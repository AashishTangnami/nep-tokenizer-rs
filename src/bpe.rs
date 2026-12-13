//! SentencePiece BPE, using weighted word types and an inverted index of bigrams.
//! The wire fields correspond to google/sentencepiece/src/sentencepiece_model.proto.
use crate::fast::{Map, Normalizer as TextNormalizer};
use anyhow::{Result, anyhow, bail, ensure};
use prost::Message;
use rayon::prelude::*;
use std::{
    cmp::Reverse,
    collections::HashSet,
    hash::BuildHasher,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use unicode_script::{Script, UnicodeScript};

#[derive(Clone, Message)]
pub struct Piece {
    #[prost(string, required, tag = "1")]
    pub text: String,
    #[prost(float, required, tag = "2")]
    pub score: f32,
    #[prost(int32, required, tag = "3")]
    pub kind: i32,
}
#[derive(Clone, Message)]
pub struct Spec {
    #[prost(int32, required, tag = "3")]
    pub model_type: i32,
    #[prost(int32, required, tag = "4")]
    pub vocab_size: i32,
    #[prost(float, required, tag = "10")]
    pub coverage: f32,
    #[prost(string, repeated, tag = "31")]
    pub user_symbols: Vec<String>,
    #[prost(bool, required, tag = "35")]
    pub byte_fallback: bool,
}
#[derive(Clone, Message)]
pub struct Normalizer {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(bytes = "vec", tag = "2")]
    pub map: Vec<u8>,
}
#[derive(Clone, Message)]
pub struct Model {
    #[prost(message, repeated, tag = "1")]
    pub pieces: Vec<Piece>,
    #[prost(message, required, tag = "2")]
    pub trainer: Spec,
    #[prost(message, required, tag = "3")]
    pub normalizer: Normalizer,
}

impl Model {
    pub fn new(
        name: &str,
        coverage: f32,
        byte_fallback: bool,
        symbols: Vec<String>,
    ) -> Result<Self> {
        ensure!(
            (0.98..=1.).contains(&coverage),
            "coverage must be between 0.98 and 1.0"
        );
        let map: &[u8] = match name {
            "identity" => &[],
            "nfkc" => include_bytes!("../assets/nfkc.bin"),
            "nmt_nfkc" => include_bytes!("../assets/nmt_nfkc.bin"),
            _ => bail!("normalizer must be nfkc, nmt_nfkc or identity"),
        };
        let mut pieces = vec![];
        let mut seen = HashSet::new();
        let mut add = |text: &str, kind| -> Result<()> {
            ensure!(
                !text.is_empty()
                    && !text.contains(['\n', '\t', '\r', '\0'])
                    && seen.insert(text.to_owned()),
                "invalid or duplicate symbol {text:?}"
            );
            pieces.push(Piece {
                text: text.into(),
                kind,
                score: 0.0,
            });
            Ok(())
        };
        add("<unk>", 2)?;
        add("<s>", 3)?;
        add("</s>", 3)?;
        for s in &symbols {
            add(s, 4)?;
        }
        if byte_fallback {
            for i in 0..256 {
                add(&format!("<0x{i:02X}>"), 6)?;
            }
        }
        let trainer = Spec {
            model_type: 2,
            vocab_size: pieces.len() as i32,
            coverage,
            user_symbols: symbols,
            byte_fallback,
        };
        Ok(Self {
            pieces,
            trainer,
            normalizer: Normalizer {
                name: name.into(),
                map: map.to_vec(),
            },
        })
    }
}

const SPACE: &[u8] = "▁".as_bytes();
/// Word counts are merged in this many independent groups.
const SHARDS: usize = 256;

/// Counts the words of training text. Several can count in parallel and be
/// learned from together, because every figure they keep is a sum.
pub struct Corpus {
    normalizer: TextNormalizer,
    reserved: regex::bytes::Regex,
    /// Each distinct word with its leading `▁`, and how often it occurred.
    words: Map<Box<[u8]>, u64>,
    /// How many `▁` the normalized lines held.
    spaces: u64,
    line: Vec<u8>,
    marks: Vec<usize>,
    pub used: u64,
}
impl Corpus {
    pub fn new(model: &Model) -> Result<Self> {
        let mut keys = model
            .pieces
            .iter()
            .map(|p| regex::escape(&p.text))
            .collect::<Vec<_>>();
        keys.sort_by_key(|s| Reverse(s.len()));
        let symbols = model.pieces.iter().filter(|p| p.kind == 4);
        Ok(Self {
            normalizer: TextNormalizer::new(
                &model.normalizer.map,
                symbols.map(|p| p.text.clone()),
            )?,
            reserved: regex::bytes::Regex::new(&keys.join("|"))?,
            words: Map::default(),
            spaces: 0,
            line: Vec::new(),
            marks: Vec::new(),
            used: 0,
        })
    }
    #[inline]
    fn word(words: &mut Map<Box<[u8]>, u64>, key: &[u8]) {
        match words.get_mut(key) {
            Some(count) => *count += 1,
            None => {
                words.insert(key.into(), 1);
            }
        }
    }
    pub fn add(&mut self, s: &str) -> Result<()> {
        if s.len() > 4192 || s.is_empty() {
            return Ok(());
        }
        let (line, marks) = (&mut self.line, &mut self.marks);
        self.normalizer.normalize_marked(s, line, marks);
        match self.reserved.replace_all(line, &b"\x1f"[..]) {
            // The usual line: no reserved symbol, so the normalizer's marks
            // are the word boundaries and each word is counted where it lies.
            std::borrow::Cow::Borrowed(_) if marks.first() == Some(&0) => {
                self.spaces += marks.len() as u64;
                marks.push(line.len());
                for at in marks.windows(2) {
                    if at[1] - at[0] > SPACE.len() {
                        Self::word(&mut self.words, &line[at[0]..at[1]])
                    }
                }
            }
            text => {
                let mut key = SPACE.to_vec();
                let mut rest = &*text;
                loop {
                    let end = rest
                        .windows(SPACE.len())
                        .position(|w| w == SPACE)
                        .unwrap_or(rest.len());
                    if end > 0 {
                        key.truncate(SPACE.len());
                        key.extend_from_slice(&rest[..end]);
                        Self::word(&mut self.words, &key)
                    }
                    if end == rest.len() {
                        break;
                    }
                    self.spaces += 1;
                    rest = &rest[end + SPACE.len()..];
                }
            }
        }
        self.used += 1;
        Ok(())
    }
    /// Smaller vocabularies reuse the initial merge sequence of the largest model.
    pub fn learn(self, base: &Model, max_vocab: usize) -> Result<Vocabulary> {
        Self::learn_all(vec![self], base, max_vocab)
    }
    /// The distinct words of all counters with their summed counts.
    fn unique(tables: Vec<Map<Box<[u8]>, u64>>) -> Result<Vec<(String, u64)>> {
        let text = |(word, n): (Box<[u8]>, u64)| -> Result<(String, u64)> {
            let word = String::from_utf8(word.into_vec())
                .map_err(|_| anyhow!("normalization produced invalid UTF-8"))?;
            Ok((word, n))
        };
        if tables.len() == 1 {
            let only = tables.into_iter().flatten().collect::<Vec<_>>();
            return only.into_par_iter().map(text).collect();
        }
        // A word has the same shard in every table, so the shards can be
        // summed side by side. The middle bits of the hash choose the shard:
        // the tables themselves use its two ends.
        let hasher = crate::fast::Seeded::default();
        let mut split = tables
            .into_par_iter()
            .map(|table| {
                let mut shards = vec![Vec::new(); SHARDS];
                for (word, n) in table {
                    let shard = (hasher.hash_one(&word) >> 28) as usize % SHARDS;
                    shards[shard].push((word, n))
                }
                shards
            })
            .collect::<Vec<_>>();
        let shards = (0..SHARDS)
            .map(|k| {
                split
                    .iter_mut()
                    .map(|shards| std::mem::take(&mut shards[k]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let merged = shards
            .into_par_iter()
            .map(|lists| {
                let largest = lists.iter().map(Vec::len).max().unwrap_or(0);
                let mut sum: Map<Box<[u8]>, u64> = Map::default();
                sum.reserve(largest);
                for (word, n) in lists.into_iter().flatten() {
                    *sum.entry(word).or_default() += n
                }
                sum.into_iter().map(text).collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(merged.into_iter().flatten().collect())
    }
    /// Learns from the text counted by all of `parts`.
    pub fn learn_all(parts: Vec<Self>, base: &Model, max_vocab: usize) -> Result<Vocabulary> {
        let spaces = parts.iter().map(|part| part.spaces).sum::<u64>();
        let words = Self::unique(parts.into_iter().map(|part| part.words).collect())?;
        // A character occurs as often as the words that hold it. Every `▁` of
        // the text was counted as it was read.
        let size = words.len().div_ceil(rayon::current_num_threads().max(1));
        let counts = words
            .par_chunks(size.max(1))
            .map(|words| {
                let mut bmp = vec![0u64; 0x10000];
                let mut astral: Map<char, u64> = Map::default();
                for (word, n) in words {
                    for c in word[SPACE.len()..].chars() {
                        if matches!(c, '\x1f' | '\0' | '▅') {
                            continue;
                        }
                        match bmp.get_mut(c as usize) {
                            Some(count) => *count += n,
                            None => *astral.entry(c).or_default() += n,
                        }
                    }
                }
                (bmp, astral)
            })
            .collect::<Vec<_>>();
        let mut total: Map<char, u64> = Map::default();
        if spaces > 0 {
            total.insert('▁', spaces);
        }
        for (bmp, astral) in counts {
            for (code, count) in bmp.into_iter().enumerate() {
                if count > 0
                    && let Some(c) = char::from_u32(code as u32)
                {
                    *total.entry(c).or_default() += count
                }
            }
            for (c, count) in astral {
                *total.entry(c).or_default() += count
            }
        }
        let mut chars: Vec<(char, u64)> = total.into_iter().collect();
        let total = chars.iter().map(|&(_, count)| count).sum::<u64>();
        ensure!(
            total > 0,
            "no eligible training text (check filters and 4192-byte line limit)"
        );
        chars.sort_unstable_by_key(|&(c, count)| (Reverse(count), c));
        let mut alphabet = Vec::new();
        // The symbol of each character: a table up to U+FFFF, a map beyond.
        let mut table = vec![UNKNOWN; 0x10000];
        let mut beyond: Map<char, u32> = Map::default();
        let mut count = 0;
        for (c, freq) in chars {
            if (count as f64 / total as f64) as f32 >= base.trainer.coverage {
                break;
            }
            count += freq;
            let id = alphabet.len() as u32;
            match table.get_mut(c as usize) {
                Some(slot) => *slot = id,
                None => {
                    beyond.insert(c, id);
                }
            }
            alphabet.push(c.to_string());
        }
        let reserved = base.pieces.len() + alphabet.len();
        ensure!(
            max_vocab >= reserved,
            "need at least {reserved} entries for alphabet and special symbols"
        );
        // The words are laid out in parts, one thread each, with the pairs of
        // each part listed beside it. A part count that is a power of two lets
        // a word's name hold its part.
        let large = || anyhow!("more than 4 billion symbols in distinct words");
        let count = (2 * rayon::current_num_threads())
            .next_power_of_two()
            .clamp(1, 32);
        let size = words.len().div_ceil(count).max(1);
        let (mut parts, lists): (Vec<_>, Vec<_>) = words
            .par_chunks(size)
            .map(|words| -> Result<_> {
                let mut block: Vec<u32> = Vec::new();
                let mut pairs: Map<Pair, Occurrences> = Map::default();
                for (word, n) in words {
                    let at = block.len();
                    let name = u32::try_from(at).map_err(|_| large())?;
                    block.extend([0, *n as u32, (*n >> 32) as u32]);
                    block.extend(word.chars().map(|c| match table.get(c as usize) {
                        Some(&id) => id,
                        None => beyond.get(&c).copied().unwrap_or(UNKNOWN),
                    }));
                    block[at] = (block.len() - at - HEAD) as u32;
                    for xy in block[at + HEAD..].windows(2) {
                        // A pair with a character outside the alphabet can never merge.
                        if xy[0] == UNKNOWN || xy[1] == UNKNOWN {
                            continue;
                        }
                        let hit = pairs.entry((xy[0], xy[1])).or_default();
                        hit.freq += n;
                        if hit.words.as_slice().last() != Some(&name) {
                            hit.words.push(name)
                        }
                    }
                }
                Ok((block, pairs))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        drop(words);
        let mut shift = 32 - count.trailing_zeros();
        let longest = parts.iter().map(Vec::len).max().unwrap_or(0);
        // What to add to a word's place in its part to get its name.
        let mut starts = (0..parts.len() as u64)
            .map(|part| (part << shift) as u32)
            .collect::<Vec<_>>();
        if longest as u64 > 1 << shift {
            // Too long for names with a part in them: make it one part.
            let mut whole: Vec<u32> = Vec::new();
            for (start, part) in starts.iter_mut().zip(&parts) {
                *start = u32::try_from(whole.len()).map_err(|_| large())?;
                whole.extend_from_slice(part)
            }
            u32::try_from(whole.len()).map_err(|_| large())?;
            parts = vec![whole];
            shift = 32;
        }
        let mut idx: Map<Pair, Occurrences> = Map::default();
        for pairs in &lists {
            for (pair, found) in pairs {
                idx.entry(*pair).or_default().freq += found.freq
            }
        }
        // Joined in the order of the parts, every list is ascending.
        idx.par_iter_mut().for_each(|(pair, hit)| {
            let found = lists
                .iter()
                .zip(&starts)
                .filter_map(|(pairs, start)| pairs.get(pair).map(|found| (found, *start)))
                .collect::<Vec<_>>();
            let room = found
                .iter()
                .map(|(found, _)| found.words.as_slice().len())
                .sum();
            let mut named = Vec::new();
            for (found, start) in found {
                named.clear();
                named.extend(found.words.as_slice().iter().map(|at| at + start));
                hit.words.extend(&named, room)
            }
        });
        drop(lists);
        let blocks = Blocks { parts, shift };
        let merges = learn_merges(blocks, idx, &alphabet, max_vocab - reserved)?;
        Ok(Vocabulary { alphabet, merges })
    }
}
pub struct Vocabulary {
    alphabet: Vec<String>,
    merges: Vec<String>,
}
impl Vocabulary {
    pub fn model(&self, base: &Model, vocab: usize) -> Result<Model> {
        let mut model = base.clone();
        let fixed = base.pieces.len() + self.alphabet.len();
        ensure!(
            (fixed..=fixed + self.merges.len()).contains(&vocab),
            "vocab {vocab} outside {fixed}..={}",
            fixed + self.merges.len()
        );
        model.trainer.vocab_size = vocab.try_into()?;
        for (i, text) in self.merges[..vocab - fixed]
            .iter()
            .chain(&self.alphabet)
            .enumerate()
        {
            model.pieces.push(Piece {
                text: text.clone(),
                score: -(i as f32),
                kind: 1,
            });
        }
        Ok(model)
    }
}
const UNKNOWN: u32 = u32::MAX;
type Pair = (u32, u32);
/// All distinct words live in one block of numbers. A word is its length, the
/// low and high half of its count, then its symbols. A word is named by where
/// it starts, so reaching it costs one memory access.
const HEAD: usize = 3;
/// A list of words. Most pairs occur in a handful of words, and a list that
/// short is kept in place instead of in memory of its own.
enum Words {
    Few(u8, [u32; FEW]),
    Many(Vec<u32>),
}
const FEW: usize = 5;
impl Default for Words {
    fn default() -> Self {
        Self::Few(0, [0; FEW])
    }
}
impl Words {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Few(len, items) => &items[..*len as usize],
            Self::Many(items) => items,
        }
    }
    #[inline]
    fn push(&mut self, word: u32) {
        match self {
            Self::Few(len, items) if (*len as usize) < FEW => {
                items[*len as usize] = word;
                *len += 1
            }
            Self::Few(_, items) => {
                let mut list = Vec::with_capacity(4 * FEW);
                list.extend_from_slice(items);
                list.push(word);
                *self = Self::Many(list)
            }
            Self::Many(items) => items.push(word),
        }
    }
    /// Adds `more` words at the end, with room for `room` in all.
    fn extend(&mut self, more: &[u32], room: usize) {
        if let Self::Few(len, items) = self
            && *len as usize + more.len() > FEW
        {
            let mut list = Vec::with_capacity(room.max(*len as usize + more.len()));
            list.extend_from_slice(&items[..*len as usize]);
            *self = Self::Many(list)
        }
        match self {
            Self::Few(..) => more.iter().for_each(|&word| self.push(word)),
            Self::Many(items) => items.extend_from_slice(more),
        }
    }
    fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Few(len, items) => items[..len as usize].to_vec(),
            Self::Many(items) => items,
        }
    }
}
#[derive(Default)]
struct Occurrences {
    freq: u64,
    /// Words that held the pair when they were listed, in ascending order.
    words: Words,
}
/// Where the count changes of one merge of (a, b) into z are collected.
/// `Side` names the pair: lost (x, a), lost (b, y), new (x, z) or new (z, y).
#[derive(Clone, Copy)]
enum Side {
    LostLeft,
    LostRight,
    NewLeft,
    NewRight,
}
trait Sink {
    /// `symbol` is x or y. `word` is the word that gained a new pair.
    fn add(&mut self, side: Side, symbol: u32, n: u64, word: Option<u32>);
}
/// Dense counts indexed by symbol, for the many merges that touch few words.
#[derive(Default)]
struct Tally {
    amount: Vec<u64>,
    words: Vec<Words>,
    touched: Vec<u32>,
}
impl Tally {
    fn drain(&mut self) -> impl Iterator<Item = (u32, u64, Words)> + '_ {
        let (amount, words) = (&mut self.amount, &mut self.words);
        self.touched.drain(..).map(move |s| {
            let at = s as usize;
            (
                s,
                std::mem::take(&mut amount[at]),
                words.get_mut(at).map(std::mem::take).unwrap_or_default(),
            )
        })
    }
}
#[derive(Default)]
struct Dense([Tally; 4]);
impl Dense {
    /// Makes room for `symbols` symbols. Only new pairs keep lists of words.
    fn fit(&mut self, symbols: usize) {
        for (side, tally) in self.0.iter_mut().enumerate() {
            tally.amount.resize(symbols, 0);
            if side >= Side::NewLeft as usize {
                tally.words.resize_with(symbols, Words::default)
            }
        }
    }
}
thread_local! {
    /// Each thread's counts for its share of a merge.
    static TALLY: std::cell::RefCell<Dense> = std::cell::RefCell::new(Dense::default());
}
impl Sink for Dense {
    #[inline]
    fn add(&mut self, side: Side, symbol: u32, n: u64, word: Option<u32>) {
        let tally = &mut self.0[side as usize];
        let at = symbol as usize;
        if tally.amount[at] == 0 {
            tally.touched.push(symbol)
        }
        tally.amount[at] += n;
        if let Some(i) = word
            && tally.words[at].as_slice().last() != Some(&i)
        {
            tally.words[at].push(i)
        }
    }
}
/// Applies one merge to the word at `at` of `block`, in place. `word` is the
/// name of the word in the whole block. Returns the weight of the pairs merged.
#[inline]
fn rewrite(
    block: &mut [u32],
    at: usize,
    word: u32,
    best: Pair,
    new_id: u32,
    sink: &mut impl Sink,
) -> u64 {
    let len = block[at] as usize;
    let n = block[at + 1] as u64 | (block[at + 2] as u64) << 32;
    let ids = &mut block[at + HEAD..at + HEAD + len];
    // A list can name a word that no longer holds the pair.
    let Some(first) = ids.windows(2).position(|p| (p[0], p[1]) == best) else {
        return 0;
    };
    let mut add = |side, symbol, word| {
        // A pair with a character outside the alphabet is not tracked.
        if symbol != UNKNOWN {
            sink.add(side, symbol, n, word)
        }
    };
    // Symbols before `write` are rewritten. Those from `read - 1` on are still the old ones.
    let (mut read, mut write, mut sites, mut merged) = (first, first, 0, false);
    while read < ids.len() {
        if read + 1 < ids.len() && (ids[read], ids[read + 1]) == best {
            // The pair to the left was counted by the previous merge if it ended here.
            if read > 0 && !merged {
                add(Side::LostLeft, ids[read - 1], None)
            }
            if read + 2 < ids.len() {
                add(Side::LostRight, ids[read + 2], None)
            }
            if write > 0 {
                add(Side::NewLeft, ids[write - 1], Some(word))
            }
            ids[write] = new_id;
            read += 2;
            sites += 1;
            merged = true;
        } else {
            if merged {
                add(Side::NewRight, ids[read], Some(word))
            }
            ids[write] = ids[read];
            read += 1;
            merged = false;
        }
        write += 1;
    }
    block[at] = write as u32;
    n * sites
}
/// Words are visited in an order that the processor cannot predict. Reading a
/// word a few steps early lets its memory arrive while earlier words are handled.
const AHEAD: usize = 8;
/// For each kind of neighbour pair: the other symbol, the weight and the words.
type Changes = [Vec<(u32, u64, Words)>; 4];
/// The words of the corpus, divided into parts that threads can take turns
/// to own. A word's name holds its part in the high bits and its start there
/// in the low ones, so names ascend with the parts.
struct Blocks {
    parts: Vec<Vec<u32>>,
    shift: u32,
}
impl Blocks {
    #[inline]
    fn part(&self, name: u32) -> usize {
        (name as u64 >> self.shift) as usize
    }
    /// The bits of a name that say where the word starts in its part.
    fn mask(&self) -> u32 {
        ((1u64 << self.shift) - 1) as u32
    }
}
/// A part of the words that a job has taken, with the range of the merge's
/// positions that lies in it.
type Taken = (usize, Vec<u32>, std::ops::Range<usize>);
/// Applies one merge on this thread to the words of `parts`, which are named
/// in `positions`. Returns the weight of the pairs merged and the changes to others.
fn rewrite_share(
    parts: &mut [Taken],
    mask: u32,
    positions: &[u32],
    best: Pair,
    new_id: u32,
) -> (u64, Changes) {
    TALLY.with_borrow_mut(|dense| {
        dense.fit(new_id as usize + 1);
        let mut lost = 0;
        for (_, block, range) in parts {
            let positions = &positions[range.clone()];
            for (k, &word) in positions.iter().enumerate() {
                if let Some(&soon) = positions.get(k + AHEAD) {
                    std::hint::black_box(block[(soon & mask) as usize]);
                }
                lost += rewrite(block, (word & mask) as usize, word, best, new_id, dense);
            }
        }
        let mut sides = dense.0.iter_mut().map(|tally| tally.drain().collect());
        (lost, std::array::from_fn(|_| sides.next().unwrap()))
    })
}
/// A share of one merge: neighbouring parts and what to do in them. The parts
/// travel with the job and come back with the result, so no two threads ever
/// hold the same words.
struct Job {
    order: usize,
    parts: Vec<Taken>,
    positions: Arc<Vec<u32>>,
    mask: u32,
    best: Pair,
    new_id: u32,
}
struct Done {
    parts: Vec<Taken>,
    lost: u64,
    changes: Changes,
}
/// How long a worker without a job keeps looking for one before it sleeps.
const AWAKE: std::time::Duration = std::time::Duration::from_micros(500);
/// A job holds at least this many words, so that it is worth handing over.
const JOB: usize = 256;
/// Threads that stay awake between merges. A merge takes microseconds, which
/// is less than it takes to wake a sleeping thread, so the workers poll for
/// jobs and only sleep once the merges have become too small to share.
struct Pool {
    /// One place per job of the merge being shared, and one for its result.
    /// A job is claimed by number, so nobody ever waits for a lock.
    jobs: Vec<Mutex<Option<Job>>>,
    done: Vec<Mutex<Option<Done>>>,
    /// How many jobs the merge has, the next one to claim and how many are done.
    count: AtomicUsize,
    next: AtomicUsize,
    finished: AtomicUsize,
    /// How many merges have been shared. A change keeps every worker awake.
    shared: AtomicUsize,
    stop: AtomicBool,
    failed: AtomicBool,
    asleep: AtomicUsize,
    sleepers: Mutex<Vec<std::thread::Thread>>,
}
/// Ends the workers when the merge loop is over, however it ends.
struct Stop<'a>(&'a Pool);
impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.stop.store(true, Ordering::SeqCst);
        self.0.wake()
    }
}
/// Tells the merge loop when a worker has died, so that it does not wait for it.
struct Watch<'a>(&'a Pool);
impl Drop for Watch<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.failed.store(true, Ordering::SeqCst)
        }
    }
}
impl Pool {
    fn new(jobs: usize) -> Self {
        Self {
            jobs: (0..jobs).map(|_| Mutex::new(None)).collect(),
            done: (0..jobs).map(|_| Mutex::new(None)).collect(),
            count: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            shared: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            asleep: AtomicUsize::new(0),
            sleepers: Mutex::new(Vec::new()),
        }
    }
    fn wake(&self) {
        if self.asleep.load(Ordering::SeqCst) > 0 {
            for thread in self.sleepers.lock().unwrap().iter() {
                thread.unpark()
            }
        }
    }
    /// True while the merge being shared has a job that nobody has claimed.
    fn waiting(&self) -> bool {
        self.next.load(Ordering::Acquire) < self.count.load(Ordering::Acquire)
    }
    /// Does one waiting job, if there is one.
    fn step(&self) -> bool {
        if !self.waiting() {
            return false;
        }
        // A number claimed just as the merge ends finds an empty place.
        let claimed = self.next.fetch_add(1, Ordering::AcqRel);
        let Some(place) = self.jobs.get(claimed) else {
            return false;
        };
        let Some(mut job) = place.lock().unwrap().take() else {
            return false;
        };
        let (lost, changes) = rewrite_share(
            &mut job.parts,
            job.mask,
            &job.positions,
            job.best,
            job.new_id,
        );
        *self.done[job.order].lock().unwrap() = Some(Done {
            parts: job.parts,
            lost,
            changes,
        });
        self.finished.fetch_add(1, Ordering::Release);
        true
    }
    fn work(&self) {
        let _watch = Watch(self);
        self.sleepers.lock().unwrap().push(std::thread::current());
        let mut since = std::time::Instant::now();
        let mut shared = 0;
        while !self.stop.load(Ordering::Relaxed) {
            let now = self.shared.load(Ordering::Relaxed);
            if self.step() || now != shared {
                shared = now;
                since = std::time::Instant::now()
            } else if since.elapsed() < AWAKE {
                std::hint::spin_loop()
            } else {
                self.asleep.fetch_add(1, Ordering::SeqCst);
                if !self.waiting() && !self.stop.load(Ordering::SeqCst) {
                    std::thread::park_timeout(std::time::Duration::from_millis(5))
                }
                self.asleep.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
    /// Applies one merge with every thread. `positions` must be ascending.
    /// Returns what each job found, in the order of the words.
    fn share(
        &self,
        blocks: &mut Blocks,
        positions: Vec<u32>,
        best: Pair,
        new_id: u32,
    ) -> Vec<(u64, Changes)> {
        let positions = Arc::new(positions);
        let mask = blocks.mask();
        // Each job takes neighbouring parts until it has its share of the words.
        let share = positions.len().div_ceil(blocks.parts.len()).max(JOB);
        let mut count = 0;
        self.finished.store(0, Ordering::SeqCst);
        let (mut from, mut held, mut parts) = (0, 0, Vec::new());
        while from < positions.len() {
            let part = blocks.part(positions[from]);
            let to = from + positions[from..].partition_point(|&name| blocks.part(name) == part);
            parts.push((part, std::mem::take(&mut blocks.parts[part]), from..to));
            held += to - from;
            from = to;
            if held >= share || from == positions.len() {
                *self.jobs[count].lock().unwrap() = Some(Job {
                    order: count,
                    parts: std::mem::take(&mut parts),
                    positions: positions.clone(),
                    mask,
                    best,
                    new_id,
                });
                count += 1;
                held = 0;
            }
        }
        // The jobs are in place before any number can be claimed.
        self.next.store(0, Ordering::Release);
        self.count.store(count, Ordering::Release);
        self.shared.fetch_add(1, Ordering::Relaxed);
        self.wake();
        // This thread does its part too, so the merge ends even with no worker.
        while self.finished.load(Ordering::Acquire) < count {
            assert!(
                !self.failed.load(Ordering::Relaxed),
                "a merge worker failed"
            );
            if !self.step() {
                std::hint::spin_loop()
            }
        }
        self.count.store(0, Ordering::Release);
        self.done[..count]
            .iter()
            .map(|place| {
                let done = place.lock().unwrap().take().expect("every job is done");
                for (part, block, _) in done.parts {
                    blocks.parts[part] = block
                }
                (done.lost, done.changes)
            })
            .collect()
    }
}
/// The scripts of a symbol's characters, as the merge rule sees them.
#[derive(Clone, Copy, PartialEq)]
enum Scripts {
    None,
    One(Script),
    Mixed,
}
impl Scripts {
    fn of(text: &str, leading: bool) -> Self {
        let mut all = Self::None;
        for (i, c) in text.chars().enumerate() {
            if c == '▁' && i == 0 && leading {
                continue;
            }
            let s = match c.script() {
                Script::Inherited => continue,
                Script::Hiragana | Script::Katakana => Script::Han,
                _ if c == 'ー' => Script::Han,
                s => s,
            };
            all = all.then(Self::One(s));
        }
        all
    }
    fn then(self, next: Self) -> Self {
        match (self, next) {
            (Self::Mixed, _) | (_, Self::Mixed) => Self::Mixed,
            (Self::None, s) | (s, Self::None) => s,
            (Self::One(a), Self::One(b)) if a == b => self,
            _ => Self::Mixed,
        }
    }
}
/// What decides whether two symbols may merge, kept per symbol so that a
/// candidate is checked without building its text.
#[derive(Clone, Copy)]
struct Shape {
    chars: u32,
    /// Scripts when the symbol starts a piece. A leading `▁` does not count.
    lead: Scripts,
    /// Scripts when the symbol follows another one.
    tail: Scripts,
}
impl Shape {
    fn of(text: &str) -> Self {
        Self {
            chars: text.chars().count() as u32,
            lead: Scripts::of(text, true),
            tail: Scripts::of(text, false),
        }
    }
    fn join(self, right: Self) -> Self {
        Self {
            chars: self.chars + right.chars,
            lead: self.lead.then(right.tail),
            tail: self.tail.then(right.tail),
        }
    }
}
#[derive(Clone, Copy)]
struct Candidate {
    freq: u64,
    pair: Pair,
    chars: u32,
}
/// A max-heap of merge candidates. The most frequent pair leaves first. Ties
/// prefer the shortest piece, then the lexical minimum, then the larger pair.
/// Texts are compared through `names`, so a candidate holds no string.
#[derive(Default)]
struct Queue(Vec<Candidate>);
impl Queue {
    fn before(a: &Candidate, b: &Candidate, names: &[String]) -> bool {
        if a.freq != b.freq {
            return a.freq > b.freq;
        }
        if a.chars != b.chars {
            return a.chars < b.chars;
        }
        let text = |c: &Candidate| {
            let (left, right) = (&names[c.pair.0 as usize], &names[c.pair.1 as usize]);
            left.bytes().chain(right.bytes())
        };
        text(a).cmp(text(b)).then(b.pair.cmp(&a.pair)).is_lt()
    }
    fn push(&mut self, new: Candidate, names: &[String]) {
        let v = &mut self.0;
        v.push(new);
        let mut i = v.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !Self::before(&v[i], &v[parent], names) {
                break;
            }
            v.swap(i, parent);
            i = parent;
        }
    }
    fn pop(&mut self, names: &[String]) -> Option<Candidate> {
        let v = &mut self.0;
        if v.is_empty() {
            return None;
        }
        let top = v.swap_remove(0);
        let mut i = 0;
        loop {
            let (left, right) = (2 * i + 1, 2 * i + 2);
            if left >= v.len() {
                break;
            }
            let child = if right < v.len() && Self::before(&v[right], &v[left], names) {
                right
            } else {
                left
            };
            if !Self::before(&v[child], &v[i], names) {
                break;
            }
            v.swap(i, child);
            i = child;
        }
        Some(top)
    }
}
fn push(q: &mut Queue, pair: Pair, freq: u64, names: &[String], shapes: &[Shape]) {
    if freq == 0 || pair.0 == UNKNOWN || pair.1 == UNKNOWN {
        return;
    }
    let shape = shapes[pair.0 as usize].join(shapes[pair.1 as usize]);
    if shape.chars <= 16 && shape.lead != Scripts::Mixed {
        q.push(
            Candidate {
                freq,
                pair,
                chars: shape.chars,
            },
            names,
        )
    }
}
/// A merge that touches at least this many words per part is shared between threads.
const SHARED: usize = 48;
fn learn_merges(
    blocks: Blocks,
    idx: Map<Pair, Occurrences>,
    alphabet: &[String],
    goal: usize,
) -> Result<Vec<String>> {
    let pool = Pool::new(blocks.parts.len());
    let workers = if blocks.parts.len() > 1 {
        rayon::current_num_threads().saturating_sub(1)
    } else {
        0
    };
    if workers == 0 {
        return merge_loop(blocks, idx, alphabet, goal, None);
    }
    rayon::scope(|scope| {
        let _stop = Stop(&pool);
        for _ in 0..workers {
            scope.spawn(|_| pool.work())
        }
        merge_loop(blocks, idx, alphabet, goal, Some(&pool))
    })
}
fn merge_loop(
    mut blocks: Blocks,
    mut idx: Map<Pair, Occurrences>,
    alphabet: &[String],
    goal: usize,
    pool: Option<&Pool>,
) -> Result<Vec<String>> {
    let mut names = alphabet.to_vec();
    let mut shapes: Vec<Shape> = names.iter().map(|s| Shape::of(s)).collect();
    let mut q = Queue::default();
    for (&pair, hit) in &idx {
        push(&mut q, pair, hit.freq, &names, &shapes)
    }
    let mut seen = HashSet::new();
    let mask = blocks.mask();
    let shared = blocks.parts.len() * SHARED;
    // Where each symbol is in the joined list of a side, while shares are joined.
    let mut slots: Vec<u32> = Vec::new();
    while seen.len() < goal {
        let Some(top) = q.pop(&names) else {
            bail!(
                "training corpus supports {} merges, need {goal}. Supply more text or reduce vocab size",
                seen.len()
            )
        };
        let best = top.pair;
        let Some(hit) = idx.get_mut(&best) else {
            continue;
        };
        if hit.freq != top.freq {
            // The count of an existing pair only falls, and the queue is not
            // told when it does. Queue the pair again with its real count.
            let freq = hit.freq;
            push(&mut q, best, freq, &names, &shapes);
            continue;
        }
        let text = format!("{}{}", names[best.0 as usize], names[best.1 as usize]);
        if !seen.insert(text.clone()) {
            continue;
        }
        let positions = std::mem::take(&mut hit.words).into_vec();
        let new_id = u32::try_from(names.len())?;
        names.push(text);
        shapes.push(shapes[best.0 as usize].join(shapes[best.1 as usize]));
        // Every pair of a word that is not next to a merge is unchanged, so only
        // the pairs collected here change their counts.
        let (lost, mut sides) = match pool {
            Some(pool)
                if positions.len() >= shared && positions.windows(2).all(|p| p[0] < p[1]) =>
            {
                let mut found = pool.share(&mut blocks, positions, best, new_id).into_iter();
                let (mut lost, mut sides) = found.next().expect("a merge has words");
                // Lists stay ascending when the shares are joined in their order.
                slots.resize(names.len(), u32::MAX);
                for (side, all) in sides.iter_mut().enumerate() {
                    for (i, entry) in all.iter().enumerate() {
                        slots[entry.0 as usize] = i as u32
                    }
                    for share in found.as_mut_slice() {
                        for (symbol, n, words) in share.1[side].drain(..) {
                            let slot = &mut slots[symbol as usize];
                            if *slot == u32::MAX {
                                *slot = all.len() as u32;
                                all.push((symbol, n, words))
                            } else {
                                let hit = &mut all[*slot as usize];
                                hit.1 += n;
                                hit.2.extend(words.as_slice(), 0)
                            }
                        }
                    }
                    for entry in all.iter() {
                        slots[entry.0 as usize] = u32::MAX
                    }
                }
                lost += found.map(|share| share.0).sum::<u64>();
                (lost, sides)
            }
            _ => TALLY.with_borrow_mut(|dense| {
                dense.fit(names.len());
                let mut lost = 0;
                for (k, &word) in positions.iter().enumerate() {
                    if let Some(&soon) = positions.get(k + AHEAD) {
                        std::hint::black_box(
                            blocks.parts[blocks.part(soon)][(soon & mask) as usize],
                        );
                    }
                    let part = blocks.part(word);
                    let at = (word & mask) as usize;
                    lost += rewrite(&mut blocks.parts[part], at, word, best, new_id, dense);
                }
                let mut sides = dense.0.iter_mut().map(|tally| tally.drain().collect());
                (lost, std::array::from_fn(|_| sides.next().unwrap()))
            }),
        };
        let mut lower = |pair: Pair, by: u64| {
            if by > 0
                && let Some(hit) = idx.get_mut(&pair)
            {
                hit.freq -= by;
                if hit.freq == 0 {
                    idx.remove(&pair);
                }
            }
        };
        lower(best, lost);
        for (x, by, _) in sides[Side::LostLeft as usize].drain(..) {
            lower((x, best.0), by)
        }
        for (y, by, _) in sides[Side::LostRight as usize].drain(..) {
            lower((best.1, y), by)
        }
        // Pairs that hold the new symbol cannot exist yet.
        let [_, _, left, right] = sides;
        let left = left.into_iter().map(|(x, n, w)| ((x, new_id), n, w));
        let right = right.into_iter().map(|(y, n, w)| ((new_id, y), n, w));
        for (pair, freq, words) in left.chain(right) {
            idx.insert(pair, Occurrences { freq, words });
            push(&mut q, pair, freq, &names, &shapes)
        }
    }
    Ok(names.split_off(alphabet.len()))
}

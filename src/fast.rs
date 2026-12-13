//! Fast SentencePiece normalization and BPE encoding.
//!
//! The output is intended to equal sentencepiece-rs 0.2.2 and Google's
//! SentencePiece for BPE models with standard whitespace settings. Models
//! outside that set are encoded by sentencepiece-rs itself.
//!
//! Speed comes from four things: a normalizer that walks the precompiled trie
//! without allocating, splitting the normalized text at word boundaries, a
//! per-thread cache of words already encoded, and a merge loop that only
//! rechecks the neighbours of each merge.
use anyhow::{Result, anyhow, ensure};
use prost::Message;
use rayon::prelude::*;
use sentencepiece_rs::{PieceType, SentencePieceProcessor};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet, hash_map::RandomState},
    hash::{BuildHasher, Hasher},
    sync::OnceLock,
};

const SPACE: &[u8] = "▁".as_bytes();
const NONE: u32 = u32::MAX;
/// Segments up to this many symbols pick the next merge by scanning.
const SCAN_LIMIT: usize = 48;
/// Longer words are encoded each time instead of being cached.
const CACHE_KEY_BYTES: usize = 96;
const CACHE_ENTRIES: usize = 1 << 18;

/// Folded-multiply hasher. The state starts from a per-process random seed,
/// so table layout cannot be predicted from the input.
#[derive(Clone, Copy)]
pub struct Seeded(u64);
impl Default for Seeded {
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        Self(*SEED.get_or_init(|| RandomState::new().hash_one(0x6e65_7061u64) | 1))
    }
}
impl BuildHasher for Seeded {
    type Hasher = Fold;
    fn build_hasher(&self) -> Fold {
        Fold(self.0)
    }
}
pub struct Fold(u64);
#[inline]
fn mix(a: u64, b: u64) -> u64 {
    let m = (a as u128).wrapping_mul(b as u128);
    (m as u64) ^ ((m >> 64) as u64)
}
const K1: u64 = 0x9E37_79B9_7F4A_7C15;
const K2: u64 = 0xD6E8_FEB8_6659_FD93;
impl Hasher for Fold {
    #[inline]
    fn finish(&self) -> u64 {
        mix(self.0, K2)
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ (bytes.len() as u64).wrapping_mul(K2);
        let (chunks, rest) = bytes.as_chunks::<8>();
        for c in chunks {
            h = mix(h ^ u64::from_le_bytes(*c), K1);
        }
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            h = mix(h ^ u64::from_le_bytes(last), K1);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.0 = self.0.rotate_left(8) ^ v as u64;
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.0 = mix(self.0 ^ v as u64, K1);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = mix(self.0 ^ v, K1);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.0 = mix(self.0 ^ v as u64, K1);
    }
}
pub type Map<K, V> = HashMap<K, V, Seeded>;
pub type Set<K> = HashSet<K, Seeded>;

#[inline]
fn char_len(first: u8) -> usize {
    match first {
        0..=0xBF => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

/// SentencePiece text normalization for models that add a dummy prefix,
/// remove extra whitespace and escape whitespace (the defaults).
#[derive(Clone)]
pub struct Normalizer {
    units: Vec<u32>,
    blob: Vec<u8>,
    symbols: Vec<Vec<u8>>,
    first: [bool; 256],
    /// `PLAIN`, `STARTER` and `FOLLOWER` for each character up to U+FFFF.
    kinds: Vec<u8>,
    /// A space needs neither a rule nor a user symbol.
    simple_space: bool,
}
/// The character always passes through unchanged.
const PLAIN: u8 = 1;
/// The character is unchanged unless a `FOLLOWER` comes next.
const STARTER: u8 = 2;
/// The character can be the second one of a normalization rule.
const FOLLOWER: u8 = 4;
/// The code point and length of the character at `at`, up to U+FFFF.
#[inline]
fn decode(input: &[u8], at: usize) -> Option<(usize, usize)> {
    let lead = *input.get(at)? as usize;
    match lead {
        0..=0x7f => Some((lead, 1)),
        0xc0..=0xdf => Some((
            (lead & 0x1f) << 6 | (*input.get(at + 1)? as usize & 0x3f),
            2,
        )),
        0xe0..=0xef => Some((
            (lead & 0xf) << 12
                | (*input.get(at + 1)? as usize & 0x3f) << 6
                | (*input.get(at + 2)? as usize & 0x3f),
            3,
        )),
        _ => None,
    }
}
impl Normalizer {
    /// `charsmap` is the model's precompiled table. An empty table means identity.
    pub fn new(charsmap: &[u8], symbols: impl IntoIterator<Item = String>) -> Result<Self> {
        let (mut units, mut blob) = (vec![], vec![]);
        if !charsmap.is_empty() {
            ensure!(charsmap.len() > 4, "normalization rule blob is broken");
            let size = u32::from_le_bytes(charsmap[..4].try_into().unwrap()) as usize;
            ensure!(
                size < charsmap.len() - 4 && size >= 1024 && size & 0x3ff == 0,
                "normalization trie has an invalid size"
            );
            let (cells, _) = charsmap[4..4 + size].as_chunks::<4>();
            units = cells.iter().map(|c| u32::from_le_bytes(*c)).collect();
            blob = charsmap[4 + size..].to_vec();
            ensure!(
                blob.last() == Some(&0),
                "normalization data block must be null-terminated"
            );
        }
        let mut symbols: Vec<Vec<u8>> = symbols.into_iter().map(String::into_bytes).collect();
        symbols.retain(|s| !s.is_empty());
        symbols.sort_by_key(|s| Reverse(s.len()));
        let mut first = [false; 256];
        for s in &symbols {
            first[s[0] as usize] = true
        }
        let mut this = Self {
            units,
            blob,
            symbols,
            first,
            kinds: vec![0; 0x10000],
            simple_space: false,
        };
        this.simple_space = !this.first[b' ' as usize] && this.rule(b" ").is_none();
        let mut utf8 = [0; 4];
        for code in 0..=0xffff {
            let Some(c) = char::from_u32(code) else {
                continue;
            };
            let text = c.encode_utf8(&mut utf8).as_bytes();
            // Spaces and `▁` have their own handling. A character that may
            // start a user symbol or has a replacement needs the full step.
            if matches!(c, ' ' | '▁') || this.first[text[0] as usize] {
                continue;
            }
            match this.rule(text) {
                None => this.kinds[code as usize] |= PLAIN,
                Some((_, true)) => {}
                Some((node, false)) => {
                    this.kinds[code as usize] |= STARTER;
                    this.followers(node, 0, 0, 0)
                }
            }
        }
        Ok(this)
    }
    #[inline]
    fn offset(unit: u32) -> usize {
        ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
    }
    /// The trie node after `byte`, and whether a rule ends there.
    #[inline]
    fn step(&self, node: usize, byte: u8) -> Option<(usize, bool)> {
        let at = node ^ byte as usize;
        let unit = *self.units.get(at)?;
        (unit & ((1 << 31) | 0xff) == byte as u32)
            .then(|| (at ^ Self::offset(unit), (unit >> 8) & 1 == 1))
    }
    /// The node that all of `text` leads to, and whether a rule ends there.
    fn rule(&self, text: &[u8]) -> Option<(usize, bool)> {
        let mut found = (Self::offset(*self.units.first()?), false);
        for &byte in text {
            found = self.step(found.0, byte)?
        }
        Some(found)
    }
    /// Marks every character that some rule accepts after `node`.
    /// `code` holds the bits of the character read so far and `left` its missing bytes.
    fn followers(&mut self, node: usize, code: usize, left: u8, depth: u8) {
        for byte in 0..=255u8 {
            let (code, left) = match (depth, byte) {
                (0, 0..=0x7f) => (byte as usize, 0),
                (0, 0xc0..=0xdf) => (byte as usize & 0x1f, 1),
                (0, 0xe0..=0xef) => (byte as usize & 0xf, 2),
                (1.., 0x80..=0xbf) => (code << 6 | (byte as usize & 0x3f), left - 1),
                // Longer characters are never copied in a run.
                _ => continue,
            };
            let Some((next, _)) = self.step(node, byte) else {
                continue;
            };
            if left == 0 {
                self.kinds[code] |= FOLLOWER
            } else {
                self.followers(next, code, left, depth + 1)
            }
        }
    }
    /// The length of the run at the start of `input` that normalization leaves unchanged.
    #[inline]
    fn plain_run(&self, input: &[u8]) -> usize {
        let mut at = 0;
        while let Some((code, len)) = decode(input, at) {
            let kind = self.kinds[code];
            if kind & PLAIN == 0 {
                if kind & STARTER == 0 {
                    break;
                }
                // Unchanged unless the next character continues a rule.
                let next = at + len;
                if next < input.len()
                    && decode(input, next).is_none_or(|(code, _)| self.kinds[code] & FOLLOWER != 0)
                {
                    break;
                }
            }
            at += len;
        }
        at
    }
    /// The longest user symbol at the start of `input`, if any.
    #[inline]
    fn symbol(&self, input: &[u8]) -> Option<&[u8]> {
        if !self.first[input[0] as usize] {
            return None;
        }
        self.symbols
            .iter()
            .find(|s| input.starts_with(s))
            .map(Vec::as_slice)
    }
    /// The normalized form of the next unit of `input` and the bytes it consumed.
    #[inline]
    fn prefix<'a>(&'a self, input: &'a [u8]) -> (&'a [u8], usize) {
        if let Some(s) = self.symbol(input) {
            return (s, s.len());
        }
        if let Some(&root) = self.units.first() {
            let mut node = Self::offset(root);
            let mut best = None;
            for (i, &byte) in input.iter().enumerate() {
                let Some((next, ends)) = self.step(node, byte) else {
                    break;
                };
                node = next;
                if ends && let Some(&value) = self.units.get(node) {
                    best = Some(((value & 0x7fff_ffff) as usize, i + 1));
                }
            }
            if let Some((at, used)) = best
                && let Some(tail) = self.blob.get(at..)
                && let Some(end) = tail.iter().position(|&b| b == 0)
            {
                return (&tail[..end], used);
            }
        }
        let n = char_len(input[0]).min(input.len());
        (&input[..n], n)
    }
    /// Writes the normalized text, with `▁` for spaces, into `out`.
    pub fn normalize_into(&self, input: &str, out: &mut Vec<u8>) {
        self.normalize_marked(input, out, &mut Vec::new())
    }
    /// `normalize_into` that also records where each `▁` of `out` starts.
    pub fn normalize_marked(&self, input: &str, out: &mut Vec<u8>, marks: &mut Vec<usize>) {
        out.clear();
        marks.clear();
        let b = input.as_bytes();
        let mut at = 0;
        while at < b.len() {
            let (text, used) = self.prefix(&b[at..]);
            if text != b" " {
                break;
            }
            at += used;
        }
        if at == b.len() {
            return;
        }
        out.reserve(b.len() - at + SPACE.len());
        marks.push(0);
        out.extend_from_slice(SPACE);
        let mut after_space = true;
        while at < b.len() {
            if b[at] == b' ' && self.simple_space {
                if !after_space {
                    marks.push(out.len());
                    out.extend_from_slice(SPACE);
                    after_space = true;
                }
                at += 1;
                continue;
            }
            let run = self.plain_run(&b[at..]);
            if run > 0 {
                out.extend_from_slice(&b[at..at + run]);
                after_space = false;
                at += run;
                continue;
            }
            let (mut text, used) = self.prefix(&b[at..]);
            if after_space {
                while text.first() == Some(&b' ') {
                    text = &text[1..]
                }
            }
            if let Some(&last) = text.last() {
                let from = out.len();
                if text.contains(&b' ') {
                    for &c in text {
                        if c == b' ' {
                            out.extend_from_slice(SPACE)
                        } else {
                            out.push(c)
                        }
                    }
                } else {
                    out.extend_from_slice(text)
                }
                after_space = last == b' ';
                // The new bytes can hold a `▁`, or complete one with the bytes before.
                let mut i = from.saturating_sub(SPACE.len() - 1);
                while i + SPACE.len() <= out.len() {
                    if out[i..].starts_with(SPACE) {
                        marks.push(i);
                        i += SPACE.len()
                    } else {
                        i += 1
                    }
                }
            }
            at += used;
        }
        while out.ends_with(SPACE) {
            out.truncate(out.len() - SPACE.len())
        }
        while marks.last().is_some_and(|&mark| mark >= out.len()) {
            marks.pop();
        }
    }
    pub fn normalize(&self, input: &str) -> Result<String> {
        let mut out = Vec::new();
        self.normalize_into(input, &mut out);
        String::from_utf8(out).map_err(|_| anyhow!("normalization produced invalid UTF-8"))
    }
}

// Only the settings that sentencepiece-rs does not expose.
#[derive(Clone, Message)]
struct Flags {
    #[prost(message, optional, tag = "2")]
    trainer: Option<TrainerFlags>,
    #[prost(message, optional, tag = "3")]
    normalizer: Option<NormalizerFlags>,
}
#[derive(Clone, Message)]
struct TrainerFlags {
    #[prost(bool, optional, tag = "24")]
    whitespace_suffix: Option<bool>,
}
#[derive(Clone, Message)]
struct NormalizerFlags {
    #[prost(bytes = "vec", optional, tag = "2")]
    map: Option<Vec<u8>>,
    #[prost(bool, optional, tag = "3")]
    dummy_prefix: Option<bool>,
    #[prost(bool, optional, tag = "4")]
    remove_extra: Option<bool>,
    #[prost(bool, optional, tag = "5")]
    escape: Option<bool>,
}

#[derive(Clone, Copy)]
struct Node {
    start: u32,
    end: u32,
    prev: u32,
    next: u32,
    /// Piece ID once this symbol is the result of a merge.
    id: u32,
    /// Piece ID and score of this symbol joined with the next one.
    pair: u32,
    score: f32,
    stamp: u32,
    frozen: bool,
    alive: bool,
}
/// Order-preserving integer form of a score that is not NaN.
#[inline]
fn rank(score: f32) -> i32 {
    let b = score.to_bits() as i32;
    b ^ ((b >> 31) & 0x7fff_ffff)
}

/// Words already encoded by one thread, plus reusable buffers.
#[derive(Default)]
pub struct Cache {
    words: Map<Box<[u8]>, (u32, u32)>,
    ids: Vec<u32>,
    text: Vec<u8>,
    nodes: Vec<Node>,
    heap: BinaryHeap<(i32, Reverse<u32>, u32, u32)>,
}

struct Fast {
    norm: Normalizer,
    /// Pieces that a merge may produce.
    merges: Map<Box<[u8]>, (u32, f32)>,
    /// Every piece, for symbols that were never merged.
    all: Map<Box<[u8]>, u32>,
    unk: u32,
    bytes: Option<Box<[u32; 256]>>,
    /// No piece spans a word boundary, so words can be encoded independently.
    words: bool,
}
impl Fast {
    fn new(sp: &SentencePieceProcessor, raw: &[u8]) -> Option<Self> {
        let model = sp.model();
        let flags = Flags::decode(raw).ok()?;
        let normalizer = flags.normalizer.unwrap_or_default();
        let standard = model.model_type() == sentencepiece_rs::ModelType::Bpe
            && normalizer.dummy_prefix.unwrap_or(true)
            && normalizer.remove_extra.unwrap_or(true)
            && normalizer.escape.unwrap_or(true)
            && !flags
                .trainer
                .and_then(|t| t.whitespace_suffix)
                .unwrap_or(false);
        if !standard || model.pieces().len() >= NONE as usize {
            return None;
        }
        let mut merges = Map::default();
        let mut all = Map::default();
        let mut symbols = vec![];
        let mut bytes = Box::new([NONE; 256]);
        let mut words = true;
        for (id, p) in model.pieces().iter().enumerate() {
            let id = id as u32;
            let text: Box<[u8]> = p.piece.as_bytes().into();
            match p.kind {
                PieceType::Normal | PieceType::UserDefined => {
                    if p.score.is_nan() {
                        return None;
                    }
                    words &= !p.piece[char_len(text[0]).min(text.len())..].contains('▁');
                    merges.insert(text.clone(), (id, p.score + 0.0));
                    if p.kind == PieceType::UserDefined {
                        symbols.push(p.piece.clone())
                    }
                }
                // Unused pieces need the resegmentation step of the reference encoder.
                PieceType::Unused => return None,
                PieceType::Byte => {
                    let hex = p.piece.strip_prefix("<0x")?.strip_suffix('>')?;
                    bytes[usize::from(u8::from_str_radix(hex, 16).ok()?)] = id
                }
                PieceType::Unknown | PieceType::Control => {}
            }
            all.insert(text, id);
        }
        let fallback = bytes.iter().any(|&id| id != NONE);
        if fallback && bytes.contains(&NONE) {
            return None;
        }
        let map = normalizer.map.unwrap_or_default();
        Some(Self {
            norm: Normalizer::new(&map, symbols).ok()?,
            merges,
            all,
            unk: model.unk_id() as u32,
            bytes: fallback.then_some(bytes),
            words,
        })
    }
    /// The candidate merge of node `i` with its right neighbour.
    #[inline]
    fn pair(&self, seg: &[u8], nodes: &mut [Node], i: u32) {
        let a = nodes[i as usize];
        let mut found = (NONE, 0.0);
        if a.next != NONE && !a.frozen {
            let b = nodes[a.next as usize];
            if !b.frozen
                && let Some(&hit) = self.merges.get(&seg[a.start as usize..b.end as usize])
            {
                found = hit
            }
        }
        let n = &mut nodes[i as usize];
        (n.pair, n.score) = found;
        n.stamp += 1;
    }
    /// Appends the IDs of one normalized segment.
    fn segment(&self, seg: &[u8], cache: &mut Cache, out: &mut Vec<u32>) {
        let nodes = &mut cache.nodes;
        nodes.clear();
        let mut at = 0;
        while at < seg.len() {
            let (len, frozen) = match self.norm.symbol(&seg[at..]) {
                Some(s) => (s.len(), true),
                None => (char_len(seg[at]).min(seg.len() - at), false),
            };
            let i = nodes.len() as u32;
            nodes.push(Node {
                start: at as u32,
                end: (at + len) as u32,
                prev: i.wrapping_sub(1),
                next: i + 1,
                id: NONE,
                pair: NONE,
                score: 0.0,
                stamp: 0,
                frozen,
                alive: true,
            });
            at += len;
        }
        let count = nodes.len();
        if count == 0 {
            return;
        }
        nodes[count - 1].next = NONE;
        for i in 0..count as u32 - 1 {
            self.pair(seg, nodes, i)
        }
        let merge = |nodes: &mut [Node], left: u32| {
            let l = nodes[left as usize];
            let r = nodes[l.next as usize];
            nodes[l.next as usize].alive = false;
            let n = &mut nodes[left as usize];
            n.end = r.end;
            n.next = r.next;
            n.id = l.pair;
            if r.next != NONE {
                nodes[r.next as usize].prev = left
            }
            self.pair(seg, nodes, left);
            if l.prev != NONE {
                self.pair(seg, nodes, l.prev)
            }
        };
        if count <= SCAN_LIMIT {
            loop {
                // The first of the highest-scoring candidates is the leftmost.
                let mut best = NONE;
                let mut i = 0;
                while i != NONE {
                    let n = &nodes[i as usize];
                    if n.pair != NONE && (best == NONE || n.score > nodes[best as usize].score) {
                        best = i
                    }
                    i = n.next;
                }
                if best == NONE {
                    break;
                }
                merge(nodes, best)
            }
        } else {
            let heap = &mut cache.heap;
            heap.clear();
            let offer = |heap: &mut BinaryHeap<_>, nodes: &[Node], i: u32| {
                let n = &nodes[i as usize];
                if n.pair != NONE {
                    heap.push((rank(n.score), Reverse(n.start), n.stamp, i))
                }
            };
            for i in 0..count as u32 {
                offer(heap, nodes, i)
            }
            while let Some((_, _, stamp, i)) = heap.pop() {
                let n = nodes[i as usize];
                if !n.alive || n.stamp != stamp || n.pair == NONE {
                    continue;
                }
                merge(nodes, i);
                offer(heap, nodes, i);
                if n.prev != NONE {
                    offer(heap, nodes, n.prev)
                }
            }
        }
        let mut i = 0;
        while i != NONE {
            let n = &nodes[i as usize];
            let text = &seg[n.start as usize..n.end as usize];
            let id = if n.id != NONE {
                n.id
            } else {
                self.all.get(text).copied().unwrap_or(self.unk)
            };
            match &self.bytes {
                Some(bytes) if id == self.unk => {
                    out.extend(text.iter().map(|&b| bytes[b as usize]))
                }
                _ => out.push(id),
            }
            i = n.next;
        }
    }
    fn word(&self, seg: &[u8], cache: &mut Cache, out: &mut Vec<u32>) {
        if seg.len() > CACHE_KEY_BYTES {
            return self.segment(seg, cache, out);
        }
        if let Some(&(at, len)) = cache.words.get(seg) {
            out.extend_from_slice(&cache.ids[at as usize..(at + len) as usize]);
            return;
        }
        let from = out.len();
        self.segment(seg, cache, out);
        if cache.words.len() < CACHE_ENTRIES && cache.ids.len() < NONE as usize / 2 {
            cache.words.insert(
                seg.into(),
                (cache.ids.len() as u32, (out.len() - from) as u32),
            );
            cache.ids.extend_from_slice(&out[from..]);
        }
    }
    fn encode(&self, text: &str, cache: &mut Cache, out: &mut Vec<u32>) -> Result<()> {
        let mut buf = std::mem::take(&mut cache.text);
        self.norm.normalize_into(text, &mut buf);
        ensure!(
            std::str::from_utf8(&buf).is_ok(),
            "normalization produced invalid UTF-8"
        );
        let from = out.len();
        if self.words {
            let mut start = 0;
            while start < buf.len() {
                // A word runs up to the next `▁`. Skip the one it may start with.
                let mut end = start + 1;
                while end < buf.len() && !(buf[end] == SPACE[0] && buf[end..].starts_with(SPACE)) {
                    end += 1
                }
                self.word(&buf[start..end], cache, out);
                start = end;
            }
        } else {
            self.segment(&buf, cache, out)
        }
        if self.bytes.is_none() {
            // Without byte fallback, a run of unknown symbols is a single token.
            let mut keep = from;
            for i in from..out.len() {
                if out[i] != self.unk || keep == from || out[keep - 1] != self.unk {
                    out[keep] = out[i];
                    keep += 1;
                }
            }
            out.truncate(keep)
        }
        cache.text = buf;
        Ok(())
    }
}

/// A SentencePiece model that encodes with the fast path when it applies.
pub struct Encoder {
    sp: SentencePieceProcessor,
    fast: Option<Fast>,
}
impl Encoder {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        let sp = SentencePieceProcessor::from_serialized_model(raw)?;
        let fast = Fast::new(&sp, raw);
        Ok(Self { sp, fast })
    }
    /// Loads the model so that every call uses sentencepiece-rs. For comparisons.
    pub fn reference(raw: &[u8]) -> Result<Self> {
        Ok(Self {
            sp: SentencePieceProcessor::from_serialized_model(raw)?,
            fast: None,
        })
    }
    /// False when this model is encoded by sentencepiece-rs instead.
    pub fn is_fast(&self) -> bool {
        self.fast.is_some()
    }
    pub fn processor(&self) -> &SentencePieceProcessor {
        &self.sp
    }
    pub fn unk_id(&self) -> u32 {
        self.sp.unk_id() as u32
    }
    /// Appends the IDs of `text` to `out`. Reuse `cache` across calls on one thread.
    pub fn encode_into(&self, text: &str, cache: &mut Cache, out: &mut Vec<u32>) -> Result<()> {
        match &self.fast {
            Some(fast) => fast.encode(text, cache, out),
            None => {
                out.extend(self.sp.encode_to_ids(text)?.into_iter().map(|id| id as u32));
                Ok(())
            }
        }
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = vec![];
        self.encode_into(text, &mut Cache::default(), &mut out)?;
        Ok(out)
    }
    /// Encodes many texts on the rayon thread pool, keeping their order.
    pub fn encode_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Result<Vec<Vec<u32>>> {
        let size = texts
            .len()
            .div_ceil(rayon::current_num_threads().max(1))
            .max(1);
        let parts = texts
            .par_chunks(size)
            .map(|rows| {
                let mut cache = Cache::default();
                rows.iter()
                    .map(|text| {
                        let mut ids = vec![];
                        self.encode_into(text.as_ref(), &mut cache, &mut ids)?;
                        Ok(ids)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(parts.into_iter().flatten().collect())
    }
    /// The piece text of each token of `text`.
    pub fn pieces(&self, text: &str) -> Result<Vec<String>> {
        // With byte fallback no token is unknown, so every ID names its own text.
        if self.fast.as_ref().is_some_and(|f| f.bytes.is_some()) {
            return self
                .encode(text)?
                .into_iter()
                .map(|id| Ok(self.sp.id_to_piece(id as usize)?.to_owned()))
                .collect();
        }
        Ok(self.sp.encode(text)?)
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let ids = ids.iter().map(|&id| id as usize).collect::<Vec<_>>();
        Ok(self.sp.decode_ids(&ids)?)
    }
    pub fn normalize(&self, text: &str) -> Result<String> {
        match &self.fast {
            Some(fast) => fast.norm.normalize(text),
            None => Ok(self.sp.normalize(text)?),
        }
    }
}

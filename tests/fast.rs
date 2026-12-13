//! The fast encoder must give the same IDs as sentencepiece-rs for every input.
use nep_tokenizer::{
    bpe::{Corpus, Model},
    fast::{Cache, Encoder},
};
use prost::Message;

const WORDS: &[&str] = &[
    "नेपाल",
    "नेपाली",
    "भाषा",
    "काठमाडौं",
    "विद्यार्थीहरूले",
    "पुस्तकालयमा",
    "हिमालबाट",
    "नदीहरू",
    "छन्।",
    "सिक्दै",
    "छौँ",
    "२०८२",
    "tokenizer",
    "language",
    "Nepal",
    "the",
    "of",
    "models",
    "2026",
    "U.S.A.",
    "re-use",
    "naïve",
    "한국어",
    "日本語",
];
/// Pieces chosen to break things: spaces of every kind, text that NFKC rewrites,
/// marks without a base, symbols the model reserves and characters it never saw.
const HARD: &[&str] = &[
    " ",
    "  ",
    "\t",
    "\n",
    "\r\n",
    "\u{a0}",
    "\u{3000}",
    "\u{200b}",
    "\u{200c}",
    "\u{200d}",
    "\u{feff}",
    "▁",
    "▁▁",
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<s>",
    "</s>",
    "<0x41>",
    "<pa",
    "d>",
    "ＡＢＣ",
    "ﬁ",
    "㎏",
    "①",
    "½",
    "ｶﾞ",
    "e\u{301}",
    "\u{93c}",
    "क\u{94d}",
    "्",
    "🇳🇵",
    "👩‍👩‍👧",
    "𝔘",
    "\u{fffd}",
    "\u{1}",
    "\u{7f}",
    "ß",
    "Ω",
    "…",
    "!!!",
    "ॐ",
    "ऽ",
];

struct Rng(u64);
impl Rng {
    fn next(&mut self, below: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % below
    }
    fn text(&mut self, parts: usize) -> String {
        let mut s = String::new();
        for _ in 0..parts {
            match self.next(10) {
                0..=4 => s.push_str(WORDS[self.next(WORDS.len())]),
                5..=6 => s.push(' '),
                _ => s.push_str(HARD[self.next(HARD.len())]),
            }
        }
        s
    }
}

fn train(normalizer: &str, coverage: f32, bytes: bool, symbols: &[&str], vocab: usize) -> Vec<u8> {
    let symbols = symbols.iter().map(|s| s.to_string()).collect();
    let base = Model::new(normalizer, coverage, bytes, symbols).unwrap();
    let mut corpus = Corpus::new(&base).unwrap();
    let mut rng = Rng(7);
    // Compounds within one script give the trainer enough distinct merges.
    let groups = [&WORDS[..12], &WORDS[12..22], &WORDS[22..]];
    for _ in 0..4000 {
        let mut line = String::new();
        for _ in 0..12 {
            let group = groups[rng.next(groups.len())];
            for _ in 0..1 + rng.next(3) {
                line.push_str(group[rng.next(group.len())])
            }
            line.push(' ')
        }
        corpus.add(&line).unwrap();
    }
    for text in HARD {
        corpus.add(&format!("क {text} ख")).unwrap()
    }
    let learned = corpus.learn(&base, vocab).unwrap();
    learned.model(&base, vocab).unwrap().encode_to_vec()
}

fn models() -> Vec<(&'static str, Vec<u8>)> {
    let symbols = ["<pad>", "<bos>", "<eos>"];
    vec![
        ("production", train("nfkc", 0.9999, true, &symbols, 700)),
        (
            "no byte fallback",
            train("nfkc", 0.98, false, &symbols, 400),
        ),
        ("identity", train("identity", 0.98, false, &[], 400)),
        (
            "nmt, full alphabet",
            train("nmt_nfkc", 1.0, true, &["<pad>", "नेपाल"], 700),
        ),
    ]
}

#[test]
fn matches_reference_on_hostile_text() {
    for (name, raw) in models() {
        let fast = Encoder::from_bytes(&raw).unwrap();
        let slow = Encoder::reference(&raw).unwrap();
        assert!(fast.is_fast(), "{name} should use the fast path");
        assert!(!slow.is_fast());
        let mut texts: Vec<String> = HARD.iter().chain(WORDS).map(|s| s.to_string()).collect();
        texts.push(String::new());
        let mut rng = Rng(0x5eed);
        for i in 0..6000 {
            texts.push(rng.text(1 + i % 40))
        }
        // One cache for every text, as a worker thread keeps it.
        let mut cache = Cache::default();
        let mut unknown = 0;
        for text in &texts {
            let expected = slow.encode(text).unwrap();
            unknown += expected.contains(&fast.unk_id()) as usize;
            let mut ids = vec![];
            fast.encode_into(text, &mut cache, &mut ids).unwrap();
            assert_eq!(ids, expected, "{name}: IDs of {text:?}");
            assert_eq!(
                fast.normalize(text).unwrap(),
                slow.normalize(text).unwrap(),
                "{name}: normalized {text:?}"
            );
            assert_eq!(
                fast.pieces(text).unwrap(),
                slow.pieces(text).unwrap(),
                "{name}: pieces of {text:?}"
            );
        }
        // Models without byte fallback must have met characters they cannot encode.
        assert_eq!(
            unknown > 0,
            name != "production" && !name.starts_with("nmt"),
            "{name}"
        );
        let batch = fast.encode_batch(&texts).unwrap();
        for (text, ids) in texts.iter().zip(batch) {
            assert_eq!(ids, slow.encode(text).unwrap(), "{name}: batch {text:?}");
        }
    }
}

#[test]
fn long_unbroken_text() {
    let (_, raw) = models().remove(0);
    let fast = Encoder::from_bytes(&raw).unwrap();
    let slow = Encoder::reference(&raw).unwrap();
    // No spaces, so the whole text is one word and takes the heap path.
    let mut rng = Rng(99);
    let word = |rng: &mut Rng, parts: usize| -> String {
        (0..parts).map(|_| WORDS[rng.next(WORDS.len())]).collect()
    };
    let text = word(&mut rng, 400);
    assert_eq!(fast.encode(&text).unwrap(), slow.encode(&text).unwrap());
    let repeated = "नेपाली".repeat(500);
    assert_eq!(
        fast.encode(&repeated).unwrap(),
        slow.encode(&repeated).unwrap()
    );
    // The reference encoder needs minutes for this many characters.
    let huge = word(&mut rng, 60_000);
    let ids = fast.encode(&huge).unwrap();
    assert_eq!(
        fast.decode(&ids).unwrap(),
        fast.normalize(&huge).unwrap().replace('▁', "")
    );
}

#[test]
fn unusual_models_use_the_reference_encoder() {
    // The fast path covers BPE with the standard whitespace settings only.
    let (_, raw) = models().remove(0);
    let mut model = Model::decode(raw.as_slice()).unwrap();
    model.pieces.last_mut().unwrap().kind = 5;
    let unused = Encoder::from_bytes(&model.encode_to_vec()).unwrap();
    assert!(!unused.is_fast());
    let text = "नेपाली भाषा <pad> ＡＢＣ";
    assert_eq!(
        unused.encode(text).unwrap(),
        Encoder::reference(&model.encode_to_vec())
            .unwrap()
            .encode(text)
            .unwrap()
    );
}

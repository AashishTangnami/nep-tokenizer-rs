use nep_tokenizer::{
    bpe::{Corpus, Model},
    data::{Source, allocate, field},
    quality::{Filters, metrics, normalize},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output},
};
use tempfile::{TempDir, tempdir};

fn invoke(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nep-tokenizer"))
        .current_dir(dir)
        .args(args)
        .env_remove("HF_TOKEN")
        .output()
        .unwrap()
}
fn run(dir: &Path, args: &[&str]) -> String {
    let out = invoke(dir, args);
    assert!(
        out.status.success(),
        "{args:?} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
fn setup() -> TempDir {
    let dir = tempdir().unwrap();
    for folder in ["examples", "configs", "tests/fixtures"] {
        fs::create_dir_all(dir.path().join(folder)).unwrap();
        for f in fs::read_dir(folder).unwrap() {
            let f = f.unwrap();
            fs::copy(f.path(), dir.path().join(f.path())).unwrap();
        }
    }
    dir
}
fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
#[test]
fn unicode_matches_reference() {
    assert_eq!(normalize("\t  नेपाली\u{a0}  ＡＢＣ  ﬁ\n"), "नेपाली ABC fi");
    let m = metrics("कि १२ a!");
    assert_eq!((m.length, m.word_count), (8, 3));
    assert_eq!(m.devanagari_ratio, 0.75);
    assert_eq!(m.digit_ratio, 0.5);
    assert_eq!(m.symbol_ratio, 2. / 6.);
    assert_eq!(m.has_sentence_punct, 1.0);
    assert_eq!(metrics("").max_repeated_char_ratio, 0.);
    assert_eq!(metrics("aaab").max_repeated_char_ratio, 0.75);
}
#[test]
fn nested_fields_and_filter_overrides() {
    let row = json!({"nested":{"body":"yes"},"missing":null});
    assert_eq!(
        field(&row, &json!(["missing", "nested.body"])),
        Some(&json!("yes"))
    );
    let base = json!({"min_words":2,"short_text":{"min_words":4,"max_chars":80}});
    let f = Filters::merged(&base, &json!({"short_text":{"min_words":2}})).unwrap();
    assert!(!f.passes("two words."));
    assert!(f.passes("two words!"));
    let g = Filters::merged(&base, &json!({"short_text":null})).unwrap();
    assert!(g.passes("two words."));
    assert!(!g.passes("one"));
}
#[test]
fn target_allocation() {
    assert_eq!(allocate(10, &[0., 0., 0.], true).unwrap(), vec![3, 3, 4]);
    assert_eq!(allocate(100, &[1., 3.], false).unwrap(), vec![25, 75]);
    assert!(allocate(1, &[-1.], false).is_err());
    let dir = setup();
    let plan = run(
        dir.path(),
        &[
            "parallel",
            "--config",
            "configs/tokenizer_sources.yml",
            "--groups",
            "configs/tokenizer_parallel_groups.yml",
            "--target-tokens",
            "5000000000",
            "--plan",
        ],
    );
    assert_eq!(plan.lines().count(), 15);
    assert_eq!(
        plan.lines()
            .map(|l| l.split('\t').next_back().unwrap().parse::<u64>().unwrap())
            .sum::<u64>(),
        5_000_000_000
    );
    assert!(plan.contains("ai4bharat/IndicCorpV2:indiccorp_v2:hin_Deva"));
    assert!(!dir.path().join("data").exists());
}
#[test]
fn weighted_caps_and_source_filters() {
    let dir = setup();
    let d = dir.path();
    fs::write(d.join("test.json"),json!({"target_tokens":120,"sources":[{"id":"first","target_tokens":20},{"id":"second","weight":3,"max_tokens":60},{"id":"third","weight":1},{"id":"skip"}]}).to_string()).unwrap();
    let p = run(
        d,
        &[
            "sample",
            "--config",
            "test.json",
            "--plan",
            "--exclude-regex",
            "^skip",
        ],
    );
    assert_eq!(
        p,
        "tokenizer\tfirst:default:train\t20\ntokenizer\tsecond:default:train\t60\ntokenizer\tthird:default:train\t25\n"
    );
}
#[test]
fn parquet_and_resumption() {
    let dir = setup();
    let d = dir.path();
    let args = [
        "sample",
        "--config",
        "examples/sources.yml",
        "--shard-dir",
        "shards",
        "--shard-rows",
        "3",
    ];
    run(d, &args);
    let file = d.join("data/demo.jsonl");
    let text = fs::read_to_string(&file).unwrap();
    let rows: Vec<Value> = text
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 14);
    assert_eq!(rows[0]["doc_id"], "48b5ab881f159ed67c7a64448f86931f");
    assert_eq!(rows[0]["tokens"], 61);
    assert_eq!(
        read(&d.join("data/demo.jsonl.stats.json"))["total"]["tokens"],
        431
    );
    fs::OpenOptions::new()
        .append(true)
        .open(&file)
        .unwrap()
        .write_all(b"partial")
        .unwrap();
    run(d, &args);
    assert_eq!(text, fs::read_to_string(file).unwrap());
    assert_eq!(fs::read_dir(d.join("shards")).unwrap().count(), 5);
    let source: Source = serde_json::from_value(json!({"id":d.join("shards")})).unwrap();
    let mut count = 0;
    source
        .visit(0, 42, |_, v| {
            assert!(rows.contains(&v));
            count += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(count, 14);
    let mismatch = invoke(
        d,
        &[
            "sample",
            "--config",
            "examples/sources.yml",
            "--target-tokens",
            "100",
        ],
    );
    assert!(!mismatch.status.success());
}
#[test]
fn partial_checkpoint_replays_only_uncommitted_rows() {
    let dir = setup();
    let d = dir.path();
    let raw = d.join("examples/ne.jsonl");
    let backup = fs::read_to_string(&raw).unwrap();
    let mut broken = backup.lines().take(4).collect::<Vec<_>>().join("\n");
    broken.push_str("\ninvalid\n");
    fs::write(&raw, broken).unwrap();
    let args = [
        "sample",
        "--config",
        "examples/sources.yml",
        "--shard-dir",
        "shards",
        "--shard-rows",
        "3",
    ];
    assert!(!invoke(d, &args).status.success());
    fs::write(&raw, backup).unwrap();
    run(d, &args);
    let text = fs::read_to_string(d.join("data/demo.jsonl")).unwrap();
    assert_eq!(text.lines().count(), 14);
    assert_eq!(
        text.lines().collect::<std::collections::HashSet<_>>().len(),
        14
    );
    assert_eq!(fs::read_dir(d.join("shards")).unwrap().count(), 5);
}
#[test]
fn parallel_train_evaluate_and_render() {
    let dir = setup();
    let d = dir.path();
    run(
        d,
        &[
            "parallel",
            "--config",
            "examples/sources.yml",
            "--groups",
            "examples/groups.yml",
            "--max-parallel",
            "2",
        ],
    );
    run(
        d,
        &[
            "train",
            "--source-repo",
            "data/demo.jsonl",
            "--train-config",
            "examples/train.yml",
        ],
    );
    // Digests of the original Python trainer's .vocab files for these fixtures.
    for (size, expected) in [
        (
            360,
            "52b6b6a0c7b5db46bf6219970069ec7fe061b235819dfc9cad0e2fb2eb0c2b3a",
        ),
        (
            400,
            "45709a21924d8c3614065c54704d01f7b43445e46ce94512d258f922a5b500e8",
        ),
    ] {
        let vocab =
            fs::read(d.join(format!("data/tokenizers/data_demo.jsonl-{size}.vocab"))).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(vocab)), expected);
    }
    let model = "data/tokenizers/data_demo.jsonl-400.model";
    let meta = read(&d.join("data/tokenizers/data_demo.jsonl-400.json"));
    assert_eq!(
        meta["config_hash"],
        "44d0a1eaa9548d26683b55d094d48c1f9d9ad872c6b00fe176cd96b055114df6"
    );
    let phrase = "नेपाली भाषा 🇳🇵";
    let encoded: Value =
        serde_json::from_str(&run(d, &["encode", "--model", model, "--text", phrase])).unwrap();
    assert_eq!(encoded["decoded"], phrase);
    assert_eq!(
        encoded["ids"],
        json!([303, 355, 288, 325, 246, 165, 141, 185, 246, 165, 141, 187])
    );
    run(d, &["build-eval", "--config", "examples/eval.yml"]);
    run(d, &["eval", "--models-dir", "data/tokenizers"]);
    assert_eq!(
        read(&d.join("data/eval_results/tokenizer_eval.json")),
        read(&d.join("tests/fixtures/reference.json"))
    );
    let table = run(
        d,
        &[
            "table",
            "--inputs",
            "data/eval_results",
            "--lang-order",
            "ne,en",
            "--aliases",
            "nep-tokenizer-demo-400:small",
        ],
    );
    assert!(table.contains("| ne | 5.3000 | **3.9000** |"));
    assert!(table.contains("small"));
}
#[test]
fn hf_json_and_unknowns() {
    let dir = setup();
    let d = dir.path();
    fs::write(d.join("eval_ne.jsonl"), "{\"text\":\"नेपाल hello other\"}\n").unwrap();
    run(
        d,
        &["eval-hf", "--models", "tests/fixtures", "--eval-dir", "."],
    );
    let m = read(&d.join("data/eval_results_hf/tokenizer_eval.json"));
    assert_eq!(m["tests__fixtures"]["ne"]["unk_rate"], 1. / 3.);
    assert_eq!(m["tests__fixtures"]["ne"]["tokens"], 3);
}
#[test]
fn invalid_model_parameters() {
    assert!(Model::new("nfkc", 1.0, false, vec!["<unk>".into()]).is_err());
    let base = Model::new("identity", 1., false, vec![]).unwrap();
    let mut c = Corpus::new(&base).unwrap();
    c.add("abc abc").unwrap();
    assert!(c.learn(&base, 100).is_err());
}
#[test]
fn pdf_page_limit() {
    let dir = setup();
    let d = dir.path();
    run(
        d,
        &[
            "notes",
            "--param",
            "tests/fixtures/example.pdf",
            "--krutrim",
            "tests/fixtures/example.pdf",
            "--max-pages",
            "1",
            "--output",
            "notes.md",
        ],
    );
    let s = fs::read_to_string(d.join("notes.md")).unwrap();
    assert_eq!(s.matches("BPE token fertility").count(), 2);
    assert!(!s.contains("Second token passage"));
}
#[test]
fn text_file_is_counted_like_rows() {
    // A text file is read in chunks by several threads. The result must not
    // depend on where the chunks or the line ends fall.
    let dir = tempdir().unwrap();
    let d = dir.path();
    let words = [
        "नेपाल",
        "भाषा",
        "काठमाडौं",
        "हिमाल",
        "नदी",
        "पुस्तक",
        "tokenizer",
        "ＡＢＣ",
        "<pad>",
        "२०८२",
    ];
    let (mut text, mut rows) = (String::new(), String::new());
    let mut seed = 7u64;
    let mut next = |below: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % below
    };
    for _ in 0..12000 {
        // Words joined in twos and threes give the trainer enough merges.
        let line = (0..1 + next(30))
            .map(|_| {
                (0..1 + next(3))
                    .map(|_| words[next(words.len() as u64) as usize])
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join(" ");
        text.push_str(&line);
        text.push_str(["\n", "\r\n", "\n\n", "\n \n"][next(4) as usize]);
        rows.push_str(&json!({"text": line}).to_string());
        rows.push('\n');
    }
    let last = "अन्तिम पङ्क्ति";
    text.push_str(last);
    rows.push_str(&json!({"text": last}).to_string());
    assert!(text.len() > 500_000);
    fs::write(d.join("a.txt"), text).unwrap();
    fs::write(d.join("a.jsonl"), rows).unwrap();
    fs::write(
        d.join("train.yml"),
        "model_type: bpe\nvocab_sizes: [400]\nuser_defined_symbols: [\"<pad>\"]\n",
    )
    .unwrap();
    for source in ["a.txt", "a.jsonl"] {
        let train = [
            "train",
            "--train-config",
            "train.yml",
            "--source-repo",
            source,
        ];
        run(d, &train);
    }
    let out = Command::new(env!("CARGO_BIN_EXE_nep-tokenizer"))
        .current_dir(d)
        .env("RAYON_NUM_THREADS", "1")
        .args([
            "train",
            "--train-config",
            "train.yml",
            "--source-repo",
            "a.txt",
        ])
        .args(["--output-dir", "single"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let vocab = |path: &str| fs::read(d.join(path)).unwrap();
    let expected = vocab("data/tokenizers/a.jsonl-400.vocab");
    assert_eq!(vocab("data/tokenizers/a.txt-400.vocab"), expected);
    assert_eq!(vocab("single/a.txt-400.vocab"), expected);
}

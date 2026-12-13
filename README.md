<div align="center">

# nep-tokenizer-rs

**SentencePiece BPE training and encoding for Nepali, written in Rust.**

Same models and token IDs as Google's SentencePiece. Several times faster. No Python or C++ needed.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Rust](https://img.shields.io/badge/rust-edition%202024-orange)
![Model format](https://img.shields.io/badge/model%20format-SentencePiece%20BPE-brightgreen)
![Platforms](https://img.shields.io/badge/tested%20on-macOS%20%7C%20Linux-lightgrey)

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Python vs Rust](#python-and-rust-versions-compared) · [Commands](#commands) · [Library](#use-it-as-a-library) · [How it works](#how-it-works) · [Known issues](#known-issues)

</div>

---

nep-tokenizer-rs is a Rust library and command-line tool for the eight workflows of [HimalayaAI/nep-tokenizer](https://github.com/HimalayaAI/nep-tokenizer/tree/6f4c727e4eb2ff93b39ea9ad4b471838b7616731): sampling a multilingual corpus, training tokenizers, building evaluation sets, scoring tokenizers and rendering comparison tables.

The trainer learns BPE merges directly in Rust and writes standard SentencePiece `.model` files. Any SentencePiece runtime can load them, and this project's own encoder returns the same token IDs as Google's.

## Highlights

- **Compatible output.** Trained vocabularies match the Python SentencePiece trainer piece for piece, and the encoder matched Google's token IDs on all 350,003 test rows.
- **Fast.** Training runs 3 to 4.6 times faster than Python SentencePiece, and encoding 3 to 6 times faster, on the same machine and files.
- **Small memory footprint.** Training on 5 million rows peaked at 2.1 GB, against 10.5 GB for Python.
- **Deterministic.** The same input gives the same model bytes with 1, 2, 4 or 15 threads.
- **One binary.** No Python runtime, Python subprocess or C++ SentencePiece installation. The Rust dependencies include native builds for compression and TLS.

## Benchmarks

Wall time on one Apple M5 Pro laptop (15 cores, macOS), against Python SentencePiece 0.2.3, on the same input files. Other machines will differ.

| Task | Rust | Python SentencePiece | Speedup |
| --- | ---: | ---: | ---: |
| Encode 50,000 Nepali rows (13.2M characters), one thread | **0.26 s** | 1.60 s | 6.2× |
| Encode the same rows, all cores | **0.044 s** | 0.145 s | 3.3× |
| Train on 200,000 rows, 16,000 entries | **0.32 s** | 1.21 s | 3.8× |
| Train on 200,000 rows, 64,000 entries | **0.48 s** | 1.40 s | 2.9× |
| Train on 5,000,000 rows, 64,000 entries | **3.9 s** | 17.9 s | 4.6× |

The figures cover BPE encoding and training only. No speedup is claimed for sampling, Hub transfers or Hugging Face evaluation. [VALIDATION.md](VALIDATION.md) records how the numbers and the identity checks were obtained.

## Python and Rust versions compared

The Python version is [HimalayaAI/nep-tokenizer](https://github.com/HimalayaAI/nep-tokenizer/tree/6f4c727e4eb2ff93b39ea9ad4b471838b7616731); the Rust version is this project. Both run the same eight workflows from the same YAML configs.

| | Python version | Rust version |
| --- | --- | --- |
| **Setup** | | |
| What you install | Python and nine packages, among them sentencepiece, datasets and transformers | One executable, built with Cargo |
| Entry points | Eight scripts | One program with nine commands: the eight scripts plus `encode` |
| **Engine** | | |
| BPE trainer | Google's SentencePiece (C++), called from Python | Written in Rust in this project |
| Encoder | Google's SentencePiece (C++) | Own encoder for standard BPE models; sentencepiece-rs for the rest |
| Token counting for budgets | tiktoken, cl100k_base | tiktoken-rs, cl100k_base; same counts on the examples |
| **Output** | | |
| Vocabulary | The reference | Same pieces, scores and types |
| Token IDs | The reference | Same on all 350,003 test rows |
| `.model` file bytes | The reference | Can differ, because optional fields and source paths are written differently. Any SentencePiece runtime loads both. |
| Result with different thread counts | Not measured | Same model bytes with 1, 2, 4 and 15 threads |
| **Performance** | | |
| Train on 5,000,000 rows, 64,000 entries | 17.9 s | **3.9 s** |
| Peak memory for that run | 10.5 GB | **2.1 GB** |
| Encode 50,000 rows, one thread | 1.60 s | **0.26 s** |
| Encode 50,000 rows, all cores | 0.145 s | **0.044 s** |
| **Coverage** | | |
| Model types | BPE in the project configs; SentencePiece also offers Unigram, Word and Char | BPE only |
| Normalization | Every SentencePiece rule set | `nfkc`, `nmt_nfkc` and `identity` |
| Hub datasets | Hugging Face `datasets` library | The dataset's Parquet export only; loading scripts are not supported |
| Hugging Face tokenizers in `eval-hf` | transformers | `tokenizer.json`, or SentencePiece files with `--use-slow` |
| Filter patterns | Python `re` | Rust `regex` crate, which has no look-around or back-references |
| PDF text in `notes` | PyPDF2 | pdf-extract; line wrapping can differ |
| Row order when shuffling | `datasets` shuffle | Own deterministic generator, so the order differs |
| Checkpoints | Own format | Own format; the two cannot be mixed |
| Hub uploads | huggingface_hub | Own client, tested against a local test server only |
| **Maturity** | | |
| Track record | SentencePiece is mature and widely used | New. Checked against the fixtures in [VALIDATION.md](VALIDATION.md); Windows is untested. |

The performance rows were measured with SentencePiece 0.2.3 called directly from Python, which is the library the Python scripts use to train and encode. They do not time the scripts' own sampling or evaluation code.

## Pipeline

```mermaid
flowchart LR
    S[("Hub datasets<br/>local files")] --> A["sample<br/>parallel"]
    A --> B[("JSONL<br/>Parquet shards")]
    B --> C["train"]
    C --> D[(".model<br/>.vocab<br/>.json")]
    S --> E["build-eval"]
    E --> F[("held-out<br/>eval sets")]
    D --> G["eval<br/>eval-hf"]
    F --> G
    G --> H["table"]
    D --> I["encode"]
```

## Quick start

You need current stable Rust with Cargo and a C build toolchain. On macOS the Xcode Command Line Tools provide the compiler. The first build downloads crates; the tests then run locally.

```sh
git clone https://github.com/AashishTangnami/nep-tokenizer-rs.git
cd nep-tokenizer-rs
cargo build --release --locked
cargo test --release --locked
```

### Run the complete offline example

Run each block from the project root. The commands use a POSIX shell. On Windows run the executable under `target/release` with the `.exe` suffix.

```sh
N=./target/release/nep-tokenizer
"$N" sample --config examples/sources.yml --shard-dir data/demo-shards --shard-rows 3
"$N" train --source-repo data/demo.jsonl --train-config examples/train.yml
"$N" build-eval --config examples/eval.yml
"$N" eval --models-dir data/tokenizers
"$N" table --inputs data/eval_results --lang-order ne,en
```

This produces 14 JSONL records, 5 Parquet shards, two models, a held-out evaluation set, a manifest and CSV/JSON results. The small source files run out before their configured token budgets. The expected table is shown below. A lower fertility value means fewer tokens per whitespace-delimited word.

| lang | 360 pieces | 400 pieces |
| --- | ---: | ---: |
| ne | 5.3000 | **3.9000** |
| en | 4.0625 | **3.8750** |

Encode a sentence with the 400-piece model that the example trained:

```sh
"$N" encode \
  --model data/tokenizers/data_demo.jsonl-400.model \
  --text "नेपाली भाषा 🇳🇵"
```

```json
{
  "ids": [303, 355, 288, 325, 246, 165, 141, 185, 246, 165, 141, 187],
  "pieces": ["▁नेपाल", "ी", "▁भाषा", "▁", "<0xF0>", "<0x9F>", "<0x87>", "<0xB3>", "<0xF0>", "<0x9F>", "<0x87>", "<0xB5>"],
  "decoded": "नेपाली भाषा 🇳🇵"
}
```

`▁` marks the start of a word. The flag emoji is not in this tiny vocabulary, so byte fallback encodes it as its eight UTF-8 bytes, and decoding still returns the original text. The command prints the JSON on one line; it is wrapped here for reading.

That model was trained on just 14 rows. It demonstrates the file format and the round trip. Train a separate model on representative data for actual language work.

Other local workflows use the same executable.

```sh
"$N" parallel --config examples/sources.yml --groups examples/groups.yml \
  --max-parallel 2 --output data/combined.jsonl
"$N" eval-hf --models tests/fixtures
"$N" table --inputs data/eval_results,data/eval_results_hf --metric unk_rate
"$N" notes --param tests/fixtures/example.pdf --krutrim tests/fixtures/example.pdf \
  --max-pages 1 --output data/notes.md
```

The HF fixture is a three-token test vocabulary. Replace its directory with a `tokenizer.json` directory or a model ID. For paper extraction pass the actual Param-1 and KrutrimAI PDFs.

## Commands

Run any command with `--help` for its options. The original script names, hyphenated and without `.py`, also work as aliases.

| Command | What it does | Original script | Implementation |
| --- | --- | --- | --- |
| `sample` | Filter and sample a corpus into JSONL or Parquet | sample_tokenizer_corpus.py | [src/sample.rs](src/sample.rs) |
| `parallel` | Sample independent groups with bounded parallelism | run_parallel_sampling.py | [src/sample.rs](src/sample.rs) |
| `train` | Train SentencePiece BPE models | train_sp_bpe.py | [src/train.rs](src/train.rs), [src/bpe.rs](src/bpe.rs) |
| `build-eval` | Build fixed evaluation sets | build_eval_corpus.py | [src/eval.rs](src/eval.rs) |
| `eval` | Score SentencePiece models | eval_tokenizer.py | [src/eval.rs](src/eval.rs) |
| `eval-hf` | Score local or Hub Hugging Face tokenizers | eval_tokenizer_hf.py | [src/eval.rs](src/eval.rs) |
| `table` | Render a comparison table | render_eval_table.py | [src/reports.rs](src/reports.rs) |
| `notes` | Extract tokenizer-related notes from two PDFs | extract_paper_notes.py | [src/reports.rs](src/reports.rs) |
| `encode` | Print the IDs, pieces and decoded text of a sentence | new in this port | [src/fast.rs](src/fast.rs) |

### Training configuration

`train` reads a YAML file; the default is [configs/train_config.yml](configs/train_config.yml).

| Field | Default | Meaning |
| --- | --- | --- |
| `model_type` | `bpe` | Only BPE is supported |
| `vocab_sizes` | `64000, 100000, 128000` | One model is written per size; all sizes share one pass over the data |
| `normalization` | `nfkc` | `nfkc`, `nmt_nfkc` or `identity` |
| `character_coverage` | `0.997` | Share of character occurrences that get their own piece |
| `byte_fallback` | `true` | Encode uncovered characters as UTF-8 byte pieces instead of `<unk>` |
| `user_defined_symbols` | `<pad>, <bos>, <eos>` | Strings that always encode to a single reserved ID |
| `corpus_tag` | `5b` | A label used in file names and metadata, not a measured size |
| `filters` | `min_chars: 20`, `min_words: 3` | Rows below these limits are skipped |

Each vocabulary size produces a `.model` (SentencePiece protobuf), a `.vocab` (pieces and scores as text) and a metadata `.json`.

## Use it as a library

Add the crate from Git, then load any SentencePiece BPE model:

```toml
[dependencies]
nep-tokenizer = { git = "https://github.com/AashishTangnami/nep-tokenizer-rs" }
```

```rust
use nep_tokenizer::fast::Encoder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let encoder = Encoder::open("data/tokenizers/data_demo.jsonl-400.model")?;

    let ids = encoder.encode("नेपाली भाषा")?;       // [303, 355, 288]
    let pieces = encoder.pieces("नेपाली भाषा")?;    // ["▁नेपाल", "ी", "▁भाषा"]
    assert_eq!(encoder.decode(&ids)?, "नेपाली भाषा");

    // Many texts at once, on all cores, in input order.
    let batch = encoder.encode_batch(&["पहिलो वाक्य", "दोस्रो वाक्य"])?;
    assert_eq!(batch.len(), 2);
    Ok(())
}
```

For a tight loop on one thread, call `encode_into` with a `Cache` and an output buffer that you reuse across calls. `Encoder::is_fast()` reports whether a model uses the fast encoder or the reference one.

| Module | Contents |
| --- | --- |
| `nep_tokenizer::fast` | `Encoder`, `Cache` and the model's `Normalizer` |
| `nep_tokenizer::bpe` | The BPE learner and the model writer |
| `nep_tokenizer::quality` | Text cleaning (NFKC and whitespace) and quality metrics |
| `nep_tokenizer::data` | Reading JSONL, text, zstd, Parquet and shard directories |
| `nep_tokenizer::sample`, `train`, `eval`, `reports`, `hub` | The command implementations and Hub transfers |

## How it works

### Trainer

1. **Read.** A plain text file is split into chunks of 64 KB to 4 MB. Every thread opens its own handle and claims chunks from a shared counter; a chunk owns each line that starts inside it. Other sources (JSONL, Parquet, the Hub) are read in batches of 8,192 rows, and `--max-samples` stops at the same row a sequential reader would.
2. **Clean and filter.** Each row is NFKC-normalized and its whitespace tidied. A table with one entry per BMP character answers "is this a space, a letter, a digit, Devanagari?" without calling a Unicode library, and a row that is already clean is used in place without copying.
3. **Count words.** Each thread counts normalized words in its own hash table, keyed by bytes. The tables are then merged in 256 independent shards on all cores. Character counts are derived once per distinct word, not once per occurrence.
4. **Choose the alphabet.** The most frequent characters, up to `character_coverage`, become pieces. The rest fall back to bytes or `<unk>`.
5. **Merge.** Distinct words live in flat `u32` blocks, and an index maps each adjacent pair to its count and the words that contain it. A priority queue yields the best pair. Because pair counts only ever fall during training, the queue is lazy: an outdated entry is re-queued when it reaches the top, not updated in place. A merge that touches many words is rewritten by a pool of worker threads that stay awake between merges. A small merge runs on one thread, where waking others would cost more than the work.
6. **Write.** The merge sequence is learned once, for the largest vocabulary. Each smaller size takes the first part of it.

### Encoder

1. **Normalize** with the rule table stored inside the model, a double-array trie. A 65,536-entry table marks the characters no rule can touch, so runs of ordinary text skip the trie.
2. **Split into words** at the `▁` marker. This is valid whenever no piece spans a word boundary, which the loader checks.
3. **Look up the word** in a per-thread cache of up to 262,144 words. Natural text repeats words constantly, so most are answered here.
4. **Merge the rest** with a linked list of symbols and a heap of candidate merges, ordered by score and then by position. This takes O(n log n) time per word, where the reference encoder is quadratic on long unbroken input: a single 200,000-character row encodes in 0.05 s.

The fast encoder is used for BPE models with the standard whitespace settings, no unused pieces and either a complete set of byte pieces or none. Every model this trainer writes qualifies. Any other model is encoded by [sentencepiece-rs](https://github.com/Rayato159/sentencepiece-rs).

### Verification

- **Token IDs** matched Google's SentencePiece on 350,003 rows: Nepali evaluation and training text, 100,000 generated rows of reserved symbols, unusual spaces, compatibility characters and emoji, and three unbroken rows of up to 200,000 characters.
- **Trained vocabularies** matched the Python trainer's `.vocab` bytes on the bundled examples and matched piece for piece on a 5-million-row Nepali corpus.
- **Thread count** does not change the output: 1, 2, 4 and 15 threads wrote the same `.model` bytes.
- **The test suite** has fifteen tests, including three that compare the fast encoder with the reference encoder and one that compares chunked reading with row-by-row reading.

See [VALIDATION.md](VALIDATION.md) for the full record and the known differences from the Python project.

## Real datasets

Review the plan before starting remote work. This first command prints all 15 source budgets and performs no downloads or uploads.

```sh
"$N" parallel --config configs/tokenizer_sources.yml \
  --groups configs/tokenizer_parallel_groups.yml \
  --target-tokens 5000000000 --scale-targets --plan
```

The next sequence is intended for a large training machine. Use a fresh working directory for production data, separate from the demo. Some repos require access. Set `HF_TOKEN` in the environment for authenticated reads. The reference configs may need updates if datasets or splits move.

```sh
"$N" parallel --config configs/tokenizer_sources.yml \
  --groups configs/tokenizer_parallel_groups.yml \
  --target-tokens 5000000000 --scale-targets --max-parallel 4 \
  --shard-dir data/shards --shard-rows 150000 --skip-local
"$N" train --source-repo data/shards --train-config configs/train_config.yml \
  --output-dir data/production-models
"$N" build-eval --config configs/eval_sources.yml --output-dir data/production-eval
"$N" eval --models-dir data/production-models --eval-dir data/production-eval \
  --output-dir data/production-results
"$N" eval-hf --models google-bert/bert-base-uncased --eval-dir data/production-eval
"$N" table --inputs data/production-results,data/eval_results_hf
```

<details>
<summary><b>Operational notes</b> (inputs, resuming, uploads, memory)</summary>

<br/>

- **Inputs.** A source ID may be a Hub dataset, local JSONL, .txt, .jsonl.zst, .txt.zst, Parquet file or directory of shards. Paths resolve from the current working directory. Use a separate directory for each run. In particular, keep stats, checkpoints and outputs outside the input folder.
- **Hub reads.** Hub input uses the dataset Parquet export. The reader stages one shard per active source on temporary disk and iterates its rows. Space must be available for a complete shard per worker. Exported subsets can be smaller than the original dataset. Check row counts, source totals, exposure of gated data and per-source token shortfalls before training.
- **Sampling.** Sampling normalizes NFKC and whitespace, applies merged global and source filters, counts ordinary cl100k_base tokens and preserves IDs or generates a BLAKE2b-128 ID. Field specs support nested names and fallback lists. A source stops at a document boundary and can exceed its budget by one row. Setting short_text to null disables the inherited short-text policy.
- **Resuming.** Reuse identical arguments and unchanged inputs to resume. Each checkpoint stores the source cursor, shard index and JSONL offset. The reader replays earlier rows to restore the deterministic shuffle. An interrupted JSONL tail is backed up before replay. Changes to source contents are not fingerprinted. Do not mix the Python checkpoints with Rust checkpoints, change source order, or run multiple jobs against one checkpoint.
- **Parallel jobs.** Parallel jobs keep separate logs, stats, checkpoints and outputs by group prefix. Merging the local JSONL requires space for both group files and the combined file. Use --skip-local with --shard-dir to keep only Parquet. A failed worker causes a nonzero exit.
- **Uploads.** For dataset or model publishing, pass --upload-repo owner/name explicitly and provide HF_TOKEN with write access. Missing repositories are requested as private. Existing repository visibility is unchanged. Sampling retries failures with exponential backoff and keeps failed shards. Train also accepts --upload-repo-type, --upload-subdir and --upload-commit-message. Artifacts commit separately. No live upload was performed during development.
- **Training.** BPE training defaults to the project's 64k, 100k and 128k settings. Edit corpus_tag to describe your actual corpus. Use --max-samples and --vocab-sizes for pilots. A vocabulary must fit both the minimum alphabet and the learnable merges. The 4,192-byte sentence limit mirrors the trainer default. Memory grows with unique words, bigram postings, heap entries and vocabulary size.
- **Evaluation.** Evaluators write tokenizer_eval.json and tokenizer_eval.csv. Word and character totals use Unicode whitespace and scalar values. Evaluation uses no automatically added BOS/EOS tokens. Fertility is total tokens divided by total words. Do not infer model quality from the toy examples.

</details>

## Known issues

These were found in a review in December 2026 and are still open. They are listed here so that they are fixed, and so that you can plan around them until then.

| Issue | What happens | What to do until it is fixed |
| --- | --- | --- |
| **Reserved symbols in text are not escaped** | Input containing a user-defined symbol such as `<pad>`, `<bos>` or `<eos>` encodes to that symbol's reserved ID. This is standard SentencePiece behaviour, but untrusted text can use it to insert control tokens. `<s>`, `</s>`, `<unk>` and the byte pieces are not affected. | Strip or escape these strings before encoding untrusted text |
| **A damaged Parquet file can stop the program** | One of 800 deliberately corrupted files made the parquet 60.2.0 reader panic instead of returning an error | Read Parquet files only from sources you trust |
| **Hub downloads are not pinned to a revision** | Datasets and tokenizers are fetched at whatever revision the Hub serves that day, so a run can change when the remote repository changes | Keep local copies of inputs that must stay fixed |
| **Four dependencies are no longer maintained** | chrono, paste, ttf-parser and unsafe-libyaml. `cargo audit` reported no known vulnerability in any of the 314 crates. | Nothing needed today |
| **Unusual models encode slowly on long inputs** | Models outside the fast encoder's conditions are encoded by sentencepiece-rs, whose time grows with the square of the input length | Split very long inputs at whitespace. Models written by this trainer are not affected. |
| **Normalization loses information** | NFKC rewrites characters such as full-width letters and ligatures, so decoded text can differ from the input. This is by design. | Train with `normalization: identity` to keep characters as written; repeated whitespace is still collapsed |
| **Training has a size limit** | Training stops with an error if the distinct words of a corpus hold more than about four billion symbols in total | Train on a sample |
| **Windows is untested** | Builds and tests were run on macOS and Linux only | See [VALIDATION.md](VALIDATION.md) |

## Acknowledgements

This project exists because of [HimalayaAI/nep-tokenizer](https://github.com/HimalayaAI/nep-tokenizer). Thank you to the HimalayaAI team and to everyone who contributed to it. The eight workflows, the dataset plans and the training settings here all follow their work, and their Python scripts were the reference that this port was checked against.

Thanks also to the authors of [SentencePiece](https://github.com/google/sentencepiece), whose model format and normalization tables this project uses, and of [sentencepiece-rs](https://github.com/Rayato159/sentencepiece-rs), which loads and decodes the models.

## License

This project is licensed under the [Apache License 2.0](LICENSE). [NOTICE.md](NOTICE.md) lists the material that comes from other projects and the terms that apply to it.

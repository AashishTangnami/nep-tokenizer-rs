# Validation record

## Reproduce locally

Run from the project root with a current stable Rust toolchain.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
```

The suite contains fifteen tests, including a loopback HTTP test for regular and basic LFS commits, three that compare the fast encoder with sentencepiece-rs and one that compares the chunked text reader with row-by-row reading. The suite does not require a Hub token or a remote data source after the dependencies are installed.

## Reference comparisons

Checks used rustc 1.100.1 on Linux x86-64, SentencePiece 0.2.3 and the Python project at commit 6f4c727e4eb2ff93b39ea9ad4b471838b7616731. Python was used only as a reference during development.

- Supplied 14 example training records and four held-out records to the Python scripts through a local dataset iterator. The sampler and evaluation builder matched the Rust JSONL records with shuffling disabled. Python tiktoken cl100k_base counted the same 431 tokens. All generated document IDs matched. PyArrow read back the five Rust-written Parquet files with matching records.
- The Python and Rust trainers produced identical .vocab bytes and equivalent JSON metadata at 360 and 400 entries. The original Python evaluator loaded the Rust files and reported identical JSON metrics for both languages and both models. The Markdown tables matched on the same JSON input.
- A separate 1,800-row mixed-script exercise at 500, 1,000 and 1,600 entries produced identical vocabulary pieces, scores, types and reference-encoded IDs.
- For the large synthetic fixture described below, the independent reference trainer and Rust trainer agreed on every piece, score and type. Google's SentencePiece processor loaded both sets of models and returned identical IDs per row. The Rust processor matched the reference IDs and the Python evaluator's aggregate metrics. Model protobuf bytes can differ because optional fields and source paths are serialized differently.
- The public test split of cornell-movie-review-data/rotten_tomatoes supplied two rows over the Hub Parquet API. The Rust HF evaluator loaded google-bert/bert-base-uncased from the Hub. A two-page generated test PDF verified page limiting and keyword extraction.

## Synthetic regression fixture

A larger regression test trains three vocabularies on 10,000 synthetic rows and encodes the same rows. The test and its 1.4 MB fixture are kept out of this repository, so the figures below are a record and cannot be re-run from a fresh checkout. The fixture contains 10,000 synthetic rows, each with 20 random Devanagari and Latin character sequences. They are deliberately artificial to generate enough distinct pairs. These numbers are for compatibility checks only.

| Vocabulary | Tokens counted by both evaluators | Different vocabulary entries | Different documents |
| ---: | ---: | ---: | ---: |
| 64,000 | 632,428 | 0 | 0 |
| 100,000 | 595,718 | 0 | 0 |
| 128,000 | 567,718 | 0 | 0 |

The test compares SHA-256 digests of the vocabulary bytes and the reference token stream. For each input row, hash the number of IDs as a little-endian u32 followed by each ID as a little-endian u32. The model settings come from configs/train_config.yml. The input has 200,000 synthetic words. No five-billion-token corpus was used.

## Speed

Measured on one Apple M5 Pro laptop (15 cores, macOS) against Python SentencePiece 0.2.3. Each figure is wall time for the same input files. Other machines will differ.

| Task | Rust | Python SentencePiece |
| --- | ---: | ---: |
| Encode 50,000 Nepali rows (13.2M characters), one thread | 0.26 s | 1.60 s |
| Encode the same rows, all cores | 0.04 s | 0.15 s |
| Train on 200,000 rows, 16,000 entries | 0.32 s | 1.21 s |
| Train on 200,000 rows, 64,000 entries | 0.48 s | 1.40 s |
| Train on 5,000,000 rows, 64,000 entries | 3.9 s | 17.9 s |

- Encoding uses src/fast.rs for BPE models with the standard whitespace settings and no unused pieces. Other models are encoded by sentencepiece-rs. The fast encoder returned the same IDs as Google's SentencePiece on 350,003 rows: the 50,000 above, 200,000 training rows, 100,000 generated rows of reserved symbols, unusual spaces, compatibility characters and emoji, and three unbroken rows of up to 200,000 characters.
- The trainer wrote the same .model bytes as before the speed work on the 200,000-row and 5,000,000-row inputs, with 1, 2, 4 and 15 threads. It also matched on 100,000 generated rows of reserved symbols and unusual characters under three settings: nfkc with byte fallback, nmt_nfkc without it, and identity. On the 5,000,000-row input, peak memory was 2.1 GB against 10.5 GB for Python.
- The trainer counts rows on all cores. A plain text file with no row limit is read in chunks by every thread. With --max-samples it still stops at the same row as a sequential reader.
- While merges are large, the trainer's threads poll for work instead of sleeping, so it uses every core during that phase even when the wall time is short.

## Known differences and limits

- The port targets the upstream SentencePiece **BPE** pipeline. It accepts nfkc, nmt_nfkc and identity normalization for the model. It does not train Unigram, Word or Char models. Exotic Unicode, malformed input, alternate SentencePiece versions, unusual control symbols and ties outside the measured fixtures may differ.
- The input shuffle uses a deterministic Rust generator and bounded buffer. Python datasets can order shards and rows differently. For record-level comparison, provide identical ordered local files and set shuffle_buffer to zero. Regex support follows the Rust regex crate.
- HF datasets require an available Parquet export for the configured split or a local export. Dataset-specific Python loaders and trust-remote-code are unsupported. HF evaluation uses tokenizer.json or conventional SentencePiece files via --use-slow. The latter cannot implement arbitrary Transformers slow tokenizers. Models that cannot load are reported and skipped. If all fail, the command exits with an error.
- A request to uavaidya/hindi-fineweb2-40b returned HTTP 401 without credentials. Verify availability and your access before the full grouped run. A successfully retrieved index alone does not prove that every shard is accessible.
- No remote repository was created or modified. Live authenticated writes, multipart transfers and private dataset reads remain unverified. The tests exercise regular and single-part LFS upload requests against a loopback fixture.
- The group selector for IndicCorpV2 was corrected to match the actual configured dataset key. Unknown selectors fail explicitly. The sampler also enforces caps after allocation, skips zero budgets, avoids floating-point underallocation at integer boundaries, and preserves cumulative statistics on resume.
- PDF text and line wrapping can vary with the parser. Scanned pages need external OCR. The note command filters extracted pages and does not perform OCR.
- The full five-billion-token job and Windows builds have not been tested. Use a representative pilot to estimate disk and RAM needs. The speed figures above cover BPE encoding and training only. No speedup is claimed for sampling, Hub transfers or HF evaluation.

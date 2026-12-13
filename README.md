# nep-tokenizer-rs

A Rust library and CLI for the eight workflows in [HimalayaAI/nep-tokenizer](https://github.com/HimalayaAI/nep-tokenizer/tree/6f4c727e4eb2ff93b39ea9ad4b471838b7616731). The trainer learns SentencePiece BPE merges directly in Rust and writes standard model files. No Python runtime, Python subprocess, or C++ SentencePiece installation is required. The Rust dependencies include native builds for compression and TLS.

## Quick start

From the extracted project directory, use current stable Rust with Cargo and a C build toolchain. On macOS the Xcode Command Line Tools provide the compiler. The first build downloads crates. The tests then run locally.

```sh
cargo build --release --locked
cargo test --release --locked
```

## Run the complete offline example

Run each block from the project root. The commands below use a POSIX shell. On Windows run the executable under target/release with the .exe suffix.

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

That model was trained on just 14 rows. It demonstrates the file format and round trip. Train a separate model on representative data for actual language work.

Other local workflows can use the same executable.

```sh
"$N" parallel --config examples/sources.yml --groups examples/groups.yml \
  --max-parallel 2 --output data/combined.jsonl
"$N" eval-hf --models tests/fixtures
"$N" table --inputs data/eval_results,data/eval_results_hf --metric unk_rate
"$N" notes --param tests/fixtures/example.pdf --krutrim tests/fixtures/example.pdf \
  --max-pages 1 --output data/notes.md
```

The HF fixture is a three-token test vocabulary. Replace its directory with a tokenizer.json directory or model ID. For paper extraction pass the actual Param-1 and KrutrimAI PDFs.

## Migration guide

Use each subcommand with `--help` for options. The hyphenated script names without .py also work as aliases.

| Original script | Command | Main implementation |
| --- | --- | --- |
| sample_tokenizer_corpus.py | sample | src/sample.rs |
| run_parallel_sampling.py | parallel | src/sample.rs |
| train_sp_bpe.py | train | src/train.rs and src/bpe.rs |
| build_eval_corpus.py | build-eval | src/eval.rs |
| eval_tokenizer.py | eval | src/eval.rs |
| eval_tokenizer_hf.py | eval-hf | src/eval.rs |
| render_eval_table.py | table | src/reports.rs |
| extract_paper_notes.py | notes | src/reports.rs |

The extra `encode` command prints IDs, pieces and decoded text. The library exposes normalization and quality metrics in `nep_tokenizer::quality`, input traversal in `data`, and BPE construction in `bpe`.

## Real datasets

Review the plan before starting remote work. This first command prints all 15 source budgets and performs no downloads or uploads.

```sh
"$N" parallel --config configs/tokenizer_sources.yml \
  --groups configs/tokenizer_parallel_groups.yml \
  --target-tokens 5000000000 --scale-targets --plan
```

The next sequence is intended for a large training machine. Use a fresh working directory for production data, separate from the demo. Some repos require access. Set HF_TOKEN in the environment for authenticated reads. The reference configs may need updates if datasets or splits move.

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

- A source ID may be a Hub dataset, local JSONL, .txt, .jsonl.zst, .txt.zst, Parquet file or directory of shards. Paths resolve from the current working directory. Use a separate directory for each run. In particular, keep stats, checkpoints and outputs outside the input folder.
- Hub input uses the dataset Parquet export. The reader stages one shard per active source on temporary disk and iterates its rows. Space must be available for a complete shard per worker. Exported subsets can be smaller than the original dataset. Check row counts, source totals, exposure of gated data and per-source token shortfalls before training.
- Sampling normalizes NFKC and whitespace, applies merged global and source filters, counts ordinary cl100k_base tokens and preserves IDs or generates a BLAKE2b-128 ID. Field specs support nested names and fallback lists. A source stops at a document boundary and can exceed its budget by one row. Setting short_text to null disables the inherited short-text policy.
- Reuse identical arguments and unchanged inputs to resume. Each checkpoint stores the source cursor, shard index and JSONL offset. The reader replays earlier rows to restore the deterministic shuffle. An interrupted JSONL tail is backed up before replay. Changes to source contents are not fingerprinted. Do not mix the Python checkpoints with Rust checkpoints, change source order, or run multiple jobs against one checkpoint.
- Parallel jobs keep separate logs, stats, checkpoints and outputs by group prefix. Merging the local JSONL requires space for both group files and the combined file. Use --skip-local with --shard-dir to keep only Parquet. A failed worker causes a nonzero exit.
- For dataset or model publishing, pass --upload-repo owner/name explicitly and provide HF_TOKEN with write access. Missing repositories are requested as private. Existing repository visibility is unchanged. Sampling retries failures with exponential backoff and keeps failed shards. Train also accepts --upload-repo-type, --upload-subdir and --upload-commit-message. Artifacts commit separately. No live upload was performed during development.
- BPE training defaults to the project's 64k, 100k and 128k settings. Edit corpus_tag to describe your actual corpus. The default 5b tag is a label, not a measured token count. Use --max-samples and --vocab-sizes for pilots. A vocabulary must fit both the minimum alphabet and the learnable merges. The 4,192-byte sentence limit mirrors the trainer default. Memory grows with unique words, bigram postings, heap entries and vocabulary size. Multi-size training reads a source once and shares the learned merge sequence.
- Each vocabulary produces a .model, a .vocab and metadata .json. Evaluators write tokenizer_eval.json and tokenizer_eval.csv. Word and character totals use Unicode whitespace and scalar values. Evaluation uses no automatically added BOS/EOS tokens. Fertility is total tokens divided by total words. Do not infer model quality from the toy examples.

## Known issues

These were found in a review in December 2026 and are still open. They are listed here so that they are fixed, and so that you can plan around them until then.

- **Reserved symbols in text are not escaped.** If the input text contains a user-defined symbol such as `<pad>`, `<bos>` or `<eos>`, the encoder returns that symbol's reserved ID. This is standard SentencePiece behaviour, but text from untrusted users can use it to insert control tokens. Strip or escape these strings before encoding untrusted text. `<s>`, `</s>`, `<unk>` and the byte pieces are not affected.
- **A damaged Parquet file can stop the program.** One of 800 deliberately corrupted Parquet files made the parquet 60.2.0 reader panic instead of returning an error. Read Parquet files only from sources you trust.
- **Hub downloads are not pinned to a revision.** Datasets and tokenizers are fetched at whatever revision the Hub serves that day, so a run can change when the remote repository changes. Keep local copies of inputs that must stay fixed.
- **Four dependencies are no longer maintained**: chrono, paste, ttf-parser and unsafe-libyaml. `cargo audit` reported no known vulnerability in any of the 314 crates on that date.
- **Unusual models encode slowly on long inputs.** Models that are not BPE, that hold unused pieces or that change the default whitespace settings are encoded by sentencepiece-rs, whose time grows with the square of the input length. Standard BPE models, including every model this trainer writes, use the fast encoder and are not affected.
- **Normalization loses information.** NFKC rewrites characters such as full-width letters and ligatures, so decoded text can differ from the input. This is by design, but it matters if you need the exact original text back.
- **Training has a size limit.** It stops with an error if the distinct words of a corpus hold more than about four billion symbols in total.
- **Windows is untested.** See [VALIDATION.md](VALIDATION.md).

## Acknowledgements

This project exists because of [HimalayaAI/nep-tokenizer](https://github.com/HimalayaAI/nep-tokenizer). Thank you to the HimalayaAI team and to everyone who contributed to it. The eight workflows, the dataset plans and the training settings here all follow their work, and their Python scripts were the reference that this port was checked against.

Thanks also to the authors of [SentencePiece](https://github.com/google/sentencepiece), whose model format and normalization tables this project uses, and of [sentencepiece-rs](https://github.com/Rayato159/sentencepiece-rs), which loads and decodes the models.

## License

This project is licensed under the [Apache License 2.0](LICENSE). [NOTICE.md](NOTICE.md) lists the material that comes from other projects and the terms that apply to it.

See [VALIDATION.md](VALIDATION.md) for the checks and compatibility limits.

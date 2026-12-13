# Source and asset notices

Copyright 2026 the nep-tokenizer-rs contributors. The Rust source code, tests and documentation of this project are licensed under the [Apache License 2.0](LICENSE). The material described below comes from other projects and keeps its own terms.

This independent Rust port follows [HimalayaAI/nep-tokenizer](https://github.com/HimalayaAI/nep-tokenizer/tree/6f4c727e4eb2ff93b39ea9ad4b471838b7616731). The four project configurations are derived from that revision. The parallel group selector for IndicCorpV2 was corrected to use the declared configuration and split. No separate license file was present in that checkout. This package does not grant additional rights to upstream material.

The binary normalization tables in assets/nfkc.bin and assets/nmt_nfkc.bin are unmodified files from the [Google SentencePiece data directory](https://github.com/google/sentencepiece/tree/217415c88106ccff2974c9100883cc9f74f6d9d9/data). Copyright 2016 Google Inc. Distributed with the [Apache License 2.0](assets/SentencePiece-LICENSE). The model schema and training behavior follow the published SentencePiece format. No external SentencePiece executable is invoked.

The example training and evaluation rows, test tokenizer and two-page PDF are small fixtures. No training corpora from Hugging Face are bundled. Check the individual datasets' terms and access conditions before downloading or publishing data.

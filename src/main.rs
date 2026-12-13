use clap::{Parser, Subcommand};
use nep_tokenizer::{eval, reports, sample, train};
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Filter and sample a corpus into JSONL or Parquet
    #[command(alias = "sample-tokenizer-corpus")]
    Sample(sample::Sample),
    /// Sample independent groups with bounded parallelism
    #[command(alias = "run-parallel-sampling")]
    Parallel(sample::Parallel),
    /// Train SentencePiece BPE models
    #[command(alias = "train-sp-bpe")]
    Train(train::Train),
    /// Build fixed evaluation sets
    #[command(name = "build-eval", alias = "build-eval-corpus")]
    Build(eval::Build),
    /// Score SentencePiece models
    #[command(alias = "eval-tokenizer")]
    Eval(eval::Evaluate),
    /// Score local or Hub Hugging Face tokenizers
    #[command(name = "eval-hf", alias = "eval-tokenizer-hf")]
    Hf(eval::Evaluate),
    /// Render a comparison table to standard output
    #[command(alias = "render-eval-table")]
    Table(reports::Table),
    /// Extract tokenizer-related notes from two PDFs
    #[command(alias = "extract-paper-notes")]
    Notes(reports::Notes),
    /// Inspect model pieces, IDs and decoded text
    Encode {
        #[arg(long)]
        model: std::path::PathBuf,
        #[arg(long)]
        text: String,
    },
}
fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Sample(a) => sample::run(a),
        Command::Parallel(a) => sample::parallel(a),
        Command::Train(a) => train::run(a),
        Command::Build(a) => eval::build(a),
        Command::Eval(a) => eval::run(a, false),
        Command::Hf(a) => eval::run(a, true),
        Command::Table(a) => reports::table(a),
        Command::Notes(a) => reports::notes(a),
        Command::Encode { model, text } => {
            let model = nep_tokenizer::fast::Encoder::open(model)?;
            let ids = model.encode(&text)?;
            println!(
                "{}",
                serde_json::json!({"ids":ids,"pieces":model.pieces(&text)?,"decoded":model.decode(&ids)?})
            );
            Ok(())
        }
    }
}

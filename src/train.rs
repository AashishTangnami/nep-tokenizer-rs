use crate::{
    bpe::{Corpus, Model},
    config,
    data::Source,
    hub::Hub,
    json_file,
    quality::Filters,
    save,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use prost::Message;
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Args)]
pub struct Train {
    /// Local JSONL, text, Parquet, folder or Hugging Face dataset ID
    #[arg(long)]
    source_repo: String,
    #[arg(long, default_value = "train")]
    split: String,
    #[arg(long)]
    config: Option<String>,
    #[arg(long, default_value = "text")]
    field: String,
    #[arg(long, default_value = "configs/train_config.yml")]
    train_config: PathBuf,
    #[arg(long, value_delimiter = ',')]
    vocab_sizes: Vec<usize>,
    #[arg(long, default_value = "data/tokenizers")]
    output_dir: PathBuf,
    #[arg(long)]
    max_samples: Option<u64>,
    #[arg(long, default_value_t = 0)]
    shuffle_buffer: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    user_defined_symbols: Option<String>,
    #[arg(long)]
    disable_user_defined_symbols: bool,
    #[arg(long)]
    upload_repo: Option<String>,
    #[arg(long,default_value="model",value_parser=["model","dataset","space"])]
    upload_repo_type: String,
    #[arg(long, default_value = "")]
    upload_subdir: String,
    #[arg(long, default_value = "Add SentencePiece tokenizer artifacts")]
    upload_commit_message: String,
}
// Python json.dumps(sort_keys=True, ensure_ascii=False) uses spaces after separators.
fn canonical(v: &Value) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(canonical).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(m) => {
            let mut keys = m.keys().collect::<Vec<_>>();
            keys.sort();
            format!(
                "{{{}}}",
                keys.iter()
                    .map(|k| format!("{}: {}", json!(k), canonical(&m[*k])))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        _ => v.to_string(),
    }
}
/// Counts the accepted lines of a UTF-8 text file. Returns how many passed the filters.
///
/// The file is divided into chunks that the counters claim one at a time and
/// read themselves. A chunk owns each line that starts inside it.
fn count_text(path: &Path, parts: &mut [Corpus], filters: &Filters) -> Result<u64> {
    let size = std::fs::metadata(path)?.len();
    let chunk = (size / (parts.len() as u64 * 8)).clamp(64 << 10, 4 << 20);
    let next = AtomicU64::new(0);
    parts
        .par_iter_mut()
        .map(|part| -> Result<u64> {
            let mut file = std::fs::File::open(path)?;
            let mut data = Vec::new();
            let mut kept = 0;
            loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= size {
                    return Ok(kept);
                }
                // One byte early, to see whether a line starts exactly at `start`.
                let from = start.saturating_sub(1);
                let wanted = ((start + chunk).min(size) - from) as usize;
                file.seek(SeekFrom::Start(from))?;
                data.clear();
                data.reserve(wanted);
                file.by_ref().take(wanted as u64).read_to_end(&mut data)?;
                let begin = if start == 0 {
                    0
                } else {
                    match data.iter().position(|&b| b == b'\n') {
                        Some(at) => at + 1,
                        None => continue,
                    }
                };
                if begin >= wanted {
                    continue;
                }
                // Read on to the end of the last line that starts in this chunk.
                let mut end = data.len();
                while data.len() >= wanted && data.last() != Some(&b'\n') {
                    let seen = data.len();
                    if file.by_ref().take(64 << 10).read_to_end(&mut data)? == 0 {
                        end = data.len();
                        break;
                    }
                    end = match data[seen..].iter().position(|&b| b == b'\n') {
                        Some(at) => seen + at + 1,
                        None => continue,
                    };
                    break;
                }
                for line in data[begin..end].split_inclusive(|&b| b == b'\n') {
                    // Same line ends as `BufRead::lines`: "\n" or "\r\n".
                    let line = match line.strip_suffix(b"\n") {
                        Some(rest) => rest.strip_suffix(b"\r").unwrap_or(rest),
                        None => line,
                    };
                    let line = std::str::from_utf8(line)
                        .with_context(|| format!("{} is not valid UTF-8", path.display()))?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let text = crate::quality::clean(line);
                    if !text.is_empty() && filters.passes(&text) {
                        part.add(&text)?;
                        kept += 1;
                    }
                }
            }
        })
        .try_reduce(|| 0, |a, b| Ok(a + b))
}
pub fn run(a: Train) -> Result<()> {
    let cfg: Value = config(&a.train_config)?;
    let sizes: Vec<usize> = if !a.vocab_sizes.is_empty() {
        a.vocab_sizes
    } else if cfg["vocab_sizes"].is_null() {
        vec![64000]
    } else {
        serde_json::from_value(cfg["vocab_sizes"].clone())?
    };
    ensure!(
        !sizes.is_empty() && sizes.iter().all(|n| *n > 0 && *n <= i32::MAX as usize),
        "invalid vocabulary sizes"
    );
    let symbols = if a.disable_user_defined_symbols {
        vec![]
    } else if let Some(s) = a.user_defined_symbols {
        s.split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(String::from)
            .collect()
    } else if cfg["user_defined_symbols"].is_null() {
        vec![]
    } else {
        serde_json::from_value(cfg["user_defined_symbols"].clone())?
    };
    let coverage = cfg["character_coverage"].as_f64().unwrap_or(0.9995);
    let byte = cfg["byte_fallback"].as_bool().unwrap_or(true);
    let norm = cfg["normalization"].as_str().unwrap_or("nfkc");
    ensure!(
        cfg["model_type"]
            .as_str()
            .unwrap_or("bpe")
            .eq_ignore_ascii_case("bpe"),
        "this trainer supports SentencePiece BPE only"
    );
    let base = Model::new(norm, coverage as f32, byte, symbols)?;
    let filters = Filters::merged(&cfg["filters"], &Value::Null)?;
    let source: Source = serde_json::from_value(
        json!({"id":a.source_repo,"config":a.config,"split":a.split,"field":a.field}),
    )?;
    // Rows are filtered and counted in parallel batches, one counter per thread.
    // Counts are sums, so the result does not depend on how rows are divided.
    const BATCH: u64 = 8192;
    let mut parts = (0..rayon::current_num_threads().clamp(1, 16))
        .map(|_| Corpus::new(&base))
        .collect::<Result<Vec<_>>>()?;
    let limit = a.max_samples.filter(|n| *n > 0);
    let mut accepted = 0u64;
    let mut batch: Vec<Value> = Vec::new();
    let mut count = |batch: &mut Vec<Value>, accepted: &mut u64| -> Result<()> {
        let texts = batch
            .par_iter()
            .map(|row| {
                let text = source.text(row);
                (!text.is_empty() && filters.passes(&text)).then_some(text)
            })
            .collect::<Vec<_>>();
        batch.clear();
        let mut keep = texts.iter().flatten().collect::<Vec<_>>();
        if let Some(n) = limit {
            keep.truncate(usize::try_from(n - *accepted).unwrap_or(usize::MAX))
        }
        *accepted += keep.len() as u64;
        if keep.is_empty() {
            return Ok(());
        }
        let size = keep.len().div_ceil(parts.len());
        parts
            .par_iter_mut()
            .zip(keep.par_chunks(size))
            .try_for_each(|(part, rows)| rows.iter().try_for_each(|text| part.add(text)))
    };
    // With no row limit the order of rows cannot matter, so a plain text file
    // is read in blocks and its lines are counted without a JSON row each.
    let plain = Path::new(&a.source_repo);
    let direct =
        limit.is_none() && a.field == "text" && a.source_repo.ends_with(".txt") && plain.is_file();
    if direct {
        accepted = count_text(plain, &mut parts, &filters)?;
    } else {
        source.visit(a.shuffle_buffer, a.seed, |_, row| {
            batch.push(row);
            // Never read past the row that could complete --max-samples.
            let size = limit.map_or(BATCH, |n| (n - accepted).min(BATCH));
            if batch.len() as u64 >= size {
                count(&mut batch, &mut accepted)?
            }
            Ok(limit.is_none_or(|n| accepted < n))
        })?;
        count(&mut batch, &mut accepted)?;
    }
    let used = parts.iter().map(|part| part.used).sum::<u64>();
    eprintln!("Training on {used} rows of {accepted} accepted");
    let learned = Corpus::learn_all(parts, &base, *sizes.iter().max().unwrap())?;
    let hash = format!("{:x}", Sha256::digest(canonical(&cfg)));
    let slug = a.source_repo.replace(['/', '\\'], "_");
    let hub = if let Some(repo) = &a.upload_repo {
        let hub = Hub::new()?;
        hub.ensure_repo(repo, &a.upload_repo_type)?;
        Some(hub)
    } else {
        None
    };
    for size in sizes {
        let model = learned.model(&base, size)?;
        let mut vocab = String::new();
        for p in &model.pieces {
            writeln!(&mut vocab, "{}\t{}", p.text, p.score)?
        }
        let mut meta = json!({"source_repo":a.source_repo,"split":a.split,"config":a.config,"field":a.field,"vocab_size":size,"model_type":"bpe","normalization":norm,"character_coverage":coverage,"byte_fallback":byte,"user_defined_symbols":base.trainer.user_symbols,"max_samples":a.max_samples,"shuffle_buffer":a.shuffle_buffer,"seed":a.seed,"config_hash":hash});
        if !cfg["corpus_tag"].is_null() {
            meta["corpus_tag"] = cfg["corpus_tag"].clone();
        }
        let path = |ext: &str| a.output_dir.join(format!("{slug}-{size}.{ext}"));
        let bytes = model.encode_to_vec();
        sentencepiece_rs::SentencePieceProcessor::from_serialized_model(&bytes)?;
        save(&path("vocab"), vocab.as_bytes())?;
        json_file(&path("json"), &meta)?;
        save(&path("model"), &bytes)?;
        eprintln!("Wrote {}", path("model").display());
        if let (Some(repo), Some(hub)) = (&a.upload_repo, &hub) {
            for ext in ["model", "vocab", "json"] {
                let target = format!("{}/{slug}-{size}.{ext}", a.upload_subdir.trim_matches('/'));
                hub.upload(
                    repo,
                    &a.upload_repo_type,
                    &path(ext),
                    target.trim_start_matches('/'),
                    &a.upload_commit_message,
                )?;
            }
        }
    }
    Ok(())
}

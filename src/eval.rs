use crate::{
    config,
    data::{Source, allocate},
    fast::{Cache, Encoder},
    hub::Hub,
    json_file, label, parent,
    quality::{Filters, space},
    ratio,
};
use anyhow::{Context, Result, anyhow, ensure};
use clap::Args;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;
use tokenizers::Tokenizer;

#[derive(Args)]
pub struct Build {
    #[arg(long, default_value = "configs/eval_sources.yml")]
    config: PathBuf,
    #[arg(long)]
    rows_per_lang: Option<u64>,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    /// Used for sources with an explicit shuffle_buffer
    #[arg(long)]
    seed: Option<u64>,
}
#[derive(Deserialize)]
struct EvalConfig {
    output_dir: Option<PathBuf>,
    rows_per_lang: Option<u64>,
    seed: Option<u64>,
    #[serde(default)]
    filters: Value,
    languages: Vec<Language>,
}
#[derive(Deserialize)]
struct Language {
    lang: String,
    rows: Option<u64>,
    sources: Vec<Source>,
}
pub fn build(a: Build) -> Result<()> {
    let cfg: EvalConfig = config(&a.config)?;
    let dir = a
        .output_dir
        .or(cfg.output_dir)
        .unwrap_or_else(|| "data/eval".into());
    let rows = a.rows_per_lang.or(cfg.rows_per_lang).unwrap_or(5000);
    let seed = a.seed.or(cfg.seed).unwrap_or(42);
    let mut manifest = json!({"output_dir":dir,"rows_per_lang":rows,"languages":{}});
    for l in cfg.languages {
        let lang = l.lang;
        label(&lang)?;
        ensure!(
            manifest["languages"].get(&lang).is_none(),
            "duplicate language {lang}"
        );
        let weights = l.sources.iter().map(|s| s.weight).collect::<Vec<_>>();
        let targets = allocate(l.rows.unwrap_or(rows), &weights, true)?;
        let path = dir.join(format!("eval_{lang}.jsonl"));
        let mut tmp = NamedTempFile::new_in(parent(&path)?)?;
        let mut out = BufWriter::new(&mut tmp);
        let mut counts = json!({});
        let mut total = 0;
        for (s, n) in l.sources.iter().zip(targets) {
            if n == 0 {
                continue;
            }
            let mut kept = 0;
            let key = s.eval_key();
            let filters = Filters::merged(&cfg.filters, &s.filters)?;
            s.visit(s.shuffle_buffer.unwrap_or(0), seed, |idx, row| {
                let text = s.text(&row);
                if text.is_empty() || !filters.passes(&text) {
                    return Ok(true);
                }
                let doc = s.doc(&row).unwrap_or_else(|| format!("{key}:{idx}"));
                let v =
                    json!({"text":text,"source":key,"lang":lang,"doc_id":doc,"url":s.url(&row)});
                serde_json::to_writer(&mut out, &v)?;
                out.write_all(b"\n")?;
                kept += 1;
                Ok(kept < n)
            })?;
            counts[key] = json!(kept);
            total += kept;
        }
        out.flush()?;
        drop(out);
        tmp.persist(&path)?;
        manifest["languages"][lang] = json!({"rows":total,"sources":counts,"output":path});
    }
    json_file(&dir.join("eval_manifest.json"), &manifest)
}
#[derive(Args)]
pub struct Evaluate {
    #[arg(long, default_value = "data/eval")]
    eval_dir: PathBuf,
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// Comma-separated model files, directories, or Hub IDs for eval-hf
    #[arg(long, value_delimiter = ',')]
    models: Vec<String>,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    /// Use a SentencePiece tokenizer.model instead of tokenizer.json for HF
    #[arg(long)]
    use_slow: bool,
}
const DEFAULT_MODELS: [&str; 5] = [
    "bharatgenai/Param2-17B-A2.4B-Thinking",
    "sarvamai/sarvam-105b",
    "openai/gpt-oss-120b",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-3-27b-it",
];
fn files(dir: &Path, ext: &str) -> Result<Vec<PathBuf>> {
    let mut list = fs::read_dir(dir)
        .with_context(|| format!("opening {}", dir.display()))?
        .map(|e| e.map(|x| x.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    list.retain(|p| p.extension().is_some_and(|e| e == ext) && p.is_file());
    list.sort();
    Ok(list)
}
fn model_key(path: &Path) -> String {
    if let Ok(meta) = config::<Value>(&path.with_extension("json"))
        && let Some(v) = meta["vocab_size"].as_u64()
    {
        let tag = meta["corpus_tag"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                (meta["source_repo"] == "himalaya-ai/nepali-tokenizer-corpus").then_some("5b")
            });
        if let Some(tag) = tag {
            return format!("nep-tokenizer-{tag}-{v}");
        }
    }
    path.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
enum Engine {
    Sp(Box<Encoder>),
    Hf(Box<Tokenizer>, Option<u32>),
}
impl Engine {
    fn hf(id: &str, slow: bool) -> Result<Self> {
        let path = Path::new(id);
        let load = |name: &str| -> Result<Vec<u8>> {
            if path.is_dir() {
                return Ok(fs::read(path.join(name))?);
            }
            if path.is_file() {
                return Ok(fs::read(if name == "tokenizer_config.json" {
                    path.with_file_name(name)
                } else {
                    path.into()
                })?);
            }
            Hub::new()?.model(id, name)
        };
        if slow || id.ends_with(".model") {
            let bytes = load("tokenizer.model").or_else(|_| load("spiece.model"))?;
            return Ok(Self::Sp(Box::new(Encoder::from_bytes(&bytes)?)));
        }
        let bytes = load("tokenizer.json")?;
        let mut t = Tokenizer::from_bytes(&bytes).map_err(|e| anyhow!("{e}"))?;
        t.with_padding(None);
        t.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        let cfg = load("tokenizer_config.json")
            .ok()
            .and_then(|v| serde_json::from_slice::<Value>(&v).ok())
            .unwrap_or_default();
        let unk = cfg["unk_token"]
            .as_str()
            .or_else(|| cfg["unk_token"]["content"].as_str())
            .and_then(|s| t.token_to_id(s))
            .or_else(|| {
                let raw = serde_json::from_slice::<Value>(&bytes).ok()?;
                raw["model"]["unk_token"]
                    .as_str()
                    .and_then(|s| t.token_to_id(s))
                    .or_else(|| raw["model"]["unk_id"].as_u64().map(|n| n as u32))
            });
        Ok(Self::Hf(Box::new(t), unk))
    }
    fn count(&self, s: &str, cache: &mut Cache, ids: &mut Vec<u32>) -> Result<(u64, u64)> {
        Ok(match self {
            Self::Sp(t) => {
                ids.clear();
                t.encode_into(s, cache, ids)?;
                (
                    ids.len() as u64,
                    ids.iter().filter(|&&id| id == t.unk_id()).count() as u64,
                )
            }
            Self::Hf(t, unk) => {
                let enc = t.encode(s, false).map_err(|e| anyhow!("{e}"))?;
                (
                    enc.len() as u64,
                    enc.get_ids().iter().filter(|&&id| Some(id) == *unk).count() as u64,
                )
            }
        })
    }
}
#[derive(Serialize)]
struct Metrics {
    docs: u64,
    tokens: u64,
    words: u64,
    chars: u64,
    fertility: f64,
    token_word_ratio: f64,
    tokens_per_char: f64,
    unk_rate: f64,
}
fn measure(engine: &Engine, path: &Path) -> Result<Metrics> {
    // Lines are scored in parallel batches. Each thread keeps its own word cache.
    let mut workers = (0..rayon::current_num_threads().max(1))
        .map(|_| (Cache::default(), Vec::new()))
        .collect::<Vec<_>>();
    let mut total = [0u64; 5];
    let mut lines = BufReader::new(fs::File::open(path)?).lines();
    loop {
        let batch = lines
            .by_ref()
            .take(16384)
            .collect::<std::io::Result<Vec<_>>>()?;
        if batch.is_empty() {
            break;
        }
        let size = batch.len().div_ceil(workers.len());
        let sums = workers
            .par_iter_mut()
            .zip(batch.par_chunks(size))
            .map(|((cache, ids), rows)| -> Result<[u64; 5]> {
                let mut sum = [0u64; 5];
                for line in rows {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let row: Value = serde_json::from_str(line)?;
                    let Some(text) = row["text"]
                        .as_str()
                        .filter(|s| !s.trim_matches(space).is_empty())
                    else {
                        continue;
                    };
                    let (n, u) = engine.count(text, cache, ids)?;
                    sum[0] += 1;
                    sum[1] += n;
                    sum[2] += text.split(space).filter(|s| !s.is_empty()).count() as u64;
                    sum[3] += text.chars().count() as u64;
                    sum[4] += u;
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>>>()?;
        for sum in sums {
            for (all, part) in total.iter_mut().zip(sum) {
                *all += part
            }
        }
    }
    let [docs, tokens, words, chars, unknown] = total;
    let fertility = ratio(tokens, words);
    Ok(Metrics {
        docs,
        tokens,
        words,
        chars,
        fertility,
        token_word_ratio: fertility,
        tokens_per_char: ratio(tokens, chars),
        unk_rate: ratio(unknown, tokens),
    })
}
pub fn run(a: Evaluate, hf: bool) -> Result<()> {
    let dir = a.output_dir.unwrap_or_else(|| {
        if hf {
            "data/eval_results_hf"
        } else {
            "data/eval_results"
        }
        .into()
    });
    let evals = files(&a.eval_dir, "jsonl")?
        .into_iter()
        .filter(|p| {
            p.file_stem()
                .unwrap()
                .to_string_lossy()
                .starts_with("eval_")
        })
        .collect::<Vec<_>>();
    ensure!(!evals.is_empty(), "no eval_*.jsonl files");
    let mut names = vec![];
    if let Some(p) = a.models_dir {
        names.push(p.to_string_lossy().into_owned());
    }
    names.extend(a.models);
    if hf && names.is_empty() {
        names = DEFAULT_MODELS.iter().map(|s| s.to_string()).collect();
    }
    let mut models = vec![];
    for name in names {
        if !hf && Path::new(&name).is_dir() {
            models.extend(
                files(Path::new(&name), "model")?
                    .into_iter()
                    .map(|p| p.to_string_lossy().into_owned()),
            )
        } else {
            models.push(name)
        }
    }
    let mut results = json!({});
    let mut csv = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(vec![]);
    csv.write_record([
        "model",
        "lang",
        "docs",
        "tokens",
        "words",
        "chars",
        "fertility",
        "token_word_ratio",
        "tokens_per_char",
        "unk_rate",
    ])?;
    let mut visited = HashSet::new();
    for name in models {
        if !visited.insert(name.clone()) {
            continue;
        }
        let (model, engine) = if hf {
            match Engine::hf(&name, a.use_slow) {
                Ok(t) => (name.replace('/', "__"), t),
                Err(e) => {
                    eprintln!("Cannot load {name}: {e:#}");
                    continue;
                }
            }
        } else {
            (
                model_key(Path::new(&name)),
                Engine::Sp(Box::new(Encoder::open(&name)?)),
            )
        };
        ensure!(results.get(&model).is_none(), "duplicate model key {model}");
        results[&model] = json!({});
        for path in &evals {
            let lang = path.file_stem().unwrap().to_string_lossy()[5..].to_owned();
            let m = measure(&engine, path)?;
            csv.serialize((
                &model,
                &lang,
                m.docs,
                m.tokens,
                m.words,
                m.chars,
                m.fertility,
                m.token_word_ratio,
                m.tokens_per_char,
                m.unk_rate,
            ))?;
            results[&model][&lang] = json!(m);
            eprintln!("{model} {lang} fertility={:.4}", m.fertility);
        }
    }
    ensure!(
        results.as_object().is_some_and(|v| !v.is_empty()),
        "no models evaluated"
    );
    json_file(&dir.join("tokenizer_eval.json"), &results)?;
    crate::save(&dir.join("tokenizer_eval.csv"), &csv.into_inner()?)
}

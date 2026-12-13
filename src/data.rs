//! Pull records incrementally, stopping as soon as the downstream budget is met.
use crate::{hub::Hub, quality::normalize};
use anyhow::{Context, Result, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

#[derive(Clone, Debug, Deserialize)]
pub struct Source {
    pub id: String,
    #[serde(default)]
    pub split: Option<String>,
    #[serde(default)]
    pub config: Option<String>,
    #[serde(default = "text_key")]
    pub field: Value,
    #[serde(default)]
    pub url_field: Value,
    #[serde(default)]
    pub doc_id_field: Value,
    #[serde(default)]
    pub lang: Option<String>,
    #[serde(default)]
    pub shuffle_buffer: Option<usize>,
    #[serde(default)]
    pub weight: f64,
    #[serde(default)]
    pub filters: Value,
    #[serde(default)]
    pub target_tokens: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
}
fn text_key() -> Value {
    json!("text")
}
pub fn field<'a>(row: &'a Value, spec: &Value) -> Option<&'a Value> {
    if let Some(keys) = spec.as_array() {
        return keys.iter().find_map(|k| field(row, k));
    }
    spec.as_str()?
        .split('.')
        .try_fold(row, |v, k| v.get(k))
        .filter(|v| !v.is_null())
}
fn stringify(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
        _ => v.to_string(),
    }
}
impl Source {
    pub fn split_name(&self) -> &str {
        self.split.as_deref().unwrap_or("train")
    }
    pub fn key(&self) -> String {
        format!(
            "{}:{}:{}",
            self.id,
            self.config.as_deref().unwrap_or("default"),
            self.split_name()
        )
    }
    pub fn eval_key(&self) -> String {
        let mut key = self.id.clone();
        for part in [&self.config, &self.split].into_iter().flatten() {
            key.push(':');
            key.push_str(part)
        }
        key
    }
    pub fn text(&self, row: &Value) -> String {
        field(row, &self.field)
            .and_then(Value::as_str)
            .map(normalize)
            .unwrap_or_default()
    }
    pub fn url(&self, row: &Value) -> Option<String> {
        field(row, &self.url_field).map(stringify)
    }
    pub fn doc(&self, row: &Value) -> Option<String> {
        field(row, &self.doc_id_field)
            .filter(|v| {
                !matches!(v, Value::Bool(false)) && v.as_i64() != Some(0) && v.as_str() != Some("")
            })
            .map(stringify)
    }
    pub fn visit(
        &self,
        buffer: usize,
        seed: u64,
        mut consume: impl FnMut(u64, Value) -> Result<bool>,
    ) -> Result<()> {
        let mut idx = 0;
        let mut emit = |row| {
            let more = consume(idx, row)?;
            idx += 1;
            Ok(more)
        };
        let mut pending = Vec::new();
        let mut rng = StdRng::seed_from_u64(seed);
        let more = stream(self, &mut |row| {
            if buffer <= 1 {
                return emit(row);
            }
            if pending.len() < buffer {
                pending.push(row);
                return Ok(true);
            }
            let i = rng.random_range(0..buffer);
            emit(std::mem::replace(&mut pending[i], row))
        })
        .with_context(|| format!("reading {}", self.key()))?;
        if more {
            pending.shuffle(&mut rng);
            for row in pending {
                if !emit(row)? {
                    break;
                }
            }
        }
        Ok(())
    }
}
type Callback<'a> = dyn FnMut(Value) -> Result<bool> + 'a;
fn stream(s: &Source, f: &mut Callback<'_>) -> Result<bool> {
    let path = Path::new(&s.id);
    if path.is_dir() {
        let mut paths = std::fs::read_dir(path)?
            .map(|p| p.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.sort();
        paths.retain(|p| {
            p.is_file()
                && matches!(
                    p.extension().and_then(|x| x.to_str()),
                    Some("jsonl" | "parquet" | "zst" | "txt")
                )
        });
        ensure!(!paths.is_empty(), "empty source directory");
        for p in paths {
            if !local(&p, f)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if path.is_file() {
        return local(path, f);
    }
    ensure!(
        !s.id.starts_with(['.', '/']) && !s.id.ends_with(".jsonl") && !s.id.ends_with(".parquet"),
        "missing file {}",
        s.id
    );
    let hub = Hub::new()?;
    for url in hub.parts(&s.id, s.config.as_deref(), s.split_name())? {
        let mut tmp = tempfile::tempfile()?;
        hub.get(&url)?.copy_to(&mut tmp)?;
        if !parquet(tmp, f)? {
            return Ok(false);
        }
    }
    Ok(true)
}
fn local(path: &Path, f: &mut Callback<'_>) -> Result<bool> {
    let file = File::open(path)?;
    let name = path.to_string_lossy();
    if name.ends_with(".parquet") {
        return parquet(file, f);
    }
    let input: Box<dyn Read> = if name.ends_with(".zst") {
        Box::new(zstd::Decoder::new(file)?)
    } else {
        Box::new(file)
    };
    let plain = name.trim_end_matches(".zst").ends_with(".txt");
    for (n, line) in BufReader::new(input).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row = if plain {
            json!({"text":line})
        } else {
            serde_json::from_str(&line)
                .with_context(|| format!("{} line {}", path.display(), n + 1))?
        };
        if !f(row)? {
            return Ok(false);
        }
    }
    Ok(true)
}
fn parquet(file: File, f: &mut Callback<'_>) -> Result<bool> {
    let reader = SerializedFileReader::new(file)?;
    for row in reader.get_row_iter(None)? {
        if !f(row?.to_json_value())? {
            return Ok(false);
        }
    }
    Ok(true)
}
pub fn allocate(total: u64, weights: &[f64], remainder: bool) -> Result<Vec<u64>> {
    ensure!(
        !weights.is_empty() && weights.iter().all(|w| w.is_finite() && *w >= 0.0),
        "expected nonnegative source weights"
    );
    let sum = weights.iter().sum::<f64>();
    let mut counts: Vec<_> = weights
        .iter()
        .map(|w| {
            if sum > 0.0 {
                // Avoid losing a token to floating point error on decimal weights.
                let raw = total as f64 * (w / sum);
                if (raw - raw.round()).abs() <= raw.abs() * f64::EPSILON * 4.0 {
                    raw.round() as u64
                } else {
                    raw as u64
                }
            } else {
                total / weights.len() as u64
            }
        })
        .collect();
    if remainder {
        let rest = total.saturating_sub(counts.iter().sum());
        *counts.last_mut().unwrap() += rest;
    }
    Ok(counts)
}

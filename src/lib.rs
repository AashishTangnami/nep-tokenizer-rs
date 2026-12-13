//! Rust implementation of the Nepali corpus and tokenizer workflows.
pub mod bpe;
pub mod data;
pub mod eval;
pub mod fast;
pub mod hub;
pub mod quality;
pub mod reports;
pub mod sample;
pub mod train;

use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::{fs, io::Write, path::Path};
use tempfile::NamedTempFile;

pub fn config<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_yaml::from_slice(&fs::read(path).with_context(|| path.display().to_string())?)
        .with_context(|| format!("reading {}", path.display()))
}
pub fn parent(path: &Path) -> Result<&Path> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    Ok(dir)
}
pub fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = NamedTempFile::new_in(parent(path)?)?;
    file.write_all(bytes)?;
    file.persist(path)?;
    Ok(())
}
pub fn json_file(path: &Path, v: &impl Serialize) -> Result<()> {
    save(path, &serde_json::to_vec_pretty(v)?)
}
pub fn label(s: &str) -> Result<()> {
    ensure!(
        !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', '\0']),
        "invalid path component {s:?}"
    );
    Ok(())
}
pub fn ratio(n: u64, d: u64) -> f64 {
    if d == 0 { 0.0 } else { n as f64 / d as f64 }
}

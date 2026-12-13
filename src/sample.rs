use crate::{
    config,
    data::{Source, allocate},
    hub::Hub,
    json_file, label, parent,
    quality::Filters,
    ratio,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use parquet::{
    basic::Compression,
    data_type::{ByteArray, ByteArrayType, Int64Type},
    file::{properties::WriterProperties, writer::SerializedFileWriter},
    schema::parser::parse_message_type,
};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Duration,
};
use tempfile::NamedTempFile;

#[derive(Args, Clone)]
pub struct Sample {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    target_tokens: Option<u64>,
    #[arg(long)]
    scale_targets: bool,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    stats: Option<PathBuf>,
    #[arg(long)]
    include_regex: Option<Regex>,
    #[arg(long)]
    exclude_regex: Option<Regex>,
    #[arg(long, value_delimiter = ',')]
    include_sources: Vec<String>,
    #[arg(long)]
    equal_split: bool,
    #[arg(long, default_value = "data/tokenizer_sampling_checkpoint.json")]
    checkpoint: PathBuf,
    #[arg(long, default_value = "tokenizer")]
    shard_prefix: String,
    #[arg(long)]
    upload_repo: Option<String>,
    /// Also retain numbered Parquet shards locally
    #[arg(long)]
    shard_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 100000)]
    shard_rows: usize,
    #[arg(long, default_value_t = 8)]
    max_upload_retries: u32,
    #[arg(long, default_value_t = 5.)]
    upload_backoff: f64,
    #[arg(long, default_value_t = 120.)]
    upload_backoff_max: f64,
    #[arg(long, default_value = "data/tokenizer_failed_shards")]
    failed_shard_dir: PathBuf,
    #[arg(long)]
    skip_local: bool,
    /// Print selected sources and token budgets without reading datasets
    #[arg(long)]
    plan: bool,
}
#[derive(Deserialize)]
struct Settings {
    target_tokens: Option<u64>,
    output_path: Option<PathBuf>,
    stats_path: Option<PathBuf>,
    token_estimator: Option<String>,
    scale_targets: Option<bool>,
    #[serde(default)]
    filters: Value,
    sources: Vec<Source>,
}
impl Settings {
    fn output(&self, a: &Sample) -> PathBuf {
        a.output
            .clone()
            .or_else(|| self.output_path.clone())
            .unwrap_or_else(|| "data/tokenizer_corpus.jsonl".into())
    }
    fn total(&self, a: &Sample) -> u64 {
        a.target_tokens
            .or(self.target_tokens)
            .unwrap_or(50_000_000_000)
    }
    fn budgets(&self, a: &Sample) -> Result<Vec<(&Source, u64)>> {
        let selected: Vec<_> = self
            .sources
            .iter()
            .filter(|s| {
                let key = s.key();
                (a.include_sources.is_empty()
                    || a.include_sources
                        .iter()
                        .any(|id| id.trim() == s.id || id.trim() == key))
                    && a.include_regex.as_ref().is_none_or(|r| r.is_match(&key))
                    && a.exclude_regex.as_ref().is_none_or(|r| !r.is_match(&key))
            })
            .collect();
        for id in &a.include_sources {
            ensure!(
                self.sources
                    .iter()
                    .any(|s| id.trim() == s.id || id.trim() == s.key()),
                "unknown source {id}"
            )
        }
        ensure!(!selected.is_empty(), "no sources selected");
        let mut keys = HashSet::new();
        for s in &selected {
            ensure!(keys.insert(s.key()), "duplicate source {}", s.key())
        }
        let total = self.total(a);
        let base = self
            .sources
            .iter()
            .map(|s| s.target_tokens)
            .sum::<Option<u64>>()
            .unwrap_or(0);
        let scale = (a.scale_targets || self.scale_targets.unwrap_or(false)) && base > 0;
        let mut known = Vec::new();
        let mut weights = Vec::new();
        for s in &selected {
            let n = if a.equal_split {
                Some(total / selected.len() as u64)
            } else {
                s.target_tokens.map(|n| {
                    if scale {
                        (total as f64 * (n as f64 / base as f64)) as u64
                    } else {
                        n
                    }
                })
            };
            if n.is_none() {
                weights.push(s.weight)
            }
            known.push(n.map(|n| n.min(s.max_tokens.unwrap_or(u64::MAX))));
        }
        let rest = total.saturating_sub(known.iter().flatten().sum());
        let mut amounts = if weights.is_empty() {
            vec![]
        } else {
            allocate(rest, &weights, false)?
        }
        .into_iter();
        Ok(selected
            .into_iter()
            .zip(known)
            .map(|(s, n)| {
                (
                    s,
                    n.unwrap_or_else(|| amounts.next().unwrap())
                        .min(s.max_tokens.unwrap_or(u64::MAX)),
                )
            })
            .collect())
    }
}

pub fn doc_id(key: &str, idx: u64, text: &str) -> String {
    let mut state = blake2b_simd::Params::new().hash_length(16).to_state();
    state
        .update(format!("{key}|{idx}|").as_bytes())
        .update(text.as_bytes())
        .finalize()
        .to_hex()
        .to_string()
}
#[derive(Serialize)]
struct Record {
    text: String,
    source: String,
    lang: String,
    doc_id: String,
    url: Option<String>,
    tokens: u64,
    row_id: u64,
}
fn parquet(path: &Path, rows: &[Record]) -> Result<()> {
    let schema = parse_message_type(
        "message corpus { REQUIRED BINARY text (UTF8); REQUIRED BINARY source (UTF8); REQUIRED BINARY lang (UTF8); REQUIRED BINARY doc_id (UTF8); OPTIONAL BINARY url (UTF8); REQUIRED INT64 tokens; REQUIRED INT64 row_id; }",
    )?;
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let mut writer = SerializedFileWriter::new(File::create(path)?, schema.into(), props.into())?;
    for batch in rows.chunks(8192) {
        let mut group = writer.next_row_group()?;
        for i in 0..7 {
            let mut col = group.next_column()?.context("missing column")?;
            if i < 5 {
                let vals = batch
                    .iter()
                    .filter_map(|r| match i {
                        0 => Some(r.text.as_str()),
                        1 => Some(r.source.as_str()),
                        2 => Some(r.lang.as_str()),
                        3 => Some(r.doc_id.as_str()),
                        _ => r.url.as_deref(),
                    })
                    .map(ByteArray::from)
                    .collect::<Vec<_>>();
                let levels = (i == 4).then(|| {
                    batch
                        .iter()
                        .map(|r| i16::from(r.url.is_some()))
                        .collect::<Vec<_>>()
                });
                col.typed::<ByteArrayType>()
                    .write_batch(&vals, levels.as_deref(), None)?;
            } else {
                let vals = batch
                    .iter()
                    .map(|r| {
                        if i == 5 {
                            r.tokens as i64
                        } else {
                            r.row_id as i64
                        }
                    })
                    .collect::<Vec<_>>();
                col.typed::<Int64Type>().write_batch(&vals, None, None)?;
            }
            col.close()?;
        }
        group.close()?;
    }
    writer.close()?;
    Ok(())
}
fn shard(a: &Sample, hub: Option<&Hub>, lang: &str, n: u64, rows: &[Record]) -> Result<()> {
    let name = format!("{}-{lang}-{n:06}.parquet", a.shard_prefix);
    let dir = a.shard_dir.as_ref().unwrap_or(&a.failed_shard_dir);
    fs::create_dir_all(dir)?;
    let tmp = NamedTempFile::new_in(dir)?;
    parquet(tmp.path(), rows)?;
    if let (Some(repo), Some(hub)) = (&a.upload_repo, hub) {
        for attempt in 0..=a.max_upload_retries {
            match hub.upload(
                repo,
                "dataset",
                tmp.path(),
                &format!("data/{name}"),
                "Add tokenizer corpus shard",
            ) {
                Ok(()) => break,
                Err(e) if attempt == a.max_upload_retries => {
                    let failed = a.failed_shard_dir.join(&name);
                    parent(&failed)?;
                    fs::copy(tmp.path(), &failed)?;
                    return Err(e)
                        .with_context(|| format!("saved failed shard {}", failed.display()));
                }
                Err(e) => {
                    let seconds = (a.upload_backoff * 2_f64.powf(attempt as f64))
                        .min(a.upload_backoff_max)
                        * (0.8 + rand::random::<f64>() * 0.4);
                    eprintln!("Retrying {name} in {seconds:.1}s after {e}");
                    std::thread::sleep(Duration::try_from_secs_f64(seconds)?);
                }
            }
        }
    }
    if a.shard_dir.is_some() {
        tmp.persist(dir.join(name))?;
    }
    Ok(())
}
#[derive(Default, Clone, Deserialize, Serialize)]
struct Stats {
    tokens: u64,
    rows: u64,
    rows_seen: u64,
    dropped: u64,
    empty: u64,
    encode_errors: u64,
    target_tokens: u64,
    kept_rate: f64,
    drop_rate: f64,
    shard_index: u64,
    done: bool,
}
#[derive(Default, Serialize, Deserialize)]
struct Checkpoint {
    signature: String,
    target_tokens: u64,
    sources: BTreeMap<String, Stats>,
    shard_index_by_lang: BTreeMap<String, u64>,
    bytes: u64,
}
fn next_shard(names: &[String], prefix: &str, lang: &str) -> u64 {
    let start = format!("{prefix}-{lang}-");
    names
        .iter()
        .filter_map(|p| {
            p.rsplit('/')
                .next()?
                .strip_prefix(&start)?
                .strip_suffix(".parquet")?
                .parse::<u64>()
                .ok()
        })
        .max()
        .map_or(0, |i| i + 1)
}
pub fn run(a: Sample) -> Result<()> {
    let cfg: Settings = config(&a.config)?;
    let total = cfg.total(&a);
    let plans = cfg.budgets(&a)?;
    if a.plan {
        for (s, n) in plans {
            println!("{}\t{}\t{n}", a.shard_prefix, s.key())
        }
        return Ok(());
    }
    let sharding = a.upload_repo.is_some() || a.shard_dir.is_some();
    ensure!(
        !a.skip_local || sharding,
        "--skip-local needs --upload-repo or --shard-dir"
    );
    ensure!(
        a.shard_rows > 0 && a.upload_backoff >= 0.0 && a.upload_backoff_max >= 0.0,
        "invalid shard size or backoff"
    );
    ensure!(
        cfg.token_estimator.as_deref().unwrap_or("tiktoken") == "tiktoken",
        "only tiktoken is supported"
    );
    label(&a.shard_prefix)?;
    let path = cfg.output(&a);
    let stats = a
        .stats
        .clone()
        .or(cfg.stats_path.clone())
        .unwrap_or_else(|| format!("{}.stats.json", path.display()).into());
    ensure!(
        path != stats && stats != a.checkpoint && a.checkpoint != path,
        "outputs must be distinct"
    );
    for (source, _) in &plans {
        let input = Path::new(&source.id);
        if input.exists() {
            for dest in [&path, &stats, &a.checkpoint] {
                if dest.exists() {
                    ensure!(
                        !dest.canonicalize()?.starts_with(input.canonicalize()?),
                        "output collides with input {}",
                        source.id
                    );
                } else if input.is_dir() {
                    ensure!(
                        !parent(dest)?
                            .canonicalize()?
                            .starts_with(input.canonicalize()?),
                        "keep outputs outside source directories"
                    );
                }
            }
        }
    }
    let identity = json!([
        total,
        path,
        a.skip_local,
        a.upload_repo,
        a.shard_dir,
        a.shard_prefix,
        a.shard_rows,
        plans.iter().map(|(s, n)| (s.key(), *n)).collect::<Vec<_>>()
    ]);
    let signature = format!(
        "{:x}",
        Sha256::new()
            .chain_update(fs::read(&a.config)?)
            .chain_update(identity.to_string())
            .finalize()
    );
    let mut ck = if a.checkpoint.exists() {
        let old: Checkpoint = config(&a.checkpoint)?;
        ensure!(
            old.signature == signature,
            "checkpoint belongs to another plan. Use a fresh --checkpoint and output"
        );
        old
    } else {
        Checkpoint {
            target_tokens: total,
            signature,
            ..Default::default()
        }
    };
    let mut out = if a.skip_local {
        None
    } else {
        parent(&path)?;
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let len = file.metadata()?.len();
        ensure!(len >= ck.bytes, "output shorter than checkpoint");
        if len > ck.bytes {
            ensure!(
                a.checkpoint.exists(),
                "refusing to append to existing {} without its checkpoint",
                path.display()
            );
            // Save a crash-interrupted append separately before replaying from the cursor.
            use std::io::{Seek, SeekFrom};
            let mut prev = File::open(&path)?;
            prev.seek(SeekFrom::Start(ck.bytes))?;
            let mut tail = NamedTempFile::new_in(parent(&path)?)?;
            std::io::copy(&mut prev, &mut tail)?;
            let (_, saved) = tail.keep()?;
            eprintln!("Uncommitted bytes saved at {}", saved.display());
            file.set_len(ck.bytes)?;
        }
        Some(BufWriter::new(file))
    };
    let mut names = vec![];
    let hub = if let Some(repo) = &a.upload_repo {
        let hub = Hub::new()?;
        names = hub.ensure_repo(repo, "dataset")?;
        Some(hub)
    } else {
        None
    };
    if let Some(dir) = &a.shard_dir
        && dir.exists()
    {
        for f in fs::read_dir(dir)? {
            names.push(f?.file_name().to_string_lossy().into_owned());
        }
    }
    // Reserve the initial index before writing any shard so a restarted upload
    // uses the same filename even if the previous process died after the commit.
    for (s, _) in &plans {
        let lang = s.lang.as_deref().unwrap_or("unknown");
        label(lang)?;
        ck.shard_index_by_lang
            .entry(lang.into())
            .or_insert_with(|| next_shard(&names, &a.shard_prefix, lang));
    }
    json_file(&a.checkpoint, &ck)?;
    for (s, target) in plans {
        let key = s.key();
        let lang = s.lang.as_deref().unwrap_or("unknown");
        label(lang)?;
        let mut st = ck.sources.get(&key).cloned().unwrap_or_default();
        if st.done {
            continue;
        }
        st.target_tokens = target;
        st.shard_index = ck.shard_index_by_lang[lang];
        let filters = Filters::merged(&cfg.filters, &s.filters)?;
        let mut rows = vec![];
        let mut commit = |st: &mut Stats,
                          rows: &mut Vec<Record>,
                          out: &mut Option<BufWriter<File>>|
         -> Result<()> {
            if !rows.is_empty() {
                shard(&a, hub.as_ref(), lang, st.shard_index, rows)?;
                st.shard_index += 1;
                rows.clear();
                ck.shard_index_by_lang.insert(lang.into(), st.shard_index);
            }
            if let Some(w) = out {
                w.flush()?;
                ck.bytes = w.get_ref().metadata()?.len();
            }
            st.kept_rate = ratio(st.rows, st.rows_seen);
            st.drop_rate = ratio(st.dropped, st.rows_seen);
            ck.sources.insert(key.clone(), st.clone());
            json_file(&a.checkpoint, &ck)
        };
        if st.tokens < target {
            s.visit(s.shuffle_buffer.unwrap_or(10000), 42, |i, row| {
                if i < st.rows_seen {
                    return Ok(true);
                }
                st.rows_seen += 1;
                let text = s.text(&row);
                if text.is_empty() {
                    st.empty += 1;
                    return Ok(true);
                }
                if !filters.passes(&text) {
                    st.dropped += 1;
                    return Ok(true);
                }
                let tokens = tiktoken_rs::cl100k_base_singleton().count_ordinary(&text) as u64;
                if tokens == 0 {
                    st.encode_errors += 1;
                    return Ok(true);
                }
                let record = Record {
                    doc_id: s.doc(&row).unwrap_or_else(|| doc_id(&key, i, &text)),
                    text,
                    source: key.clone(),
                    lang: lang.into(),
                    url: s.url(&row),
                    tokens,
                    row_id: i,
                };
                if let Some(w) = &mut out {
                    serde_json::to_writer(&mut *w, &record)?;
                    w.write_all(b"\n")?;
                }
                st.rows += 1;
                st.tokens += tokens;
                if sharding {
                    rows.push(record);
                }
                if rows.len() == a.shard_rows || (!sharding && st.rows.is_multiple_of(1000)) {
                    commit(&mut st, &mut rows, &mut out)?
                }
                Ok(st.tokens < target)
            })?;
        }
        st.done = true;
        commit(&mut st, &mut rows, &mut out)?;
        eprintln!(
            "{key} kept {} rows, {} / {target} tokens",
            st.rows, st.tokens
        );
    }
    let tokens = ck.sources.values().map(|s| s.tokens).sum::<u64>();
    let rows = ck.sources.values().map(|s| s.rows).sum::<u64>();
    json_file(
        &stats,
        &json!({"sources":ck.sources,"total":{"tokens":tokens,"rows":rows,"target_tokens":total}}),
    )
}
#[derive(Args)]
pub struct Parallel {
    #[command(flatten)]
    sample: Sample,
    #[arg(long)]
    groups: PathBuf,
    #[arg(long, default_value_t = 4)]
    max_parallel: usize,
    #[arg(long, default_value = "data")]
    checkpoint_dir: PathBuf,
    #[arg(long, default_value = "data")]
    stats_dir: PathBuf,
}
#[derive(Deserialize)]
struct Group {
    shard_prefix: String,
    log: Option<PathBuf>,
    target_tokens: Option<u64>,
    #[serde(default)]
    weight: f64,
    #[serde(default)]
    equal_split: bool,
    #[serde(default)]
    sources: Vec<String>,
    include_regex: Option<String>,
}
pub fn parallel(a: Parallel) -> Result<()> {
    ensure!(a.max_parallel > 0, "--max-parallel must be positive");
    let groups: Vec<Group> = config(&a.groups)?;
    let cfg: Settings = config(&a.sample.config)?;
    let target = cfg.total(&a.sample);
    let dest = cfg.output(&a.sample);
    let mut jobs = vec![];
    let mut prefixes = HashSet::new();
    let explicit = groups.iter().filter_map(|g| g.target_tokens).sum::<u64>();
    let weights: Vec<_> = groups
        .iter()
        .filter(|g| g.target_tokens.is_none())
        .map(|g| g.weight)
        .collect();
    let mut budgets = if weights.is_empty() {
        vec![]
    } else {
        allocate(target.saturating_sub(explicit), &weights, false)?
    }
    .into_iter();
    ensure!(!groups.is_empty(), "no sampling groups");
    for g in groups {
        let p = g.shard_prefix;
        label(&p)?;
        ensure!(prefixes.insert(p.clone()), "duplicate group prefix {p}");
        let mut job = a.sample.clone();
        job.shard_prefix = p.clone();
        job.checkpoint = a
            .checkpoint_dir
            .join(format!("tokenizer_checkpoint_{p}.json"));
        job.stats = Some(a.stats_dir.join(format!("tokenizer_stats_{p}.json")));
        job.output = Some(a.checkpoint_dir.join(format!("tokenizer_corpus_{p}.jsonl")));
        ensure!(
            job.output.as_ref() != Some(&dest),
            "group output must differ from final output"
        );
        job.target_tokens = g.target_tokens.or_else(|| budgets.next());
        job.equal_split |= g.equal_split;
        job.include_sources = g.sources;
        job.include_regex = if job.include_sources.is_empty() {
            g.include_regex.as_deref().map(Regex::new).transpose()?
        } else {
            None
        };
        cfg.budgets(&job)?;
        jobs.push((
            job,
            g.log
                .unwrap_or_else(|| a.stats_dir.join(format!("tokenizer_{p}.log"))),
        ));
    }
    if a.sample.plan {
        for (job, _) in jobs {
            run(job)?;
        }
        return Ok(());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a.max_parallel.min(jobs.len()))
        .build()?;
    pool.install(|| {
        jobs.par_iter().try_for_each(|(job, log)| -> Result<()> {
            let result = run(job.clone());
            if !job.plan {
                let message = match &result {
                    Ok(()) => fs::read_to_string(job.stats.as_ref().unwrap())?,
                    Err(e) => format!("{e:#}"),
                };
                crate::save(log, message.as_bytes())?;
            }
            result
        })
    })?;
    if !a.sample.skip_local && !a.sample.plan {
        let mut tmp = NamedTempFile::new_in(parent(&dest)?)?;
        for (job, _) in jobs {
            std::io::copy(&mut File::open(job.output.unwrap())?, &mut tmp)?;
        }
        tmp.persist(&dest)?;
    }
    Ok(())
}

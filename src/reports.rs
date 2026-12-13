use crate::{config, save};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde_json::Value;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    path::{Path, PathBuf},
};

#[derive(Args)]
pub struct Table {
    #[arg(long, value_delimiter = ',', required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long, default_value = "fertility")]
    metric: String,
    #[arg(long, default_value_t = 4)]
    round: usize,
    #[arg(long, value_delimiter = ',')]
    aliases: Vec<String>,
    #[arg(long, value_delimiter = ',')]
    lang_order: Vec<String>,
    #[arg(long)]
    no_bold_min: bool,
    #[arg(long,default_value="right",value_parser=["left","center","right"])]
    align: String,
}
pub fn table(a: Table) -> Result<()> {
    ensure!(a.round <= 64, "excessive precision");
    let aliases = a
        .aliases
        .iter()
        .filter_map(|s| s.split_once(':'))
        .map(|(x, y)| (x.trim(), y.trim()))
        .collect::<HashMap<_, _>>();
    let mut langs = BTreeSet::new();
    let mut columns = Vec::new();
    let mut names = HashSet::new();
    for path in a.inputs {
        let p = if path.is_dir() {
            path.join("tokenizer_eval.json")
        } else {
            path
        };
        let data: Value = config(&p)?;
        for (key, results) in data.as_object().context("expected evaluation object")? {
            let name = key.replace("__", "/");
            let base = name.rsplit('/').next().unwrap();
            let base = aliases.get(base).copied().unwrap_or(base);
            let mut name = base.to_string();
            let mut i = 2;
            while !names.insert(name.clone()) {
                name = format!("{base}#{i}");
                i += 1;
            }
            langs.extend(
                results
                    .as_object()
                    .context("expected language metrics")?
                    .keys()
                    .cloned(),
            );
            columns.push((name, results.clone()));
        }
    }
    let ordered = if a.lang_order.is_empty() {
        langs.into_iter().collect()
    } else {
        a.lang_order
    };
    let align = match a.align.as_str() {
        "center" => ":---:",
        "left" => "---",
        _ => "---:",
    };
    let print = |cells: Vec<String>| println!("| {} |", cells.join(" | "));
    let mut header = vec!["lang".to_owned()];
    header.extend(columns.iter().map(|(name, _)| name.replace('|', "\\|")));
    print(header);
    let mut sep = vec!["---".into()];
    sep.extend(vec![align.into(); columns.len()]);
    print(sep);
    for lang in ordered {
        let values = columns
            .iter()
            .map(|(_, r)| r[lang.trim()][&a.metric].as_f64())
            .collect::<Vec<_>>();
        let min = values.iter().flatten().copied().reduce(f64::min);
        let mut row = vec![lang.trim().replace('|', "\\|")];
        for v in values {
            let Some(n) = v else {
                row.push("NA".into());
                continue;
            };
            let num = format!("{n:.digits$}", digits = a.round);
            row.push(if !a.no_bold_min && Some(n) == min {
                format!("**{num}**")
            } else {
                num
            });
        }
        print(row)
    }
    Ok(())
}
#[derive(Args)]
pub struct Notes {
    #[arg(long)]
    param: PathBuf,
    #[arg(long)]
    krutrim: PathBuf,
    #[arg(long, default_value = "docs/tokenizer_paper_notes.md")]
    output: PathBuf,
    #[arg(long)]
    max_pages: Option<usize>,
}
fn snippets(path: &Path, keywords: &[&str], pages: Option<usize>) -> Result<String> {
    let text = pdf_extract::extract_text_by_pages(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let mut lines = vec![];
    for line in text
        .iter()
        .take(pages.unwrap_or(usize::MAX))
        .flat_map(|s| s.lines())
    {
        let lower = line.to_lowercase();
        if keywords.iter().any(|k| lower.contains(k)) {
            let item = format!(
                "- {}",
                line.split_whitespace().collect::<Vec<_>>().join(" ")
            );
            if !lines.contains(&item) {
                lines.push(item)
            }
        }
        if lines.len() == 6 {
            break;
        }
    }
    if lines.is_empty() {
        lines.push(
            "- No matching text was extracted. Check whether the PDF contains searchable text."
                .into(),
        )
    }
    Ok(lines.join("\n"))
}
pub fn notes(a: Notes) -> Result<()> {
    let param = snippets(
        &a.param,
        &["fertility", "token", "vocab", "bharat"],
        a.max_pages,
    )?;
    let krutrim = snippets(
        &a.krutrim,
        &["token", "word", "ratio", "vocab"],
        a.max_pages,
    )?;
    let body = format!(
        "# Tokenizer Paper Notes\n\n## Param-1 (2407.12481v2)\n\n### BharatGen fertility baselines from the project\n\n- 64k vocabulary yields 1.87 tokens per word\n- 128k vocabulary yields 1.60 tokens per word\n\n### Extracted snippets\n\n{param}\n\n## KrutrimAI (2507.13390v1)\n\n### Extracted snippets\n\n{krutrim}\n"
    );
    save(&a.output, body.as_bytes())
}

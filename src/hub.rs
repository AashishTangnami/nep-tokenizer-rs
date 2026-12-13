//! Hugging Face Parquet exports, tokenizer downloads and authenticated commits.
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{
    StatusCode,
    blocking::{Client, RequestBuilder, Response},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek},
    path::Path,
    time::Duration,
};
const ROOT: &str = "https://huggingface.co";

pub struct Hub {
    origin: String,
    client: Client,
    token: Option<String>,
}
fn valid(repo: &str) -> Result<()> {
    ensure!(
        repo.split('/').count() <= 2
            && repo.split('/').all(|s| !s.is_empty()
                && s != "."
                && s != ".."
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))),
        "invalid HF ID {repo:?}"
    );
    Ok(())
}
impl Hub {
    pub fn new() -> Result<Self> {
        Ok(Self {
            origin: ROOT.into(),
            client: Client::builder()
                .user_agent("nep-tokenizer-rs/0.1")
                .connect_timeout(Duration::from_secs(30))
                .timeout(Duration::from_secs(3600))
                .build()?,
            token: std::env::var("HF_TOKEN").ok().filter(|s| !s.is_empty()),
        })
    }
    fn auth(&self, r: RequestBuilder) -> RequestBuilder {
        if let Some(t) = &self.token {
            r.bearer_auth(t)
        } else {
            r
        }
    }
    pub fn get(&self, url: &str) -> Result<Response> {
        ensure!(
            url.starts_with("https://huggingface.co/"),
            "untrusted HF download URL"
        );
        Ok(self.auth(self.client.get(url)).send()?.error_for_status()?)
    }
    pub fn parts(&self, id: &str, config: Option<&str>, split: &str) -> Result<Vec<String>> {
        valid(id)?;
        let data: Value = self
            .get(&format!("{ROOT}/api/datasets/{id}/parquet"))?
            .json()?;
        let configs = data.as_object().context("invalid parquet index")?;
        let name = if let Some(c) = config {
            c
        } else if configs.len() == 1 {
            configs.keys().next().unwrap()
        } else if configs.contains_key("default") {
            "default"
        } else if configs.contains_key("sample-10BT") {
            bail!("specify a config for {id}, for example sample-10BT")
        } else {
            bail!("specify a config for {id}")
        };
        let links: Vec<String> = serde_json::from_value(data[name][split].clone())
            .with_context(|| format!("missing Parquet export for {id}:{name}:{split}"))?;
        ensure!(!links.is_empty(), "empty HF split");
        Ok(links)
    }
    pub fn model(&self, id: &str, name: &str) -> Result<Vec<u8>> {
        valid(id)?;
        Ok(self
            .get(&format!("{ROOT}/{id}/resolve/main/{name}"))?
            .bytes()?
            .to_vec())
    }
    pub fn ensure_repo(&self, repo: &str, kind: &str) -> Result<Vec<String>> {
        valid(repo)?;
        ensure!(self.token.is_some(), "set HF_TOKEN for upload");
        let info = self
            .auth(self.client.get(format!("{ROOT}/api/{kind}s/{repo}")))
            .send()?;
        if info.status() == StatusCode::NOT_FOUND {
            let (org, name) = repo
                .split_once('/')
                .map_or((None, repo), |(org, name)| (Some(org), name));
            let mut body = json!({"type":kind,"name":name,"organization":org,"private":true});
            if kind == "space" {
                body["sdk"] = json!("static");
            }
            self.auth(self.client.post(format!("{ROOT}/api/repos/create")))
                .json(&body)
                .send()?
                .error_for_status()?;
            return Ok(vec![]);
        }
        let info: Value = info.error_for_status()?.json()?;
        Ok(info["siblings"]
            .as_array()
            .context("missing file list")?
            .iter()
            .filter_map(|s| s["rfilename"].as_str().map(String::from))
            .collect())
    }
    pub fn upload(
        &self,
        repo: &str,
        kind: &str,
        path: &Path,
        name: &str,
        message: &str,
    ) -> Result<()> {
        valid(repo)?;
        ensure!(self.token.is_some(), "set HF_TOKEN for upload");
        for part in name.split('/') {
            crate::label(part)?
        }
        let root = format!("{}/api/{kind}s/{repo}", self.origin);
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut sample = [0; 512];
        let n = file.read(&mut sample)?;
        file.rewind()?;
        let req =
            json!({"files":[{"path":name,"size":size,"sample":STANDARD.encode(&sample[..n])}]});
        let res: Value = self
            .auth(self.client.post(format!("{root}/preupload/main")))
            .json(&req)
            .send()?
            .error_for_status()?
            .json()?;
        let item = &res["files"][0];
        ensure!(item["shouldIgnore"] != true, "HF ignores {name}");
        let entry = match item["uploadMode"].as_str() {
            Some("regular") => {
                json!({"key":"file","value":{"path":name,"encoding":"base64","content":STANDARD.encode(std::fs::read(path)?)}})
            }
            Some("lfs") => {
                let mut hash = Sha256::new();
                std::io::copy(&mut file, &mut hash)?;
                let oid = format!("{:x}", hash.finalize());
                file.rewind()?;
                let prefix = if kind == "model" {
                    String::new()
                } else {
                    format!("{kind}s/")
                };
                let url = format!("{}/{prefix}{repo}.git/info/lfs/objects/batch", self.origin);
                let obj = json!({"oid":oid,"size":size});
                let payload = json!({
                    "operation":"upload", "transfers":["basic","multipart"],
                    "objects":[obj], "hash_algo":"sha256", "ref":{"name":"main"}
                });
                let res: Value = self
                    .auth(self.client.post(url))
                    .json(&payload)
                    .header("Content-Type", "application/vnd.git-lfs+json")
                    .header("Accept", "application/vnd.git-lfs+json")
                    .send()?
                    .error_for_status()?
                    .json()?;
                let out = &res["objects"][0];
                ensure!(
                    out["error"].is_null() && out["oid"] == oid,
                    "LFS negotiation failed"
                );
                let actions = &out["actions"];
                if !actions.is_null() {
                    let upload = &actions["upload"];
                    let url = upload["href"].as_str().context("missing LFS URL")?;
                    let hdr = &upload["header"];
                    if let Some(chunk) = hdr["chunk_size"].as_str() {
                        let chunk = chunk.parse::<u64>()?;
                        ensure!(chunk > 0);
                        let mut parts = vec![];
                        for i in 1..=size.div_ceil(chunk) {
                            let len = chunk.min(size - file.stream_position()?);
                            let mut buf = vec![0; usize::try_from(len)?];
                            file.read_exact(&mut buf)?;
                            let part = hdr[i.to_string()].as_str().context("missing part URL")?;
                            let r = self.client.put(part).body(buf).send()?.error_for_status()?;
                            let etag = r.headers().get("etag").context("missing ETag")?.to_str()?;
                            parts.push(json!({"partNumber":i,"etag":etag}));
                        }
                        self.client
                            .post(url)
                            .json(&json!({"oid":oid,"parts":parts}))
                            .send()?
                            .error_for_status()?;
                    } else {
                        self.client.put(url).body(file).send()?.error_for_status()?;
                    }
                    if let Some(url) = actions["verify"]["href"].as_str() {
                        ensure!(
                            url.starts_with("https://huggingface.co/"),
                            "unexpected verification host"
                        );
                        self.auth(self.client.post(url))
                            .json(&obj)
                            .send()?
                            .error_for_status()?;
                    }
                }
                json!({"key":"lfsFile","value":{"path":name,"algo":"sha256","oid":oid,"size":size}})
            }
            _ => bail!("unknown upload mode"),
        };
        let header = json!({"key":"header","value":{"summary":message,"description":""}});
        self.auth(self.client.post(format!("{root}/commit/main")))
            .header("Content-Type", "application/x-ndjson")
            .body(format!("{header}\n{entry}\n"))
            .send()?
            .error_for_status()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
    };
    #[test]
    fn local_commit_protocol() {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", server.local_addr().unwrap());
        let hub = Hub {
            origin: origin.clone(),
            token: Some("fixture".into()),
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap(),
        };
        let worker = std::thread::spawn(move || {
            let mut commits = vec![];
            for step in 0..6 {
                let (mut stream, _) = server.accept().unwrap();
                let mut input = BufReader::new(&stream);
                let mut lines = vec![];
                loop {
                    let mut line = String::new();
                    assert!(input.read_line(&mut line).unwrap() > 0);
                    if line.trim().is_empty() {
                        break;
                    }
                    lines.push(line.to_lowercase());
                }
                let size = lines
                    .iter()
                    .find_map(|l| l.strip_prefix("content-length: "))
                    .unwrap()
                    .trim()
                    .parse::<usize>()
                    .unwrap();
                let mut bytes = vec![0; size];
                input.read_exact(&mut bytes).unwrap();
                let body = String::from_utf8(bytes).unwrap();
                let auth = lines
                    .iter()
                    .any(|l| l.starts_with("authorization: bearer fixture"));
                assert_eq!(auth, step != 4);
                let response=match step{
                0|2=>{
                    assert!(lines[0].contains("/preupload/main"));
                    let mode=if step==0{"regular"}else{"lfs"};
                    json!({"files":[{"uploadMode":mode}]})
                }
                3=>{
                    assert!(lines[0].contains("/info/lfs/objects/batch"));
                    let obj=serde_json::from_str::<Value>(&body).unwrap();
                    let oid=&obj["objects"][0]["oid"];
                    assert_eq!(oid,&format!("{:x}",Sha256::digest(b"data")));
                    json!({"objects":[{"oid":oid,"actions":{"upload":{"href":format!("{origin}/signed")}}}]})
                }
                4=>{assert!(lines[0].starts_with("put /signed"));assert_eq!(body,"data");json!({})}
                _=>{
                    assert!(lines[0].contains("/commit/main"));
                    let values=body.lines().map(|l|serde_json::from_str::<Value>(l).unwrap()).collect::<Vec<_>>();
                    assert_eq!(values[0]["key"],"header");commits.push(values[1].clone());json!({})
                }
            }.to_string();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.len(),
                    response
                )
                .unwrap();
            }
            commits
        });
        let mut path = tempfile::NamedTempFile::new().unwrap();
        path.write_all(b"data").unwrap();
        for name in ["small.json", "shard.parquet"] {
            hub.upload("owner/test", "dataset", path.path(), name, "fixture")
                .unwrap();
        }
        let commits = worker.join().unwrap();
        assert_eq!(commits[0]["key"], "file");
        assert_eq!(commits[0]["value"]["content"], "ZGF0YQ==");
        assert_eq!(commits[1]["key"], "lfsFile");
        assert_eq!(commits[1]["value"]["size"], 4);
    }
}

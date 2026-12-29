//! Download pinned model files and explicit OLMicro intermediate revisions (ADR 009)
//! without replacing an existing installation.
use agora_server::{
    core::server::descriptor::{format_hex_digest, parse_hex_digest},
    models::{
        checkpoint,
        olmicro::{
            Olmicro,
            arguments::{REVISION, files, pinned_digest, verify},
        },
        pipeline::{Pipeline, PipelineSpec},
        spec::{Digest, Split},
    },
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
    pin::Pin,
    task::{Context as TaskContext, Poll},
    time::{Duration, Instant},
};
use tempfile::NamedTempFile;
use tokio::{
    io::{AsyncReadExt, AsyncWrite, AsyncWriteExt},
    process::Command,
    time::timeout,
};
use url::Url;

const REPO_ID: &str = "allenai/olmicro-275m-base";
const HF_RESOLVE_ORIGIN: &str = "https://huggingface.co/allenai/olmicro-275m-base/resolve";
const ABI_ASSETS: [&str; 3] = ["config.json", "tokenizer.json", "tokenizer_config.json"];
const WEIGHTS_FILENAME: &str = "model.safetensors";
const MAX_REVISION_BYTES: usize = 128;
const MAX_HTTP_HEADERS_BYTES: usize = 64 * 1024;
const MAX_JSON_ASSET_BYTES: u64 = 16 * 1024 * 1024;
/// Covers 8-byte prefix + 16 MiB safetensors header cap + 4 * 275,493,760 F32 weights.
const MAX_WEIGHTS_BYTES: u64 = 1_120_000_000;
const MAX_MANIFEST_BYTES: usize = 4 * 1024;
const RESOURCE_DEADLINE: Duration = Duration::from_secs(610);
const MAX_TRANSIENT_RETRIES: usize = 2;

/// Downloads and verifies the default compiled-in pinned OLMicro base checkpoint (`REVISION`).
///
/// Preserves zero-network cache hits, exact `verified=` stdout lines, and `SHA256SUMS` authority.
pub(super) async fn model(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    for name in files() {
        let mut cmd = Command::new("curl");
        cmd.args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "10",
            "--max-time",
            "300",
            "--retry",
            "2",
            "--retry-max-time",
            "600",
        ])
        .arg(format!("{HF_RESOLVE_ORIGIN}/{REVISION}/{name}"));
        fetch_one(dir, name, cmd, RESOURCE_DEADLINE)
            .await
            .with_context(|| format!("fetching {name}"))?;
        println!("verified={}", dir.join(name).display());
    }
    Ok(())
}

/// Downloads, resolves, verifies, and atomically publishes an explicit OLMicro intermediate
/// revision under `dir/checkpoints/<commit>.safetensors` with provenance manifest
/// `dir/checkpoints/<commit>.<sha256(requested_revision)>.json` (ADR 009).
pub(super) async fn intermediate(
    dir: &Path,
    requested_revision: &str,
    weights_pin: Option<Digest>,
) -> Result<()> {
    let pipeline = Olmicro.pipeline(&Split::default())?;
    let abi_pins = AbiPins {
        config: pinned_digest("config.json")?,
        tokenizer: pinned_digest("tokenizer.json")?,
        tokenizer_config: pinned_digest("tokenizer_config.json")?,
    };
    let compiled_base = Some((REVISION, pinned_digest(WEIGHTS_FILENAME)?));
    let out = intermediate_with(
        dir,
        HF_RESOLVE_ORIGIN,
        &pipeline,
        abi_pins,
        compiled_base,
        verify,
        requested_revision,
        weights_pin,
        FetchLimits::DEFAULT,
        RESOURCE_DEADLINE,
        #[cfg(test)]
        false,
        #[cfg(test)]
        &TestHooks::default(),
    )
    .await?;
    println!("weights={}", out.weights_path.display());
    println!("manifest={}", out.manifest_path.display());
    println!("resolved_commit={}", out.resolved.commit);
    println!(
        "weights_sha256={}",
        format_hex_digest(&out.resolved.weights_sha256)
    );
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Revision {
    Branch(String),
    Commit(String),
}

impl Revision {
    fn parse(raw: &str) -> Result<Self> {
        ensure!(
            !raw.is_empty() && raw.len() <= MAX_REVISION_BYTES,
            "revision must be 1..={MAX_REVISION_BYTES} ASCII bytes"
        );
        ensure!(raw.is_ascii(), "revision must contain only ASCII bytes");
        ensure!(raw != "HEAD", "revision must not be HEAD");
        ensure!(!raw.contains(".."), "revision must not contain '..'");
        ensure!(!raw.ends_with('.'), "revision must not end with '.'");
        ensure!(
            !raw.ends_with(".lock"),
            "revision must not end with '.lock'"
        );
        let bytes = raw.as_bytes();
        ensure!(
            bytes[0].is_ascii_alphanumeric(),
            "revision must start with an ASCII letter or digit"
        );
        ensure!(
            bytes
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
            "revision contains disallowed character (expected [A-Za-z0-9][A-Za-z0-9._-]*)"
        );
        // Reserve all-hex strings strictly for full 40-digit lowercase Git commit SHAs.
        if bytes.iter().all(|b| b.is_ascii_hexdigit()) {
            let commit = parse_commit_sha(raw)?;
            return Ok(Self::Commit(commit));
        }
        Ok(Self::Branch(raw.to_string()))
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Branch(s) | Self::Commit(s) => s.as_str(),
        }
    }
}

fn parse_commit_sha(raw: &str) -> Result<String> {
    ensure!(
        raw.len() == 40 && raw.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "commit SHA must be exactly 40 lowercase hex digits"
    );
    Ok(raw.to_string())
}

fn parse_linked_etag(raw: &str) -> Result<Digest> {
    ensure!(
        !raw.starts_with("W/") && !raw.starts_with("w/"),
        "weak X-Linked-Etag is not a valid SHA-256 pin"
    );
    let inner = if raw.starts_with('"') || raw.ends_with('"') {
        ensure!(
            raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"'),
            "malformed quoted X-Linked-Etag"
        );
        &raw[1..raw.len() - 1]
    } else {
        raw
    };
    ensure!(
        inner.len() == 64 && inner.bytes().all(|b| b.is_ascii_hexdigit()),
        "X-Linked-Etag must be a 64-hex SHA-256 digest"
    );
    let normalized = inner.to_ascii_lowercase();
    parse_hex_digest(&normalized)
}

fn build_asset_url(origin: &str, rev: &str, filename: &str) -> Result<Url> {
    let mut url = Url::parse(origin).with_context(|| format!("invalid fetch origin {origin}"))?;
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("fetch origin cannot be a base URL"))?;
        segs.pop_if_empty();
        segs.push(rev);
        segs.push(filename);
    }
    Ok(url)
}

#[derive(Clone, Copy, Debug)]
struct AbiPins {
    config: Digest,
    tokenizer: Digest,
    tokenizer_config: Digest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Resolved {
    commit: String,
    weights_sha256: Digest,
}

#[derive(Clone, Debug)]
struct IntermediateResult {
    weights_path: PathBuf,
    manifest_path: PathBuf,
    resolved: Resolved,
}

/// Canonical provenance manifest sidecar published atomically after assets and weights (ADR 009).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointManifestV1 {
    version: u8,
    repo: String,
    requested_revision: String,
    resolved_commit: String,
    weights_sha256: String,
    config_sha256: String,
    tokenizer_sha256: String,
    tokenizer_config_sha256: String,
}

impl CheckpointManifestV1 {
    fn build(requested_revision: &str, resolved: &Resolved, abi: AbiPins) -> Self {
        Self {
            version: 1,
            repo: REPO_ID.to_string(),
            requested_revision: requested_revision.to_string(),
            resolved_commit: resolved.commit.clone(),
            weights_sha256: format_hex_digest(&resolved.weights_sha256),
            config_sha256: format_hex_digest(&abi.config),
            tokenizer_sha256: format_hex_digest(&abi.tokenizer),
            tokenizer_config_sha256: format_hex_digest(&abi.tokenizer_config),
        }
    }
}

#[derive(Debug)]
struct HttpBlock {
    status: u16,
    location: Option<String>,
    repo_commit: Option<String>,
    linked_etag: Option<Digest>,
}

fn trim_http_ows(s: &str) -> &str {
    s.trim_matches(|c| c == ' ' || c == '\t')
}

/// Strictly parses HTTP response header blocks dumped by `curl`, skipping 1xx interim blocks
/// and rejecting malformed, folded, duplicate-in-block, or invalid identity headers.
fn parse_http_blocks(raw: &[u8]) -> Result<Vec<HttpBlock>> {
    ensure!(
        raw.len() <= MAX_HTTP_HEADERS_BYTES,
        "HTTP response headers exceeded {MAX_HTTP_HEADERS_BYTES} bytes"
    );
    let text = std::str::from_utf8(raw).context("HTTP response headers are not valid UTF-8")?;
    let mut blocks = Vec::new();
    let mut current: Option<HttpBlock> = None;

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if let Some(blk) = current.take()
                && !(100..200).contains(&blk.status)
            {
                blocks.push(blk);
            }
            continue;
        }
        if current.is_none() {
            let mut parts = line.splitn(3, ' ');
            let proto = parts.next().unwrap_or("");
            let code_str = parts.next().unwrap_or("");
            ensure!(
                proto.starts_with("HTTP/"),
                "malformed HTTP status line in response headers"
            );
            let status: u16 = code_str
                .parse()
                .context("malformed HTTP status code in response headers")?;
            ensure!(
                (100..=599).contains(&status),
                "out-of-range HTTP status code {status}"
            );
            current = Some(HttpBlock {
                status,
                location: None,
                repo_commit: None,
                linked_etag: None,
            });
            continue;
        }

        // Reject obsolete folded headers (`obs-fold`) starting with SP or HTAB.
        ensure!(
            !line.starts_with(' ') && !line.starts_with('\t'),
            "folded HTTP header line is not permitted"
        );
        let (name, value_raw) = line
            .split_once(':')
            .context("malformed HTTP header line missing ':'")?;
        ensure!(
            !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_graphic() && b != b':' && b != b' '),
            "invalid HTTP header name"
        );
        let value = trim_http_ows(value_raw);
        let blk = current.as_mut().unwrap();
        if blk.status < 200 {
            continue;
        }
        if name.eq_ignore_ascii_case("x-repo-commit") {
            ensure!(
                blk.repo_commit.is_none(),
                "duplicate X-Repo-Commit header in response block"
            );
            blk.repo_commit = Some(parse_commit_sha(value)?);
        } else if name.eq_ignore_ascii_case("x-linked-etag") {
            ensure!(
                blk.linked_etag.is_none(),
                "duplicate X-Linked-Etag header in response block"
            );
            blk.linked_etag = Some(parse_linked_etag(value)?);
        } else if name.eq_ignore_ascii_case("location") {
            ensure!(
                blk.location.is_none(),
                "duplicate Location header in response block"
            );
            ensure!(!value.is_empty(), "empty Location header");
            blk.location = Some(value.to_string());
        }
    }

    if let Some(blk) = current.take()
        && !(100..200).contains(&blk.status)
    {
        blocks.push(blk);
    }
    ensure!(!blocks.is_empty(), "no HTTP response block received");
    Ok(blocks)
}

#[derive(Clone, Copy, Debug)]
struct FetchLimits {
    json_bytes: u64,
    weights_bytes: u64,
}

impl FetchLimits {
    const DEFAULT: Self = Self {
        json_bytes: MAX_JSON_ASSET_BYTES,
        weights_bytes: MAX_WEIGHTS_BYTES,
    };
}

fn build_curl_args(
    is_head: bool,
    header_dump: Option<&Path>,
    url: &Url,
    #[cfg(test)] allow_http_loopback: bool,
) -> Vec<String> {
    #[cfg(test)]
    let proto = if allow_http_loopback {
        "=http"
    } else {
        "=https"
    };
    #[cfg(not(test))]
    let proto = "=https";

    let mut args = vec![
        "--disable".to_string(),
        "--globoff".to_string(),
        "--fail".to_string(),
        "--silent".to_string(),
        "--show-error".to_string(),
        "--proto".to_string(),
        proto.to_string(),
        "--proto-redir".to_string(),
        proto.to_string(),
        "--suppress-connect-headers".to_string(),
        "--connect-timeout".to_string(),
        "10".to_string(),
        "--max-time".to_string(),
        "300".to_string(),
    ];
    #[cfg(test)]
    if allow_http_loopback {
        args.push("--noproxy".to_string());
        args.push("*".to_string());
    }
    if is_head {
        args.push("--head".to_string());
    } else {
        args.push("--location".to_string());
        args.push("--max-redirs".to_string());
        args.push("5".to_string());
        if let Some(hdr_path) = header_dump {
            args.push("--dump-header".to_string());
            args.push(hdr_path.to_string_lossy().into_owned());
        }
    }
    args.push("--".to_string());
    args.push(url.as_str().to_string());
    args
}

enum HttpOpError {
    Transient(anyhow::Error),
    Fatal(anyhow::Error),
}

fn is_transient_http_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
}

fn is_transient_curl_exit(code: Option<i32>) -> bool {
    // Allowlist transient transport/network curl exit codes only:
    // 6=DNS, 7=connect, 18=partial file, 28=timeout, 35=TLS handshake,
    // 52=empty reply, 55=send error, 56=recv error, 92=HTTP/2 stream error.
    matches!(code, Some(6 | 7 | 18 | 28 | 35 | 52 | 55 | 56 | 92))
}

fn check_identity_headers(
    blocks: &[HttpBlock],
    expected_commit: Option<&str>,
    expected_linked_etag: Option<Digest>,
) -> Result<()> {
    let mut seen_commit: Option<&str> = None;
    let mut seen_etag: Option<Digest> = None;
    for blk in blocks {
        if let Some(c) = blk.repo_commit.as_deref() {
            if let Some(exp) = expected_commit
                && c != exp
            {
                bail!("GET response reported X-Repo-Commit {c} != expected commit {exp}");
            }
            if let Some(prev) = seen_commit
                && prev != c
            {
                bail!("conflicting X-Repo-Commit across redirect blocks");
            }
            seen_commit = Some(c);
        }
        if let Some(etag) = blk.linked_etag {
            if let Some(exp) = expected_linked_etag
                && etag != exp
            {
                bail!(
                    "GET response reported X-Linked-Etag {} != expected {}",
                    format_hex_digest(&etag),
                    format_hex_digest(&exp)
                );
            }
            if let Some(prev) = seen_etag
                && prev != etag
            {
                bail!("conflicting X-Linked-Etag across redirect blocks");
            }
            seen_etag = Some(etag);
        }
    }
    Ok(())
}

fn classify_failed_curl(
    op: &str,
    status: std::process::ExitStatus,
    hdr_bytes: &[u8],
    expected_commit: Option<&str>,
    expected_linked_etag: Option<Digest>,
) -> HttpOpError {
    let parsed_status = if hdr_bytes.is_empty() {
        None
    } else {
        match parse_http_blocks(hdr_bytes) {
            Ok(blocks) => {
                // Never retry a response whose headers already contradict expected identity.
                if let Err(id_err) =
                    check_identity_headers(&blocks, expected_commit, expected_linked_etag)
                {
                    return HttpOpError::Fatal(
                        id_err.context(format!("{op} failed with {status}")),
                    );
                }
                blocks.last().map(|b| b.status)
            }
            Err(parse_err) => {
                return HttpOpError::Fatal(
                    parse_err.context(format!("{op} failed with {status} and malformed headers")),
                );
            }
        }
    };
    if status.code() == Some(47) {
        return HttpOpError::Fatal(anyhow::anyhow!("{op} exceeded redirect limit ({status})"));
    }
    // Only curl exit 22 (--fail HTTP error) delegates retryability to HTTP status allowlist;
    // all other exits must be in the explicit transient transport exit-code allowlist (P2.1).
    let retryable = if status.code() == Some(22) {
        parsed_status.is_some_and(is_transient_http_status)
    } else {
        is_transient_curl_exit(status.code())
    };
    let err = match parsed_status {
        Some(code) => anyhow::anyhow!("{op} failed with HTTP {code} ({status})"),
        None => anyhow::anyhow!("{op} failed with {status}"),
    };
    if retryable {
        HttpOpError::Transient(err)
    } else {
        HttpOpError::Fatal(err)
    }
}

/// Wraps a local `tokio::fs::File` so `tokio::io::copy` failures caused by local filesystem
/// writes are distinguished from `curl` stdout read errors and classified as non-retryable.
struct TrackedFileWriter {
    inner: tokio::fs::File,
    local_write_failed: bool,
}

impl AsyncWrite for TrackedFileWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        match Pin::new(&mut self.inner).poll_write(cx, buf) {
            Poll::Ready(Err(e)) => {
                self.local_write_failed = true;
                Poll::Ready(Err(e))
            }
            other => other,
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
        match Pin::new(&mut self.inner).poll_flush(cx) {
            Poll::Ready(Err(e)) => {
                self.local_write_failed = true;
                Poll::Ready(Err(e))
            }
            other => other,
        }
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<std::io::Result<()>> {
        match Pin::new(&mut self.inner).poll_shutdown(cx) {
            Poll::Ready(Err(e)) => {
                self.local_write_failed = true;
                Poll::Ready(Err(e))
            }
            other => other,
        }
    }
}

async fn run_head_once(
    url: &Url,
    deadline: Instant,
    #[cfg(test)] allow_http_loopback: bool,
) -> std::result::Result<HttpBlock, HttpOpError> {
    let rem = deadline
        .checked_duration_since(Instant::now())
        .ok_or_else(|| HttpOpError::Fatal(anyhow::anyhow!("HEAD resolution timed out")))?;
    let args = build_curl_args(
        true,
        None,
        url,
        #[cfg(test)]
        allow_http_loopback,
    );
    let mut cmd = Command::new("curl");
    cmd.args(&args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e).context("spawning curl")))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| HttpOpError::Fatal(anyhow::anyhow!("missing curl stdout")))?;

    let read_and_wait = async {
        let mut buf = Vec::new();
        let mut limited = (&mut stdout).take((MAX_HTTP_HEADERS_BYTES + 1) as u64);
        limited
            .read_to_end(&mut buf)
            .await
            .map_err(|e| HttpOpError::Transient(anyhow::Error::from(e)))?;
        if buf.len() > MAX_HTTP_HEADERS_BYTES {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(HttpOpError::Fatal(anyhow::anyhow!(
                "HEAD response headers exceeded {MAX_HTTP_HEADERS_BYTES} bytes"
            )));
        }
        let status = child
            .wait()
            .await
            .map_err(|e| HttpOpError::Transient(anyhow::Error::from(e)))?;
        Ok((buf, status))
    };

    let (buf, status) = match timeout(rem, read_and_wait).await {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => return Err(e),
        Err(_) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(HttpOpError::Fatal(anyhow::anyhow!(
                "HEAD resolution timed out"
            )));
        }
    };

    if !status.success() {
        return Err(classify_failed_curl(
            "HEAD request",
            status,
            &buf,
            None,
            None,
        ));
    }

    let blocks = parse_http_blocks(&buf).map_err(HttpOpError::Fatal)?;
    if blocks.len() != 1 {
        return Err(HttpOpError::Fatal(anyhow::anyhow!(
            "HEAD without redirects returned {} response blocks",
            blocks.len()
        )));
    }
    let block = blocks.into_iter().next().unwrap();
    let ok_status = matches!(block.status, 200 | 301 | 302 | 303 | 307 | 308);
    if !ok_status {
        return Err(HttpOpError::Fatal(anyhow::anyhow!(
            "unexpected HEAD HTTP status {}",
            block.status
        )));
    }
    if block.status != 200 && block.location.is_none() {
        return Err(HttpOpError::Fatal(anyhow::anyhow!(
            "HEAD redirect HTTP {} missing Location header",
            block.status
        )));
    }
    Ok(block)
}

async fn resolve_revision(
    origin: &str,
    rev: &Revision,
    weights_pin: Option<Digest>,
    compiled_base: Option<(&str, Digest)>,
    deadline: Instant,
    #[cfg(test)] allow_http_loopback: bool,
) -> Result<Resolved> {
    let url = build_asset_url(origin, rev.as_str(), WEIGHTS_FILENAME)?;
    let mut last_err = None;
    let mut head_opt = None;
    for attempt in 0..=MAX_TRANSIENT_RETRIES {
        if attempt > 0 {
            let backoff = Duration::from_millis(150 * (1u64 << (attempt - 1)));
            if Instant::now() + backoff >= deadline {
                break;
            }
            tokio::time::sleep(backoff).await;
        }
        match run_head_once(
            &url,
            deadline,
            #[cfg(test)]
            allow_http_loopback,
        )
        .await
        {
            Ok(blk) => {
                head_opt = Some(blk);
                break;
            }
            Err(HttpOpError::Fatal(e)) => return Err(e),
            Err(HttpOpError::Transient(e)) => last_err = Some(e),
        }
    }
    let head = match head_opt {
        Some(h) => h,
        None => {
            return Err(last_err.unwrap_or_else(|| anyhow::anyhow!("HEAD resolution failed")));
        }
    };

    let commit = match rev {
        Revision::Branch(branch) => head.repo_commit.with_context(|| {
            format!(
                "Hub HEAD response for branch '{branch}' omitted X-Repo-Commit; pass a full 40-digit lowercase commit SHA instead"
            )
        })?,
        Revision::Commit(expected) => {
            if let Some(reported) = head.repo_commit.as_deref() {
                ensure!(
                    reported == expected,
                    "Hub reported X-Repo-Commit {reported} != requested commit {expected}"
                );
            }
            expected.clone()
        }
    };

    // Establish expected SHA-256 BEFORE any weights GET (ADR 009 §Resolve step 3).
    let mut sources: Vec<(&'static str, Digest)> = Vec::new();
    if let Some(pin) = weights_pin {
        sources.push(("--weights-sha256", pin));
    }
    if let Some(linked) = head.linked_etag {
        sources.push(("HEAD X-Linked-Etag", linked));
    }
    if let Some((base_rev, base_sha)) = compiled_base
        && commit == base_rev
    {
        sources.push(("compiled base SHA256SUMS", base_sha));
    }
    let Some((_, expected_sha)) = sources.first().copied() else {
        bail!(
            "cannot establish expected SHA-256 for commit {commit} (Hub omitted X-Linked-Etag); pass --weights-sha256 <64-hex>"
        );
    };
    for &(label, digest) in &sources[1..] {
        ensure!(
            digest == expected_sha,
            "SHA-256 pin disagreement for commit {commit}: {} ({}) != {label} ({})",
            sources[0].0,
            format_hex_digest(&expected_sha),
            format_hex_digest(&digest)
        );
    }

    Ok(Resolved {
        commit,
        weights_sha256: expected_sha,
    })
}

#[allow(clippy::too_many_arguments)]
async fn fetch_get_once(
    staging_dir: &Path,
    url: &Url,
    expected_commit: &str,
    expected_linked_etag: Option<Digest>,
    max_bytes: u64,
    deadline: Instant,
    #[cfg(test)] allow_http_loopback: bool,
) -> std::result::Result<NamedTempFile, HttpOpError> {
    let rem = deadline
        .checked_duration_since(Instant::now())
        .ok_or_else(|| HttpOpError::Fatal(anyhow::anyhow!("GET download timed out")))?;
    let header_temp = NamedTempFile::new_in(staging_dir)
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e).context("creating header temp")))?;
    let body_temp = NamedTempFile::new_in(staging_dir)
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e).context("creating body temp")))?;
    let body_std = body_temp
        .reopen()
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e).context("reopening body temp")))?;
    let mut body_async = TrackedFileWriter {
        inner: tokio::fs::File::from_std(body_std),
        local_write_failed: false,
    };

    let args = build_curl_args(
        false,
        Some(header_temp.path()),
        url,
        #[cfg(test)]
        allow_http_loopback,
    );
    let mut cmd = Command::new("curl");
    cmd.args(&args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e).context("spawning curl")))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| HttpOpError::Fatal(anyhow::anyhow!("missing curl stdout")))?;

    let stream_and_wait = async {
        let mut limited = (&mut stdout).take(max_bytes.saturating_add(1));
        let written = match tokio::io::copy(&mut limited, &mut body_async).await {
            Ok(n) => n,
            Err(e) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                let err = anyhow::Error::from(e).context("streaming download body");
                return if body_async.local_write_failed {
                    Err(HttpOpError::Fatal(err))
                } else {
                    Err(HttpOpError::Transient(err))
                };
            }
        };
        if written > max_bytes {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(HttpOpError::Fatal(anyhow::anyhow!(
                "download body exceeded limit of {max_bytes} bytes"
            )));
        }
        if let Err(e) = body_async.flush().await {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(HttpOpError::Fatal(
                anyhow::Error::from(e).context("flushing body temp"),
            ));
        }
        let status = child
            .wait()
            .await
            .map_err(|e| HttpOpError::Transient(anyhow::Error::from(e)))?;
        Ok(status)
    };

    let status = match timeout(rem, stream_and_wait).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return Err(e),
        Err(_) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(HttpOpError::Fatal(anyhow::anyhow!("download timed out")));
        }
    };

    // Read dumped headers bounded to MAX_HTTP_HEADERS_BYTES + 1.
    let mut hdr_bytes = Vec::new();
    let mut hdr_file = header_temp
        .reopen()
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e)))?;
    std::io::Read::by_ref(&mut hdr_file)
        .take((MAX_HTTP_HEADERS_BYTES + 1) as u64)
        .read_to_end(&mut hdr_bytes)
        .map_err(|e| HttpOpError::Fatal(anyhow::Error::from(e)))?;
    if hdr_bytes.len() > MAX_HTTP_HEADERS_BYTES {
        return Err(HttpOpError::Fatal(anyhow::anyhow!(
            "GET response headers exceeded {MAX_HTTP_HEADERS_BYTES} bytes"
        )));
    }

    if !status.success() {
        return Err(classify_failed_curl(
            "download",
            status,
            &hdr_bytes,
            Some(expected_commit),
            expected_linked_etag,
        ));
    }

    let blocks = parse_http_blocks(&hdr_bytes).map_err(HttpOpError::Fatal)?;
    let final_status = blocks.last().map(|b| b.status).unwrap_or(0);
    if final_status != 200 {
        return Err(HttpOpError::Fatal(anyhow::anyhow!(
            "expected final HTTP 200, got HTTP {final_status}"
        )));
    }
    // Check identity headers across ALL blocks (origin and any redirect hops).
    check_identity_headers(&blocks, Some(expected_commit), expected_linked_etag)
        .map_err(HttpOpError::Fatal)?;

    Ok(body_temp)
}

#[allow(clippy::too_many_arguments)]
async fn fetch_get_with_retries(
    staging_dir: &Path,
    url: &Url,
    expected_commit: &str,
    expected_linked_etag: Option<Digest>,
    max_bytes: u64,
    deadline: Instant,
    #[cfg(test)] allow_http_loopback: bool,
) -> Result<NamedTempFile> {
    let mut last_err = None;
    for attempt in 0..=MAX_TRANSIENT_RETRIES {
        if attempt > 0 {
            let backoff = Duration::from_millis(150 * (1u64 << (attempt - 1)));
            if Instant::now() + backoff >= deadline {
                break;
            }
            tokio::time::sleep(backoff).await;
        }
        match fetch_get_once(
            staging_dir,
            url,
            expected_commit,
            expected_linked_etag,
            max_bytes,
            deadline,
            #[cfg(test)]
            allow_http_loopback,
        )
        .await
        {
            Ok(temp) => return Ok(temp),
            Err(HttpOpError::Fatal(e)) => return Err(e),
            Err(HttpOpError::Transient(e)) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("download failed after retries")))
}

/// Rejects symlinks (including dangling links) and non-regular files; returns `Ok(true)` if
/// a regular file exists, `Ok(false)` ONLY on `ErrorKind::NotFound`.
fn ensure_regular_or_absent(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(
                !meta.file_type().is_symlink() && meta.file_type().is_file(),
                "refusing non-regular or symlinked file target {}",
                path.display()
            );
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => {
            Err(anyhow::Error::from(e)
                .context(format!("inspecting target path {}", path.display())))
        }
    }
}

#[cfg(test)]
type PublishHookFn = dyn Fn(&str, &Path) -> Result<()> + Sync;
#[cfg(test)]
type SyncHookFn = dyn Fn(&Path, &Path) -> Result<()> + Sync;

#[cfg(test)]
#[derive(Default)]
struct TestHooks<'a> {
    before_publish: Option<&'a PublishHookFn>,
    on_sync_dir: Option<&'a SyncHookFn>,
}

fn parent_dir_for_sync(path: &Path) -> Option<&Path> {
    path.file_name()?;
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => Some(p),
        _ => Some(Path::new(".")),
    }
}

/// Ensures `dir` exists as a real (non-symlink) directory, creating missing ancestors top-down
/// and syncing parent directories on Unix (including re-syncing existing entries left behind by
/// an interrupted prior creation so a persistent parent sync error can never be bypassed on retry).
fn ensure_real_dir(
    dir: &Path,
    sync_existing_ancestors: bool,
    #[cfg(test)] hooks: &TestHooks<'_>,
) -> Result<()> {
    let mut to_create: Vec<PathBuf> = Vec::new();
    let mut existing_prefix: Option<PathBuf> = None;
    let mut cur = dir;
    loop {
        match fs::symlink_metadata(cur) {
            Ok(meta) => {
                ensure!(
                    !meta.file_type().is_symlink() && meta.file_type().is_dir(),
                    "refusing symlinked or non-directory path {}",
                    cur.display()
                );
                existing_prefix = Some(cur.to_path_buf());
                break;
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                to_create.push(cur.to_path_buf());
                match cur.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => {
                        cur = parent;
                    }
                    _ => {
                        let dot_meta = fs::symlink_metadata(Path::new("."))
                            .context("inspecting current directory '.'")?;
                        ensure!(
                            !dot_meta.file_type().is_symlink() && dot_meta.file_type().is_dir(),
                            "refusing symlinked or non-directory current path '.'"
                        );
                        break;
                    }
                }
            }
            Err(e) => {
                return Err(anyhow::Error::from(e)
                    .context(format!("inspecting directory {}", cur.display())));
            }
        }
    }

    // Re-establish durability of existing ancestor entries (P1.1) before creating deeper
    // directories or publishing files, so an interrupted creation whose parent sync failed
    // cannot silently succeed on retry while the fault persists.
    if let Some(existing) = existing_prefix {
        if sync_existing_ancestors {
            let mut chain: Vec<PathBuf> = Vec::new();
            let mut anc = existing.as_path();
            loop {
                if parent_dir_for_sync(anc).is_some() {
                    chain.push(anc.to_path_buf());
                }
                match anc.parent() {
                    Some(p) if !p.as_os_str().is_empty() => anc = p,
                    _ => break,
                }
            }
            for entry in chain.into_iter().rev() {
                if let Some(parent) = parent_dir_for_sync(&entry) {
                    sync_dir(
                        parent,
                        &entry,
                        #[cfg(test)]
                        hooks,
                    )?;
                }
            }
        } else if let Some(parent) = parent_dir_for_sync(&existing) {
            sync_dir(
                parent,
                &existing,
                #[cfg(test)]
                hooks,
            )?;
        }
    }

    for ancestor in to_create.into_iter().rev() {
        match fs::create_dir(&ancestor) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => {
                return Err(anyhow::Error::from(e)
                    .context(format!("creating directory {}", ancestor.display())));
            }
        }
        let meta = fs::symlink_metadata(&ancestor)?;
        ensure!(
            !meta.file_type().is_symlink() && meta.file_type().is_dir(),
            "refusing symlinked or non-directory path {}",
            ancestor.display()
        );
        if let Some(parent) = parent_dir_for_sync(&ancestor) {
            sync_dir(
                parent,
                &ancestor,
                #[cfg(test)]
                hooks,
            )?;
        }
    }
    Ok(())
}

fn sync_dir(dir: &Path, published: &Path, #[cfg(test)] hooks: &TestHooks<'_>) -> Result<()> {
    #[cfg(test)]
    if let Some(hook) = hooks.on_sync_dir {
        hook(dir, published).with_context(|| {
            format!(
                "published {}, directory sync failed (durability uncertain)",
                published.display()
            )
        })?;
    }
    #[cfg(unix)]
    {
        File::open(dir)
            .and_then(|d| d.sync_all())
            .with_context(|| {
                format!(
                    "published {}, directory sync failed (durability uncertain)",
                    published.display()
                )
            })?;
    }
    #[cfg(not(unix))]
    {
        let _ = (dir, published);
    }
    Ok(())
}

fn parse_manifest_object(raw: &[u8], label: &str) -> Result<CheckpointManifestV1> {
    ensure!(
        raw.len() <= MAX_MANIFEST_BYTES,
        "{label} exceeds {MAX_MANIFEST_BYTES} bytes"
    );
    // Reject positional JSON arrays before typed deserialization while preserving
    // serde_json's duplicate-key and deny_unknown_fields checks on the original bytes.
    ensure!(
        raw.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'{'),
        "{label} must be a JSON object"
    );
    serde_json::from_slice(raw).with_context(|| format!("parsing {label}"))
}

fn read_and_verify_manifest(path: &Path, expected: &CheckpointManifestV1) -> Result<()> {
    let exists = ensure_regular_or_absent(path)?;
    ensure!(exists, "manifest {} is missing", path.display());
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut raw = Vec::new();
    std::io::Read::by_ref(&mut file)
        .take((MAX_MANIFEST_BYTES + 1) as u64)
        .read_to_end(&mut raw)?;
    let parsed = parse_manifest_object(&raw, &format!("manifest {}", path.display()))?;
    ensure!(
        &parsed == expected,
        "manifest {} disagrees with verified revision metadata",
        path.display()
    );
    Ok(())
}

async fn verify_weights_file_blocking(
    path: PathBuf,
    pipeline: Pipeline,
    expected_sha: Digest,
) -> Result<()> {
    tokio::task::spawn_blocking(move || {
        let exists = ensure_regular_or_absent(&path)?;
        ensure!(exists, "weights file {} is missing", path.display());
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let actual = checkpoint::verify_full(file, &pipeline)?;
        ensure!(
            actual == expected_sha,
            "weights {} SHA-256 {} != expected {}",
            path.display(),
            format_hex_digest(&actual),
            format_hex_digest(&expected_sha)
        );
        Ok(())
    })
    .await
    .context("weights verification task panicked")?
}

async fn verify_weights_temp_blocking(
    file: File,
    pipeline: Pipeline,
    expected_sha: Digest,
) -> Result<()> {
    tokio::task::spawn_blocking(move || {
        let actual = checkpoint::verify_full(file, &pipeline)?;
        ensure!(
            actual == expected_sha,
            "downloaded weights SHA-256 {} != expected {}",
            format_hex_digest(&actual),
            format_hex_digest(&expected_sha)
        );
        Ok(())
    })
    .await
    .context("weights verification task panicked")?
}

#[allow(clippy::too_many_arguments)]
async fn intermediate_with<V>(
    dir: &Path,
    origin: &str,
    pipeline: &Pipeline,
    abi_pins: AbiPins,
    compiled_base: Option<(&str, Digest)>,
    abi_verify: V,
    requested_revision: &str,
    weights_pin: Option<Digest>,
    limits: FetchLimits,
    per_resource_deadline: Duration,
    #[cfg(test)] allow_http_loopback: bool,
    #[cfg(test)] hooks: &TestHooks<'_>,
) -> Result<IntermediateResult>
where
    V: Fn(&str, File) -> Result<()> + Sync,
{
    // 1. Parse requested revision BEFORE any I/O.
    let rev = Revision::parse(requested_revision)?;

    // 2. Resolve branch/commit and establish expected weights SHA-256 via HEAD BEFORE any GET.
    let head_deadline = Instant::now() + per_resource_deadline;
    let resolved = resolve_revision(
        origin,
        &rev,
        weights_pin,
        compiled_base,
        head_deadline,
        #[cfg(test)]
        allow_http_loopback,
    )
    .await?;

    // Validate/create real directories (`dir` and `dir/checkpoints`).
    ensure_real_dir(
        dir,
        true,
        #[cfg(test)]
        hooks,
    )?;
    let checkpoints_dir = dir.join("checkpoints");
    ensure_real_dir(
        &checkpoints_dir,
        false,
        #[cfg(test)]
        hooks,
    )?;

    // 3. Prove ABI compatibility at resolved commit C BEFORE any weights GET (even when local
    //    copies exist!). Check both remote downloads AND any existing local files.
    let mut staged_assets: Vec<(&'static str, NamedTempFile, bool)> = Vec::with_capacity(3);
    for name in ABI_ASSETS {
        let local_path = dir.join(name);
        let local_exists = ensure_regular_or_absent(&local_path)?;
        if local_exists {
            abi_verify(name, File::open(&local_path)?).with_context(|| {
                format!(
                    "local {name} failed ABI verification for commit {}",
                    resolved.commit
                )
            })?;
        }
        let url = build_asset_url(origin, &resolved.commit, name)?;
        let dl_deadline = Instant::now() + per_resource_deadline;
        let temp = fetch_get_with_retries(
            dir,
            &url,
            &resolved.commit,
            None,
            limits.json_bytes,
            dl_deadline,
            #[cfg(test)]
            allow_http_loopback,
        )
        .await
        .with_context(|| format!("fetching {name} at commit {}", resolved.commit))?;
        abi_verify(name, temp.reopen()?).with_context(|| {
            format!(
                "ABI mismatch at commit {} for {name} (incompatible model configuration or tokenizer)",
                resolved.commit
            )
        })?;
        staged_assets.push((name, temp, local_exists));
    }

    // 4. Compute deterministic paths and inspect existing weights + manifest BEFORE downloading weights.
    let req_hash = format_hex_digest(&Sha256::digest(requested_revision.as_bytes()).into());
    let weights_path = checkpoints_dir.join(format!("{}.safetensors", resolved.commit));
    let manifest_path = checkpoints_dir.join(format!("{}.{req_hash}.json", resolved.commit));
    let expected_manifest = CheckpointManifestV1::build(requested_revision, &resolved, abi_pins);

    let mut weights_exists = ensure_regular_or_absent(&weights_path)?;
    let manifest_exists = ensure_regular_or_absent(&manifest_path)?;
    if manifest_exists {
        read_and_verify_manifest(&manifest_path, &expected_manifest)?;
        // Recheck weights after observing manifest to avoid a stale absence during a race (ADR 009).
        weights_exists = ensure_regular_or_absent(&weights_path)?;
        ensure!(
            weights_exists,
            "orphan manifest {} exists without weights {}",
            manifest_path.display(),
            weights_path.display()
        );
    }

    let mut staged_weights: Option<NamedTempFile> = None;
    if weights_exists {
        // Matching local weights (either with manifest or valid orphan): full scan, skip weights GET!
        verify_weights_file_blocking(
            weights_path.clone(),
            pipeline.clone(),
            resolved.weights_sha256,
        )
        .await?;
    } else {
        let url = build_asset_url(origin, &resolved.commit, WEIGHTS_FILENAME)?;
        let dl_deadline = Instant::now() + per_resource_deadline;
        let temp = fetch_get_with_retries(
            &checkpoints_dir,
            &url,
            &resolved.commit,
            Some(resolved.weights_sha256),
            limits.weights_bytes,
            dl_deadline,
            #[cfg(test)]
            allow_http_loopback,
        )
        .await
        .with_context(|| format!("fetching {WEIGHTS_FILENAME} at commit {}", resolved.commit))?;
        verify_weights_temp_blocking(temp.reopen()?, pipeline.clone(), resolved.weights_sha256)
            .await?;
        staged_weights = Some(temp);
    }

    // 5. Publish missing ABI JSON assets first (into `dir`), then weights, then manifest LAST.
    let mut synced_asset_dir = false;
    for (name, temp, local_exists) in staged_assets {
        if !local_exists {
            let path = dir.join(name);
            temp.as_file().sync_all()?;
            #[cfg(test)]
            if let Some(hook) = hooks.before_publish {
                hook(name, &path)?;
            }
            publish_noclobber(temp, &path, |winner| {
                let exists = ensure_regular_or_absent(winner)?;
                ensure!(exists, "winner {} disappeared", winner.display());
                abi_verify(name, File::open(winner)?).with_context(|| {
                    format!(
                        "winner {name} failed ABI verification for commit {}",
                        resolved.commit
                    )
                })
            })?;
            sync_dir(
                dir,
                &path,
                #[cfg(test)]
                hooks,
            )?;
            synced_asset_dir = true;
        }
    }
    // Establish durability of the asset directory before manifest publication, including
    // recovery and cache-hit paths (P1.1).
    if !synced_asset_dir {
        sync_dir(
            dir,
            dir,
            #[cfg(test)]
            hooks,
        )?;
    }

    if let Some(temp) = staged_weights {
        temp.as_file().sync_all()?;
        let pipe_c = pipeline.clone();
        let expected_sha = resolved.weights_sha256;
        #[cfg(test)]
        if let Some(hook) = hooks.before_publish {
            hook("weights", &weights_path)?;
        }
        let winner_needed_check = match temp.persist_noclobber(&weights_path) {
            Ok(_) => false,
            Err(e) if e.error.kind() == ErrorKind::AlreadyExists => true,
            Err(e) => return Err(e.into()),
        };
        if winner_needed_check {
            verify_weights_file_blocking(weights_path.clone(), pipe_c, expected_sha).await?;
        }
    }
    // Establish durability of the weights directory before manifest publication, including
    // recovery from an orphan weights file or concurrent publisher (P1.1).
    sync_dir(
        &checkpoints_dir,
        &weights_path,
        #[cfg(test)]
        hooks,
    )?;

    // 6. Write, reopen, validate, sync, and publish the manifest LAST as atomic completion record.
    if !manifest_exists {
        let manifest_bytes = serde_json::to_vec_pretty(&expected_manifest)?;
        ensure!(
            manifest_bytes.len() <= MAX_MANIFEST_BYTES,
            "serialized manifest exceeds {MAX_MANIFEST_BYTES} bytes"
        );
        let mut mtemp = NamedTempFile::new_in(&checkpoints_dir)?;
        mtemp.write_all(&manifest_bytes)?;
        mtemp.write_all(b"\n")?;
        mtemp.as_file().flush()?;
        // Reopen and validate the temporary JSON before publishing.
        let mut reopen = mtemp.reopen()?;
        let mut verify_buf = Vec::new();
        reopen.read_to_end(&mut verify_buf)?;
        let reparsed = parse_manifest_object(&verify_buf, "reopened temporary manifest")?;
        ensure!(
            reparsed == expected_manifest,
            "reopened temporary manifest failed self-verification"
        );
        mtemp.as_file().sync_all()?;
        #[cfg(test)]
        if let Some(hook) = hooks.before_publish {
            hook("manifest", &manifest_path)?;
        }
        publish_noclobber(mtemp, &manifest_path, |winner| {
            read_and_verify_manifest(winner, &expected_manifest)
        })?;
    }
    // Always establish final checkpoint-directory durability before reporting success,
    // even on cache hits so a prior sync failure can never become a silent success (P1.1).
    sync_dir(
        &checkpoints_dir,
        &manifest_path,
        #[cfg(test)]
        hooks,
    )?;

    Ok(IntermediateResult {
        weights_path,
        manifest_path,
        resolved,
    })
}

async fn fetch_one(dir: &Path, name: &str, mut cmd: Command, limit: Duration) -> Result<()> {
    let path = dir.join(name);
    if path.try_exists()? {
        return verify(name, File::open(&path)?);
    }
    let temp = NamedTempFile::new_in(dir)?;
    let mut child = cmd.kill_on_drop(true).stdout(temp.reopen()?).spawn()?;
    let Ok(status) = timeout(limit, child.wait()).await else {
        let _ = child.start_kill();
        child.wait().await?;
        anyhow::bail!("{name} download timed out")
    };
    let status = status?;
    ensure!(status.success(), "{name} download failed with {status}");
    verify(name, temp.reopen()?)?;
    temp.as_file().sync_all()?;
    publish(temp, &path, |f| verify(name, f))
}

fn publish(temp: NamedTempFile, path: &Path, check: impl FnOnce(File) -> Result<()>) -> Result<()> {
    publish_noclobber(temp, path, |winner| check(File::open(winner)?))
}

fn publish_noclobber(
    temp: NamedTempFile,
    path: &Path,
    check: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    match temp.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == ErrorKind::AlreadyExists => {
            drop(e);
            check(path)
        }
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agora_server::models::pipeline::{BlockSchema, ParamSpec};
    use std::{
        collections::HashMap,
        io::{BufRead, BufReader},
        net::TcpListener,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
    };

    fn tiny_pipeline() -> Result<Pipeline> {
        struct TinySpec;
        impl PipelineSpec for TinySpec {
            fn block_schema(&self) -> Result<Vec<BlockSchema>> {
                Ok(vec![BlockSchema {
                    parameters: vec![
                        ParamSpec {
                            name: "a.weight".into(),
                            shape: vec![2],
                        },
                        ParamSpec {
                            name: "b.weight".into(),
                            shape: vec![2],
                        },
                    ],
                    output_width: 2,
                }])
            }
        }
        TinySpec.pipeline(&Split::default())
    }

    fn make_tiny_weights(val: f32) -> (Vec<u8>, Digest) {
        let mut a_bytes = Vec::new();
        // BF16 1.0 = 0x3f80
        a_bytes.extend_from_slice(&0x3f80u16.to_le_bytes());
        a_bytes.extend_from_slice(&0x3f80u16.to_le_bytes());
        let mut b_bytes = Vec::new();
        b_bytes.extend_from_slice(&val.to_le_bytes());
        b_bytes.extend_from_slice(&val.to_le_bytes());
        let hdr = serde_json::json!({
            "__metadata__": { "format": "pt" },
            "a.weight": { "dtype": "BF16", "shape": [2], "data_offsets": [0, 4] },
            "b.weight": { "dtype": "F32", "shape": [2], "data_offsets": [4, 12] },
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&a_bytes);
        out.extend_from_slice(&b_bytes);
        let sha: Digest = Sha256::digest(&out).into();
        (out, sha)
    }

    #[tokio::test]
    async fn fetch_deadline_reaps_curl() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for bin in ["sleep", "false", "true"] {
            let mut cmd = Command::new(bin);
            cmd.arg("30");
            let err = fetch_one(dir.path(), "config.json", cmd, Duration::from_millis(100))
                .await
                .unwrap_err();
            if bin == "sleep" {
                assert!(err.to_string().contains("timed out"));
            }
            assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        }
        Ok(())
    }

    #[test]
    fn concurrent_install_verifies_winner() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("config.json");
        fs::write(&path, b"bad")?;
        let check = |mut file: File| {
            let mut bytes = vec![];
            std::io::Read::read_to_end(&mut file, &mut bytes)?;
            ensure!(bytes == b"good", "invalid winner");
            Ok(())
        };
        assert!(publish(NamedTempFile::new_in(dir.path())?, &path, check).is_err());
        assert_eq!(fs::read(&path)?, b"bad");
        fs::write(&path, b"good")?;
        publish(NamedTempFile::new_in(dir.path())?, &path, check)?;
        assert_eq!(fs::read(&path)?, b"good");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    /// Scenario: Validate default OLMicro manifest constants, `Revision::parse` acceptance/rejection
    /// rules, HTTPS-only `curl` argv construction, and strict HTTP header block parsing.
    /// Guarantees: Default base pins stay unchanged and invalid revisions or malformed/duplicate
    /// headers fail closed before any I/O.
    #[test]
    fn default_manifest_and_revision_parser_rules() -> Result<()> {
        // Default pinned commit and four files() entries remain unchanged.
        assert_eq!(REVISION, "bba704d4cb1889a68ca89cc97054313df4c48edc");
        let list: Vec<&str> = files().collect();
        assert_eq!(
            list,
            vec![
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors"
            ]
        );

        // Valid revisions
        assert_eq!(
            Revision::parse("main")?,
            Revision::Branch("main".to_string())
        );
        assert_eq!(
            Revision::parse("stage1-step0000000")?,
            Revision::Branch("stage1-step0000000".to_string())
        );
        assert_eq!(
            Revision::parse("stage1-step0161186")?,
            Revision::Branch("stage1-step0161186".to_string())
        );
        assert_eq!(
            Revision::parse("v1.0_rc-2")?,
            Revision::Branch("v1.0_rc-2".to_string())
        );
        let full_commit = "0123456789abcdef0123456789abcdef01234567";
        assert_eq!(
            Revision::parse(full_commit)?,
            Revision::Commit(full_commit.to_string())
        );

        // Reject invalid inputs before any I/O
        let long_129 = "a".repeat(129);
        let upper_commit = "0123456789ABCDEF0123456789ABCDEF01234567";
        let short_hex = "0123456789abcdef";
        for bad in [
            "",
            long_129.as_str(),
            "HEAD",
            short_hex,
            upper_commit,
            "--revision=--output",
            "-branch",
            ".hidden",
            "branch.",
            "branch.lock",
            "../x",
            "a..b",
            "a/b",
            "a\\b",
            "a%2Fb",
            "main?foo=1",
            "main#frag",
            "main{1}",
            "main\r\nX: 1",
            "main\n",
            "main\0",
            "main ",
            " main",
            "café",
            "main~1",
            "main^2",
        ] {
            assert!(
                Revision::parse(bad).is_err(),
                "unexpectedly accepted revision {bad:?}"
            );
        }

        // Verify curl argv shape: --disable first, HTTPS-only, single URL after `--`, fixed filenames.
        let url = build_asset_url(HF_RESOLVE_ORIGIN, full_commit, WEIGHTS_FILENAME)?;
        assert_eq!(
            url.as_str(),
            format!("{HF_RESOLVE_ORIGIN}/{full_commit}/{WEIGHTS_FILENAME}")
        );
        let head_args = build_curl_args(true, None, &url, false);
        assert_eq!(head_args[0], "--disable");
        assert!(head_args.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(
            head_args
                .windows(2)
                .any(|w| w == ["--proto-redir", "=https"])
        );
        let sep_idx = head_args.iter().position(|a| a == "--").unwrap();
        assert_eq!(sep_idx + 2, head_args.len());
        assert_eq!(head_args[sep_idx + 1], url.as_str());

        let hdr_p = Path::new("/tmp/fake.hdr");
        let get_args = build_curl_args(false, Some(hdr_p), &url, false);
        assert_eq!(get_args[0], "--disable");
        assert!(get_args.windows(2).any(|w| w == ["--max-redirs", "5"]));
        assert!(
            get_args
                .windows(2)
                .any(|w| w == ["--proto-redir", "=https"])
        );
        let g_sep = get_args.iter().position(|a| a == "--").unwrap();
        assert_eq!(g_sep + 2, get_args.len());
        assert_eq!(get_args[g_sep + 1], url.as_str());

        // Header parser edge cases
        assert!(parse_linked_etag(&format!("\"{}\"", "AB".repeat(32))).is_ok());
        assert!(parse_linked_etag(&"ab".repeat(32)).is_ok());
        assert!(parse_linked_etag(&format!("W/\"{}\"", "ab".repeat(32))).is_err());
        assert!(parse_linked_etag(&format!("\"{}", "ab".repeat(32))).is_err());
        assert!(parse_linked_etag("short").is_err());
        assert!(parse_http_blocks(b"HTTP/1.1 200 OK\r\n folded: 1\r\n\r\n").is_err());
        assert!(parse_http_blocks(b"HTTP/1.1 200 OK\r\nNoColon\r\n\r\n").is_err());
        assert!(
            parse_http_blocks(
                format!(
                    "HTTP/1.1 200 OK\r\nX-Repo-Commit: {full_commit}\r\nx-repo-commit: {full_commit}\r\n\r\n"
                )
                .as_bytes()
            )
            .is_err()
        );
        Ok(())
    }

    type HandlerFn = Box<dyn Fn(&str, &str, usize) -> MockReply + Send + Sync>;

    enum MockReply {
        Raw(Vec<u8>),
        Slow(Duration, Vec<u8>),
    }

    struct MockServer {
        origin: String,
        requests: Arc<Mutex<Vec<(String, String)>>>,
        stop: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start(handler: HandlerFn) -> Result<Self> {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let addr = listener.local_addr()?;
            listener.set_nonblocking(true)?;
            let requests = Arc::new(Mutex::new(Vec::new()));
            let reqs_c = requests.clone();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = stop.clone();
            let req_counter = Arc::new(AtomicUsize::new(0));
            let handle = thread::spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                            let mut reader = BufReader::new(stream.try_clone().unwrap());
                            let mut line = String::new();
                            if reader.read_line(&mut line).is_err() || line.is_empty() {
                                continue;
                            }
                            let mut parts = line.split_whitespace();
                            let method = parts.next().unwrap_or("").to_string();
                            let path = parts.next().unwrap_or("").to_string();
                            loop {
                                let mut h = String::new();
                                match reader.read_line(&mut h) {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) if h == "\r\n" || h == "\n" => break,
                                    Ok(_) => {}
                                }
                            }
                            reqs_c.lock().unwrap().push((method.clone(), path.clone()));
                            let n = req_counter.fetch_add(1, Ordering::SeqCst);
                            match handler(&method, &path, n) {
                                MockReply::Raw(bytes) => {
                                    let _ = stream.write_all(&bytes);
                                    let _ = stream.flush();
                                }
                                MockReply::Slow(d, bytes) => {
                                    thread::sleep(d);
                                    let _ = stream.write_all(&bytes);
                                    let _ = stream.flush();
                                }
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Ok(Self {
                origin: format!("http://{addr}/allenai/olmicro-275m-base/resolve"),
                requests,
                stop,
                handle: Some(handle),
            })
        }

        fn recorded(&self) -> Vec<(String, String)> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn http_resp(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut out = format!("HTTP/1.1 {status}\r\n").into_bytes();
        for &(k, v) in headers {
            out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
        }
        out.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
        out.extend_from_slice(b"Connection: close\r\n\r\n");
        out.extend_from_slice(body);
        out
    }

    /// Scenario: Run real `curl` against a loopback HTTP server across fresh fetch with base
    /// sentinel, partial-body retry, cache hit, commit alias, moved branch, remote ABI mutations,
    /// orphan weights/manifest recovery, symlinks, fault modes, and concurrent races.
    /// Guarantees: Explicit revisions resolve once via HEAD, prove ABI compatibility before
    /// downloading weights, never touch `DIR/model.safetensors`, and leave zero leaked temps.
    #[tokio::test]
    async fn intermediate_loopback_end_to_end_cache_branch_move_and_failures() -> Result<()> {
        let pipe = tiny_pipeline()?;
        let cfg_bytes = b"{\"arch\":\"tiny-v1\"}".to_vec();
        let tok_bytes = b"{\"tok\":\"tiny-v1\"}".to_vec();
        let tok_cfg_bytes = b"{\"tok_cfg\":\"tiny-v1\"}".to_vec();
        let abi_pins = AbiPins {
            config: Sha256::digest(&cfg_bytes).into(),
            tokenizer: Sha256::digest(&tok_bytes).into(),
            tokenizer_config: Sha256::digest(&tok_cfg_bytes).into(),
        };
        let abi_verify = move |name: &str, mut f: File| -> Result<()> {
            let mut b = Vec::new();
            f.read_to_end(&mut b)?;
            let got: Digest = Sha256::digest(&b).into();
            let exp = match name {
                "config.json" => abi_pins.config,
                "tokenizer.json" => abi_pins.tokenizer,
                "tokenizer_config.json" => abi_pins.tokenizer_config,
                _ => bail!("unknown asset {name}"),
            };
            ensure!(got == exp, "{name} ABI digest mismatch");
            Ok(())
        };

        let c1 = "1111111111111111111111111111111111111111";
        let c2 = "2222222222222222222222222222222222222222";
        let (w1_bytes, w1_sha) = make_tiny_weights(0.5);
        let (w2_bytes, w2_sha) = make_tiny_weights(1.5);
        let w1_hex_upper = format_hex_digest(&w1_sha).to_ascii_uppercase();
        let w2_hex = format_hex_digest(&w2_sha);

        // Shared mutable branch pointer (moves from c1 to c2 AFTER first HEAD!)
        let branch_target = Arc::new(Mutex::new(c1.to_string()));
        let fail_first_weights_partial = Arc::new(AtomicBool::new(true));
        let mutate_asset: Arc<Mutex<Option<&'static str>>> = Arc::new(Mutex::new(None));
        let bt = branch_target.clone();
        let fp = fail_first_weights_partial.clone();
        let ma = mutate_asset.clone();
        let cfg_b = cfg_bytes.clone();
        let tok_b = tok_bytes.clone();
        let tok_cfg_b = tok_cfg_bytes.clone();
        let w1_b = w1_bytes.clone();
        let w2_b = w2_bytes.clone();
        let w1_hu = w1_hex_upper.clone();
        let w2_h = w2_hex.clone();

        let server = MockServer::start(Box::new(move |method, path, _n| {
            // Final headerless CDN 200 hop for weights!
            if method == "GET" && path == "/cdn/blob1" {
                if fp.swap(false, Ordering::SeqCst) {
                    // Simulate partial body + abrupt close (retryable transient failure!)
                    let mut raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        w1_b.len()
                    )
                    .into_bytes();
                    raw.extend_from_slice(&w1_b[..4]);
                    return MockReply::Raw(raw);
                }
                return MockReply::Raw(http_resp("200 OK", &[], &w1_b));
            }
            if method == "GET" && path == "/cdn/blob2" {
                return MockReply::Raw(http_resp("200 OK", &[], &w2_b));
            }
            // HEAD resolution for branch or commit
            if method == "HEAD" && path.ends_with("/model.safetensors") {
                if path.contains("/stage1-step0100000/") {
                    let cur = bt.lock().unwrap().clone();
                    // Move the branch immediately after first HEAD to prove all GETs use ONLY C!
                    let etag = if cur == c1 {
                        format!("\"{w1_hu}\"")
                    } else {
                        format!("\"{w2_h}\"")
                    };
                    return MockReply::Raw(http_resp(
                        "302 Found",
                        &[
                            ("Location", "/cdn/blob"),
                            ("x-RePo-CoMmIt", &cur),
                            ("X-LiNkEd-EtAg", &etag),
                        ],
                        &[],
                    ));
                }
                if path.contains(&format!("/{c1}/")) {
                    // Commit input WITHOUT X-Repo-Commit header (valid per ADR 009!)
                    return MockReply::Raw(http_resp(
                        "302 Found",
                        &[("Location", "/cdn/blob1"), ("X-Linked-Etag", &w1_hu)],
                        &[],
                    ));
                }
                if path.contains(&format!("/{c2}/")) {
                    return MockReply::Raw(http_resp(
                        "200 OK",
                        &[("X-Repo-Commit", c2), ("X-Linked-Etag", &w2_h)],
                        &[],
                    ));
                }
            }
            if method == "GET" {
                let mut_target = *ma.lock().unwrap();
                for (fname, body) in [
                    ("config.json", &cfg_b),
                    ("tokenizer.json", &tok_b),
                    ("tokenizer_config.json", &tok_cfg_b),
                ] {
                    if path.ends_with(&format!("/{fname}")) {
                        let commit = if path.contains(c1) { c1 } else { c2 };
                        let payload = if mut_target == Some(fname) {
                            b"{\"mutated\":true}".as_slice()
                        } else {
                            body.as_slice()
                        };
                        return MockReply::Raw(http_resp(
                            "200 OK",
                            &[("X-Repo-Commit", commit)],
                            payload,
                        ));
                    }
                }
                if path.ends_with(&format!("/{c1}/model.safetensors")) {
                    return MockReply::Raw(http_resp(
                        "302 Found",
                        &[
                            ("Location", "/cdn/blob1"),
                            ("X-Repo-Commit", c1),
                            ("X-Linked-Etag", &w1_hu),
                        ],
                        &[],
                    ));
                }
                if path.ends_with(&format!("/{c2}/model.safetensors")) {
                    return MockReply::Raw(http_resp(
                        "302 Found",
                        &[
                            ("Location", "/cdn/blob2"),
                            ("X-Repo-Commit", c2),
                            ("X-Linked-Etag", &w2_h),
                        ],
                        &[],
                    ));
                }
            }
            MockReply::Raw(http_resp("404 Not Found", &[], b"not found"))
        }))?;

        // 1. Fresh DIR with a sentinel base `model.safetensors`: must NEVER touch base file!
        let dir = tempfile::tempdir()?;
        let sentinel_base = dir.path().join("model.safetensors");
        fs::write(&sentinel_base, b"SENTINEL-BASE-DO-NOT-TOUCH")?;

        let r1 = intermediate_with(
            dir.path(),
            &server.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0100000",
            Some(w1_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(30),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert_eq!(r1.resolved.commit, c1);
        assert_eq!(r1.resolved.weights_sha256, w1_sha);
        assert_eq!(fs::read(&sentinel_base)?, b"SENTINEL-BASE-DO-NOT-TOUCH");
        assert!(r1.weights_path.is_file());
        assert!(r1.manifest_path.is_file());
        // Verify all GETs used commit c1 (never raw branch name!), and partial body retried cleanly!
        let reqs = server.recorded();
        let gets: Vec<&String> = reqs
            .iter()
            .filter(|(m, _)| m == "GET")
            .map(|(_, p)| p)
            .collect();
        assert!(gets.iter().all(|p| !p.contains("stage1-step0100000")));
        assert!(gets.iter().filter(|p| p.as_str() == "/cdn/blob1").count() == 2);

        // 2. Refetch SAME branch -> cache hit skips weights GET completely!
        let before_count = server.recorded().len();
        let r1_again = intermediate_with(
            dir.path(),
            &server.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0100000",
            None,
            FetchLimits::DEFAULT,
            Duration::from_secs(30),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert_eq!(r1_again.weights_path, r1.weights_path);
        assert_eq!(r1_again.manifest_path, r1.manifest_path);
        let after_reqs = &server.recorded()[before_count..];
        assert!(
            !after_reqs
                .iter()
                .any(|(m, p)| m == "GET"
                    && (p.ends_with("model.safetensors") || p.contains("/cdn/"))),
            "cache hit must skip weights GET: {after_reqs:?}"
        );

        // 3. Commit alias shares weights file and publishes a distinct manifest!
        let r1_alias = intermediate_with(
            dir.path(),
            &server.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            c1,
            None,
            FetchLimits::DEFAULT,
            Duration::from_secs(30),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert_eq!(r1_alias.weights_path, r1.weights_path);
        assert_ne!(r1_alias.manifest_path, r1.manifest_path);
        assert!(r1_alias.manifest_path.is_file());

        // 4. Move branch to c2 -> gets a brand new weights & manifest path!
        *branch_target.lock().unwrap() = c2.to_string();
        let r2 = intermediate_with(
            dir.path(),
            &server.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0100000",
            Some(w2_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(30),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert_eq!(r2.resolved.commit, c2);
        assert_ne!(r2.weights_path, r1.weights_path);
        assert_ne!(r2.manifest_path, r1.manifest_path);
        assert_eq!(fs::read(&sentinel_base)?, b"SENTINEL-BASE-DO-NOT-TOUCH");

        // 5. Mutate EACH remote ABI JSON while local copies are valid -> ZERO weights GETs!
        let fresh_dir = tempfile::tempdir()?;
        fs::write(fresh_dir.path().join("config.json"), &cfg_bytes)?;
        fs::write(fresh_dir.path().join("tokenizer.json"), &tok_bytes)?;
        fs::write(
            fresh_dir.path().join("tokenizer_config.json"),
            &tok_cfg_bytes,
        )?;
        for bad_name in ABI_ASSETS {
            *mutate_asset.lock().unwrap() = Some(bad_name);
            let before = server.recorded().len();
            let err = intermediate_with(
                fresh_dir.path(),
                &server.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                c2,
                Some(w2_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(30),
                true,
                &TestHooks::default(),
            )
            .await
            .unwrap_err();
            assert!(
                err.to_string().contains(bad_name) && err.to_string().contains(c2),
                "ABI failure must name commit and asset: {err:#}"
            );
            let after = &server.recorded()[before..];
            assert!(
                !after
                    .iter()
                    .any(|(m, p)| m == "GET" && p.ends_with("model.safetensors")),
                "ABI mismatch must stop BEFORE weights GET"
            );
            assert!(
                !fresh_dir
                    .path()
                    .join("checkpoints")
                    .join(format!("{c2}.safetensors"))
                    .exists()
            );
        }
        *mutate_asset.lock().unwrap() = None;

        // 6. Orphan cases:
        //    (a) Valid orphan weights file acquires missing manifest without weights GET!
        fs::remove_file(&r2.manifest_path)?;
        let before = server.recorded().len();
        let r2_healed = intermediate_with(
            dir.path(),
            &server.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0100000",
            Some(w2_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(30),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert!(r2_healed.manifest_path.is_file());
        assert!(
            !server.recorded()[before..]
                .iter()
                .any(|(m, p)| m == "GET" && p.ends_with("model.safetensors"))
        );

        //    (b) Orphan manifest WITHOUT weights fails closed without replacement!
        fs::remove_file(&r2.weights_path)?;
        assert!(
            intermediate_with(
                dir.path(),
                &server.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                "stage1-step0100000",
                Some(w2_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(30),
                true,
                &TestHooks::default(),
            )
            .await
            .is_err()
        );
        assert!(!r2.weights_path.exists());

        //    (c) Corrupt manifests (unknown field, wrong version, wrong repo, wrong commit,
        //        missing field, oversize > 4 KiB) all fail closed!
        fs::write(&r2.weights_path, &w2_bytes)?;
        let oversize_manifest = format!("{{\"version\":1,\"pad\":\"{}\"}}", "x".repeat(5000));
        let mut wrong_repo_m =
            CheckpointManifestV1::build("stage1-step0100000", &r2.resolved, abi_pins);
        wrong_repo_m.repo = "evil/other-repo".into();
        let mut wrong_ver_m =
            CheckpointManifestV1::build("stage1-step0100000", &r2.resolved, abi_pins);
        wrong_ver_m.version = 2;
        for bad_manifest in [
            br#"{"version":1,"extra":true}"#.to_vec(),
            serde_json::to_vec(&wrong_repo_m)?,
            serde_json::to_vec(&wrong_ver_m)?,
            oversize_manifest.into_bytes(),
        ] {
            fs::write(&r2.manifest_path, &bad_manifest)?;
            assert!(
                intermediate_with(
                    dir.path(),
                    &server.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0100000",
                    Some(w2_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(30),
                    true,
                    &TestHooks::default(),
                )
                .await
                .is_err()
            );
        }

        //    (d) Symlinked `checkpoints` directory and symlinked file targets rejected!
        #[cfg(unix)]
        {
            let sym_dir = tempfile::tempdir()?;
            let outside = tempfile::tempdir()?;
            std::os::unix::fs::symlink(outside.path(), sym_dir.path().join("checkpoints"))?;
            assert!(
                intermediate_with(
                    sym_dir.path(),
                    &server.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    c2,
                    Some(w2_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(30),
                    true,
                    &TestHooks::default(),
                )
                .await
                .is_err()
            );

            // Dangling symlink at config.json must be rejected (never treated as NotFound!)
            let sym_file_dir = tempfile::tempdir()?;
            std::os::unix::fs::symlink(
                outside.path().join("nonexistent"),
                sym_file_dir.path().join("config.json"),
            )?;
            assert!(
                intermediate_with(
                    sym_file_dir.path(),
                    &server.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    c2,
                    Some(w2_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(30),
                    true,
                    &TestHooks::default(),
                )
                .await
                .is_err()
            );
        }

        //    (e) Conflicting CLI pin rejected before any GET!
        let wrong_pin = [0xffu8; 32];
        assert!(
            intermediate_with(
                dir.path(),
                &server.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                c2,
                Some(wrong_pin),
                FetchLimits::DEFAULT,
                Duration::from_secs(30),
                true,
                &TestHooks::default(),
            )
            .await
            .is_err()
        );

        //    (f) Verify failure modes: missing proof, missing branch commit, redirect loop, 404,
        //        timeout, oversize body, conflicting commit/etag across redirect hops, wrong body!
        let fault_mode = Arc::new(Mutex::new("missing_proof"));
        let fm = fault_mode.clone();
        let w1_b_f = w1_bytes.clone();
        let w2_b_f = w2_bytes.clone();
        let cfg_b_f = cfg_bytes.clone();
        let tok_b_f = tok_bytes.clone();
        let tok_cfg_b_f = tok_cfg_bytes.clone();
        let w1_hu_f = w1_hex_upper.clone();
        let w2_h_f = w2_hex.clone();
        let fault_server = MockServer::start(Box::new(move |method, path, _n| {
            let mode = *fm.lock().unwrap();
            match (mode, method) {
                ("missing_proof", "HEAD") => {
                    MockReply::Raw(http_resp("200 OK", &[("X-Repo-Commit", c1)], &[]))
                }
                ("missing_branch_commit", "HEAD") => {
                    MockReply::Raw(http_resp("200 OK", &[("X-Linked-Etag", &w1_hu_f)], &[]))
                }
                ("redirect_loop", "HEAD") => MockReply::Raw(http_resp(
                    "200 OK",
                    &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_hu_f)],
                    &[],
                )),
                ("redirect_loop", "GET") => MockReply::Raw(http_resp(
                    "302 Found",
                    &[("Location", path), ("X-Repo-Commit", c1)],
                    &[],
                )),
                ("timeout", "HEAD") => MockReply::Slow(
                    Duration::from_millis(600),
                    http_resp("200 OK", &[("X-Repo-Commit", c1)], &[]),
                ),
                ("conflict_commit_get", "HEAD")
                | ("conflict_etag_get", "HEAD")
                | ("wrong_body", "HEAD")
                | ("oversize_weights", "HEAD") => MockReply::Raw(http_resp(
                    "200 OK",
                    &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_hu_f)],
                    &[],
                )),
                ("conflict_commit_get", "GET") => {
                    if path.ends_with("/config.json") {
                        MockReply::Raw(http_resp("200 OK", &[("X-Repo-Commit", c2)], &cfg_b_f))
                    } else {
                        MockReply::Raw(http_resp("404 Not Found", &[], b""))
                    }
                }
                ("conflict_etag_get", "GET")
                | ("wrong_body", "GET")
                | ("oversize_weights", "GET") => {
                    for (fname, body) in [
                        ("config.json", &cfg_b_f),
                        ("tokenizer.json", &tok_b_f),
                        ("tokenizer_config.json", &tok_cfg_b_f),
                    ] {
                        if path.ends_with(&format!("/{fname}")) {
                            return MockReply::Raw(http_resp(
                                "200 OK",
                                &[("X-Repo-Commit", c1)],
                                body,
                            ));
                        }
                    }
                    if path.ends_with("/model.safetensors") {
                        if mode == "conflict_etag_get" {
                            return MockReply::Raw(http_resp(
                                "302 Found",
                                &[
                                    ("Location", "/cdn/conflict"),
                                    ("X-Repo-Commit", c1),
                                    ("X-Linked-Etag", &w2_h_f),
                                ],
                                &[],
                            ));
                        }
                        if mode == "wrong_body" {
                            // Serve w2_bytes when w1_sha was pinned!
                            return MockReply::Raw(http_resp(
                                "200 OK",
                                &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_hu_f)],
                                &w2_b_f,
                            ));
                        }
                        // oversize_weights: serve w1_bytes (> tiny limit 16 bytes) without Content-Length!
                        let mut raw = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
                        raw.extend_from_slice(&w1_b_f);
                        return MockReply::Raw(raw);
                    }
                    if path == "/cdn/conflict" {
                        return MockReply::Raw(http_resp("200 OK", &[], &w1_b_f));
                    }
                    MockReply::Raw(http_resp("404 Not Found", &[], b""))
                }
                _ => MockReply::Raw(http_resp("404 Not Found", &[], b"nope")),
            }
        }))?;
        for (mode, rev, pin, limits, dl) in [
            (
                "missing_proof",
                "stage1-step0100000",
                None,
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "missing_branch_commit",
                "stage1-step0100000",
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "redirect_loop",
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "404",
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "timeout",
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_millis(200),
            ),
            (
                "conflict_commit_get",
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "conflict_etag_get",
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "wrong_body",
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
            ),
            (
                "oversize_weights",
                c1,
                Some(w1_sha),
                FetchLimits {
                    json_bytes: MAX_JSON_ASSET_BYTES,
                    weights_bytes: 16,
                },
                Duration::from_secs(10),
            ),
        ] {
            let err_dir = tempfile::tempdir()?;
            *fault_mode.lock().unwrap() = mode;
            assert!(
                intermediate_with(
                    err_dir.path(),
                    &fault_server.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    rev,
                    pin,
                    limits,
                    dl,
                    true,
                    &TestHooks::default(),
                )
                .await
                .is_err(),
                "fault mode {mode} should fail"
            );
            // Zero temp files leaked inside checkpoints/ (if created)!
            let cp = err_dir.path().join("checkpoints");
            if cp.exists() {
                assert_eq!(
                    fs::read_dir(&cp)?.count(),
                    0,
                    "fault mode {mode} leaked temp files in checkpoints/"
                );
            }
        }

        // Verify pin-only succeeds even when Hub omits X-Linked-Etag!
        *fault_mode.lock().unwrap() = "missing_proof";
        let head_ok = resolve_revision(
            &fault_server.origin,
            &Revision::parse("stage1-step0100000")?,
            Some(w1_sha),
            None,
            Instant::now() + Duration::from_secs(10),
            true,
        )
        .await?;
        assert_eq!(head_ok.commit, c1);
        assert_eq!(head_ok.weights_sha256, w1_sha);

        // Verify explicit fetch of compiled base commit stores under checkpoints/<commit>.safetensors
        // using compiled base pin and NEVER touches DIR/model.safetensors!
        let base_dir = tempfile::tempdir()?;
        let base_sentinel = base_dir.path().join("model.safetensors");
        fs::write(&base_sentinel, b"DO-NOT-TOUCH-BASE")?;
        let r_base = intermediate_with(
            base_dir.path(),
            &server.origin,
            &pipe,
            abi_pins,
            Some((c1, w1_sha)),
            abi_verify,
            c1,
            None,
            FetchLimits::DEFAULT,
            Duration::from_secs(30),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert_eq!(
            r_base.weights_path,
            base_dir
                .path()
                .join("checkpoints")
                .join(format!("{c1}.safetensors"))
        );
        assert_eq!(fs::read(&base_sentinel)?, b"DO-NOT-TOUCH-BASE");

        // Concurrent race: two parallel publishers racing on an empty dir both succeed cleanly
        // with zero leaked temp files!
        let race_dir = tempfile::tempdir()?;
        let no_hooks = TestHooks::default();
        let (race_a, race_b) = tokio::join!(
            intermediate_with(
                race_dir.path(),
                &server.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                c2,
                Some(w2_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(30),
                true,
                &no_hooks,
            ),
            intermediate_with(
                race_dir.path(),
                &server.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                c2,
                Some(w2_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(30),
                true,
                &no_hooks,
            )
        );
        let ra = race_a?;
        let rb = race_b?;
        assert_eq!(ra.weights_path, rb.weights_path);
        assert_eq!(ra.manifest_path, rb.manifest_path);
        assert_eq!(
            fs::read_dir(race_dir.path().join("checkpoints"))?.count(),
            2
        );

        // Invalid winner check for publish_noclobber across config, weights, and manifest targets
        // leaves zero leaked temp files!
        let win_dir = tempfile::tempdir()?;
        for target_name in ["config.json", "weights.safetensors", "manifest.json"] {
            let p = win_dir.path().join(target_name);
            fs::write(&p, b"corrupt-winner")?;
            let tmp = NamedTempFile::new_in(win_dir.path())?;
            let res = publish_noclobber(tmp, &p, |_| bail!("invalid winner"));
            assert!(res.is_err());
            assert_eq!(fs::read(&p)?, b"corrupt-winner");
        }
        assert_eq!(fs::read_dir(win_dir.path())?.count(), 3);

        // Verify HashMap import used for clean manifest field checks
        let parsed: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&fs::read(&r1.manifest_path)?)?;
        assert_eq!(parsed.len(), 8);
        assert_eq!(parsed["version"], serde_json::json!(1));
        assert_eq!(parsed["repo"], serde_json::json!(REPO_ID));
        Ok(())
    }

    /// Scenario: Compare exact production HTTPS `curl` argv for HEAD and GET and exercise
    /// default `fetch_one` cache hit against an isolated copy with an unavailable binary.
    /// Guarantees: Production `curl` flags match ADR 009 verbatim and default cache hits require
    /// zero network access and create no sidecar directories.
    #[tokio::test]
    async fn default_fetch_offline_cache_hit_and_exact_curl_argv() -> Result<()> {
        // Exact complete curl argv equality for HEAD and GET in production HTTPS mode.
        let full_commit = "0123456789abcdef0123456789abcdef01234567";
        let url = build_asset_url(HF_RESOLVE_ORIGIN, full_commit, WEIGHTS_FILENAME)?;
        let expected_head = vec![
            "--disable",
            "--globoff",
            "--fail",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--suppress-connect-headers",
            "--connect-timeout",
            "10",
            "--max-time",
            "300",
            "--head",
            "--",
            url.as_str(),
        ];
        assert_eq!(build_curl_args(true, None, &url, false), expected_head);

        let hdr = Path::new("/tmp/private.hdr");
        let expected_get = vec![
            "--disable",
            "--globoff",
            "--fail",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--suppress-connect-headers",
            "--connect-timeout",
            "10",
            "--max-time",
            "300",
            "--location",
            "--max-redirs",
            "5",
            "--dump-header",
            "/tmp/private.hdr",
            "--",
            url.as_str(),
        ];
        assert_eq!(build_curl_args(false, Some(hdr), &url, false), expected_get);

        // If the pinned local OLMicro assets exist on disk, copy `config.json` into an isolated
        // temp dir and verify network-free `fetch_one` succeeds with an unavailable binary and
        // creates zero sidecars (independent of any developer-installed checkpoints/ dir).
        let local_model = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/olmicro-275m-base");
        if local_model.join("config.json").is_file() {
            let iso = tempfile::tempdir()?;
            fs::copy(
                local_model.join("config.json"),
                iso.path().join("config.json"),
            )?;
            let cmd = Command::new("nonexistent-curl-binary-adr009");
            fetch_one(iso.path(), "config.json", cmd, Duration::from_secs(5)).await?;
            assert!(!iso.path().join("checkpoints").exists());
        }
        Ok(())
    }

    /// Scenario: Exercise HTTP retry counts (404, 501, 503), `103 Early Hints` interim responses,
    /// immediate post-HEAD branch movement, ordered commit-only requests, oversize headers, GET
    /// timeout, two-block redirect conflicts, and exit-23/exit-52/truncated-conflict classification.
    /// Guarantees: Only allowlisted transient failures retry, conflicting identity metadata is
    /// rejected without retry, and GETs strictly follow the resolved commit sequence.
    #[tokio::test]
    async fn intermediate_http_retry_allowlist_interim_headers_and_timeouts() -> Result<()> {
        let pipe = tiny_pipeline()?;
        let cfg_bytes = b"{\"arch\":\"tiny-v1\"}".to_vec();
        let tok_bytes = b"{\"tok\":\"tiny-v1\"}".to_vec();
        let tok_cfg_bytes = b"{\"tok_cfg\":\"tiny-v1\"}".to_vec();
        let abi_pins = AbiPins {
            config: Sha256::digest(&cfg_bytes).into(),
            tokenizer: Sha256::digest(&tok_bytes).into(),
            tokenizer_config: Sha256::digest(&tok_cfg_bytes).into(),
        };
        let abi_verify = move |name: &str, mut f: File| -> Result<()> {
            let mut b = Vec::new();
            f.read_to_end(&mut b)?;
            let got: Digest = Sha256::digest(&b).into();
            let exp = match name {
                "config.json" => abi_pins.config,
                "tokenizer.json" => abi_pins.tokenizer,
                "tokenizer_config.json" => abi_pins.tokenizer_config,
                _ => bail!("unknown asset {name}"),
            };
            ensure!(got == exp, "{name} ABI digest mismatch");
            Ok(())
        };

        let c1 = "1111111111111111111111111111111111111111";
        let c2 = "2222222222222222222222222222222222222222";
        let (w1_bytes, w1_sha) = make_tiny_weights(0.25);
        let w1_hex = format_hex_digest(&w1_sha);
        let (_, w2_sha) = make_tiny_weights(0.75);
        let w2_hex = format_hex_digest(&w2_sha);

        // 1. Exact retry counts: 404 -> 1, 501 -> 1 (permanent!), 503 -> 3 (transient!)
        let status_mode = Arc::new(Mutex::new("404 Not Found"));
        let sm = status_mode.clone();
        let retry_server = MockServer::start(Box::new(move |_method, _path, _n| {
            let st = *sm.lock().unwrap();
            MockReply::Raw(http_resp(st, &[], &[]))
        }))?;
        for (st, expected_attempts) in [
            ("404 Not Found", 1usize),
            ("501 Not Implemented", 1usize),
            ("503 Service Unavailable", 3usize),
        ] {
            *status_mode.lock().unwrap() = st;
            let before = retry_server.recorded().len();
            let err = resolve_revision(
                &retry_server.origin,
                &Revision::parse(c1)?,
                Some(w1_sha),
                None,
                Instant::now() + Duration::from_secs(10),
                true,
            )
            .await
            .unwrap_err();
            let attempts = retry_server.recorded().len() - before;
            assert_eq!(
                attempts, expected_attempts,
                "HTTP {st} should make {expected_attempts} attempt(s), got {attempts} (err: {err:#})"
            );
        }

        // 2. Interim 103 Early Hints + 200 OK, branch moves immediately during HEAD, exact
        //    ordered request sequence, and conflicting metadata across two populated redirect blocks!
        let mode = Arc::new(Mutex::new("interim_ordered"));
        let branch_moved = Arc::new(AtomicBool::new(false));
        let m_c = mode.clone();
        let bm_c = branch_moved.clone();
        let cfg_b = cfg_bytes.clone();
        let tok_b = tok_bytes.clone();
        let tok_cfg_b = tok_cfg_bytes.clone();
        let w1_b = w1_bytes.clone();
        let w1_h = w1_hex.clone();
        let w2_h = w2_hex.clone();
        let srv = MockServer::start(Box::new(move |method, path, _n| {
            let cur = *m_c.lock().unwrap();
            match cur {
                "interim_ordered" => {
                    if method == "HEAD" && path.ends_with("/stage1-step0000010/model.safetensors") {
                        let target = if bm_c.swap(true, Ordering::SeqCst) {
                            c2
                        } else {
                            c1
                        };
                        let mut raw =
                            b"HTTP/1.1 103 Early Hints\r\nLink: </pre>; rel=preload\r\n\r\n"
                                .to_vec();
                        raw.extend_from_slice(&http_resp(
                            "302 Found",
                            &[
                                ("Location", "/cdn/w1"),
                                ("X-Repo-Commit", target),
                                ("X-Linked-Etag", &w1_h),
                            ],
                            &[],
                        ));
                        return MockReply::Raw(raw);
                    }
                    for (fname, body) in [
                        ("config.json", &cfg_b),
                        ("tokenizer.json", &tok_b),
                        ("tokenizer_config.json", &tok_cfg_b),
                    ] {
                        if method == "GET" && path.ends_with(&format!("/{c1}/{fname}")) {
                            let mut raw = b"HTTP/1.1 103 Early Hints\r\n\r\n".to_vec();
                            raw.extend_from_slice(&http_resp(
                                "200 OK",
                                &[("X-Repo-Commit", c1)],
                                body,
                            ));
                            return MockReply::Raw(raw);
                        }
                    }
                    if method == "GET" && path.ends_with(&format!("/{c1}/model.safetensors")) {
                        return MockReply::Raw(http_resp(
                            "302 Found",
                            &[
                                ("Location", "/cdn/w1"),
                                ("X-Repo-Commit", c1),
                                ("X-Linked-Etag", &w1_h),
                            ],
                            &[],
                        ));
                    }
                    if method == "GET" && path == "/cdn/w1" {
                        return MockReply::Raw(http_resp("200 OK", &[], &w1_b));
                    }
                    MockReply::Raw(http_resp("404 Not Found", &[], b""))
                }
                "oversize_head_hdr" => {
                    let big = "x".repeat(MAX_HTTP_HEADERS_BYTES + 128);
                    MockReply::Raw(http_resp("200 OK", &[("X-Pad", &big)], &[]))
                }
                "oversize_get_hdr" => {
                    if method == "HEAD" {
                        MockReply::Raw(http_resp(
                            "200 OK",
                            &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_h)],
                            &[],
                        ))
                    } else {
                        let big = "x".repeat(MAX_HTTP_HEADERS_BYTES + 128);
                        MockReply::Raw(http_resp("200 OK", &[("X-Pad", &big)], &cfg_b))
                    }
                }
                "get_timeout" => {
                    if method == "HEAD" {
                        MockReply::Raw(http_resp(
                            "200 OK",
                            &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_h)],
                            &[],
                        ))
                    } else {
                        MockReply::Slow(
                            Duration::from_millis(600),
                            http_resp("200 OK", &[("X-Repo-Commit", c1)], &cfg_b),
                        )
                    }
                }
                "two_block_commit_conflict" => {
                    if method == "HEAD" {
                        MockReply::Raw(http_resp(
                            "200 OK",
                            &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_h)],
                            &[],
                        ))
                    } else if path.ends_with("/config.json") {
                        MockReply::Raw(http_resp(
                            "302 Found",
                            &[("Location", "/hop2/cfg"), ("X-Repo-Commit", c1)],
                            &[],
                        ))
                    } else {
                        MockReply::Raw(http_resp("200 OK", &[("X-Repo-Commit", c2)], &cfg_b))
                    }
                }
                "two_block_etag_conflict" => {
                    if method == "HEAD" {
                        MockReply::Raw(http_resp(
                            "200 OK",
                            &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_h)],
                            &[],
                        ))
                    } else if path.ends_with("/config.json") {
                        MockReply::Raw(http_resp(
                            "302 Found",
                            &[
                                ("Location", "/hop2/cfg"),
                                ("X-Repo-Commit", c1),
                                ("X-Linked-Etag", &w1_h),
                            ],
                            &[],
                        ))
                    } else {
                        MockReply::Raw(http_resp(
                            "200 OK",
                            &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w2_h)],
                            &cfg_b,
                        ))
                    }
                }
                _ => MockReply::Raw(http_resp("404 Not Found", &[], b"")),
            }
        }))?;

        let dir = tempfile::tempdir()?;
        let res = intermediate_with(
            dir.path(),
            &srv.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0000010",
            Some(w1_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(10),
            true,
            &TestHooks::default(),
        )
        .await?;
        assert_eq!(res.resolved.commit, c1);
        assert!(branch_moved.load(Ordering::SeqCst));
        let ordered = srv.recorded();
        let expected_seq = vec![
            (
                "HEAD".to_string(),
                "/allenai/olmicro-275m-base/resolve/stage1-step0000010/model.safetensors"
                    .to_string(),
            ),
            (
                "GET".to_string(),
                format!("/allenai/olmicro-275m-base/resolve/{c1}/config.json"),
            ),
            (
                "GET".to_string(),
                format!("/allenai/olmicro-275m-base/resolve/{c1}/tokenizer.json"),
            ),
            (
                "GET".to_string(),
                format!("/allenai/olmicro-275m-base/resolve/{c1}/tokenizer_config.json"),
            ),
            (
                "GET".to_string(),
                format!("/allenai/olmicro-275m-base/resolve/{c1}/model.safetensors"),
            ),
            ("GET".to_string(), "/cdn/w1".to_string()),
        ];
        assert_eq!(ordered, expected_seq);

        for (fault, dl, needle) in [
            ("oversize_head_hdr", Duration::from_secs(10), "exceeded"),
            ("oversize_get_hdr", Duration::from_secs(10), "exceeded"),
            ("get_timeout", Duration::from_millis(200), "timed out"),
            (
                "two_block_commit_conflict",
                Duration::from_secs(10),
                "X-Repo-Commit",
            ),
            (
                "two_block_etag_conflict",
                Duration::from_secs(10),
                "X-Linked-Etag",
            ),
        ] {
            *mode.lock().unwrap() = fault;
            let td = tempfile::tempdir()?;
            let err = intermediate_with(
                td.path(),
                &srv.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                c1,
                Some(w1_sha),
                FetchLimits::DEFAULT,
                dl,
                true,
                &TestHooks::default(),
            )
            .await
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(needle),
                "fault {fault} expected error containing {needle:?}, got: {msg}"
            );
        }
        // Verify P2.1 retry classifier edge cases directly:
        // (a) HTTP 503 with non-allowlisted curl exit 23 is Fatal (never retried),
        // (b) allowlisted curl exit 52 after a 302 redirect is Transient,
        // (c) truncated GET with conflicting X-Repo-Commit across redirect blocks is Fatal (no retry!).
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            let status_23 = std::process::ExitStatus::from_raw(23 << 8);
            assert!(matches!(
                classify_failed_curl(
                    "download",
                    status_23,
                    b"HTTP/1.1 503 Service Unavailable\r\n\r\n",
                    Some(c1),
                    None
                ),
                HttpOpError::Fatal(_)
            ));
            let status_52 = std::process::ExitStatus::from_raw(52 << 8);
            assert!(matches!(
                classify_failed_curl(
                    "download",
                    status_52,
                    format!("HTTP/1.1 302 Found\r\nLocation: /cdn\r\nX-Repo-Commit: {c1}\r\n\r\n")
                        .as_bytes(),
                    Some(c1),
                    None,
                ),
                HttpOpError::Transient(_)
            ));
        }
        {
            let trunc_conflict_srv = MockServer::start(Box::new(move |_method, path, n| {
                if path != "/cdn" {
                    return MockReply::Raw(http_resp(
                        "302 Found",
                        &[("Location", "/cdn"), ("X-Repo-Commit", c1)],
                        &[],
                    ));
                }
                if n == 1 {
                    return MockReply::Raw(
                        format!(
                            "HTTP/1.1 200 OK\r\nX-Repo-Commit: {c2}\r\nContent-Length: 20\r\nConnection: close\r\n\r\nok"
                        )
                        .into_bytes(),
                    );
                }
                MockReply::Raw(http_resp("200 OK", &[("X-Repo-Commit", c1)], b"ok"))
            }))?;
            let td = tempfile::tempdir()?;
            let url = build_asset_url(&trunc_conflict_srv.origin, c1, WEIGHTS_FILENAME)?;
            let err = fetch_get_with_retries(
                td.path(),
                &url,
                c1,
                None,
                1024,
                Instant::now() + Duration::from_secs(10),
                true,
            )
            .await
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("X-Repo-Commit"),
                "truncated conflicting GET must fail with X-Repo-Commit, got: {err:#}"
            );
            assert_eq!(
                trunc_conflict_srv.recorded().len(),
                2,
                "truncated conflicting GET must NOT retry (expected 1 origin + 1 redirect hop)"
            );
        }

        // Verify exact ordered request sequence & faults above completed.
        Ok(())
    }

    /// Scenario: Feed positional JSON arrays, wrong ref/commit/digest fields, duplicate/missing
    /// keys to manifest verification, and trigger a local tokenizer ABI mismatch.
    /// Guarantees: Non-object and tampered manifests are rejected fail-closed and local ABI
    /// mismatch errors identify both the asset filename and the resolved commit.
    #[tokio::test]
    async fn intermediate_manifest_validation_and_local_abi_diagnostics() -> Result<()> {
        let pipe = tiny_pipeline()?;
        let cfg_bytes = b"{\"arch\":\"tiny-v1\"}".to_vec();
        let tok_bytes = b"{\"tok\":\"tiny-v1\"}".to_vec();
        let tok_cfg_bytes = b"{\"tok_cfg\":\"tiny-v1\"}".to_vec();
        let abi_pins = AbiPins {
            config: Sha256::digest(&cfg_bytes).into(),
            tokenizer: Sha256::digest(&tok_bytes).into(),
            tokenizer_config: Sha256::digest(&tok_cfg_bytes).into(),
        };
        let abi_verify = move |name: &str, mut f: File| -> Result<()> {
            let mut b = Vec::new();
            f.read_to_end(&mut b)?;
            let got: Digest = Sha256::digest(&b).into();
            let exp = match name {
                "config.json" => abi_pins.config,
                "tokenizer.json" => abi_pins.tokenizer,
                "tokenizer_config.json" => abi_pins.tokenizer_config,
                _ => bail!("unknown asset {name}"),
            };
            ensure!(got == exp, "{name} ABI digest mismatch");
            Ok(())
        };

        let c1 = "1111111111111111111111111111111111111111";
        let (w1_bytes, w1_sha) = make_tiny_weights(0.5);
        let w1_hex = format_hex_digest(&w1_sha);
        let resolved = Resolved {
            commit: c1.to_string(),
            weights_sha256: w1_sha,
        };
        let expected = CheckpointManifestV1::build("stage1-step0000010", &resolved, abi_pins);

        // Complete manifest corruption matrix including positional JSON array (P2.2),
        // wrong-ref, wrong-commit, wrong-weights-digest, wrong-config-digest, duplicate field,
        // missing field, unknown field, wrong version, and oversize > 4 KiB.
        let dir = tempfile::tempdir()?;
        let mp = dir.path().join("manifest.json");
        let array_manifest = serde_json::to_vec(&serde_json::json!([
            expected.version,
            expected.repo,
            expected.requested_revision,
            expected.resolved_commit,
            expected.weights_sha256,
            expected.config_sha256,
            expected.tokenizer_sha256,
            expected.tokenizer_config_sha256,
        ]))?;
        let mut wrong_ref = expected.clone();
        wrong_ref.requested_revision = "stage1-step0000999".into();
        let mut wrong_commit = expected.clone();
        wrong_commit.resolved_commit = "2222222222222222222222222222222222222222".into();
        let mut wrong_weights = expected.clone();
        wrong_weights.weights_sha256 = "00".repeat(32);
        let mut wrong_cfg = expected.clone();
        wrong_cfg.config_sha256 = "00".repeat(32);
        let dup_field = format!(
            r#"{{"version":1,"version":1,"repo":"{}","requested_revision":"{}","resolved_commit":"{}","weights_sha256":"{}","config_sha256":"{}","tokenizer_sha256":"{}","tokenizer_config_sha256":"{}"}}"#,
            expected.repo,
            expected.requested_revision,
            expected.resolved_commit,
            expected.weights_sha256,
            expected.config_sha256,
            expected.tokenizer_sha256,
            expected.tokenizer_config_sha256,
        )
        .into_bytes();
        let missing_field = format!(
            r#"{{"version":1,"repo":"{}","requested_revision":"{}","resolved_commit":"{}","weights_sha256":"{}","config_sha256":"{}","tokenizer_sha256":"{}"}}"#,
            expected.repo,
            expected.requested_revision,
            expected.resolved_commit,
            expected.weights_sha256,
            expected.config_sha256,
            expected.tokenizer_sha256,
        )
        .into_bytes();

        for (label, raw) in [
            ("json_array", array_manifest),
            ("wrong_ref", serde_json::to_vec(&wrong_ref)?),
            ("wrong_commit", serde_json::to_vec(&wrong_commit)?),
            ("wrong_weights_sha", serde_json::to_vec(&wrong_weights)?),
            ("wrong_config_sha", serde_json::to_vec(&wrong_cfg)?),
            ("duplicate_field", dup_field),
            ("missing_field", missing_field),
        ] {
            fs::write(&mp, &raw)?;
            assert!(
                read_and_verify_manifest(&mp, &expected).is_err(),
                "manifest case {label} must be rejected"
            );
        }

        // Local ABI mismatch diagnostic must include BOTH `resolved.commit` and asset name (P2.4).
        let cfg_b = cfg_bytes.clone();
        let tok_b = tok_bytes.clone();
        let tok_cfg_b = tok_cfg_bytes.clone();
        let w1_b = w1_bytes.clone();
        let srv = MockServer::start(Box::new(move |method, path, _n| {
            let body: &[u8] = if method == "HEAD" {
                &[]
            } else if path.ends_with("/config.json") {
                &cfg_b
            } else if path.ends_with("/tokenizer.json") {
                &tok_b
            } else if path.ends_with("/tokenizer_config.json") {
                &tok_cfg_b
            } else {
                &w1_b
            };
            MockReply::Raw(http_resp(
                "200 OK",
                &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_hex)],
                body,
            ))
        }))?;
        let local_bad_dir = tempfile::tempdir()?;
        fs::write(local_bad_dir.path().join("config.json"), &cfg_bytes)?;
        fs::write(local_bad_dir.path().join("tokenizer.json"), b"corrupt-tok")?;
        let err = intermediate_with(
            local_bad_dir.path(),
            &srv.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            c1,
            Some(w1_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(10),
            true,
            &TestHooks::default(),
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.json") && msg.contains(c1),
            "local ABI error must report both asset name and resolved commit {c1}, got: {msg}"
        );
        Ok(())
    }

    /// Scenario: Inject directory sync failures on manifest publication and parent/ancestor creation
    /// (both via hook and real Unix `chmod 0o300`, including `denied/new/../../model`) and inject
    /// competing invalid winners before all five real publication targets plus pre-manifest abort.
    /// Guarantees: Retries keep failing until directory sync succeeds, invalid winners are never
    /// clobbered, orphan weights recover without re-downloading, and zero temp files leak.
    #[tokio::test]
    async fn intermediate_publication_sync_durability_and_real_invalid_winners() -> Result<()> {
        let pipe = tiny_pipeline()?;
        let cfg_bytes = b"{\"arch\":\"tiny-v1\"}".to_vec();
        let tok_bytes = b"{\"tok\":\"tiny-v1\"}".to_vec();
        let tok_cfg_bytes = b"{\"tok_cfg\":\"tiny-v1\"}".to_vec();
        let abi_pins = AbiPins {
            config: Sha256::digest(&cfg_bytes).into(),
            tokenizer: Sha256::digest(&tok_bytes).into(),
            tokenizer_config: Sha256::digest(&tok_cfg_bytes).into(),
        };
        let abi_verify = move |name: &str, mut f: File| -> Result<()> {
            let mut b = Vec::new();
            f.read_to_end(&mut b)?;
            let got: Digest = Sha256::digest(&b).into();
            let exp = match name {
                "config.json" => abi_pins.config,
                "tokenizer.json" => abi_pins.tokenizer,
                "tokenizer_config.json" => abi_pins.tokenizer_config,
                _ => bail!("unknown asset {name}"),
            };
            ensure!(got == exp, "{name} ABI digest mismatch");
            Ok(())
        };

        let c1 = "1111111111111111111111111111111111111111";
        let (w1_bytes, w1_sha) = make_tiny_weights(0.5);
        let (alt_bytes, _) = make_tiny_weights(9.5);
        let w1_hex = format_hex_digest(&w1_sha);
        let cfg_b = cfg_bytes.clone();
        let tok_b = tok_bytes.clone();
        let tok_cfg_b = tok_cfg_bytes.clone();
        let w1_b = w1_bytes.clone();
        let srv = MockServer::start(Box::new(move |method, path, _n| {
            let body: &[u8] = if method == "HEAD" {
                &[]
            } else if path.ends_with("/config.json") {
                &cfg_b
            } else if path.ends_with("/tokenizer.json") {
                &tok_b
            } else if path.ends_with("/tokenizer_config.json") {
                &tok_cfg_b
            } else {
                &w1_b
            };
            MockReply::Raw(http_resp(
                "200 OK",
                &[("X-Repo-Commit", c1), ("X-Linked-Etag", &w1_hex)],
                body,
            ))
        }))?;

        // 1. P1.1: Inject failure at the final manifest directory sync. First fetch must fail
        //    reporting durability uncertain. Retrying while sync still fails must STILL fail!
        //    Once sync succeeds, retry succeeds with sync_dir actually called (> 0 times) and
        //    without re-downloading weights!
        let sync_dir_root = tempfile::tempdir()?;
        let nested_model_dir = sync_dir_root.path().join("a").join("b").join("model");
        let fail_manifest_sync = Arc::new(AtomicBool::new(true));
        let sync_calls = Arc::new(AtomicUsize::new(0));
        let synced_parents = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
        let fms = fail_manifest_sync.clone();
        let sc = sync_calls.clone();
        let sp = synced_parents.clone();
        let sync_hook = move |dir: &Path, published: &Path| -> Result<()> {
            sc.fetch_add(1, Ordering::SeqCst);
            sp.lock().unwrap().push(dir.to_path_buf());
            if fms.load(Ordering::SeqCst)
                && published.extension().and_then(|e| e.to_str()) == Some("json")
                && published
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    == Some("checkpoints")
            {
                bail!("injected EIO on manifest dir sync");
            }
            Ok(())
        };
        let hooks = TestHooks {
            before_publish: None,
            on_sync_dir: Some(&sync_hook),
        };
        let err1 = intermediate_with(
            &nested_model_dir,
            &srv.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0000010",
            Some(w1_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(10),
            true,
            &hooks,
        )
        .await
        .unwrap_err();
        let msg1 = format!("{err1:#}");
        assert!(msg1.contains("durability uncertain"), "got: {msg1}");
        // Verify every newly created nested ancestor parent was synced!
        {
            let parents = synced_parents.lock().unwrap();
            assert!(parents.contains(&sync_dir_root.path().to_path_buf()));
            assert!(parents.contains(&sync_dir_root.path().join("a")));
            assert!(parents.contains(&sync_dir_root.path().join("a").join("b")));
        }

        // Retry while manifest sync STILL fails -> must NOT become a silent cache-hit success!
        let calls_before_retry_fail = sync_calls.load(Ordering::SeqCst);
        assert!(
            intermediate_with(
                &nested_model_dir,
                &srv.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                "stage1-step0000010",
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
                true,
                &hooks,
            )
            .await
            .is_err(),
            "cache hit must still fail if final dir sync fails"
        );
        assert!(sync_calls.load(Ordering::SeqCst) > calls_before_retry_fail);

        // Now clear injected sync fault -> retry succeeds AND invokes sync_dir, skipping weights GET!
        fail_manifest_sync.store(false, Ordering::SeqCst);
        let calls_before_ok = sync_calls.load(Ordering::SeqCst);
        let reqs_before_ok = srv.recorded().len();
        let ok = intermediate_with(
            &nested_model_dir,
            &srv.origin,
            &pipe,
            abi_pins,
            None,
            abi_verify,
            "stage1-step0000010",
            Some(w1_sha),
            FetchLimits::DEFAULT,
            Duration::from_secs(10),
            true,
            &hooks,
        )
        .await?;
        assert!(ok.manifest_path.is_file());
        assert!(
            sync_calls.load(Ordering::SeqCst) > calls_before_ok,
            "cache-hit retry must synchronize directories before reporting success"
        );
        assert!(
            !srv.recorded()[reqs_before_ok..]
                .iter()
                .any(|(m, p)| m == "GET" && p.ends_with("model.safetensors")),
            "retry after sync failure must skip weights GET"
        );

        // 1b. P1.1 parent & ancestor directory creation sync durability on retry:
        //     Inject a persistent parent sync fault for BOTH single-level (`model`) AND nested
        //     (`new/sub/model`) creation. Attempt 1 fails after creating the directory; attempt 2
        //     with the fault STILL active MUST ALSO FAIL (never silently publishing manifest);
        //     attempt 3 once the fault clears MUST succeed!
        for (rel_target, fail_parent_rel) in [
            ("model", ""),
            ("nested/model", "nested"),
            ("new/sub/model", ""),
            ("a/b/c", "a"),
        ] {
            let td = tempfile::tempdir()?;
            let target = td.path().join(rel_target);
            let fail_parent = if fail_parent_rel.is_empty() {
                td.path().to_path_buf()
            } else {
                td.path().join(fail_parent_rel)
            };
            let fault_active = Arc::new(AtomicBool::new(true));
            let fa = fault_active.clone();
            let fp = fail_parent.clone();
            let p_hook = move |dir: &Path, _published: &Path| -> Result<()> {
                if fa.load(Ordering::SeqCst) && dir == fp {
                    bail!("injected persistent parent sync fault on {}", dir.display());
                }
                Ok(())
            };
            let p_hooks = TestHooks {
                before_publish: None,
                on_sync_dir: Some(&p_hook),
            };
            assert!(
                intermediate_with(
                    &target,
                    &srv.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0000010",
                    Some(w1_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(10),
                    true,
                    &p_hooks,
                )
                .await
                .is_err(),
                "{rel_target} attempt 1 must fail when parent sync fails"
            );
            assert!(
                intermediate_with(
                    &target,
                    &srv.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0000010",
                    Some(w1_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(10),
                    true,
                    &p_hooks,
                )
                .await
                .is_err(),
                "{rel_target} attempt 2 with fault still active MUST STILL FAIL"
            );
            fault_active.store(false, Ordering::SeqCst);
            let ok3 = intermediate_with(
                &target,
                &srv.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                "stage1-step0000010",
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
                true,
                &p_hooks,
            )
            .await?;
            assert!(ok3.manifest_path.is_file());
        }

        // 1c. Real Unix production error path (no sync hook): chmod 0o300 on a parent/ancestor
        //     of an absolute path allows mkdir inside it but fails `File::open(parent)` during
        //     `sync_dir`. Both attempt 1 AND attempt 2 MUST fail with "durability uncertain"
        //     until permissions are restored (0o700), at which point attempt 3 succeeds!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for (rel_target, fail_parent_rel) in [
                ("model", ""),
                ("nested/model", "nested"),
                ("new/sub/model", ""),
                ("a/b/c", "a"),
                ("denied/new/../../model", "denied"),
            ] {
                let td = tempfile::tempdir()?;
                let fail_parent = if fail_parent_rel.is_empty() {
                    td.path().to_path_buf()
                } else {
                    let p = td.path().join(fail_parent_rel);
                    fs::create_dir_all(&p)?;
                    p
                };
                let target = td.path().join(rel_target);
                fs::set_permissions(&fail_parent, fs::Permissions::from_mode(0o300))?;
                let res1 = intermediate_with(
                    &target,
                    &srv.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0000010",
                    Some(w1_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(10),
                    true,
                    &TestHooks::default(),
                )
                .await;
                let res2 = intermediate_with(
                    &target,
                    &srv.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0000010",
                    Some(w1_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(10),
                    true,
                    &TestHooks::default(),
                )
                .await;
                fs::set_permissions(&fail_parent, fs::Permissions::from_mode(0o700))?;

                let err1 = res1.expect_err("attempt 1 with 0o300 ancestor must fail");
                let err2 = res2.expect_err("attempt 2 with 0o300 ancestor must STILL fail");
                assert!(
                    format!("{err1:#}").contains("durability uncertain"),
                    "{rel_target} attempt 1 unexpected error: {err1:#}"
                );
                assert!(
                    format!("{err2:#}").contains("durability uncertain"),
                    "{rel_target} attempt 2 unexpected error: {err2:#}"
                );

                let ok3 = intermediate_with(
                    &target,
                    &srv.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0000010",
                    Some(w1_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(10),
                    true,
                    &TestHooks::default(),
                )
                .await?;
                assert!(ok3.manifest_path.is_file());
            }
        }

        // 2. P2.6: Inject real competing invalid winners immediately before EACH of the 5 real
        //    publication points (config.json, tokenizer.json, tokenizer_config.json, weights,
        //    manifest) AND interruption immediately before manifest publish + retry without
        //    weights GET, verifying unchanged sentinel base, preserved winners, and zero temp leaks!
        for stage in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "weights",
            "manifest",
            "abort_before_manifest",
        ] {
            let td = tempfile::tempdir()?;
            let root = td.path().join("model");
            fs::create_dir(&root)?;
            let base = root.join("model.safetensors");
            fs::write(&base, b"SENTINEL-BASE")?;
            let cp = root.join("checkpoints");
            let weights_p = cp.join(format!("{c1}.safetensors"));
            let req_hash = format_hex_digest(&Sha256::digest(b"stage1-step0000010").into());
            let manifest_p = cp.join(format!("{c1}.{req_hash}.json"));
            let bad_winner = if stage == "weights" {
                alt_bytes.clone()
            } else {
                b"{\"corrupt\":\"winner\"}".to_vec()
            };
            let target_p = match stage {
                "weights" => weights_p.clone(),
                "manifest" | "abort_before_manifest" => manifest_p.clone(),
                _ => root.join(stage),
            };
            let bw_c = bad_winner.clone();
            let before_hook = move |label: &str, path: &Path| -> Result<()> {
                if stage == "abort_before_manifest" && label == "manifest" {
                    bail!("injected crash before manifest publish");
                }
                if label == stage {
                    fs::write(path, &bw_c)?;
                }
                Ok(())
            };
            let fail_hooks = TestHooks {
                before_publish: Some(&before_hook),
                on_sync_dir: None,
            };
            let err = intermediate_with(
                &root,
                &srv.origin,
                &pipe,
                abi_pins,
                None,
                abi_verify,
                "stage1-step0000010",
                Some(w1_sha),
                FetchLimits::DEFAULT,
                Duration::from_secs(10),
                true,
                &fail_hooks,
            )
            .await
            .unwrap_err();
            let _ = err;
            assert_eq!(fs::read(&base)?, b"SENTINEL-BASE");
            if stage == "abort_before_manifest" {
                assert!(!manifest_p.exists());
                assert!(weights_p.is_file());
                let before_reqs = srv.recorded().len();
                let healed = intermediate_with(
                    &root,
                    &srv.origin,
                    &pipe,
                    abi_pins,
                    None,
                    abi_verify,
                    "stage1-step0000010",
                    Some(w1_sha),
                    FetchLimits::DEFAULT,
                    Duration::from_secs(10),
                    true,
                    &TestHooks::default(),
                )
                .await?;
                assert!(healed.manifest_path.is_file());
                assert!(
                    !srv.recorded()[before_reqs..]
                        .iter()
                        .any(|(m, p)| m == "GET" && p.ends_with("model.safetensors"))
                );
            } else {
                assert_eq!(
                    fs::read(&target_p)?,
                    bad_winner,
                    "invalid winner at {stage} must never be clobbered"
                );
            }
            // Zero leaked temporary files in either `root` or `checkpoints`!
            for dir_check in [&root, &cp] {
                if dir_check.exists() {
                    for entry in fs::read_dir(dir_check)? {
                        let p = entry?.path();
                        assert!(
                            p == base
                                || p == cp
                                || p == weights_p
                                || p == manifest_p
                                || ABI_ASSETS.iter().any(|n| p == root.join(n)),
                            "stage {stage} leaked unexpected temp file {}",
                            p.display()
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

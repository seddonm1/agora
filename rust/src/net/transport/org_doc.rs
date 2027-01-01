//! Production [`Organization`](super::io::Organization) and
//! [`ObserverOrg`](super::io::ObserverOrg) adapter backed by `iroh-docs` and `iroh-blobs`.
//!
//! Uses `iroh-docs` range-based set reconciliation and per-author Ed25519 signatures
//! over a shared namespace derived from [`Invite::key`](super::Invite::key), feeding
//! validated entries into the pure Sans-I/O [`BanTable`](crate::net::protocol::sentinel::BanTable),
//! [`WorkLedger`](crate::net::protocol::ledger::WorkLedger), and
//! [`ObserverDirectory`](crate::net::protocol::observer::ObserverDirectory) state machines.
//!
//! Key schema (each entry is cryptographically signed by its author `EndpointId`):
//! - `ban/<hex(target)>` -> postcard [`Accusation`]
//! - `receipt/<hex(run_id)>/<stage>/<round>/<hex(group_id)>/<start>-<end>` -> postcard [`WorkReceipt`]
//! - `attest/<hex(run_id)>/<stage>/<round>/<hex(group_id)>/<hex(reducer)>` -> postcard [`ReceiptAttestation`]
//! - `observer/<hex(peer)>` -> postcard [`ObserverRecordV1`]
//! - `pipeline/<hex(peer)>` -> postcard [`PipelineRecordV1`]
//! - `quarantine/<hex(corpus)>/<shard>/<row>` -> 81-byte canonical postcard `QuarantineVoteV1`

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use futures_util::{Stream, StreamExt};
use iroh::EndpointId;
use iroh_blobs::Hash;
use iroh_docs::{
    Author, AuthorId, Capability, ContentStatus, Entry, NamespaceSecret,
    api::Doc,
    engine::LiveEvent,
    protocol::Docs,
    store::{DownloadPolicy, FilterKind, Query},
};
use iroh_tickets::endpoint::EndpointTicket;
use serde::{Deserialize, Serialize};
use tokio::{
    io::AsyncReadExt,
    sync::{mpsc, oneshot, watch},
    time::{self, Instant},
};
use tokio_util::bytes::Bytes;
use tokio_util::sync::CancellationToken;

use super::org_store::{
    LEGAL_ROW_ENVELOPE, MAX_DOC_ROWS, OfflineDocRow, OfflineDocStream, OrgStateGuard,
};
use crate::{
    data::{CorpusId, DocumentCoordinate},
    net::protocol::{
        PeerId,
        ledger::{ReceiptAttestation, WorkReceipt},
        observer::{
            DocOrder, MAX_DIRECTORY_ENTRIES, MAX_OBSERVER_ENTRY_BYTES, ObserverFact,
            ObserverRecordV1, decode_observer, encode_observer, observer_key, parse_observer_key,
        },
        pipeline_directory::{
            MAX_PIPELINE_DIRECTORY_ENTRIES, MAX_PIPELINE_ENTRY_BYTES, PipelineFact,
            PipelineRecordV1, decode_pipeline_record, encode_pipeline_record, parse_pipeline_key,
            pipeline_key,
        },
        quarantine::QuarantineVote,
        sentinel::Accusation,
    },
};

/// Maximum accepted blob size for any org-doc entry (guards against memory abuse).
pub(super) const MAX_ORG_ENTRY_BYTES: u64 = MAX_OBSERVER_ENTRY_BYTES as u64;
/// Exact canonical wire size of `QuarantineVoteV1` (`1 + 32 + 32 + 8 + 8 = 81` bytes).
pub(super) const QUARANTINE_ENTRY_BYTES: usize = 81;
/// Maximum canonical byte length of `quarantine/<64-hex>/<u64>/<u64>` (`11 + 64 + 1 + 20 + 1 + 20 = 117`).
pub(super) const MAX_QUARANTINE_KEY_BYTES: usize = 117;
const QUARANTINE_WIRE_VERSION: u8 = 1;
const MAX_PENDING_ENTRIES: usize = 512;
const MAX_DEDUP_ENTRIES: usize = 4096;

/// Canonical fixed-size adapter DTO for `quarantine/<corpus>/<shard>/<row>` entries (ADR 011 §11.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct QuarantineVoteV1 {
    version: u8,
    voter: PeerId,
    corpus_id: CorpusId,
    shard_idx_le: [u8; 8],
    physical_row_le: [u8; 8],
}

/// Decoded, author- and key-verified organization fact ready for Sans-I/O ingestion.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum OrgFact {
    Ban(Accusation),
    Receipt(WorkReceipt),
    Attestation(ReceiptAttestation),
    Observer(Box<ObserverFact>),
    Pipeline(Box<PipelineFact>),
    Quarantine(QuarantineVote),
}

/// Outbound write command handled by [`run_org_doc`].
pub(super) enum OrgWrite {
    /// Best-effort write for ban/receipt/attestation keys.
    FireAndForget(Vec<u8>, Vec<u8>),
    /// Acknowledged latest-value publication for `observer/<local>` returning its [`DocOrder`].
    Observer {
        key: Vec<u8>,
        value: Vec<u8>,
        reply: oneshot::Sender<Result<DocOrder>>,
    },
    /// Acknowledged latest-value publication for `pipeline/<local>` returning its [`DocOrder`].
    Pipeline {
        key: Vec<u8>,
        value: Vec<u8>,
        reply: oneshot::Sender<Result<DocOrder>>,
    },
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Canonical `iroh-docs` key for a ban accusation against `target`.
pub(super) fn ban_key(target: &PeerId) -> Vec<u8> {
    format!("ban/{}", hex_encode(target)).into_bytes()
}

/// Canonical `iroh-docs` key for a reducer's post-SENTINEL [`WorkReceipt`].
pub(super) fn receipt_key(r: &WorkReceipt) -> Vec<u8> {
    format!(
        "receipt/{}/{}/{}/{}/{}-{}",
        hex_encode(&r.run_id),
        r.stage_id,
        r.round,
        hex_encode(&r.group_id),
        r.chunk_start,
        r.chunk_end
    )
    .into_bytes()
}

/// Canonical `iroh-docs` key for a receiver's [`ReceiptAttestation`].
pub(super) fn attest_key(a: &ReceiptAttestation) -> Vec<u8> {
    format!(
        "attest/{}/{}/{}/{}/{}",
        hex_encode(&a.run_id),
        a.stage_id,
        a.round,
        hex_encode(&a.group_id),
        hex_encode(&a.reducer)
    )
    .into_bytes()
}

/// Canonical `iroh-docs` key for a document quarantine vote (`quarantine/<corpus>/<shard>/<row>`).
pub(super) fn quarantine_key(corpus_id: &CorpusId, shard_idx: u64, physical_row: u64) -> Vec<u8> {
    format!(
        "quarantine/{}/{shard_idx}/{physical_row}",
        hex_encode(corpus_id)
    )
    .into_bytes()
}

fn decode_hex_32(s: &str) -> Result<[u8; 32]> {
    let bytes = s.as_bytes();
    ensure!(
        is_lower_hex(bytes, 64),
        "expected 64 lowercase hex characters"
    );
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = match bytes[2 * i] {
            b'0'..=b'9' => bytes[2 * i] - b'0',
            b'a'..=b'f' => bytes[2 * i] - b'a' + 10,
            _ => unreachable!(),
        };
        let lo = match bytes[2 * i + 1] {
            b'0'..=b'9' => bytes[2 * i + 1] - b'0',
            b'a'..=b'f' => bytes[2 * i + 1] - b'a' + 10,
            _ => unreachable!(),
        };
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

/// Strictly parses a canonical `quarantine/<64-hex>/<u64>/<u64>` key.
pub(super) fn parse_quarantine_key(key: &[u8]) -> Result<(CorpusId, DocumentCoordinate)> {
    ensure!(
        key.len() <= MAX_QUARANTINE_KEY_BYTES,
        "quarantine key exceeds {MAX_QUARANTINE_KEY_BYTES} bytes"
    );
    let s = std::str::from_utf8(key).context("quarantine key is not valid utf-8")?;
    let mut parts = s.split('/');
    let (Some("quarantine"), Some(corpus_s), Some(shard_s), Some(row_s), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        bail!("invalid quarantine key structure");
    };
    let corpus_id = decode_hex_32(corpus_s)?;
    let shard_idx = parse_canonical_u64(shard_s).context("noncanonical quarantine shard index")?;
    let physical_row = parse_canonical_u64(row_s).context("noncanonical quarantine row index")?;
    Ok((
        corpus_id,
        DocumentCoordinate {
            shard_idx,
            physical_row,
        },
    ))
}

/// Encodes a [`QuarantineVote`] into `(key, 81-byte canonical postcard)` for `iroh-docs`.
pub(super) fn encode_quarantine(vote: &QuarantineVote) -> Result<(Vec<u8>, Vec<u8>)> {
    let dto = QuarantineVoteV1 {
        version: QUARANTINE_WIRE_VERSION,
        voter: vote.voter,
        corpus_id: vote.corpus_id,
        shard_idx_le: vote.shard_idx.to_le_bytes(),
        physical_row_le: vote.physical_row.to_le_bytes(),
    };
    let value = postcard::to_allocvec(&dto)?;
    ensure!(
        value.len() == QUARANTINE_ENTRY_BYTES,
        "quarantine vote encoded length {} != {QUARANTINE_ENTRY_BYTES}",
        value.len()
    );
    let key = quarantine_key(&vote.corpus_id, vote.shard_idx, vote.physical_row);
    ensure!(
        key.len() <= MAX_QUARANTINE_KEY_BYTES,
        "quarantine key length {} exceeds {MAX_QUARANTINE_KEY_BYTES}",
        key.len()
    );
    Ok((key, value))
}

/// Shared 6-prefix download policy installed on BOTH memory and persistent org docs (ADR 011 §11.3).
fn org_download_policy() -> DownloadPolicy {
    DownloadPolicy::NothingExcept(vec![
        FilterKind::Prefix(Bytes::from_static(b"ban/")),
        FilterKind::Prefix(Bytes::from_static(b"receipt/")),
        FilterKind::Prefix(Bytes::from_static(b"attest/")),
        FilterKind::Prefix(Bytes::from_static(b"observer/")),
        FilterKind::Prefix(Bytes::from_static(b"pipeline/")),
        FilterKind::Prefix(Bytes::from_static(b"quarantine/")),
    ])
}

/// Encodes an [`Accusation`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_ban(acc: &Accusation) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((ban_key(&acc.target), postcard::to_allocvec(acc)?))
}

/// Encodes a [`WorkReceipt`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_receipt(receipt: &WorkReceipt) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((receipt_key(receipt), postcard::to_allocvec(receipt)?))
}

/// Encodes a [`ReceiptAttestation`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_attestation(att: &ReceiptAttestation) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((attest_key(att), postcard::to_allocvec(att)?))
}

/// Encodes an [`ObserverRecordV1`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_observer_entry(record: &ObserverRecordV1) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((observer_key(&record.peer), encode_observer(record)?))
}

/// Encodes a [`PipelineRecordV1`] into `(key, value)` for `iroh-docs`.
pub(super) fn encode_pipeline_entry(record: &PipelineRecordV1) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((pipeline_key(&record.peer), encode_pipeline_record(record)?))
}

/// Validates an online pipeline record's embedded `EndpointTicket` against its peer identity
/// and the local endpoint's relay/loopback scope policy.
pub(super) fn validate_pipeline_ticket(
    record: &PipelineRecordV1,
    allow_relay: bool,
) -> Result<Option<iroh::EndpointAddr>> {
    if !record.online {
        return Ok(None);
    }
    let text = std::str::from_utf8(&record.address)?;
    ensure!(!text.contains("agora4."), "pipeline ticket contains invite");
    let ticket: EndpointTicket = text.parse()?;
    let canonical = ticket.to_string();
    ensure!(
        canonical.as_bytes() == record.address.as_slice(),
        "noncanonical pipeline EndpointTicket"
    );
    let addr = ticket.endpoint_addr().clone();
    ensure!(
        *addr.id.as_bytes() == record.peer,
        "pipeline ticket EndpointId disagrees with record peer"
    );
    super::Invite {
        key: [0; 32],
        seeds: vec![addr.clone()],
    }
    .validate_scope(allow_relay)?;
    Ok(Some(addr))
}

/// Validates a serving observer's embedded `EndpointTicket` against its peer identity
/// and the local endpoint's relay/loopback scope policy.
pub(super) fn validate_observer_ticket(
    record: &ObserverRecordV1,
    allow_relay: bool,
) -> Result<Option<iroh::EndpointAddr>> {
    if !record.serving {
        return Ok(None);
    }
    let text = std::str::from_utf8(&record.address)?;
    ensure!(!text.contains("agora4."), "observer ticket contains invite");
    let ticket: EndpointTicket = text.parse()?;
    let canonical = ticket.to_string();
    ensure!(
        canonical.as_bytes() == record.address.as_slice(),
        "noncanonical observer EndpointTicket"
    );
    let addr = ticket.endpoint_addr().clone();
    ensure!(
        *addr.id.as_bytes() == record.peer,
        "observer ticket EndpointId disagrees with record peer"
    );
    super::Invite {
        key: [0; 32],
        seeds: vec![addr.clone()],
    }
    .validate_scope(allow_relay)?;
    Ok(Some(addr))
}

/// Pure decoder verifying size cap, key schema, trailing bytes, and cryptographic
/// author binding (`entry.author() == payload author`) before Sans-I/O ingestion.
pub(super) fn decode_org_entry_with_order(
    author: &PeerId,
    key: &[u8],
    value: &[u8],
    order: DocOrder,
    allow_relay: bool,
) -> Option<OrgFact> {
    if value.len() as u64 > MAX_ORG_ENTRY_BYTES {
        return None;
    }
    if key.starts_with(b"ban/") {
        let (acc, rest) = postcard::take_from_bytes::<Accusation>(value).ok()?;
        if !rest.is_empty() || !acc.is_valid() || &acc.accuser != author {
            return None;
        }
        if key != ban_key(&acc.target).as_slice() {
            return None;
        }
        Some(OrgFact::Ban(acc))
    } else if key.starts_with(b"receipt/") {
        let (receipt, rest) = postcard::take_from_bytes::<WorkReceipt>(value).ok()?;
        if !rest.is_empty() || !receipt.is_valid() || &receipt.issuer != author {
            return None;
        }
        if key != receipt_key(&receipt).as_slice() {
            return None;
        }
        Some(OrgFact::Receipt(receipt))
    } else if key.starts_with(b"attest/") {
        let (att, rest) = postcard::take_from_bytes::<ReceiptAttestation>(value).ok()?;
        if !rest.is_empty() || !att.is_valid() || &att.attester != author {
            return None;
        }
        if key != attest_key(&att).as_slice() {
            return None;
        }
        Some(OrgFact::Attestation(att))
    } else if key.starts_with(b"observer/") {
        let key_peer = parse_observer_key(key).ok()?;
        if &key_peer != author {
            return None;
        }
        let record = decode_observer(value).ok()?;
        if &record.peer != author {
            return None;
        }
        if validate_observer_ticket(&record, allow_relay).is_err() {
            return None;
        }
        Some(OrgFact::Observer(Box::new(ObserverFact { order, record })))
    } else if key.starts_with(b"pipeline/") {
        let key_peer = parse_pipeline_key(key).ok()?;
        if &key_peer != author {
            return None;
        }
        let record = decode_pipeline_record(value).ok()?;
        if &record.peer != author {
            return None;
        }
        if validate_pipeline_ticket(&record, allow_relay).is_err() {
            return None;
        }
        Some(OrgFact::Pipeline(Box::new(PipelineFact { order, record })))
    } else if key.starts_with(b"quarantine/") {
        let _ = parse_quarantine_key(key).ok()?;
        if value.len() != QUARANTINE_ENTRY_BYTES {
            return None;
        }
        let (dto, rest) = postcard::take_from_bytes::<QuarantineVoteV1>(value).ok()?;
        if !rest.is_empty() || dto.version != QUARANTINE_WIRE_VERSION || &dto.voter != author {
            return None;
        }
        let shard_idx = u64::from_le_bytes(dto.shard_idx_le);
        let physical_row = u64::from_le_bytes(dto.physical_row_le);
        let vote = QuarantineVote {
            voter: dto.voter,
            corpus_id: dto.corpus_id,
            shard_idx,
            physical_row,
        };
        let (expected_key, expected_value) = encode_quarantine(&vote).ok()?;
        if key != expected_key.as_slice() || value != expected_value.as_slice() {
            return None;
        }
        Some(OrgFact::Quarantine(vote))
    } else {
        None
    }
}

/// Convenience wrapper for unit tests that do not test `observer/` ordering.
#[cfg(test)]
pub(super) fn decode_org_entry(author: &PeerId, key: &[u8], value: &[u8]) -> Option<OrgFact> {
    decode_org_entry_with_order(
        author,
        key,
        value,
        DocOrder {
            timestamp_us: 0,
            content_hash: [0; 32],
        },
        false,
    )
}

/// Opens the shared org document namespace derived from `invite_key`, imports
/// the local endpoint's Ed25519 key as its `iroh-docs` author, and configures
/// prefix-scoped download policy.
pub(super) async fn open_org_doc(
    docs: &Docs,
    secret_key: &[u8; 32],
    invite_key: &[u8; 32],
    initial_peers: Vec<iroh::EndpointAddr>,
) -> Result<(
    Doc,
    AuthorId,
    impl futures_util::Stream<Item = Result<LiveEvent>> + Send + Unpin + 'static,
)> {
    let author = Author::from_bytes(secret_key);
    let author_id = author.id();
    docs.author_import(author).await?;

    let ns_bytes = blake3::derive_key("agora-v4 org-doc-namespace", invite_key);
    let ns_secret = NamespaceSecret::from_bytes(&ns_bytes);
    let doc = docs.import_namespace(Capability::Write(ns_secret)).await?;
    doc.set_download_policy(org_download_policy()).await?;

    // Subscribe BEFORE starting sync so zero live/reconciliation events can be missed.
    let events = doc.subscribe().await?;
    doc.start_sync(initial_peers).await?;
    Ok((doc, author_id, events))
}

fn entry_order(entry: &Entry) -> DocOrder {
    DocOrder {
        timestamp_us: entry.timestamp(),
        content_hash: *entry.content_hash().as_bytes(),
    }
}

async fn read_bounded_blob(
    blobs: &iroh_blobs::api::Store,
    hash: Hash,
    expected_len: u64,
    max_bytes: u64,
) -> Option<Vec<u8>> {
    if expected_len > max_bytes {
        return None;
    }
    // Stream at most max_bytes + 1 bytes instead of unbounded get_bytes (P0.10, P2-5).
    let mut reader = blobs.blobs().reader(hash).take(max_bytes + 1);
    let mut bytes = Vec::with_capacity(expected_len as usize);
    reader.read_to_end(&mut bytes).await.ok()?;
    if bytes.len() as u64 != expected_len || bytes.len() as u64 > max_bytes {
        return None;
    }
    if iroh_blobs::Hash::new(&bytes) != hash {
        return None;
    }
    Some(bytes)
}

fn record_observer_order(
    observer_orders: &mut BTreeMap<PeerId, DocOrder>,
    peer: PeerId,
    order: DocOrder,
    pinned: Option<PeerId>,
) {
    observer_orders.insert(peer, order);
    let max_len = MAX_DIRECTORY_ENTRIES + usize::from(pinned.is_some());
    while observer_orders.len() > max_len {
        let victim = observer_orders
            .keys()
            .rev()
            .find(|&&k| Some(k) != pinned)
            .copied();
        let Some(highest) = victim else { break };
        observer_orders.remove(&highest);
    }
}

fn record_pipeline_order(
    pipeline_orders: &mut BTreeMap<PeerId, DocOrder>,
    peer: PeerId,
    order: DocOrder,
) {
    pipeline_orders.insert(peer, order);
    while pipeline_orders.len() > MAX_PIPELINE_DIRECTORY_ENTRIES {
        if let Some(&highest) = pipeline_orders.keys().next_back() {
            pipeline_orders.remove(&highest);
        } else {
            break;
        }
    }
}

async fn ingest_entry(
    inner: &super::TransportInner,
    blobs: &iroh_blobs::api::Store,
    ingested: &mut HashSet<(AuthorId, Vec<u8>, Hash)>,
    observer_orders: &mut BTreeMap<PeerId, DocOrder>,
    pipeline_orders: &mut BTreeMap<PeerId, DocOrder>,
    entry: &Entry,
) {
    let Some(cap) = is_admissible_key_and_size(entry) else {
        return;
    };
    let order = entry_order(entry);
    if entry.key().starts_with(b"observer/") {
        // Validate key and author binding BEFORE reading blob or updating order cache (P0.10).
        let author = *entry.author().as_bytes();
        if observer_orders
            .get(&author)
            .is_some_and(|prev| *prev >= order)
        {
            return;
        }
        let Some(bytes) =
            read_bounded_blob(blobs, entry.content_hash(), entry.content_len(), cap).await
        else {
            return;
        };
        // Advance order cache ONLY after complete payload & ticket validation succeeds (P0.10).
        if let Some(fact) =
            decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
        {
            record_observer_order(observer_orders, author, order, inner.pinned_observer());
            inner.apply_org_fact(fact);
        }
        return;
    }
    if entry.key().starts_with(b"pipeline/") {
        let author = *entry.author().as_bytes();
        if pipeline_orders
            .get(&author)
            .is_some_and(|prev| *prev >= order)
        {
            return;
        }
        // P2-5: Enforce the pipeline-specific 4 KiB cap BEFORE reading blob bytes!
        let Some(bytes) =
            read_bounded_blob(blobs, entry.content_hash(), entry.content_len(), cap).await
        else {
            return;
        };
        if let Some(fact) =
            decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
        {
            record_pipeline_order(pipeline_orders, author, order);
            inner.apply_org_fact(fact);
        }
        return;
    }
    let dedup_key = (entry.author(), entry.key().to_vec(), entry.content_hash());
    if ingested.contains(&dedup_key) {
        return;
    }
    let Some(bytes) =
        read_bounded_blob(blobs, entry.content_hash(), entry.content_len(), cap).await
    else {
        return;
    };
    if ingested.len() >= MAX_DEDUP_ENTRIES {
        ingested.clear();
    }
    ingested.insert(dedup_key);
    let author = *entry.author().as_bytes();
    if let Some(fact) =
        decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
    {
        inner.apply_org_fact(fact);
    }
}

async fn scan_doc(
    inner: &super::TransportInner,
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    ingested: &mut HashSet<(AuthorId, Vec<u8>, Hash)>,
    observer_orders: &mut BTreeMap<PeerId, DocOrder>,
    pipeline_orders: &mut BTreeMap<PeerId, DocOrder>,
) {
    let Ok(stream) = doc.get_many(Query::all()).await else {
        return;
    };
    tokio::pin!(stream);
    while let Some(Ok(entry)) = stream.next().await {
        ingest_entry(
            inner,
            blobs,
            ingested,
            observer_orders,
            pipeline_orders,
            &entry,
        )
        .await;
    }
}

fn is_lower_hex(bytes: &[u8], expected_len: usize) -> bool {
    bytes.len() == expected_len && bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_canonical_u16(s: &str) -> bool {
    s.parse::<u16>().ok().is_some_and(|v| v.to_string() == s)
}

fn is_canonical_u32(s: &str) -> Option<u32> {
    let v = s.parse::<u32>().ok()?;
    (v.to_string() == s).then_some(v)
}

fn parse_canonical_u64(s: &str) -> Option<u64> {
    let v = s.parse::<u64>().ok()?;
    (v.to_string() == s).then_some(v)
}

fn is_canonical_u64(s: &str) -> bool {
    parse_canonical_u64(s).is_some()
}

fn is_valid_receipt_key(key: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(key) else {
        return false;
    };
    let mut parts = s.split('/');
    let (Some("receipt"), Some(run), Some(stage), Some(round), Some(group), Some(range), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    if !is_lower_hex(run.as_bytes(), 64)
        || !is_canonical_u16(stage)
        || !is_canonical_u64(round)
        || !is_lower_hex(group.as_bytes(), 32)
    {
        return false;
    }
    let Some((start_s, end_s)) = range.split_once('-') else {
        return false;
    };
    let (Some(start), Some(end)) = (is_canonical_u32(start_s), is_canonical_u32(end_s)) else {
        return false;
    };
    start < end
}

fn is_valid_attest_key(key: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(key) else {
        return false;
    };
    let mut parts = s.split('/');
    let (Some("attest"), Some(run), Some(stage), Some(round), Some(group), Some(reducer), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    is_lower_hex(run.as_bytes(), 64)
        && is_canonical_u16(stage)
        && is_canonical_u64(round)
        && is_lower_hex(group.as_bytes(), 32)
        && is_lower_hex(reducer.as_bytes(), 64)
}

fn is_admissible_key_and_size(entry: &Entry) -> Option<u64> {
    if entry.is_empty() || entry.content_len() == 0 {
        return None;
    }
    let key = entry.key();
    let len = entry.content_len();
    if key.starts_with(b"ban/") {
        if is_lower_hex(&key[4..], 64) && len <= MAX_ORG_ENTRY_BYTES {
            Some(MAX_ORG_ENTRY_BYTES)
        } else {
            None
        }
    } else if key.starts_with(b"receipt/") {
        if key.len() <= 256 && is_valid_receipt_key(key) && len <= MAX_ORG_ENTRY_BYTES {
            Some(MAX_ORG_ENTRY_BYTES)
        } else {
            None
        }
    } else if key.starts_with(b"attest/") {
        if key.len() <= 256 && is_valid_attest_key(key) && len <= MAX_ORG_ENTRY_BYTES {
            Some(MAX_ORG_ENTRY_BYTES)
        } else {
            None
        }
    } else if key.starts_with(b"observer/") {
        let author = *entry.author().as_bytes();
        if parse_observer_key(key).ok() == Some(author) && len <= MAX_ORG_ENTRY_BYTES {
            Some(MAX_ORG_ENTRY_BYTES)
        } else {
            None
        }
    } else if key.starts_with(b"pipeline/") {
        let author = *entry.author().as_bytes();
        if parse_pipeline_key(key).ok() == Some(author) && len <= MAX_PIPELINE_ENTRY_BYTES as u64 {
            Some(MAX_PIPELINE_ENTRY_BYTES as u64)
        } else {
            None
        }
    } else if key.starts_with(b"quarantine/") {
        if key.len() <= MAX_QUARANTINE_KEY_BYTES
            && len == QUARANTINE_ENTRY_BYTES as u64
            && parse_quarantine_key(key).is_ok()
        {
            Some(QUARANTINE_ENTRY_BYTES as u64)
        } else {
            None
        }
    } else {
        None
    }
}

fn safe_entry_id(entry: &Entry) -> String {
    format!(
        "author={}, key={}, hash={}",
        hex_encode(entry.author().as_bytes()),
        String::from_utf8_lossy(entry.key()),
        entry.content_hash()
    )
}

enum BlobReadOutcome {
    Bytes(Vec<u8>),
    MissingOrPartial(String),
    Corrupt(String),
    IoError(anyhow::Error),
}

async fn read_bounded_blob_checked(
    blobs: &iroh_blobs::api::Store,
    hash: Hash,
    expected_len: u64,
    max_bytes: u64,
) -> BlobReadOutcome {
    if expected_len == 0 || expected_len > max_bytes {
        return BlobReadOutcome::Corrupt(format!(
            "declared blob length {expected_len} out of bounds 1..={max_bytes}"
        ));
    }
    match blobs.blobs().status(hash).await {
        Ok(iroh_blobs::api::blobs::BlobStatus::Complete { size }) => {
            if size != expected_len || size > max_bytes {
                return BlobReadOutcome::Corrupt(format!(
                    "complete blob size {size} != declared {expected_len} (max {max_bytes})"
                ));
            }
        }
        Ok(iroh_blobs::api::blobs::BlobStatus::NotFound) => {
            return BlobReadOutcome::MissingOrPartial("blob not found in store".to_string());
        }
        Ok(iroh_blobs::api::blobs::BlobStatus::Partial { size }) => {
            return BlobReadOutcome::MissingOrPartial(format!(
                "blob only partially stored ({size:?} / {expected_len} bytes)"
            ));
        }
        Err(e) => return BlobReadOutcome::IoError(anyhow::Error::from(e)),
    }
    let mut reader = blobs.blobs().reader(hash).take(max_bytes + 1);
    let mut bytes = Vec::with_capacity((expected_len as usize).min(max_bytes as usize));
    if let Err(e) = reader.read_to_end(&mut bytes).await {
        return BlobReadOutcome::IoError(anyhow::Error::from(e));
    }
    if bytes.len() as u64 != expected_len || bytes.len() as u64 > max_bytes {
        return BlobReadOutcome::Corrupt(format!(
            "blob length {} != declared {expected_len}",
            bytes.len()
        ));
    }
    if iroh_blobs::Hash::new(&bytes) != hash {
        return BlobReadOutcome::Corrupt("blob BLAKE3 hash mismatch".to_string());
    }
    BlobReadOutcome::Bytes(bytes)
}

/// Shared caches passed from offline startup hydration straight into `run_org_doc_persistent`.
pub(super) struct OrgDriverCaches {
    pub(super) ingested: HashSet<(AuthorId, Vec<u8>, Hash)>,
    pub(super) observer_orders: BTreeMap<PeerId, DocOrder>,
    pub(super) pipeline_orders: BTreeMap<PeerId, DocOrder>,
    /// Dedicated local-author tracking exempt from the 512-entry peer cache eviction (P0-10).
    pub(super) local_peer: PeerId,
    pub(super) local_incarnation: u64,
    pub(super) local_observer_order: Option<DocOrder>,
    pub(super) local_pipeline_order: Option<DocOrder>,
    pub(super) local_observer_desired: Option<ObserverRecordV1>,
    pub(super) local_pipeline_desired: Option<PipelineRecordV1>,
}

impl OrgDriverCaches {
    pub(super) fn new(local_peer: PeerId, local_incarnation: u64) -> Self {
        Self {
            ingested: HashSet::new(),
            observer_orders: BTreeMap::new(),
            pipeline_orders: BTreeMap::new(),
            local_peer,
            local_incarnation,
            local_observer_order: None,
            local_pipeline_order: None,
            local_observer_desired: None,
            local_pipeline_desired: None,
        }
    }
}

/// Starting monotonic sequence/epoch floors returned after withdrawing obsolete local service rows.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StartupServiceFloors {
    pub(crate) observer_seq: u64,
    pub(crate) pipeline_seq: u64,
    pub(crate) pipeline_epoch: u64,
}

/// Prior local service rows observed during offline hydration (retained even if ticket scope
/// changed between restarts so valid offline withdrawals can always be built, ADR 010).
#[derive(Default)]
pub(super) struct PriorLocalService {
    pub(super) observer: Option<(DocOrder, ObserverRecordV1)>,
    pub(super) pipeline: Option<(DocOrder, PipelineRecordV1)>,
}

/// Explicit indirect blob pin registry wired into the single `FsStore` GC protection
/// callback alongside `iroh-docs`'s `ProtectCallbackHandler` (ADR 012 §11.3).
///
/// Explicitly pins:
/// - Latest **2** complete signed checkpoint snapshots (manifest + all pages),
/// - Any in-flight staged checkpoint snapshot being verified/installed,
/// - Published `ReceiptUnit3` indirect blobs tagged by epoch until covered & compacted,
/// - Pending `fraud3` proof-set blobs until covered by a verified signed checkpoint,
/// - Ref-counted active reader pins held via RAII [`BlobPinGuard`].
#[derive(Default)]
pub(crate) struct ProtectedBlobPins {
    inner: std::sync::Mutex<ProtectedBlobPinState>,
}

#[derive(Default)]
struct ProtectedBlobPinState {
    snapshots: [Option<Vec<Hash>>; 2],
    staged_snapshot: Option<Vec<Hash>>,
    published_units: HashMap<Hash, u64>,
    pending_proofs: std::collections::BTreeSet<Hash>,
    active_readers: HashMap<Hash, usize>,
}

/// RAII active-reader pin releasing its blob hash reference automatically on drop.
pub struct BlobPinGuard {
    pins: Arc<ProtectedBlobPins>,
    hash: Hash,
}

impl Drop for BlobPinGuard {
    fn drop(&mut self) {
        let mut st = self.pins.inner.lock().unwrap();
        if let Some(count) = st.active_readers.get_mut(&self.hash) {
            if *count <= 1 {
                st.active_readers.remove(&self.hash);
            } else {
                *count -= 1;
            }
        }
    }
}

impl ProtectedBlobPins {
    /// Installs the hashes for the latest two complete signed snapshots (current and optional
    /// previous), clearing any staged snapshot pins atomically.
    pub(crate) fn install_snapshots(&self, current: Vec<Hash>, previous: Option<Vec<Hash>>) {
        let mut st = self.inner.lock().unwrap();
        st.snapshots = [Some(current), previous];
        st.staged_snapshot = None;
    }

    /// Pins an in-flight staged snapshot (manifest + pages) while downloading/verifying.
    pub(crate) fn set_staged_snapshot(&self, hashes: Vec<Hash>) {
        self.inner.lock().unwrap().staged_snapshot = Some(hashes);
    }

    /// Clears the in-flight staged snapshot pins (e.g., on abort or after install).
    pub(crate) fn clear_staged_snapshot(&self) {
        self.inner.lock().unwrap().staged_snapshot = None;
    }

    /// Pins one published `ReceiptUnit3` blob hash for `epoch` until covered by a signed seal.
    pub(crate) fn pin_published_unit(&self, hash: Hash, epoch: u64) {
        let mut st = self.inner.lock().unwrap();
        st.published_units
            .entry(hash)
            .and_modify(|e| *e = (*e).max(epoch))
            .or_insert(epoch);
    }

    /// Releases ONLY published unit pins strictly covered by `closed_hours` (`epoch < closed_hours`).
    pub(crate) fn compact_covered_units(&self, closed_hours: u64) -> usize {
        let mut st = self.inner.lock().unwrap();
        let before = st.published_units.len();
        st.published_units.retain(|_, epoch| *epoch >= closed_hours);
        before.saturating_sub(st.published_units.len())
    }

    /// Pins a pending `fraud3` proof-set blob hash.
    pub(crate) fn pin_pending_proof(&self, hash: Hash) {
        self.inner.lock().unwrap().pending_proofs.insert(hash);
    }

    /// Replaces the set of active pending `fraud3` proof-set blob hashes.
    pub(crate) fn replace_pending_proofs(&self, hashes: std::collections::BTreeSet<Hash>) {
        self.inner.lock().unwrap().pending_proofs = hashes;
    }

    /// Acquires a ref-counted active-reader pin for `hash` released automatically on drop.
    pub(crate) fn pin_active_reader(self: &Arc<Self>, hash: Hash) -> BlobPinGuard {
        let mut st = self.inner.lock().unwrap();
        *st.active_readers.entry(hash).or_insert(0) += 1;
        drop(st);
        BlobPinGuard {
            pins: self.clone(),
            hash,
        }
    }

    /// Inserts all explicitly tagged indirect hashes into `live` during a GC protection pass.
    pub(crate) fn insert_all_into(&self, live: &mut HashSet<Hash>) {
        let st = self.inner.lock().unwrap();
        for slot in st.snapshots.iter().flatten() {
            for &h in slot {
                live.insert(h);
            }
        }
        if let Some(ref staged) = st.staged_snapshot {
            for &h in staged {
                live.insert(h);
            }
        }
        for &h in st.published_units.keys() {
            live.insert(h);
        }
        for &h in &st.pending_proofs {
            live.insert(h);
        }
        for &h in st.active_readers.keys() {
            live.insert(h);
        }
    }

    /// Returns total distinct pinned indirect blob hashes currently protected.
    pub(crate) fn distinct_pinned_count(&self) -> usize {
        let mut set = HashSet::new();
        self.insert_all_into(&mut set);
        set.len()
    }
}

/// Consolidated production health snapshot for a persistent org-doc replica (ADR 010, P1-11).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PersistentOrgHealth {
    /// Last counted document rows (including deletion markers).
    pub row_count: usize,
    /// Last measured state directory usage in bytes.
    pub used_bytes: u64,
    /// Enforced quota or live volume budget in bytes.
    pub budget_bytes: u64,
    /// True when usage reached or exceeded 80% of `budget_bytes`.
    pub warn_80: bool,
    /// True when usage reached or exceeded 90% of `budget_bytes`.
    pub stop_90: bool,
    /// Count of skipped unknown, oversized, or semantically invalid remote entries.
    pub skipped_invalid: u64,
    /// Count of writes rejected due to full bounded write queue (`try_send`).
    pub rejected_writes: u64,
    /// Count of failed local writes.
    pub failed_writes: u64,
    /// Count of GC protection failures/aborts.
    pub protect_failures: u64,
    /// Count of completed protected GC cycles observed on `FsStore`.
    pub gc_cycles: u64,
    /// Unix timestamp (ms) of the last completed persistent repair scan (0 if none yet).
    pub last_scan_unix_ms: u64,
    /// True when endpoint and relay admission are currently open.
    pub admitting: bool,
    /// True when physical rows exceeded the §11.3 legal envelope (`73,730`).
    pub envelope_alert: bool,
    /// True when remote Docs sync is isolated due to unexplained row growth.
    pub sync_isolated: bool,
    /// True if the last repair scan failed (causing GC to abort fail-closed).
    pub scan_failed: bool,
}

/// Observable operational telemetry for a persistent org-doc replica (ADR 010 §Disk budget).
#[derive(Default)]
pub(super) struct PersistentOrgMetrics {
    pub(super) row_count: AtomicUsize,
    pub(super) used_bytes: AtomicU64,
    pub(super) budget_bytes: AtomicU64,
    pub(super) warn_80: AtomicBool,
    pub(super) stop_90: AtomicBool,
    pub(super) skipped_invalid: AtomicU64,
    pub(super) rejected_writes: AtomicU64,
    pub(super) failed_writes: AtomicU64,
    pub(super) protect_failures: AtomicU64,
    pub(super) gc_cycles: AtomicU64,
    pub(super) last_scan_unix_ms: AtomicU64,
    pub(super) envelope_alert: AtomicBool,
    pub(super) sync_isolated: Arc<AtomicBool>,
    pub(super) scan_failed: AtomicBool,
}

impl PersistentOrgMetrics {
    pub(super) fn record_disk_usage(&self, usage: super::org_store::DiskUsage) {
        self.used_bytes.store(usage.used_bytes, Ordering::Relaxed);
        self.budget_bytes
            .store(usage.budget_bytes, Ordering::Relaxed);
        self.warn_80.store(usage.warn_80, Ordering::Relaxed);
        self.stop_90.store(usage.stop_90, Ordering::Relaxed);
    }

    pub(super) fn record_row_count(&self, rows: usize) {
        self.row_count.store(rows, Ordering::Relaxed);
        if rows > LEGAL_ROW_ENVELOPE {
            self.envelope_alert.store(true, Ordering::Release);
            self.sync_isolated.store(true, Ordering::Release);
        }
    }

    pub(super) fn snapshot(&self, admitting: bool) -> PersistentOrgHealth {
        PersistentOrgHealth {
            row_count: self.row_count.load(Ordering::Relaxed),
            used_bytes: self.used_bytes.load(Ordering::Relaxed),
            budget_bytes: self.budget_bytes.load(Ordering::Relaxed),
            warn_80: self.warn_80.load(Ordering::Relaxed),
            stop_90: self.stop_90.load(Ordering::Relaxed),
            skipped_invalid: self.skipped_invalid.load(Ordering::Relaxed),
            rejected_writes: self.rejected_writes.load(Ordering::Relaxed),
            failed_writes: self.failed_writes.load(Ordering::Relaxed),
            protect_failures: self.protect_failures.load(Ordering::Relaxed),
            gc_cycles: self.gc_cycles.load(Ordering::Acquire),
            last_scan_unix_ms: self.last_scan_unix_ms.load(Ordering::Relaxed),
            admitting,
            envelope_alert: self.envelope_alert.load(Ordering::Acquire),
            sync_isolated: self.sync_isolated.load(Ordering::Acquire),
            scan_failed: self.scan_failed.load(Ordering::Acquire),
        }
    }
}

/// Folds a single verified entry during offline hydration or pre-admission reconciliation
/// without accumulating unbounded metadata in memory (ADR 010, P0-16).
#[allow(clippy::too_many_arguments)]
async fn hydrate_one_entry_offline(
    entry: &Entry,
    blobs: &iroh_blobs::api::Store,
    internet: bool,
    pinned_observer: Option<PeerId>,
    local_peer: PeerId,
    org: &mut super::OrgState,
    caches: &mut OrgDriverCaches,
    metrics: &PersistentOrgMetrics,
    prior_local: &mut PriorLocalService,
) -> Result<()> {
    let Some(cap) = is_admissible_key_and_size(entry) else {
        metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    };
    let order = entry_order(entry);
    let author = *entry.author().as_bytes();
    let bytes = match read_bounded_blob_checked(
        blobs,
        entry.content_hash(),
        entry.content_len(),
        cap,
    )
    .await
    {
        BlobReadOutcome::Bytes(b) => b,
        BlobReadOutcome::MissingOrPartial(msg) => {
            bail!(
                "startup hydration failed closed: missing/partial blob for admissible org entry ({}; {msg})",
                safe_entry_id(entry)
            );
        }
        BlobReadOutcome::Corrupt(msg) => {
            bail!(
                "startup hydration failed closed: corrupt blob for org entry ({}; {msg})",
                safe_entry_id(entry)
            );
        }
        BlobReadOutcome::IoError(err) => {
            return Err(err.context(format!(
                "startup hydration failed reading blob store ({})",
                safe_entry_id(entry)
            )));
        }
    };

    // Track prior local observer/pipeline rows even if ticket scope changed between restarts.
    if entry.key().starts_with(b"observer/") && author == local_peer {
        if let Ok(rec) = decode_observer(&bytes)
            && rec.peer == local_peer
            && prior_local
                .observer
                .as_ref()
                .is_none_or(|(prev_o, _)| order > *prev_o)
        {
            prior_local.observer = Some((order, rec));
        }
        if caches.local_observer_order.is_none_or(|prev| order > prev) {
            caches.local_observer_order = Some(order);
        }
    } else if entry.key().starts_with(b"pipeline/")
        && author == local_peer
        && let Ok(rec) = decode_pipeline_record(&bytes)
        && rec.peer == local_peer
    {
        if prior_local
            .pipeline
            .as_ref()
            .is_none_or(|(prev_o, _)| order > *prev_o)
        {
            prior_local.pipeline = Some((order, rec));
        }
        if caches.local_pipeline_order.is_none_or(|prev| order > prev) {
            caches.local_pipeline_order = Some(order);
        }
    }

    let Some(fact) = decode_org_entry_with_order(&author, entry.key(), &bytes, order, internet)
    else {
        metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    };

    match fact {
        OrgFact::Ban(acc) => {
            let dedup = (entry.author(), entry.key().to_vec(), entry.content_hash());
            if caches.ingested.len() >= MAX_DEDUP_ENTRIES {
                caches.ingested.clear();
            }
            caches.ingested.insert(dedup);
            // Recompute bans strictly via observe() — NEVER call accuse() during replay!
            let _ = org.bans.observe(&acc);
        }
        OrgFact::Receipt(receipt) => {
            let dedup = (entry.author(), entry.key().to_vec(), entry.content_hash());
            if caches.ingested.len() >= MAX_DEDUP_ENTRIES {
                caches.ingested.clear();
            }
            caches.ingested.insert(dedup);
            org.ledger.observe_receipt(receipt);
        }
        OrgFact::Attestation(att) => {
            let dedup = (entry.author(), entry.key().to_vec(), entry.content_hash());
            if caches.ingested.len() >= MAX_DEDUP_ENTRIES {
                caches.ingested.clear();
            }
            caches.ingested.insert(dedup);
            org.ledger.observe_attestation(att);
        }
        OrgFact::Observer(obs) => {
            if caches
                .observer_orders
                .get(&author)
                .is_some_and(|prev| *prev >= order)
            {
                return Ok(());
            }
            record_observer_order(&mut caches.observer_orders, author, order, pinned_observer);
            org.observers.observe_at(*obs, None);
            // Only track replayed order for peers actually retained in the bounded directory (P0-16)!
            if org.observers.get(&author).is_some() {
                org.replayed_observer_orders
                    .entry(author)
                    .and_modify(|prev| {
                        if order > *prev {
                            *prev = order;
                        }
                    })
                    .or_insert(order);
            }
            org.replayed_observer_orders
                .retain(|p, _| org.observers.get(p).is_some());
        }
        OrgFact::Pipeline(pf) => {
            if caches
                .pipeline_orders
                .get(&author)
                .is_some_and(|prev| *prev >= order)
            {
                return Ok(());
            }
            record_pipeline_order(&mut caches.pipeline_orders, author, order);
            let _ = org.pipelines.observe_at_with_invalidated(*pf, None);
            if org.pipelines.get(&author).is_some() {
                org.replayed_pipeline_orders
                    .entry(author)
                    .and_modify(|prev| {
                        if order > *prev {
                            *prev = order;
                        }
                    })
                    .or_insert(order);
            }
            org.replayed_pipeline_orders
                .retain(|p, _| org.pipelines.get(p).is_some());
        }
        OrgFact::Quarantine(vote) => {
            let dedup = (entry.author(), entry.key().to_vec(), entry.content_hash());
            if caches.ingested.len() >= MAX_DEDUP_ENTRIES {
                caches.ingested.clear();
            }
            caches.ingested.insert(dedup);
            let _ = org.quarantine.observe(vote);
        }
    }
    Ok(())
}

/// Streams verified `docs/docs.redb` rows directly into private [`super::OrgState`] and
/// [`OrgDriverCaches`] BEFORE opening network sockets or admission (ADR 010, P0-04, P0-16).
///
/// Guarantees the blocking `DocsStore` producer is joined on both normal completion and error!
#[allow(clippy::too_many_arguments)]
pub(super) async fn hydrate_stream_offline(
    mut stream: OfflineDocStream,
    blobs: &iroh_blobs::api::Store,
    internet: bool,
    pinned_observer: Option<PeerId>,
    local_peer: PeerId,
    org: &mut super::OrgState,
    caches: &mut OrgDriverCaches,
    metrics: &PersistentOrgMetrics,
) -> Result<PriorLocalService> {
    let mut prior_local = PriorLocalService::default();
    let mut total_rows = 0usize;
    let mut fold_err: Option<anyhow::Error> = None;

    while let Some(item) = stream.next_row().await {
        match item {
            Ok(OfflineDocRow::DeletionMarker) => {
                total_rows += 1;
                if total_rows >= MAX_DOC_ROWS {
                    metrics.row_count.store(total_rows, Ordering::Relaxed);
                    fold_err = Some(anyhow::anyhow!(
                        "persisted docs store reached row limit ({MAX_DOC_ROWS} rows)"
                    ));
                    break;
                }
            }
            Ok(OfflineDocRow::Entry(entry)) => {
                total_rows += 1;
                if total_rows >= MAX_DOC_ROWS {
                    metrics.row_count.store(total_rows, Ordering::Relaxed);
                    fold_err = Some(anyhow::anyhow!(
                        "persisted docs store reached row limit ({MAX_DOC_ROWS} rows)"
                    ));
                    break;
                }
                if let Err(e) = hydrate_one_entry_offline(
                    &entry,
                    blobs,
                    internet,
                    pinned_observer,
                    local_peer,
                    org,
                    caches,
                    metrics,
                    &mut prior_local,
                )
                .await
                {
                    fold_err = Some(e);
                    break;
                }
            }
            Err(e) => {
                fold_err = Some(e);
                break;
            }
        }
    }

    // Always join the blocking producer cleanly before returning so DocsStore is dropped!
    let prod_res = stream.finish(fold_err.is_some()).await;
    if let Some(err) = fold_err {
        return Err(err);
    }
    prod_res?;
    metrics.row_count.store(total_rows, Ordering::Relaxed);
    Ok(prior_local)
}

/// Bounded event pump state allowing `doc.set_bytes` / `doc.leave` / `flush` to execute
/// without deadlocking on `iroh-docs`'s bounded subscription channel (P0-01).
#[derive(Default)]
pub(super) struct EventPumpState {
    pending_complete: VecDeque<Entry>,
    pending_hashes: HashMap<Hash, Vec<Entry>>,
    pending_total: usize,
    pending_overflow: bool,
    needs_scan: bool,
    events_err: Option<anyhow::Error>,
    events_closed: bool,
}

impl EventPumpState {
    fn push_event(&mut self, item: Option<Result<LiveEvent>>, draining: bool) {
        match item {
            Some(Ok(LiveEvent::InsertLocal { .. }))
            | Some(Ok(LiveEvent::NeighborUp(_)))
            | Some(Ok(LiveEvent::NeighborDown(_))) => {}
            Some(Ok(LiveEvent::InsertRemote {
                entry,
                content_status,
                ..
            })) => {
                if is_admissible_key_and_size(&entry).is_none() {
                    return;
                }
                if content_status == ContentStatus::Complete {
                    if self.pending_complete.len() < MAX_PENDING_ENTRIES {
                        self.pending_complete.push_back(entry);
                    } else {
                        self.pending_overflow = true;
                        self.needs_scan = true;
                    }
                } else if self.pending_total < MAX_PENDING_ENTRIES {
                    self.pending_total += 1;
                    self.pending_hashes
                        .entry(entry.content_hash())
                        .or_default()
                        .push(entry);
                } else {
                    self.pending_overflow = true;
                    self.needs_scan = true;
                }
            }
            Some(Ok(LiveEvent::ContentReady { hash })) => {
                if let Some(entries) = self.pending_hashes.remove(&hash) {
                    self.pending_total = self.pending_total.saturating_sub(entries.len());
                    for entry in entries {
                        if self.pending_complete.len() < MAX_PENDING_ENTRIES {
                            self.pending_complete.push_back(entry);
                        } else {
                            self.pending_overflow = true;
                            self.needs_scan = true;
                        }
                    }
                    if self.pending_overflow {
                        self.needs_scan = true;
                    }
                } else {
                    self.needs_scan = true;
                }
            }
            Some(Ok(LiveEvent::PendingContentReady | LiveEvent::SyncFinished(_))) => {
                self.needs_scan = true;
            }
            Some(Err(e)) => {
                self.events_closed = true;
                if self.events_err.is_none() {
                    self.events_err = Some(e.context("persistent iroh-docs subscription error"));
                }
            }
            None => {
                self.events_closed = true;
                if !draining && self.events_err.is_none() {
                    self.events_err = Some(anyhow::anyhow!(
                        "persistent iroh-docs subscription closed unexpectedly"
                    ));
                }
            }
        }
    }
}

/// Polls `fut` to completion while continuously draining `events` so bounded `iroh-docs`
/// subscription channels can never backpressure local `doc.set_bytes()` calls (P0-01).
async fn await_while_pumping_events<F, T, E>(
    fut: F,
    events: &mut E,
    pump: &mut EventPumpState,
    draining: bool,
) -> T
where
    F: Future<Output = T>,
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    tokio::pin!(fut);
    loop {
        if pump.events_closed {
            return fut.await;
        }
        tokio::select! {
            biased;
            res = &mut fut => return res,
            maybe = events.next() => {
                pump.push_event(maybe, draining);
            }
        }
    }
}

/// Opens the persistent org document namespace WITHOUT starting sync yet (ADR 010 §Startup step 3).
///
/// Imports the author and write capability ONLY on a fresh directory; on reopen, requires
/// `docs.open(namespace_id)` to succeed without creating a new replica.
pub(super) async fn open_org_doc_persistent_no_sync(
    docs: &Docs,
    guard: &OrgStateGuard,
) -> Result<(
    Doc,
    AuthorId,
    impl futures_util::Stream<Item = Result<LiveEvent>> + Send + Unpin + 'static,
)> {
    let author = Author::from_bytes(&guard.endpoint_secret());
    let author_id = author.id();
    let doc = if guard.is_new() {
        docs.author_import(author).await?;
        let ns_secret = super::org_store::derive_namespace_secret(&guard.invite_key());
        docs.import_namespace(Capability::Write(ns_secret)).await?
    } else {
        docs.open(guard.namespace_id())
            .await?
            .context("persisted org namespace missing when opening Docs::persistent")?
    };

    doc.set_download_policy(org_download_policy()).await?;

    // Subscribe BEFORE starting sync so zero live/reconciliation events can be missed.
    let events = doc.subscribe().await?;
    Ok((doc, author_id, events))
}

/// Reconciles `doc.get_many(Query::all().include_empty())` BEFORE local withdrawal and BEFORE
/// enabling admission (ADR 010 §Startup step 3, P0-09), propagating all query/item/blob errors.
#[allow(clippy::too_many_arguments)]
pub(super) async fn reconcile_doc_initial<E>(
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    events: &mut E,
    pump: &mut EventPumpState,
    internet: bool,
    pinned_observer: Option<PeerId>,
    local_peer: PeerId,
    org: &mut super::OrgState,
    caches: &mut OrgDriverCaches,
    metrics: &PersistentOrgMetrics,
    prior_local: &mut PriorLocalService,
) -> Result<()>
where
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    let stream = await_while_pumping_events(
        doc.get_many(Query::all().include_empty()),
        events,
        pump,
        false,
    )
    .await
    .context("initial pre-admission reconcile query failed")?;
    tokio::pin!(stream);
    let mut rows = 0usize;
    while let Some(item) = await_while_pumping_events(stream.next(), events, pump, false).await {
        let entry = item.context("initial pre-admission reconcile item error")?;
        rows += 1;
        if rows >= MAX_DOC_ROWS {
            metrics.row_count.store(rows, Ordering::Relaxed);
            bail!(
                "persistent org-doc reached row limit ({MAX_DOC_ROWS} rows) during startup reconcile"
            );
        }
        if !entry.is_empty() {
            hydrate_one_entry_offline(
                &entry,
                blobs,
                internet,
                pinned_observer,
                local_peer,
                org,
                caches,
                metrics,
                prior_local,
            )
            .await?;
        }
    }
    metrics.row_count.store(rows, Ordering::Relaxed);
    let now_ms = unix_now_ms();
    metrics.last_scan_unix_ms.store(now_ms, Ordering::Relaxed);
    Ok(())
}

fn is_newer_entry_exists_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("newerentryexists") || msg.contains("newer entry")
}

#[allow(clippy::too_many_arguments)]
async fn publish_local_withdrawal_strict<E>(
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    events: &mut E,
    pump: &mut EventPumpState,
    author_id: AuthorId,
    key: &[u8],
    value: &[u8],
    prev_order: DocOrder,
    deadline: Instant,
) -> Result<DocOrder>
where
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    let expected_hash = iroh_blobs::Hash::new(value);
    let expected_len = value.len() as u64;
    let mut last_order = prev_order;

    // Retry boundedly when wall-clock rollback causes `InsertError::NewerEntryExists` or
    // leaves the older entry winning on readback (ADR 010, P1-01, P0-12).
    for attempt in 0..8u32 {
        if attempt > 0 {
            let backoff = Duration::from_millis(25 * u64::from(attempt));
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            time::sleep(backoff.min(rem)).await;
        }
        let set_res = await_while_pumping_events(
            doc.set_bytes(author_id, key.to_vec(), value.to_vec()),
            events,
            pump,
            false,
        )
        .await;
        match set_res {
            Ok(_) => {
                await_while_pumping_events(blobs.sync_db(), events, pump, false)
                    .await
                    .context("syncing FsStore after local withdrawal write")?;
                let entry = await_while_pumping_events(
                    doc.get_exact(author_id, key.to_vec(), false),
                    events,
                    pump,
                    false,
                )
                .await?
                .context("withdrawn local service entry missing on readback")?;
                let ord = entry_order(&entry);
                if entry.content_hash() == expected_hash
                    && entry.content_len() == expected_len
                    && ord > prev_order
                {
                    return Ok(ord);
                }
                last_order = ord;
            }
            Err(e) if is_newer_entry_exists_error(&e) => {
                if let Ok(Some(entry)) = await_while_pumping_events(
                    doc.get_exact(author_id, key.to_vec(), false),
                    events,
                    pump,
                    false,
                )
                .await
                {
                    last_order = entry_order(&entry);
                }
                continue;
            }
            Err(e) => return Err(e.context("publishing local service withdrawal")),
        }
    }
    bail!(
        "failed to supersede stale local service row (old order {:?} still wins over {:?}; check system clock)",
        prev_order,
        last_order
    )
}

/// Replaces any prior serving/online local `observer/<local>` or `pipeline/<local>` rows with
/// acknowledged offline values BEFORE sharing the replica (ADR 010 §Startup step 4).
#[allow(clippy::too_many_arguments)]
pub(super) async fn withdraw_obsolete_local_service<E>(
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    events: &mut E,
    pump: &mut EventPumpState,
    author_id: AuthorId,
    local_peer: PeerId,
    new_incarnation: u64,
    prior: &PriorLocalService,
    org: &mut super::OrgState,
    caches: &mut OrgDriverCaches,
    pinned_observer: Option<PeerId>,
    deadline: Instant,
) -> Result<StartupServiceFloors>
where
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    let mut floors = StartupServiceFloors::default();

    if let Some((prev_order, prev_rec)) = &prior.observer {
        floors.observer_seq = prev_rec.sequence;
        if prev_rec.serving {
            let next_seq = prev_rec
                .sequence
                .checked_add(1)
                .context("observer withdrawal sequence overflow")?;
            let mut off = prev_rec.clone();
            off.peer = local_peer;
            off.incarnation = new_incarnation;
            off.sequence = next_seq;
            off.serving = false;
            off.address.clear();
            off.snapshot = None;
            off.validate()?;
            let (key, value) = encode_observer_entry(&off)?;
            let new_order = publish_local_withdrawal_strict(
                doc,
                blobs,
                events,
                pump,
                author_id,
                &key,
                &value,
                *prev_order,
                deadline,
            )
            .await?;
            caches.local_observer_order = Some(new_order);
            caches.local_observer_desired = Some(off.clone());
            record_observer_order(
                &mut caches.observer_orders,
                local_peer,
                new_order,
                pinned_observer,
            );
            org.observers.observe_at(
                ObserverFact {
                    order: new_order,
                    record: off,
                },
                None,
            );
            org.replayed_observer_orders.remove(&local_peer);
            floors.observer_seq = next_seq;
        } else {
            caches.local_observer_desired = Some(prev_rec.clone());
        }
    }

    if let Some((prev_order, prev_rec)) = &prior.pipeline {
        floors.pipeline_seq = prev_rec.sequence;
        floors.pipeline_epoch = prev_rec.epoch;
        if prev_rec.online {
            let next_seq = prev_rec
                .sequence
                .checked_add(1)
                .context("pipeline withdrawal sequence overflow")?;
            let next_epoch = prev_rec
                .epoch
                .checked_add(1)
                .context("pipeline withdrawal epoch overflow")?;
            let mut off = prev_rec.clone();
            off.peer = local_peer;
            off.incarnation = new_incarnation;
            off.epoch = next_epoch;
            off.sequence = next_seq;
            off.online = false;
            off.fallback = false;
            off.address.clear();
            off.max_window = 0;
            off.max_activation_bytes = 0;
            off.validate()?;
            let (key, value) = encode_pipeline_entry(&off)?;
            let new_order = publish_local_withdrawal_strict(
                doc,
                blobs,
                events,
                pump,
                author_id,
                &key,
                &value,
                *prev_order,
                deadline,
            )
            .await?;
            caches.local_pipeline_order = Some(new_order);
            caches.local_pipeline_desired = Some(off.clone());
            record_pipeline_order(&mut caches.pipeline_orders, local_peer, new_order);
            let _ = org.pipelines.observe_at_with_invalidated(
                PipelineFact {
                    order: new_order,
                    record: off,
                },
                None,
            );
            org.replayed_pipeline_orders.remove(&local_peer);
            floors.pipeline_seq = next_seq;
            floors.pipeline_epoch = next_epoch;
        } else {
            caches.local_pipeline_desired = Some(prev_rec.clone());
        }
    }

    Ok(floors)
}

/// Flushes BOTH blob metadata (`blobs.sync_db`) AND `iroh-docs` write-table commit via
/// `doc.get_many(Query::all().limit(1))` consumed through EOF — attempting both even if the
/// first fails so neither flush is skipped (ADR 010, P0-06).
pub(super) async fn flush_docs_and_blobs(doc: &Doc, blobs: &iroh_blobs::api::Store) -> Result<()> {
    let blob_res = blobs
        .sync_db()
        .await
        .context("syncing FsStore blob database");
    let doc_res: Result<()> = async {
        let stream = doc
            .get_many(Query::all().limit(1))
            .await
            .context("flushing iroh-docs store via snapshot query")?;
        tokio::pin!(stream);
        while let Some(item) = stream.next().await {
            let _ = item.context("reading iroh-docs flush query item")?;
        }
        Ok(())
    }
    .await;
    match (blob_res, doc_res) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(be), Ok(())) => Err(be),
        (Ok(()), Err(de)) => Err(de),
        (Err(be), Err(de)) => bail!("blob sync failed ({be:#}); docs flush also failed ({de:#})"),
    }
}

fn unix_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u128::from(u64::MAX)) as u64
}

/// Parameters for the persistent `iroh-docs` driver (`run_org_doc_persistent`).
pub(super) struct PersistentOrgDriver<E> {
    pub(super) weak: Weak<super::TransportInner>,
    pub(super) doc: Doc,
    pub(super) blobs: iroh_blobs::api::Store,
    pub(super) author_id: AuthorId,
    pub(super) events: E,
    pub(super) pump: EventPumpState,
    pub(super) writes_rx: mpsc::Receiver<OrgWrite>,
    pub(super) sync_wake_rx: watch::Receiver<u64>,
    pub(super) drain: CancellationToken,
    pub(super) admitting: Arc<AtomicBool>,
    pub(super) relay_admitting: Arc<AtomicBool>,
    pub(super) gc_state: Arc<AtomicU8>,
    pub(super) fatal_tx: watch::Sender<Option<String>>,
    pub(super) caches: OrgDriverCaches,
    pub(super) metrics: Arc<PersistentOrgMetrics>,
    pub(super) guard: Arc<std::sync::Mutex<Option<OrgStateGuard>>>,
}

enum IngestOutcome {
    Done,
    SupersedeLocalObserver(DocOrder, ObserverRecordV1),
    SupersedeLocalPipeline(DocOrder, PipelineRecordV1),
}

async fn ingest_entry_persistent(
    inner: &super::TransportInner,
    blobs: &iroh_blobs::api::Store,
    caches: &mut OrgDriverCaches,
    metrics: &PersistentOrgMetrics,
    entry: &Entry,
    verify_integrity_on_hit: bool,
) -> Result<IngestOutcome> {
    let Some(cap) = is_admissible_key_and_size(entry) else {
        metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
        return Ok(IngestOutcome::Done);
    };
    let order = entry_order(entry);
    let author = *entry.author().as_bytes();
    let is_local = author == caches.local_peer;

    if entry.key().starts_with(b"observer/") {
        let already_seen = if is_local {
            caches
                .local_observer_order
                .is_some_and(|prev| prev >= order)
        } else {
            caches
                .observer_orders
                .get(&author)
                .is_some_and(|prev| *prev >= order)
        };
        if already_seen && !verify_integrity_on_hit {
            return Ok(IngestOutcome::Done);
        }
        let bytes =
            match read_bounded_blob_checked(blobs, entry.content_hash(), entry.content_len(), cap)
                .await
            {
                BlobReadOutcome::Bytes(b) => b,
                BlobReadOutcome::MissingOrPartial(msg) => {
                    if already_seen {
                        bail!(
                            "previously ingested observer blob missing/partial ({}; {msg})",
                            safe_entry_id(entry)
                        );
                    }
                    return Ok(IngestOutcome::Done);
                }
                BlobReadOutcome::Corrupt(msg) => {
                    bail!(
                        "corrupt observer blob in persistent store ({}; {msg})",
                        safe_entry_id(entry)
                    )
                }
                BlobReadOutcome::IoError(err) => {
                    return Err(
                        err.context(format!("reading observer blob ({})", safe_entry_id(entry)))
                    );
                }
            };
        if already_seen {
            return Ok(IngestOutcome::Done);
        }
        // Quarantine reconciled local records from an earlier incarnation (P0-10)!
        if is_local
            && let Ok(rec) = decode_observer(&bytes)
            && rec.peer == caches.local_peer
            && rec.incarnation != caches.local_incarnation
        {
            caches.local_observer_order = Some(order);
            return Ok(IngestOutcome::SupersedeLocalObserver(order, rec));
        }
        if let Some(fact) =
            decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
        {
            if is_local {
                caches.local_observer_order = Some(order);
            }
            record_observer_order(
                &mut caches.observer_orders,
                author,
                order,
                inner.pinned_observer(),
            );
            inner.apply_org_fact(fact);
        } else {
            metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(IngestOutcome::Done);
    }

    if entry.key().starts_with(b"pipeline/") {
        let already_seen = if is_local {
            caches
                .local_pipeline_order
                .is_some_and(|prev| prev >= order)
        } else {
            caches
                .pipeline_orders
                .get(&author)
                .is_some_and(|prev| *prev >= order)
        };
        if already_seen && !verify_integrity_on_hit {
            return Ok(IngestOutcome::Done);
        }
        let bytes =
            match read_bounded_blob_checked(blobs, entry.content_hash(), entry.content_len(), cap)
                .await
            {
                BlobReadOutcome::Bytes(b) => b,
                BlobReadOutcome::MissingOrPartial(msg) => {
                    if already_seen {
                        bail!(
                            "previously ingested pipeline blob missing/partial ({}; {msg})",
                            safe_entry_id(entry)
                        );
                    }
                    return Ok(IngestOutcome::Done);
                }
                BlobReadOutcome::Corrupt(msg) => {
                    bail!(
                        "corrupt pipeline blob in persistent store ({}; {msg})",
                        safe_entry_id(entry)
                    )
                }
                BlobReadOutcome::IoError(err) => {
                    return Err(
                        err.context(format!("reading pipeline blob ({})", safe_entry_id(entry)))
                    );
                }
            };
        if already_seen {
            return Ok(IngestOutcome::Done);
        }
        if is_local
            && let Ok(rec) = decode_pipeline_record(&bytes)
            && rec.peer == caches.local_peer
            && rec.incarnation != caches.local_incarnation
        {
            caches.local_pipeline_order = Some(order);
            return Ok(IngestOutcome::SupersedeLocalPipeline(order, rec));
        }
        if let Some(fact) =
            decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
        {
            if is_local {
                caches.local_pipeline_order = Some(order);
            }
            record_pipeline_order(&mut caches.pipeline_orders, author, order);
            inner.apply_org_fact(fact);
        } else {
            metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(IngestOutcome::Done);
    }

    let dedup_key = (entry.author(), entry.key().to_vec(), entry.content_hash());
    let already_seen = caches.ingested.contains(&dedup_key);
    if already_seen && !verify_integrity_on_hit {
        return Ok(IngestOutcome::Done);
    }
    let bytes = match read_bounded_blob_checked(
        blobs,
        entry.content_hash(),
        entry.content_len(),
        cap,
    )
    .await
    {
        BlobReadOutcome::Bytes(b) => b,
        BlobReadOutcome::MissingOrPartial(msg) => {
            if already_seen {
                bail!(
                    "previously ingested org blob missing/partial ({}; {msg})",
                    safe_entry_id(entry)
                );
            }
            return Ok(IngestOutcome::Done);
        }
        BlobReadOutcome::Corrupt(msg) => {
            bail!(
                "corrupt org blob in persistent store ({}; {msg})",
                safe_entry_id(entry)
            )
        }
        BlobReadOutcome::IoError(err) => {
            return Err(err.context(format!("reading org blob ({})", safe_entry_id(entry))));
        }
    };
    if already_seen {
        return Ok(IngestOutcome::Done);
    }
    if caches.ingested.len() >= MAX_DEDUP_ENTRIES {
        caches.ingested.clear();
    }
    caches.ingested.insert(dedup_key);
    if let Some(fact) =
        decode_org_entry_with_order(&author, entry.key(), &bytes, order, inner.internet)
    {
        inner.apply_org_fact(fact);
    } else {
        metrics.skipped_invalid.fetch_add(1, Ordering::Relaxed);
    }
    Ok(IngestOutcome::Done)
}

#[allow(clippy::too_many_arguments)]
async fn supersede_stale_local_observer<E>(
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    events: &mut E,
    pump: &mut EventPumpState,
    author_id: AuthorId,
    inner: &super::TransportInner,
    caches: &mut OrgDriverCaches,
    stale_order: DocOrder,
    stale_rec: ObserverRecordV1,
) -> Result<()>
where
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    let mut rec = caches.local_observer_desired.clone().unwrap_or_else(|| {
        let mut off = stale_rec.clone();
        off.serving = false;
        off.address.clear();
        off.snapshot = None;
        off
    });
    rec.peer = caches.local_peer;
    rec.incarnation = caches.local_incarnation;
    rec.sequence = rec
        .sequence
        .max(stale_rec.sequence)
        .checked_add(1)
        .context("compensating observer sequence overflow")?;
    rec.validate()?;
    let (key, value) = encode_observer_entry(&rec)?;
    let new_order = publish_local_withdrawal_strict(
        doc,
        blobs,
        events,
        pump,
        author_id,
        &key,
        &value,
        stale_order,
        Instant::now() + Duration::from_secs(2),
    )
    .await?;
    caches.local_observer_order = Some(new_order);
    caches.local_observer_desired = Some(rec.clone());
    record_observer_order(
        &mut caches.observer_orders,
        caches.local_peer,
        new_order,
        inner.pinned_observer(),
    );
    inner.apply_org_fact(OrgFact::Observer(Box::new(ObserverFact {
        order: new_order,
        record: rec,
    })));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn supersede_stale_local_pipeline<E>(
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    events: &mut E,
    pump: &mut EventPumpState,
    author_id: AuthorId,
    inner: &super::TransportInner,
    caches: &mut OrgDriverCaches,
    stale_order: DocOrder,
    stale_rec: PipelineRecordV1,
) -> Result<()>
where
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    let mut rec = caches.local_pipeline_desired.clone().unwrap_or_else(|| {
        let mut off = stale_rec.clone();
        off.online = false;
        off.fallback = false;
        off.address.clear();
        off.max_window = 0;
        off.max_activation_bytes = 0;
        off
    });
    rec.peer = caches.local_peer;
    rec.incarnation = caches.local_incarnation;
    rec.epoch = rec
        .epoch
        .max(stale_rec.epoch)
        .checked_add(1)
        .context("compensating pipeline epoch overflow")?;
    rec.sequence = rec
        .sequence
        .max(stale_rec.sequence)
        .checked_add(1)
        .context("compensating pipeline sequence overflow")?;
    rec.validate()?;
    let (key, value) = encode_pipeline_entry(&rec)?;
    let new_order = publish_local_withdrawal_strict(
        doc,
        blobs,
        events,
        pump,
        author_id,
        &key,
        &value,
        stale_order,
        Instant::now() + Duration::from_secs(2),
    )
    .await?;
    caches.local_pipeline_order = Some(new_order);
    caches.local_pipeline_desired = Some(rec.clone());
    record_pipeline_order(&mut caches.pipeline_orders, caches.local_peer, new_order);
    inner.apply_org_fact(OrgFact::Pipeline(Box::new(PipelineFact {
        order: new_order,
        record: rec,
    })));
    Ok(())
}

/// Handles one queued write while continuously pumping `events` (P0-01) and verifying
/// independent `Hash::new(&value)` on directory acknowledgements (P0-12).
///
/// Returns `Err` on fatal persistent storage I/O error so the driver terminates immediately (P0-07).
#[allow(clippy::too_many_arguments)]
async fn handle_org_write<E>(
    write: OrgWrite,
    doc: &Doc,
    blobs: &iroh_blobs::api::Store,
    events: &mut E,
    pump: &mut EventPumpState,
    draining: bool,
    author_id: AuthorId,
    weak: &Weak<super::TransportInner>,
    caches: &mut OrgDriverCaches,
    metrics: &PersistentOrgMetrics,
) -> Result<()>
where
    E: Stream<Item = Result<LiveEvent>> + Unpin,
{
    match write {
        OrgWrite::FireAndForget(key, value) => {
            let res: Result<()> = async {
                await_while_pumping_events(
                    doc.set_bytes(author_id, key, value),
                    events,
                    pump,
                    draining,
                )
                .await
                .context("persistent fire-and-forget doc.set_bytes failed")?;
                await_while_pumping_events(blobs.sync_db(), events, pump, draining)
                    .await
                    .context("persistent fire-and-forget blobs.sync_db failed")?;
                Ok(())
            }
            .await;
            if let Err(e) = res {
                metrics.failed_writes.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
            Ok(())
        }
        OrgWrite::Observer { key, value, reply } => {
            let expected_hash = iroh_blobs::Hash::new(&value);
            let expected_len = value.len() as u64;
            let mut fatal_io: Option<anyhow::Error> = None;
            let res: Result<DocOrder> = async {
                let set_res = await_while_pumping_events(
                    doc.set_bytes(author_id, key.clone(), value.clone()),
                    events,
                    pump,
                    draining,
                )
                .await;
                if let Err(e) = set_res {
                    if !is_newer_entry_exists_error(&e) {
                        fatal_io = Some(anyhow::anyhow!("persistent observer set_bytes failed: {e:#}"));
                        return Err(e.context("persistent observer set_bytes failed"));
                    }
                    // Newer entry already exists: read & apply actual winner, reject caller!
                    if let Some(winner) = await_while_pumping_events(
                        doc.get_exact(author_id, key.clone(), false),
                        events,
                        pump,
                        draining,
                    )
                    .await?
                        && let Some(inner) = weak.upgrade()
                    {
                        let _ = ingest_entry_persistent(
                            &inner, blobs, caches, metrics, &winner, false,
                        )
                        .await;
                    }
                    bail!("observer write superseded by higher-order entry");
                }
                if let Err(e) =
                    await_while_pumping_events(blobs.sync_db(), events, pump, draining).await
                {
                    fatal_io = Some(anyhow::anyhow!(
                        "persistent observer blobs.sync_db failed: {e:#}"
                    ));
                    return Err(
                        anyhow::Error::from(e).context("syncing FsStore after observer write")
                    );
                }
                let entry = await_while_pumping_events(
                    doc.get_exact(author_id, key.clone(), false),
                    events,
                    pump,
                    draining,
                )
                .await?
                .ok_or_else(|| anyhow::anyhow!("observer entry missing after write"))?;
                let inner = weak
                    .upgrade()
                    .ok_or_else(|| anyhow::anyhow!("transport closed during observer write"))?;
                if entry.content_hash() != expected_hash || entry.content_len() != expected_len {
                    // Competing higher-order entry won: validate & apply the ACTUAL winner (P0-12)!
                    let _ = ingest_entry_persistent(&inner, blobs, caches, metrics, &entry, false)
                        .await;
                    bail!(
                        "observer write superseded before readback (expected hash {expected_hash}, got {})",
                        entry.content_hash()
                    );
                }
                let order = entry_order(&entry);
                let author = *author_id.as_bytes();
                let fact =
                    decode_org_entry_with_order(&author, &key, &value, order, inner.internet)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "published observer entry failed local decode/validation"
                            )
                        })?;
                if let OrgFact::Observer(ref obs) = fact {
                    caches.local_observer_order = Some(order);
                    caches.local_observer_desired = Some(obs.record.clone());
                }
                record_observer_order(
                    &mut caches.observer_orders,
                    author,
                    order,
                    inner.pinned_observer(),
                );
                inner.apply_org_fact(fact);
                Ok(order)
            }
            .await;
            if res.is_err() {
                metrics.failed_writes.fetch_add(1, Ordering::Relaxed);
            }
            let _ = reply.send(res);
            if let Some(err) = fatal_io {
                return Err(err);
            }
            Ok(())
        }
        OrgWrite::Pipeline { key, value, reply } => {
            let expected_hash = iroh_blobs::Hash::new(&value);
            let expected_len = value.len() as u64;
            let mut fatal_io: Option<anyhow::Error> = None;
            let res: Result<DocOrder> = async {
                ensure!(
                    value.len() <= MAX_PIPELINE_ENTRY_BYTES,
                    "pipeline entry exceeds 4 KiB cap"
                );
                let set_res = await_while_pumping_events(
                    doc.set_bytes(author_id, key.clone(), value.clone()),
                    events,
                    pump,
                    draining,
                )
                .await;
                if let Err(e) = set_res {
                    if !is_newer_entry_exists_error(&e) {
                        fatal_io = Some(anyhow::anyhow!("persistent pipeline set_bytes failed: {e:#}"));
                        return Err(e.context("persistent pipeline set_bytes failed"));
                    }
                    if let Some(winner) = await_while_pumping_events(
                        doc.get_exact(author_id, key.clone(), false),
                        events,
                        pump,
                        draining,
                    )
                    .await?
                        && let Some(inner) = weak.upgrade()
                    {
                        let _ = ingest_entry_persistent(
                            &inner, blobs, caches, metrics, &winner, false,
                        )
                        .await;
                    }
                    bail!("pipeline write superseded by higher-order entry");
                }
                if let Err(e) =
                    await_while_pumping_events(blobs.sync_db(), events, pump, draining).await
                {
                    fatal_io = Some(anyhow::anyhow!(
                        "persistent pipeline blobs.sync_db failed: {e:#}"
                    ));
                    return Err(
                        anyhow::Error::from(e).context("syncing FsStore after pipeline write")
                    );
                }
                let entry = await_while_pumping_events(
                    doc.get_exact(author_id, key.clone(), false),
                    events,
                    pump,
                    draining,
                )
                .await?
                .ok_or_else(|| anyhow::anyhow!("pipeline entry missing after write"))?;
                let inner = weak
                    .upgrade()
                    .ok_or_else(|| anyhow::anyhow!("transport closed during pipeline write"))?;
                if entry.content_hash() != expected_hash || entry.content_len() != expected_len {
                    let _ = ingest_entry_persistent(&inner, blobs, caches, metrics, &entry, false)
                        .await;
                    bail!(
                        "pipeline write superseded before readback (expected hash {expected_hash}, got {})",
                        entry.content_hash()
                    );
                }
                let order = entry_order(&entry);
                let author = *author_id.as_bytes();
                let fact =
                    decode_org_entry_with_order(&author, &key, &value, order, inner.internet)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "published pipeline entry failed local decode/validation"
                            )
                        })?;
                if let OrgFact::Pipeline(ref pf) = fact {
                    caches.local_pipeline_order = Some(order);
                    caches.local_pipeline_desired = Some(pf.record.clone());
                }
                record_pipeline_order(&mut caches.pipeline_orders, author, order);
                inner.apply_org_fact(fact);
                Ok(order)
            }
            .await;
            if res.is_err() {
                metrics.failed_writes.fetch_add(1, Ordering::Relaxed);
            }
            let _ = reply.send(res);
            if let Some(err) = fatal_io {
                return Err(err);
            }
            Ok(())
        }
    }
}

struct ActiveRepairScan {
    stream: Pin<Box<dyn Stream<Item = Result<Entry>> + Send>>,
    rows: usize,
}

/// Ensures even an unexpected panic or abrupt exit from `run_org_doc_persistent` immediately
/// closes admission, transitions GC to teardown, and notifies the Observer supervisor (P0-07).
struct DriverExitGuard {
    admitting: Arc<AtomicBool>,
    relay_admitting: Arc<AtomicBool>,
    gc_state: Arc<AtomicU8>,
    fatal_tx: watch::Sender<Option<String>>,
    drain: CancellationToken,
    weak: Weak<super::TransportInner>,
    clean: bool,
}

impl DriverExitGuard {
    fn notify_fatal(&mut self, msg: String) {
        self.admitting.store(false, Ordering::Release);
        self.relay_admitting.store(false, Ordering::Release);
        super::advance_gc_state(&self.gc_state, super::GC_SHUTTING_DOWN);
        if let Some(inner) = self.weak.upgrade() {
            inner.close_all_active_connections();
        }
        // Always use `send_replace` so even late subscribers created after failure see the error!
        self.fatal_tx.send_replace(Some(msg));
        self.clean = true;
    }

    fn mark_clean(&mut self) {
        self.clean = true;
    }
}

impl Drop for DriverExitGuard {
    fn drop(&mut self) {
        if !self.clean && !self.drain.is_cancelled() {
            self.admitting.store(false, Ordering::Release);
            self.relay_admitting.store(false, Ordering::Release);
            super::advance_gc_state(&self.gc_state, super::GC_SHUTTING_DOWN);
            if let Some(inner) = self.weak.upgrade() {
                inner.close_all_active_connections();
            }
            self.fatal_tx.send_replace(Some(
                "persistent org-doc driver exited unexpectedly".to_string(),
            ));
        }
    }
}

/// Persistent org-doc driver with deadlock-free event pumping, incremental interruptible
/// repair scans, local-incarnation quarantine, 10 s disk-quota/permission/row enforcement,
/// fatal supervisor propagation, and ordered doc leave/flush/close.
pub(super) async fn run_org_doc_persistent<E>(driver: PersistentOrgDriver<E>) -> Result<()>
where
    E: futures_util::Stream<Item = Result<LiveEvent>> + Send + Unpin + 'static,
{
    let PersistentOrgDriver {
        weak,
        doc,
        blobs,
        author_id,
        mut events,
        mut pump,
        mut writes_rx,
        mut sync_wake_rx,
        drain,
        admitting,
        relay_admitting,
        gc_state,
        fatal_tx,
        mut caches,
        metrics,
        guard,
    } = driver;

    let mut exit_guard = DriverExitGuard {
        admitting: admitting.clone(),
        relay_admitting: relay_admitting.clone(),
        gc_state: gc_state.clone(),
        fatal_tx,
        drain: drain.clone(),
        weak: weak.clone(),
        clean: false,
    };

    let mut known_peers: HashSet<EndpointId> = HashSet::new();
    let mut next_sync = Instant::now() + Duration::from_millis(500);
    let mut next_quota = Instant::now() + Duration::from_secs(10);
    let mut sync_cursor: usize = 0;
    let mut consecutive_sync_failures: u32 = 0;
    let mut active_scan: Option<ActiveRepairScan> = None;
    let mut fatal_err: Option<anyhow::Error> = None;

    const SCAN_BATCH_SIZE: usize = 16;

    macro_rules! fail_driver {
        ($err:expr) => {{
            let e: anyhow::Error = $err;
            exit_guard.notify_fatal(format!("{e:#}"));
            fatal_err = Some(e);
            break;
        }};
    }

    loop {
        if let Some(err) = pump.events_err.take() {
            fail_driver!(err);
        }

        // Drain any complete entries buffered while an earlier write/sync was pumping events.
        let mut buffered_failed = None;
        while let Some(entry) = pump.pending_complete.pop_front() {
            let Some(inner) = weak.upgrade() else {
                break;
            };
            match ingest_entry_persistent(&inner, &blobs, &mut caches, &metrics, &entry, false)
                .await
            {
                Ok(IngestOutcome::Done) => {}
                Ok(IngestOutcome::SupersedeLocalObserver(ord, rec)) => {
                    if let Err(e) = supersede_stale_local_observer(
                        &doc,
                        &blobs,
                        &mut events,
                        &mut pump,
                        author_id,
                        &inner,
                        &mut caches,
                        ord,
                        rec,
                    )
                    .await
                    {
                        buffered_failed = Some(e);
                        break;
                    }
                }
                Ok(IngestOutcome::SupersedeLocalPipeline(ord, rec)) => {
                    if let Err(e) = supersede_stale_local_pipeline(
                        &doc,
                        &blobs,
                        &mut events,
                        &mut pump,
                        author_id,
                        &inner,
                        &mut caches,
                        ord,
                        rec,
                    )
                    .await
                    {
                        buffered_failed = Some(e);
                        break;
                    }
                }
                Err(e) => {
                    buffered_failed = Some(e);
                    break;
                }
            }
        }
        if let Some(err) = buffered_failed {
            fail_driver!(err);
        }

        // Start a new incremental repair scan when triggered and none is active.
        if pump.needs_scan && active_scan.is_none() {
            pump.needs_scan = false;
            pump.pending_overflow = false;
            match await_while_pumping_events(
                doc.get_many(Query::all().include_empty()),
                &mut events,
                &mut pump,
                false,
            )
            .await
            {
                Ok(stream) => {
                    active_scan = Some(ActiveRepairScan {
                        stream: Box::pin(stream),
                        rows: 0,
                    });
                }
                Err(e) => {
                    fail_driver!(e.context("starting persistent org-doc repair scan"));
                }
            }
        }

        // Process one bounded slice of an active repair scan so writes, events, and shutdown
        // interleave smoothly without starvation (P0-16, P1-08).
        if let Some(scan) = active_scan.as_mut() {
            let Some(inner) = weak.upgrade() else {
                break;
            };
            let mut finished = false;
            let mut scan_failed = None;
            for _ in 0..SCAN_BATCH_SIZE {
                if drain.is_cancelled() {
                    break;
                }
                match await_while_pumping_events(scan.stream.next(), &mut events, &mut pump, false)
                    .await
                {
                    Some(Ok(entry)) => {
                        scan.rows += 1;
                        if scan.rows >= MAX_DOC_ROWS {
                            metrics.row_count.store(scan.rows, Ordering::Relaxed);
                            scan_failed = Some(anyhow::anyhow!(
                                "persistent org-doc reached row limit ({MAX_DOC_ROWS} rows)"
                            ));
                            break;
                        }
                        if !entry.is_empty() {
                            match ingest_entry_persistent(
                                &inner,
                                &blobs,
                                &mut caches,
                                &metrics,
                                &entry,
                                true,
                            )
                            .await
                            {
                                Ok(IngestOutcome::Done) => {}
                                Ok(IngestOutcome::SupersedeLocalObserver(ord, rec)) => {
                                    if let Err(e) = supersede_stale_local_observer(
                                        &doc,
                                        &blobs,
                                        &mut events,
                                        &mut pump,
                                        author_id,
                                        &inner,
                                        &mut caches,
                                        ord,
                                        rec,
                                    )
                                    .await
                                    {
                                        scan_failed = Some(e);
                                        break;
                                    }
                                }
                                Ok(IngestOutcome::SupersedeLocalPipeline(ord, rec)) => {
                                    if let Err(e) = supersede_stale_local_pipeline(
                                        &doc,
                                        &blobs,
                                        &mut events,
                                        &mut pump,
                                        author_id,
                                        &inner,
                                        &mut caches,
                                        ord,
                                        rec,
                                    )
                                    .await
                                    {
                                        scan_failed = Some(e);
                                        break;
                                    }
                                }
                                Err(e) => {
                                    scan_failed = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    Some(Err(e)) => {
                        scan_failed =
                            Some(e.context("reading item during persistent org-doc scan"));
                        break;
                    }
                    None => {
                        metrics.record_row_count(scan.rows);
                        metrics.scan_failed.store(false, Ordering::Release);
                        metrics
                            .last_scan_unix_ms
                            .store(unix_now_ms(), Ordering::Relaxed);
                        finished = true;
                        break;
                    }
                }
            }
            if let Some(err) = scan_failed {
                metrics.scan_failed.store(true, Ordering::Release);
                fail_driver!(err);
            }
            if finished {
                active_scan = None;
            }
        }

        if drain.is_cancelled() {
            break;
        }

        // If a repair scan is mid-flight, yield once to service ready events/writes/drain before
        // advancing the next batch without blocking for 1s.
        let scan_active = active_scan.is_some();

        tokio::select! {
            _ = drain.cancelled() => {
                break;
            }
            maybe = events.next(), if !pump.events_closed => {
                pump.push_event(maybe, false);
            }
            Some(write) = writes_rx.recv() => {
                if let Err(e) = handle_org_write(
                    write,
                    &doc,
                    &blobs,
                    &mut events,
                    &mut pump,
                    false,
                    author_id,
                    &weak,
                    &mut caches,
                    &metrics,
                )
                .await
                {
                    fail_driver!(e);
                }
            }
            Ok(()) = sync_wake_rx.changed() => {
                sync_wake_rx.borrow_and_update();
                if !admitting.load(Ordering::Acquire)
                    || metrics.sync_isolated.load(Ordering::Acquire)
                {
                    continue;
                }
                let Some(inner) = weak.upgrade() else { break; };
                let candidates = inner.org_candidate_addrs();
                let fresh: Vec<_> = candidates
                    .into_iter()
                    .filter(|addr| known_peers.insert(addr.id))
                    .collect();
                drop(inner);
                if !fresh.is_empty() {
                    match await_while_pumping_events(doc.start_sync(fresh), &mut events, &mut pump, false).await {
                        Ok(()) => consecutive_sync_failures = 0,
                        Err(e) => {
                            consecutive_sync_failures += 1;
                            if consecutive_sync_failures >= 5 {
                                fail_driver!(e.context("repeated persistent doc.start_sync failures"));
                            }
                        }
                    }
                }
            }
            _ = time::sleep_until(next_quota) => {
                next_quota = Instant::now() + Duration::from_secs(10);
                let usage_res = {
                    let g = guard.lock().unwrap();
                    g.as_ref().map(OrgStateGuard::check_disk_usage)
                };
                if let Some(res) = usage_res {
                    match res {
                        Ok(usage) => {
                            metrics.record_disk_usage(usage);
                            if usage.stop_90 {
                                fail_driver!(anyhow::anyhow!(
                                    "persistent org state exceeded 90% disk budget ({} / {} bytes); stopping admission",
                                    usage.used_bytes,
                                    usage.budget_bytes
                                ));
                            }
                            if usage.warn_80 {
                                eprintln!(
                                    "warning: persistent org state usage at >=80% ({} / {} bytes)",
                                    usage.used_bytes, usage.budget_bytes
                                );
                            }
                        }
                        Err(e) => {
                            fail_driver!(e.context("persistent org state tree/quota check failed"));
                        }
                    }
                }
            }
            _ = time::sleep_until(next_sync) => {
                next_sync = Instant::now() + Duration::from_secs(1);
                let Some(inner) = weak.upgrade() else { break; };
                if admitting.load(Ordering::Acquire)
                    && !metrics.sync_isolated.load(Ordering::Acquire)
                {
                    let candidates = inner.org_candidate_addrs();
                    known_peers.retain(|id| candidates.iter().any(|a| a.id == *id));
                    let mut to_sync: Vec<_> = candidates
                        .iter()
                        .filter(|addr| known_peers.insert(addr.id))
                        .cloned()
                        .collect();
                    if to_sync.is_empty() && !candidates.is_empty() {
                        let idx = sync_cursor % candidates.len();
                        sync_cursor = sync_cursor.wrapping_add(1);
                        to_sync.push(candidates[idx].clone());
                    }
                    if !to_sync.is_empty() {
                        match await_while_pumping_events(doc.start_sync(to_sync), &mut events, &mut pump, false).await {
                            Ok(()) => consecutive_sync_failures = 0,
                            Err(e) => {
                                consecutive_sync_failures += 1;
                                if consecutive_sync_failures >= 5 {
                                    fail_driver!(e.context("repeated persistent doc.start_sync failures"));
                                }
                            }
                        }
                    }
                }
                pump.needs_scan = true;
            }
            _ = tokio::task::yield_now(), if scan_active => {}
        }
    }

    // Drop any in-flight scan stream before draining and closing the doc.
    drop(active_scan);

    // Drain phase (ADR 010 §Shutdown steps 2–3, P0-01):
    // Close write admission and finish EVERY already-queued write while STILL pumping `events`
    // so bounded subscription channels can never deadlock local `doc.set_bytes()`!
    writes_rx.close();
    let mut drain_write_err: Option<anyhow::Error> = None;
    while let Some(write) = writes_rx.recv().await {
        if let Err(e) = handle_org_write(
            write,
            &doc,
            &blobs,
            &mut events,
            &mut pump,
            true,
            author_id,
            &weak,
            &mut caches,
            &metrics,
        )
        .await
            && drain_write_err.is_none()
        {
            drain_write_err = Some(e);
        }
    }

    // Leave sync, flush BOTH blob DB and docs write queue, then close doc handle cleanly —
    // continuing to pump `events` throughout!
    let leave_res = await_while_pumping_events(doc.leave(), &mut events, &mut pump, true)
        .await
        .context("doc.leave() during shutdown");
    let flush_res = await_while_pumping_events(
        flush_docs_and_blobs(&doc, &blobs),
        &mut events,
        &mut pump,
        true,
    )
    .await;
    let close_res = await_while_pumping_events(doc.close(), &mut events, &mut pump, true)
        .await
        .context("doc.close() during shutdown");

    exit_guard.mark_clean();

    let mut errs: Vec<String> = Vec::new();
    if let Some(e) = fatal_err {
        errs.push(format!("{e:#}"));
    }
    if let Some(e) = drain_write_err {
        errs.push(format!("drain write: {e:#}"));
    }
    if let Err(e) = leave_res {
        errs.push(format!("{e:#}"));
    }
    if let Err(e) = flush_res {
        errs.push(format!("{e:#}"));
    }
    if let Err(e) = close_res {
        errs.push(format!("{e:#}"));
    }
    if !errs.is_empty() {
        bail!("persistent org-doc driver errors: {}", errs.join("; "));
    }
    Ok(())
}

/// Parameters for [`run_org_doc`].
pub(super) struct OrgDocDriver<E> {
    pub(super) weak: Weak<super::TransportInner>,
    pub(super) doc: Doc,
    pub(super) blobs: iroh_blobs::api::Store,
    pub(super) author_id: AuthorId,
    pub(super) events: E,
    pub(super) writes_rx: mpsc::Receiver<OrgWrite>,
    pub(super) sync_wake_rx: watch::Receiver<u64>,
    pub(super) stop: CancellationToken,
}

/// Background driver syncing local org writes into `iroh-docs`, reconciling with
/// non-banned peers, and feeding verified remote entries into Sans-I/O state.
pub(super) async fn run_org_doc<E>(driver: OrgDocDriver<E>)
where
    E: futures_util::Stream<Item = Result<LiveEvent>> + Send + Unpin + 'static,
{
    let OrgDocDriver {
        weak,
        doc,
        blobs,
        author_id,
        mut events,
        mut writes_rx,
        mut sync_wake_rx,
        stop,
    } = driver;
    let mut ingested: HashSet<(AuthorId, Vec<u8>, Hash)> = HashSet::new();
    let mut observer_orders: BTreeMap<PeerId, DocOrder> = BTreeMap::new();
    let mut pipeline_orders: BTreeMap<PeerId, DocOrder> = BTreeMap::new();
    let mut pending_hashes: HashMap<Hash, Vec<Entry>> = HashMap::new();
    let mut pending_total: usize = 0;
    let mut known_peers: HashSet<EndpointId> = HashSet::new();
    let mut next_sync = Instant::now() + Duration::from_millis(500);
    let mut sync_cursor: usize = 0;

    let work = async {
        loop {
            tokio::select! {
                biased;
                Some(write) = writes_rx.recv() => {
                    match write {
                        OrgWrite::FireAndForget(key, value) => {
                            let _ = doc.set_bytes(author_id, key, value).await;
                        }
                        OrgWrite::Observer { key, value, reply } => {
                            let res = async {
                                let hash = doc.set_bytes(author_id, key.clone(), value.clone()).await?;
                                let entry = doc
                                    .get_exact(author_id, key.clone(), false)
                                    .await?
                                    .ok_or_else(|| anyhow::anyhow!("observer entry missing after write"))?;
                                ensure!(entry.content_hash() == hash, "observer entry hash mismatch");
                                let order = entry_order(&entry);
                                if let Some(inner) = weak.upgrade() {
                                    let author = *author_id.as_bytes();
                                    if let Some(fact) = decode_org_entry_with_order(
                                        &author,
                                        &key,
                                        &value,
                                        order,
                                        inner.internet,
                                    ) {
                                        record_observer_order(
                                            &mut observer_orders,
                                            author,
                                            order,
                                            inner.pinned_observer(),
                                        );
                                        inner.apply_org_fact(fact);
                                    }
                                }
                                Ok(order)
                            }
                            .await;
                            let _ = reply.send(res);
                        }
                        OrgWrite::Pipeline { key, value, reply } => {
                            let res = async {
                                ensure!(
                                    value.len()
                                        <= crate::net::protocol::pipeline_directory::MAX_PIPELINE_ENTRY_BYTES,
                                    "pipeline entry exceeds 4 KiB cap"
                                );
                                let hash = doc.set_bytes(author_id, key.clone(), value.clone()).await?;
                                let entry = doc
                                    .get_exact(author_id, key.clone(), false)
                                    .await?
                                    .ok_or_else(|| anyhow::anyhow!("pipeline entry missing after write"))?;
                                ensure!(entry.content_hash() == hash, "pipeline entry hash mismatch");
                                ensure!(
                                    entry.content_len() == value.len() as u64,
                                    "pipeline entry readback length mismatch"
                                );
                                let order = entry_order(&entry);
                                // P2-5: Require successful local decode and application before acknowledging!
                                let inner = weak
                                    .upgrade()
                                    .ok_or_else(|| anyhow::anyhow!("transport closed during pipeline write"))?;
                                let author = *author_id.as_bytes();
                                let fact = decode_org_entry_with_order(
                                    &author,
                                    &key,
                                    &value,
                                    order,
                                    inner.internet,
                                )
                                .ok_or_else(|| {
                                    anyhow::anyhow!("published pipeline entry failed local decode/validation")
                                })?;
                                record_pipeline_order(&mut pipeline_orders, author, order);
                                inner.apply_org_fact(fact);
                                Ok(order)
                            }
                            .await;
                            let _ = reply.send(res);
                        }
                    }
                }
                Ok(()) = sync_wake_rx.changed() => {
                    sync_wake_rx.borrow_and_update();
                    let Some(inner) = weak.upgrade() else { break; };
                    let candidates = inner.org_candidate_addrs();
                    let fresh: Vec<_> = candidates
                        .into_iter()
                        .filter(|addr| known_peers.insert(addr.id))
                        .collect();
                    drop(inner);
                    if !fresh.is_empty() {
                        let _ = doc.start_sync(fresh).await;
                    }
                }
                _ = time::sleep_until(next_sync) => {
                    let Some(inner) = weak.upgrade() else { break; };
                    let candidates = inner.org_candidate_addrs();
                    known_peers.retain(|id| candidates.iter().any(|a| a.id == *id));
                    let mut to_sync: Vec<_> = candidates
                        .iter()
                        .filter(|addr| known_peers.insert(addr.id))
                        .cloned()
                        .collect();
                    if to_sync.is_empty() && !candidates.is_empty() {
                        // Round-robin anti-entropy range reconciliation with one peer per tick.
                        let idx = sync_cursor % candidates.len();
                        sync_cursor = sync_cursor.wrapping_add(1);
                        to_sync.push(candidates[idx].clone());
                    }
                    if !to_sync.is_empty() {
                        let _ = doc.start_sync(to_sync).await;
                    }
                    scan_doc(&inner, &doc, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders).await;
                    next_sync = Instant::now() + Duration::from_secs(1);
                }
                maybe = events.next() => {
                    let Some(Ok(ev)) = maybe else { break; };
                    let Some(inner) = weak.upgrade() else { break; };
                    match ev {
                        LiveEvent::InsertLocal { .. } => {}
                        LiveEvent::InsertRemote {
                            entry,
                            content_status,
                            ..
                        } => {
                            if is_admissible_key_and_size(&entry).is_none() {
                                continue;
                            }
                            if content_status == ContentStatus::Complete {
                                ingest_entry(&inner, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders, &entry).await;
                            } else if pending_total < MAX_PENDING_ENTRIES {
                                pending_total += 1;
                                pending_hashes
                                    .entry(entry.content_hash())
                                    .or_default()
                                    .push(entry);
                            }
                        }
                        LiveEvent::ContentReady { hash } => {
                            if let Some(entries) = pending_hashes.remove(&hash) {
                                pending_total = pending_total.saturating_sub(entries.len());
                                for entry in entries {
                                    ingest_entry(&inner, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders, &entry).await;
                                }
                            } else {
                                scan_doc(&inner, &doc, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders).await;
                            }
                        }
                        LiveEvent::PendingContentReady | LiveEvent::SyncFinished(_) => {
                            scan_doc(&inner, &doc, &blobs, &mut ingested, &mut observer_orders, &mut pipeline_orders).await;
                        }
                        LiveEvent::NeighborUp(_) | LiveEvent::NeighborDown(_) => {}
                    }
                }
            }
        }
    };
    let _ = stop.run_until_cancelled(work).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::protocol::sentinel::FaultKind;

    #[test]
    fn org_entry_codec_verifies_author_and_key_binding() -> Result<()> {
        let acc = Accusation {
            accuser: [1; 32],
            target: [2; 32],
            run_id: [3; 32],
            stage_id: 0,
            round: 1,
            group_id: [4; 16],
            chunk: 0,
            kind: FaultKind::ContributionAnomaly,
            score: 12.0,
            threshold: 3.0,
        };
        let (k, v) = encode_ban(&acc)?;
        assert_eq!(
            decode_org_entry(&[1; 32], &k, &v),
            Some(OrgFact::Ban(acc.clone()))
        );
        // Wrong cryptographic author rejected.
        assert_eq!(decode_org_entry(&[9; 32], &k, &v), None);
        // Wrong target key rejected.
        assert_eq!(decode_org_entry(&[1; 32], &ban_key(&[9; 32]), &v), None);
        // Trailing bytes rejected.
        let mut bad = v.clone();
        bad.push(0);
        assert_eq!(decode_org_entry(&[1; 32], &k, &bad), None);

        let receipt = WorkReceipt {
            issuer: [5; 32],
            run_id: [3; 32],
            stage_id: 0,
            round: 2,
            group_id: [6; 16],
            chunk_start: 0,
            chunk_end: 2,
            accepted_chunks: 2,
            rejected_senders: 0,
            contributors: vec![([1; 32], 10), ([5; 32], 20)],
        };
        let (rk, rv) = encode_receipt(&receipt)?;
        assert_eq!(
            decode_org_entry(&[5; 32], &rk, &rv),
            Some(OrgFact::Receipt(receipt.clone()))
        );
        assert_eq!(decode_org_entry(&[1; 32], &rk, &rv), None);

        let att = ReceiptAttestation {
            attester: [1; 32],
            reducer: [5; 32],
            run_id: [3; 32],
            stage_id: 0,
            round: 2,
            group_id: [6; 16],
            accepted_chunks: 2,
            max_weight_sum: 30,
        };
        let (ak, av) = encode_attestation(&att)?;
        assert_eq!(
            decode_org_entry(&[1; 32], &ak, &av),
            Some(OrgFact::Attestation(att))
        );
        assert_eq!(decode_org_entry(&[5; 32], &ak, &av), None);
        Ok(())
    }

    /// Scenario: Encodes a canonical `QuarantineVote` into `iroh-docs` `(key, value)` and probes
    /// golden 81-byte wire layout plus author mismatch, key mismatch, noncanonical key syntax,
    /// wrong version, and trailing-byte rejections.
    /// Guarantees: `QuarantineVoteV1` is exactly 81 bytes in canonical postcard layout, valid
    /// author-bound entries decode cleanly, and every malformed or spoofed entry is rejected.
    #[test]
    fn quarantine_org_entry_golden_wire_and_validation() -> Result<()> {
        let voter = [0x11; 32];
        let corpus_id = [0xab; 32];
        let vote = QuarantineVote {
            voter,
            corpus_id,
            shard_idx: 7,
            physical_row: 18_423,
        };
        let (k, v) = encode_quarantine(&vote)?;
        assert_eq!(v.len(), QUARANTINE_ENTRY_BYTES);
        let mut expected_wire = Vec::with_capacity(81);
        expected_wire.push(1u8);
        expected_wire.extend_from_slice(&voter);
        expected_wire.extend_from_slice(&corpus_id);
        expected_wire.extend_from_slice(&7u64.to_le_bytes());
        expected_wire.extend_from_slice(&18_423u64.to_le_bytes());
        assert_eq!(v, expected_wire);

        let expected_key = format!("quarantine/{}/7/18423", "ab".repeat(32));
        assert_eq!(k, expected_key.as_bytes());
        assert_eq!(
            parse_quarantine_key(&k)?,
            (
                corpus_id,
                DocumentCoordinate {
                    shard_idx: 7,
                    physical_row: 18_423,
                }
            )
        );
        assert_eq!(
            decode_org_entry(&voter, &k, &v),
            Some(OrgFact::Quarantine(vote))
        );

        // Wrong cryptographic author rejected.
        assert_eq!(decode_org_entry(&[0x22; 32], &k, &v), None);
        // Key disagrees with decoded payload rejected.
        let wrong_key = quarantine_key(&corpus_id, 7, 18_424);
        assert_eq!(decode_org_entry(&voter, &wrong_key, &v), None);
        // Leading zero in shard/row rejected.
        let noncanonical = format!("quarantine/{}/07/18423", "ab".repeat(32)).into_bytes();
        assert!(parse_quarantine_key(&noncanonical).is_err());
        assert_eq!(decode_org_entry(&voter, &noncanonical, &v), None);
        // Uppercase hex rejected.
        let uppercase = format!("quarantine/{}/7/18423", "AB".repeat(32)).into_bytes();
        assert!(parse_quarantine_key(&uppercase).is_err());
        // Wrong wire version rejected.
        let mut bad_ver = v.clone();
        bad_ver[0] = 2;
        assert_eq!(decode_org_entry(&voter, &k, &bad_ver), None);
        // Trailing byte rejected.
        let mut trailing = v.clone();
        trailing.push(0);
        assert_eq!(decode_org_entry(&voter, &k, &trailing), None);
        // Maximum u64 key fits within 117 bytes.
        let max_key = quarantine_key(&corpus_id, u64::MAX, u64::MAX);
        assert_eq!(max_key.len(), MAX_QUARANTINE_KEY_BYTES);
        assert!(parse_quarantine_key(&max_key).is_ok());
        Ok(())
    }
}

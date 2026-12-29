//! Optional read-only Observer follower routes and pull streams over `agora/sparta/2`.
//!
//! Normal reducers publish each locally produced quantized mean into an immutable
//! [`FollowRoute`] when a formed group contains optional
//! [`crate::net::protocol::AveragingMode::Observer`]
//! peers. Followers pull chunks over `FollowOpen` using bounded 16 KiB `FollowTx`
//! and `FollowRx` leases without ever blocking or delaying trainer reductions.

use std::{
    collections::HashSet,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use tokio::{
    sync::watch,
    time::{Instant, sleep, timeout_at},
};
use tokio_util::sync::CancellationToken;

use super::{
    budget::{ByteBudget, Lane},
    io::{RecvHalf, SendHalf, SpartaNet},
    streams::{Ack, Exchange, Opening, PublishFenceToken, RoundClock, Stream, open_stream},
};
use crate::{
    net::protocol::{
        PeerId,
        all_reduce::{Evidence, ReduceStreamHeader},
        matchmaking::{ExchangeFlow, GroupInfo},
        scheduling::RoundKey,
    },
    tch::{WireCodec, WirePrecision, codec},
};

/// Block size leased from `FollowTx` / `FollowRx` (8 concurrent 16 KiB blocks = 128 KiB).
pub(crate) const FOLLOW_BLOCK_BYTES: usize = 16 * 1024;
/// Maximum concurrent optional follower handlers per endpoint.
pub(crate) const MAX_FOLLOW_HANDLERS: usize = 32;
/// Grace period after local producer completion for unopened Observer streams.
pub(crate) const FOLLOW_UNOPENED_GRACE: Duration = Duration::from_secs(2);

/// Immutable outcome for one locally reduced chunk shared across all Observer readers.
#[derive(Clone)]
pub(crate) enum FollowSlot {
    /// Positive denominator quantized mean values (`Arc<[f32]>`).
    Mean {
        values: Arc<[f32]>,
        evidence: Evidence,
    },
    /// Validated zero denominator.
    ZeroDenominator,
    /// Producer failed or timed out before producing this chunk.
    Failed,
}

/// Shared immutable result table published by one `Normal` reducer for optional Observers.
pub(crate) struct FollowRoute {
    pub(crate) key: RoundKey,
    pub(crate) group: Arc<GroupInfo>,
    pub(crate) range: Range<u32>,
    slots: Mutex<Vec<Option<FollowSlot>>>,
    seen: Mutex<HashSet<PeerId>>,
    active_readers: AtomicUsize,
    rev_tx: watch::Sender<u64>,
    pub(crate) stop: CancellationToken,
    pub(crate) deadline: Instant,
    pub(crate) sender_ms: Duration,
    publish_fence: Mutex<Option<PublishFenceToken>>,
}

impl FollowRoute {
    /// Creates an empty follower route for `(group, reducer_range)`.
    pub(crate) fn new(
        group: Arc<GroupInfo>,
        range: Range<u32>,
        clock: RoundClock,
        parent_stop: &CancellationToken,
    ) -> Self {
        let len = (range.end - range.start) as usize;
        let (rev_tx, _) = watch::channel(0u64);
        Self {
            key: group.key(),
            group,
            range,
            slots: Mutex::new(vec![None; len]),
            seen: Mutex::new(HashSet::new()),
            active_readers: AtomicUsize::new(0),
            rev_tx,
            stop: parent_stop.child_token(),
            deadline: clock.deadline,
            sender_ms: Duration::from_millis(clock.sender_ms()),
            publish_fence: Mutex::new(None),
        }
    }

    /// Binds a generation-qualified owner publication fence to this follower route (P0-04).
    pub(crate) fn set_publish_fence(&self, token: Option<PublishFenceToken>) {
        *self.publish_fence.lock().unwrap() = token;
    }

    /// Returns `true` iff no fence is bound or the bound publication epoch token is still valid.
    pub(crate) fn is_publish_open(&self) -> bool {
        self.publish_fence
            .lock()
            .unwrap()
            .as_ref()
            .is_none_or(PublishFenceToken::is_valid)
    }

    /// Claims one unique Observer reader for this route, returning `false` on duplicate.
    pub(crate) fn admit_observer(&self, peer: PeerId) -> bool {
        if self.stop.is_cancelled() || !self.is_publish_open() || Instant::now() >= self.deadline {
            return false;
        }
        self.seen.lock().unwrap().insert(peer)
    }

    /// Number of currently active admitted Observer readers.
    pub(crate) fn active_readers(&self) -> usize {
        self.active_readers.load(Ordering::SeqCst)
    }

    /// Publishes one locally produced chunk outcome and wakes waiting readers.
    pub(crate) fn publish(&self, chunk: u32, slot: FollowSlot) {
        if chunk < self.range.start || chunk >= self.range.end {
            return;
        }
        let idx = (chunk - self.range.start) as usize;
        let mut guard = self.slots.lock().unwrap();
        if guard[idx].is_none() {
            guard[idx] = Some(slot);
            drop(guard);
            self.rev_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
    }

    /// Marks every unpublished chunk as [`FollowSlot::Failed`] and wakes waiting readers.
    pub(crate) fn finish_producer(&self) {
        let mut guard = self.slots.lock().unwrap();
        let mut changed = false;
        for slot in guard.iter_mut() {
            if slot.is_none() {
                *slot = Some(FollowSlot::Failed);
                changed = true;
            }
        }
        drop(guard);
        if changed {
            self.rev_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
    }

    /// Cancels this route immediately, waking all waiting readers.
    pub(crate) fn cancel(&self) {
        self.stop.cancel();
        self.rev_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// Waits until chunk `chunk` is published (or route cancelled/expired).
    async fn wait_slot(&self, chunk: u32) -> Option<FollowSlot> {
        let idx = (chunk - self.range.start) as usize;
        let mut rx = self.rev_tx.subscribe();
        loop {
            rx.mark_unchanged();
            if self.stop.is_cancelled() || Instant::now() >= self.deadline {
                return None;
            }
            if let Some(slot) = self.slots.lock().unwrap()[idx].clone() {
                return Some(slot);
            }
            tokio::select! {
                biased;
                _ = self.stop.cancelled() => return None,
                _ = tokio::time::sleep_until(self.deadline) => return None,
                res = rx.changed() => {
                    if res.is_err() {
                        return None;
                    }
                }
            }
        }
    }
}

struct ActiveReaderGuard(Arc<FollowRoute>);
impl Drop for ActiveReaderGuard {
    fn drop(&mut self) {
        self.0.active_readers.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Streams a reducer's published range to one authenticated `Observer` reader
/// using bounded 16 KiB `FollowTx` leases and `Raw(Fp32)` frames.
pub(super) async fn serve_follower<S: SendHalf, R: RecvHalf>(
    route: Arc<FollowRoute>,
    budget: &ByteBudget,
    remote: PeerId,
    is_banned: impl Fn(&PeerId) -> bool,
    mut stream: Stream<S, R>,
) -> Result<()> {
    route.active_readers.fetch_add(1, Ordering::SeqCst);
    let _guard = ActiveReaderGuard(route.clone());
    let write_step = route.sender_ms.min(Duration::from_secs(2));

    // Send Ack::Ready once for the whole assigned range.
    let ready = postcard::to_allocvec(&Ack::Ready)?;
    let ready_by = (Instant::now() + write_step).min(route.deadline);
    timeout_at(ready_by, stream.tx.control(&ready)).await??;

    for k in route.range.clone() {
        ensure!(!is_banned(&remote), "follower banned");
        let Some(slot) = route.wait_slot(k).await else {
            anyhow::bail!("follow route cancelled or expired");
        };
        ensure!(
            !route.stop.is_cancelled()
                && route.is_publish_open()
                && !is_banned(&remote)
                && Instant::now() < route.deadline,
            "follower route invalidated"
        );
        match slot {
            FollowSlot::Failed => anyhow::bail!("producer failed on chunk {k}"),
            FollowSlot::ZeroDenominator => {
                let mut prefix = [0u8; 9];
                prefix[0] = 2;
                prefix[1..5].copy_from_slice(&k.to_le_bytes());
                prefix[5..9].copy_from_slice(&0u32.to_le_bytes());
                let by = (Instant::now() + write_step).min(route.deadline);
                timeout_at(by, stream.tx.stream().write_all(&prefix)).await??;
            }
            FollowSlot::Mean { values, evidence } => {
                let n = values.len();
                let encoded_len = 9u32
                    .checked_add(u32::try_from(n * 4)?)
                    .context("follow frame overflow")?;
                let mut prefix = [0u8; 57];
                prefix[0] = 1;
                prefix[1..5].copy_from_slice(&k.to_le_bytes());
                prefix[5..9].copy_from_slice(&encoded_len.to_le_bytes());
                prefix[9..41].copy_from_slice(&evidence.positive);
                prefix[41..].copy_from_slice(&evidence.weight_sum.to_le_bytes());

                let mut codec_hdr = [0u8; 9];
                codec_hdr[0] = 0x06; // Raw(Fp32)
                codec_hdr[1..5].copy_from_slice(&(n as u32).to_le_bytes());
                codec_hdr[5..9].copy_from_slice(&0u32.to_le_bytes());

                ensure!(
                    route.is_publish_open(),
                    "follower publication fenced before chunk header"
                );
                let by = (Instant::now() + write_step).min(route.deadline);
                timeout_at(by, async {
                    stream.tx.stream().write_all(&prefix).await?;
                    stream.tx.stream().write_all(&codec_hdr).await?;
                    Ok::<_, anyhow::Error>(())
                })
                .await??;

                // Stream raw LE FP32 values in bounded 16 KiB `FollowTx` blocks without
                // holding the lease across any slot wait.
                let block_elems = FOLLOW_BLOCK_BYTES / 4;
                let mut at = 0usize;
                while at < n {
                    ensure!(
                        !route.stop.is_cancelled()
                            && route.is_publish_open()
                            && !is_banned(&remote)
                            && Instant::now() < route.deadline,
                        "follower invalidated mid-chunk"
                    );
                    let take = block_elems.min(n - at);
                    let byte_len = take * 4;
                    let _lease = budget.reserve(Lane::FollowTx, FOLLOW_BLOCK_BYTES).await?;
                    ensure!(
                        !route.stop.is_cancelled()
                            && route.is_publish_open()
                            && !is_banned(&remote)
                            && Instant::now() < route.deadline,
                        "follower invalidated after budget reserve"
                    );
                    let mut buf = vec![0u8; byte_len];
                    for (i, &v) in values[at..at + take].iter().enumerate() {
                        buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                    let by = (Instant::now() + write_step).min(route.deadline);
                    timeout_at(by, stream.tx.stream().write_all(&buf)).await??;
                    at += take;
                }
            }
        }
    }
    stream.tx.send_fin()?;
    let ack_by = (Instant::now() + write_step).min(route.deadline);
    timeout_at(ack_by, stream.tx.await_ack()).await??;
    Ok(())
}

/// Connects an `Observer` to one assigned `Normal` reducer over `FollowOpen` and
/// receives quantized means into the exchange's result slots without SENTINEL
/// baseline scoring, accusations, or receipt attestations.
pub(super) async fn follow_reducer<N: SpartaNet>(
    e: &Exchange<N>,
    reducer_id: PeerId,
) -> Result<()> {
    let mut stream = timeout_at(e.clock.initial(), connect_follow(e, reducer_id)).await??;
    let range = e
        .group
        .chunks_for_reducer(&reducer_id)
        .context("missing assigned range for reducer")?;
    let end = range.end;
    let group_precision = e.group.codec.precision();
    let local_idx = e.ordinal(e.local);
    let raw_codec = WireCodec::Raw(WirePrecision::Fp32);

    e.stats.lock().unwrap().follower_streams += 1;

    enum PendingFollow {
        Zero,
        Mean(Vec<f32>, Evidence),
    }

    for k in range {
        let by = e.clock.by(2 * e.clock.s());
        let read_chunk = async {
            ensure!(
                e.net.is_active() && !e.net.is_banned(&reducer_id),
                "follower invalidated or reducer banned"
            );
            let mut prefix = [0u8; 9];
            stream.rx.stream().read_exact(&mut prefix).await?;
            let kind = prefix[0];
            let chunk_idx = u32::from_le_bytes(prefix[1..5].try_into()?);
            let size = u32::from_le_bytes(prefix[5..9].try_into()?) as usize;
            ensure!(chunk_idx == k, "wrong follower chunk index");
            if kind == 2 {
                ensure!(size == 0, "invalid follower NoOp length");
                return Ok::<PendingFollow, anyhow::Error>(PendingFollow::Zero);
            }
            ensure!(kind == 1, "invalid follower frame kind {kind}");
            let mut proof = Evidence::default();
            stream.rx.stream().read_exact(&mut proof.positive).await?;
            let mut sum_bytes = [0u8; 16];
            stream.rx.stream().read_exact(&mut sum_bytes).await?;
            proof.weight_sum = u128::from_le_bytes(sum_bytes);
            proof.validate_with_roster(&e.group.ordered_peers, local_idx, 0)?;

            let n = e.group.elem_range(k).len();
            let expected_size = 9usize
                .checked_add(n.checked_mul(4).context("follow len overflow")?)
                .context("follow frame overflow")?;
            ensure!(size == expected_size, "bad raw follower frame size {size}");

            let mut codec_hdr = [0u8; 9];
            stream.rx.stream().read_exact(&mut codec_hdr).await?;
            codec::validate_header(&codec_hdr, size, n, raw_codec)?;

            let mut values = Vec::with_capacity(n);
            let block_elems = FOLLOW_BLOCK_BYTES / 4;
            let mut rem = n;
            while rem > 0 {
                let take = rem.min(block_elems);
                let byte_len = take * 4;
                let _lease = e
                    .budget()
                    .reserve(Lane::FollowRx, FOLLOW_BLOCK_BYTES)
                    .await?;
                let mut buf = vec![0u8; byte_len];
                stream.rx.stream().read_exact(&mut buf).await?;
                for chunk in buf.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    ensure!(v.is_finite(), "non-finite follower scalar");
                    let qv = group_precision.quantize_f32(v)?;
                    ensure!(
                        qv.to_bits() == v.to_bits(),
                        "noncanonical quantized value on follower stream"
                    );
                    values.push(v);
                }
                e.stats.lock().unwrap().follower_bytes += byte_len as u64;
                rem -= take;
            }
            Ok(PendingFollow::Mean(values, proof))
        };
        let pending = timeout_at(by, read_chunk).await??;
        // On the final chunk, require terminal EOF and FIN acknowledgement BEFORE
        // recording the final slot so truncated/reset/trailing streams cannot commit it (P0.7).
        if k + 1 == end {
            timeout_at(by, stream.rx.expect_eof()).await??;
            timeout_at(by, stream.tx.await_ack()).await??;
        }
        ensure!(
            e.net.is_active()
                && !e.net.is_banned(&reducer_id)
                && Instant::now() < by.min(e.clock.deadline),
            "late or banned reducer on follower stream"
        );
        match pending {
            PendingFollow::Zero => e.record_zero(k)?,
            PendingFollow::Mean(values, proof) => e.record_mean(k, values, Some(proof))?,
        }
    }
    Ok(())
}

async fn connect_follow<N: SpartaNet>(
    e: &Exchange<N>,
    reducer_id: PeerId,
) -> Result<Stream<N::Send, N::Recv>> {
    let header = ReduceStreamHeader {
        key: e.group.key(),
        digest: e.group.digest_for(ExchangeFlow::Paced)?,
        sender: e.local,
        reducer: reducer_id,
        weight: 0,
    };
    let data = postcard::to_allocvec(&Opening::FollowOpen(header))?;
    let mut delay = Duration::from_millis(25);
    loop {
        ensure!(
            e.net.is_active() && !e.net.is_banned(&reducer_id),
            "ineligible reducer"
        );
        if let Ok(mut stream) = open_stream(&e.net, reducer_id).await {
            stream.tx.control(&data).await?;
            stream.tx.send_fin()?;
            e.stats.lock().unwrap().control_bytes += data.len() as u64 + 4;
            match stream.rx.control(e.budget()).await? {
                Ack::Ready => return Ok(stream),
                Ack::Rejected(r) => anyhow::bail!("follow rejected: {r:?}"),
                Ack::Pending => {
                    let _ = stream.rx.expect_eof().await;
                    let _ = stream.tx.await_ack().await;
                }
            }
        }
        sleep(delay).await;
        delay = (delay * 2).min(Duration::from_millis(200));
    }
}

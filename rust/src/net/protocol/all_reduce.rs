//! Stream bindings, sender transitions, evidence and checked buffer dimensions.
use super::{PeerId, matchmaking::GroupInfo, scheduling::RoundKey};
use crate::{
    core::all_reduce::partition::DEFAULT_CHUNK_ELEMS,
    tch::{WireCodec, codec},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Authenticated opening of a single sender-to-reducer stream.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ReduceStreamHeader {
    /// Group key.
    pub key: RoundKey,
    /// Canonical agreement digest.
    pub digest: [u8; 32],
    /// QUIC remote.
    pub sender: PeerId,
    /// Intended local reducer.
    pub reducer: PeerId,
    /// Fixed token weight for this stream.
    pub weight: u64,
}
impl ReduceStreamHeader {
    /// Validates all bindings before admitting a payload.
    pub fn validate(&self, g: &GroupInfo, remote: PeerId, local: PeerId) -> Result<()> {
        ensure!(
            self.key == g.key()
                && self.digest == g.digest()?
                && self.sender == remote
                && remote != local
                && self.reducer == local
                && g.chunks_for_reducer(&local).is_some()
                && g.ordered_peers.iter().any(|(id, m)| *id == remote
                    && (*m == super::AveragingMode::Normal || self.weight == 0)),
            "bad reduce opening"
        );
        Ok(())
    }
}
/// Positive contributors for one validated mean.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Evidence {
    /// Little-endian bits in sorted roster order.
    pub positive: [u8; 32],
    /// Exact denominator.
    pub weight_sum: u128,
}
impl Evidence {
    /// Whether a given roster entry carried positive weight.
    pub fn contains(&self, j: usize) -> bool {
        j < 256 && self.positive[j / 8] & (1 << (j % 8)) != 0
    }
    /// Adds a unique positive contributor.
    pub fn add(&mut self, j: usize, w: u64) -> Result<()> {
        ensure!(j < 256 && !self.contains(j), "duplicate contributor");
        if w > 0 {
            self.positive[j / 8] |= 1 << (j % 8);
            self.weight_sum = self
                .weight_sum
                .checked_add(u128::from(w))
                .ok_or_else(|| anyhow::anyhow!("weight overflow"))?;
        }
        Ok(())
    }
    /// Checks that no bits refer to absent members or contradict this recipient.
    pub fn validate(&self, n: usize, me: usize, w: u64) -> Result<()> {
        let count = self
            .positive
            .iter()
            .map(|v| v.count_ones() as u128)
            .sum::<u128>();
        let others = count.saturating_sub(u128::from(w > 0));
        ensure!(
            me < n
                && n <= 256
                && count > 0
                && self.contains(me) == (w > 0)
                && !(n..256).any(|j| self.contains(j))
                && (u128::from(w) + others..=u128::from(w) + others * u128::from(u64::MAX))
                    .contains(&self.weight_sum),
            "inconsistent contributor evidence"
        );
        Ok(())
    }
}
/// One sender's state, with a deadline only while the sender can make progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SenderState {
    /// Initial opening deadline.
    AwaitOpen(Duration),
    /// Ready for exactly this index.
    AwaitFrame(u32, Duration),
    /// An in-progress frame keeps its original deadline.
    Reading(u32, Duration),
    /// Body received, CPU work pending.
    Validating(u32),
    /// Contribution accepted irrevocably.
    Submitted(u32),
    /// One independent response write.
    Replying(u32, Duration),
    /// Last response acknowledged.
    Finished,
    /// Failed or timed out.
    Retired,
}
impl SenderState {
    /// Opens at most once.
    pub fn on_open(&mut self, k: u32) -> Result<()> {
        let Self::AwaitOpen(by) = *self else {
            anyhow::bail!("duplicate open")
        };
        *self = Self::AwaitFrame(k, by);
        Ok(())
    }
    /// Starts one read for the expected index.
    pub fn begin_read(&mut self, k: u32) -> Result<()> {
        let Self::AwaitFrame(next, by) = *self else {
            anyhow::bail!("unexpected read")
        };
        ensure!(next == k, "bad index");
        *self = Self::Reading(k, by);
        Ok(())
    }
    /// Disarms the read deadline once the entire body is available.
    pub fn validating(&mut self, k: u32) -> Result<()> {
        ensure!(
            matches!(*self,Self::Reading(i,_) if i==k),
            "unexpected frame"
        );
        *self = Self::Validating(k);
        Ok(())
    }
    /// Records a validated contribution once.
    pub fn accept_chunk(&mut self, k: u32) -> Result<()> {
        ensure!(*self == Self::Validating(k), "duplicate submission");
        *self = Self::Submitted(k);
        Ok(())
    }
    /// Only a completed reply rearms a new sender timer.
    pub fn on_write_done(&mut self, k: u32, end: u32, by: Duration) -> Result<()> {
        ensure!(
            matches!(*self,Self::Replying(i,_) if i==k) && k < end,
            "wrong reply"
        );
        *self = if k + 1 == end {
            Self::Finished
        } else {
            Self::AwaitFrame(k + 1, by)
        };
        Ok(())
    }
    /// Next absolute deadline, if any.
    pub fn next_deadline(&self) -> Option<Duration> {
        match *self {
            Self::AwaitOpen(d)
            | Self::AwaitFrame(_, d)
            | Self::Reading(_, d)
            | Self::Replying(_, d) => Some(d),
            _ => None,
        }
    }
    /// Retires a failed sender once.
    pub fn fail_sender(&mut self) -> bool {
        if matches!(self, Self::Finished | Self::Retired) {
            return false;
        }
        *self = Self::Retired;
        true
    }
    /// Expires only actionable deadlines.
    pub fn poll_timeouts(&mut self, now: Duration) -> bool {
        self.next_deadline().is_some_and(|d| now >= d) && self.fail_sender()
    }
}
/// Peak encoded, exponent and decoded contribution sizes.
pub struct BufferCost {
    /// Encoded body, header and split scratch.
    pub wire: usize,
    /// Contribution including its decoded FP32 values.
    pub contribution: usize,
    /// Sole f64 accumulator.
    pub accumulator: usize,
}
impl BufferCost {
    /// Rejects codec-sized proposals exceeding the stricter network ceiling.
    pub fn new(n: usize, c: WireCodec) -> Result<Self> {
        ensure!(
            (1..=DEFAULT_CHUNK_ELEMS).contains(&n),
            "oversize network frame"
        );
        let wire = codec::encoded_bound(n, c)? + n;
        Ok(Self {
            wire,
            contribution: wire + 4 * n,
            accumulator: 8 * n,
        })
    }
}

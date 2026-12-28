//! One-shot barriers scoped to a specific real endpoint and transfer point.
use crate::net::protocol::PeerId;
use std::sync::{LazyLock, Mutex};
use tokio::sync::oneshot;
/// Interception points compiled only into fault-test builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    /// Election start.
    Election,
    /// Plan validated.
    Plan,
    /// Route reservation.
    Route,
    /// Before resolving a remote reducer.
    Address,
    /// Before acknowledging registration.
    Ready,
    /// Frame prefix.
    Prefix(u32),
    /// Before reading a frame body.
    Body(u32),
    /// Accepted contribution.
    Commit(u32),
    /// First half of a contribution has been sent.
    Upload(u32),
    /// A mean is durable in its local slot.
    Recorded(u32),
    /// Before a reply write.
    Reply(u32),
    /// Before sending FIN.
    Fin,
    /// Before waiting for ACK.
    Ack,
    /// Before codec admission.
    Codec,
    /// Blocking work started.
    Start,
    /// Blocking work finished.
    Finish,
}
type Hook = (PeerId, Point, oneshot::Sender<()>, oneshot::Receiver<()>);
static HOOKS: LazyLock<Mutex<Vec<Hook>>> = LazyLock::new(Mutex::default);
/// Pauses the next matching operation until release is sent or dropped.
pub fn pause(id: PeerId, p: Point) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
    let (a, b) = oneshot::channel();
    let (c, d) = oneshot::channel();
    HOOKS.lock().unwrap().push((id, p, a, d));
    (b, c)
}
pub(super) async fn hit(id: PeerId, p: Point) {
    let hook = {
        let mut hooks = HOOKS.lock().unwrap();
        hooks
            .iter()
            .position(|h| h.0 == id && h.1 == p)
            .map(|i| hooks.remove(i))
    };
    if let Some((_, _, tx, rx)) = hook {
        let _ = tx.send(());
        let _ = rx.await;
    }
}

//! Embedded `iroh-relay` server so any hosted node (trainer or Full Observer)
//! can act as a private in-process cluster relay for peers behind NATs or firewalls.

use std::{
    collections::BTreeSet,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result, ensure};
use iroh::RelayUrl;
use iroh_relay::server::{Access, AccessControl, ClientRequest, RelayConfig, Server, ServerConfig};
use tokio::sync::watch;

use crate::net::protocol::PeerId;

/// Relay admission hook wired to the node's live organization ban set and optional
/// persistent readiness gate so quorum-banned peers (and external peers before startup
/// readiness or after admission closes) are rejected by the in-process relay too.
#[derive(Debug)]
struct BanAccessControl {
    bans: watch::Receiver<BTreeSet<PeerId>>,
    admitting: Option<(Arc<AtomicBool>, PeerId)>,
}

impl AccessControl for BanAccessControl {
    async fn on_connect(&self, request: &ClientRequest) -> Access {
        let peer = *request.endpoint_id().as_bytes();
        if self.bans.borrow().contains(&peer) {
            return Access::Deny {
                reason: Some("banned".into()),
            };
        }
        if let Some((gate, local_peer)) = &self.admitting
            && peer != *local_peer
            && !gate.load(Ordering::Acquire)
        {
            return Access::Deny {
                reason: Some("observer not admitting".into()),
            };
        }
        Access::Allow
    }
}

/// Validates that a wildcard relay bind (`0.0.0.0` or `::`) is paired with an
/// explicit concrete `advertise_url` whose host is not unspecified.
pub fn validate_relay_advertisement(
    bind: SocketAddr,
    advertise_url: Option<&RelayUrl>,
) -> Result<()> {
    if let Some(url) = advertise_url {
        if let Some(host) = url.host_str() {
            let trimmed = host.trim_matches(['[', ']']);
            if let Ok(ip) = trimmed.parse::<std::net::IpAddr>() {
                ensure!(
                    !ip.is_unspecified(),
                    "advertised relay URL cannot use unspecified address {ip}"
                );
            }
        }
    } else if bind.ip().is_unspecified() {
        anyhow::bail!(
            "serve_relay bound to wildcard {bind} requires an explicit reachable `relay` URL"
        );
    }
    Ok(())
}

/// Running embedded Iroh relay server handle with graceful shutdown.
pub struct RelayServer {
    server: Server,
    addr: SocketAddr,
    url: RelayUrl,
}

impl RelayServer {
    /// Spawns an HTTP `iroh-relay` server bound to `bind`.
    ///
    /// Pass `advertise_url` when running behind a TLS reverse proxy or public
    /// domain (e.g. `https://relay.example.com`). When omitted, defaults to
    /// `http://<bound-addr>`.
    ///
    /// # Errors
    ///
    /// Returns an error if binding the socket or spawning the relay server fails.
    pub async fn spawn(bind: SocketAddr, advertise_url: Option<RelayUrl>) -> Result<Self> {
        let (_tx, bans) = watch::channel(BTreeSet::new());
        Self::spawn_with_ban_watch(bind, advertise_url, bans).await
    }

    /// Spawns an HTTP `iroh-relay` server bound to `bind` whose admission hook
    /// denies any peer present in the live `bans` set.
    ///
    /// # Errors
    ///
    /// Returns an error if binding the socket or spawning the relay server fails.
    pub async fn spawn_with_ban_watch(
        bind: SocketAddr,
        advertise_url: Option<RelayUrl>,
        bans: watch::Receiver<BTreeSet<PeerId>>,
    ) -> Result<Self> {
        Self::spawn_inner(bind, advertise_url, bans, None).await
    }

    /// Spawns an HTTP `iroh-relay` server gated on both live bans and a persistent Observer
    /// admission flag (always permitting the local Observer's own endpoint to come online).
    pub(crate) async fn spawn_with_admission_gate(
        bind: SocketAddr,
        advertise_url: Option<RelayUrl>,
        bans: watch::Receiver<BTreeSet<PeerId>>,
        admitting: Arc<AtomicBool>,
        local_peer: PeerId,
    ) -> Result<Self> {
        Self::spawn_inner(bind, advertise_url, bans, Some((admitting, local_peer))).await
    }

    async fn spawn_inner(
        bind: SocketAddr,
        advertise_url: Option<RelayUrl>,
        bans: watch::Receiver<BTreeSet<PeerId>>,
        admitting: Option<(Arc<AtomicBool>, PeerId)>,
    ) -> Result<Self> {
        validate_relay_advertisement(bind, advertise_url.as_ref())?;
        let mut relay_cfg = RelayConfig::new(bind);
        relay_cfg.access = Arc::new(BanAccessControl { bans, admitting });
        let mut config = ServerConfig::default();
        config.relay = Some(relay_cfg);
        let server = Server::spawn(config)
            .await
            .context("spawning embedded iroh-relay server")?;
        let addr = server
            .http_addr()
            .context("embedded iroh-relay bound without HTTP address")?;
        let url = match advertise_url {
            Some(url) => url,
            None => format!("http://{addr}")
                .parse()
                .context("constructing local relay URL")?,
        };
        Ok(Self { server, addr, url })
    }

    /// Local socket address the relay HTTP server is bound to.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Reachable [`RelayUrl`] that clients pass to [`crate::net::TransportOptions::relay`].
    pub fn url(&self) -> &RelayUrl {
        &self.url
    }

    /// Gracefully stops all relay server tasks and closes listeners.
    ///
    /// # Errors
    ///
    /// Returns an error if the relay supervisor terminated abnormally.
    pub async fn shutdown(self) -> Result<()> {
        self.server
            .shutdown()
            .await
            .context("shutting down embedded iroh-relay server")
    }
}

//! Command-line entry point for [`agora_server`].
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

mod cli;

/// Runs the selected command on a runtime shared with Iroh.
#[tokio::main(worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    cli::run().await
}

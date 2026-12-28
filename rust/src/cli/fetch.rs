//! Download pinned model files without replacing an existing installation.
use agora_server::models::olmicro::arguments::{REVISION, files, verify};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    path::Path,
    time::Duration,
};
use tempfile::NamedTempFile;
use tokio::{process::Command, time::timeout};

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
        .arg(format!(
            "https://huggingface.co/allenai/olmicro-275m-base/resolve/{REVISION}/{name}"
        ));
        fetch_one(dir, name, cmd, Duration::from_secs(610))
            .await
            .with_context(|| format!("fetching {name}"))?;
        println!("verified={}", dir.join(name).display());
    }
    Ok(())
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
    match temp.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => check(File::open(path)?),
        Err(e) => Err(e.into()),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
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
}

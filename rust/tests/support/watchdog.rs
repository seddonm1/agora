//! External process watchdog. Reader threads keep both pipes draining during training.
use anyhow::{Result, bail};
use std::{
    io::Read,
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};
pub fn run(command: &mut Command, limit: Duration) -> Result<Output> {
    after_output(command, limit, || {})
}
pub fn after_output(
    command: &mut Command,
    limit: Duration,
    callback: impl FnOnce() + Send + 'static,
) -> Result<Output> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    fn drain(
        mut pipe: impl Read + Send + 'static,
        callback: impl FnOnce() + Send + 'static,
    ) -> thread::JoinHandle<std::io::Result<Vec<u8>>> {
        thread::spawn(move || {
            let mut bytes = vec![];
            let mut first = [0];
            if pipe.read(&mut first)? == 1 {
                bytes.push(first[0]);
                callback();
            }
            pipe.read_to_end(&mut bytes)?;
            Ok(bytes)
        })
    }
    let stdout = drain(child.stdout.take().unwrap(), callback);
    let stderr = drain(child.stderr.take().unwrap(), || {});
    let start = Instant::now();
    loop {
        let status = child.try_wait()?;
        if let Some(status) = status
            && stdout.is_finished()
            && stderr.is_finished()
        {
            return Ok(Output {
                status,
                stdout: stdout.join().unwrap()?,
                stderr: stderr.join().unwrap()?,
            });
        }
        if start.elapsed() >= limit {
            #[cfg(unix)]
            let _ = Command::new("/bin/kill")
                .args(["-KILL", "--", &format!("-{}", child.id())])
                .status();
            let _ = child.kill();
            child.wait()?;
            bail!("watchdog exceeded {limit:?}")
        }
        thread::sleep(Duration::from_millis(25));
    }
}

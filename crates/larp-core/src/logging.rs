//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

struct LogWriter {
    tx: SyncSender<Box<[u8]>>,
    dropped: Arc<AtomicUsize>,
}

impl LogWriter {
    fn start<W: Write + Send + 'static>(
        mut output: W,
        capacity: usize,
    ) -> (Self, thread::JoinHandle<W>) {
        let (tx, rx) = sync_channel::<Box<[u8]>>(capacity);
        let dropped = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&dropped);
        let worker = thread::Builder::new()
            .name("larp-log".into())
            .spawn(move || {
                let mut out = io::BufWriter::new(&mut output);
                while let Ok(first) = rx.recv() {
                    for event in std::iter::once(first).chain(rx.try_iter()) {
                        let _ = out.write_all(&event);
                    }
                    let lost = counter.swap(0, Ordering::Relaxed);
                    if lost != 0 {
                        let _ = writeln!(out, "logging: {lost} log lines dropped");
                    }
                    let _ = out.flush();
                }
                drop(out);
                output
            })
            .expect("start logging thread");
        (Self { tx, dropped }, worker)
    }
}

impl<'a> MakeWriter<'a> for LogWriter {
    type Writer = &'a Self;

    fn make_writer(&'a self) -> Self::Writer {
        self
    }
}

impl Write for &LogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // tracing-subscriber submits a complete formatted event in one write.
        if !buf.is_empty() && self.tx.try_send(buf.into()).is_err() {
            let lines =
                buf.iter().filter(|&&b| b == b'\n').count() + usize::from(!buf.ends_with(b"\n"));
            self.dropped.fetch_add(lines, Ordering::Relaxed);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        // Only the consumer may wait for stderr.
        Ok(())
    }
}

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT));
    let (writer, _worker) = LogWriter::start(io::stderr(), 1024);
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(writer),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn preserves_order() {
        let (log, worker) = LogWriter::start(Vec::new(), 4);
        for line in ["first\n", "second\n", "third\n"] {
            log.make_writer().write_all(line.as_bytes()).unwrap();
        }
        drop(log);
        assert_eq!(worker.join().unwrap(), b"first\nsecond\nthird\n");
    }

    struct Stalled {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    impl Write for Stalled {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let _ = self.entered.send(());
            let _ = self.release.recv();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn full_queue_never_waits_for_stderr() {
        let (entered, blocked) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let sink = Stalled {
            entered,
            release: wait,
        };
        let (log, worker) = LogWriter::start(sink, 1);
        let producer = std::thread::spawn(move || {
            let mut writer = log.make_writer();
            writer.write_all(b"in flight\n").unwrap();
            blocked.recv().unwrap();
            writer.write_all(b"queued\n").unwrap();
            writer.write_all(b"lost\nalso lost\n").unwrap();
            done.send(log.dropped.load(Ordering::Relaxed)).unwrap();
        });
        let count = result.recv_timeout(Duration::from_millis(500));
        drop(release);
        producer.join().unwrap();
        worker.join().unwrap();
        assert_eq!(count, Ok(2));
    }
}

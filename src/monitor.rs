use crate::backend::MetricsBackend;
use crate::types::GpuSnapshot;
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;
use tokio::task::JoinHandle;

/// Configuration for the GPU monitor polling loop.
pub struct MonitorConfig {
    pub interval: Duration,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(1),
        }
    }
}

/// Async GPU monitor that polls backends on a dedicated thread
/// and publishes snapshots via a `watch` channel.
pub struct GpuMonitor {
    rx: watch::Receiver<Vec<GpuSnapshot>>,
    shutdown: Arc<AtomicBool>,
    _handle: JoinHandle<()>,
}

impl GpuMonitor {
    /// Start the monitor with the given backends and config.
    ///
    /// Backends are moved onto a dedicated blocking thread. The monitor
    /// polls all backends at `config.interval` and publishes a combined
    /// `Vec<GpuSnapshot>` via a `watch` channel.
    pub fn start(backends: Vec<Box<dyn MetricsBackend>>, config: MonitorConfig) -> Result<Self> {
        if backends.is_empty() {
            anyhow::bail!("No GPU backends available");
        }

        let (tx, rx) = watch::channel(Vec::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = shutdown.clone();

        let handle = tokio::task::spawn_blocking(move || {
            Self::poll_loop(backends, config.interval, &tx, &shutdown_flag);
        });

        Ok(Self {
            rx,
            shutdown,
            _handle: handle,
        })
    }

    /// Get the latest GPU snapshots (non-blocking).
    pub fn latest(&self) -> Vec<GpuSnapshot> {
        self.rx.borrow().clone()
    }

    /// Get a `watch::Receiver` to observe snapshot updates.
    pub fn subscribe(&self) -> watch::Receiver<Vec<GpuSnapshot>> {
        self.rx.clone()
    }

    fn poll_loop(
        mut backends: Vec<Box<dyn MetricsBackend>>,
        interval: Duration,
        tx: &watch::Sender<Vec<GpuSnapshot>>,
        shutdown: &AtomicBool,
    ) {
        while !shutdown.load(Ordering::Relaxed) {
            let mut snapshots = Vec::new();

            for backend in &mut backends {
                match backend.poll() {
                    Ok(mut metrics) => snapshots.append(&mut metrics),
                    Err(e) => log::warn!("Backend poll failed: {e}"),
                }
            }

            if tx.send(snapshots).is_err() {
                break; // all receivers dropped
            }

            std::thread::sleep(interval);
        }
    }
}

impl Drop for GpuMonitor {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }
}

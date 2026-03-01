use crate::backend::MetricsBackend;
use crate::types::{GpuSnapshot, GpuVendor};
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// Specifies which GPU to monitor.
#[derive(Debug, Clone)]
pub enum GpuSelector {
    /// Select by GPU name (exact or partial match).
    ByName(String),
    /// Select by vendor.
    ByVendor(GpuVendor),
    /// Select by index (order from backends).
    ByIndex(usize),
    /// Select first available GPU.
    First,
    /// Select all GPUs.
    All,
}

impl GpuSelector {
    fn matches(&self, snapshot: &GpuSnapshot, index: usize) -> bool {
        match self {
            Self::ByName(name) => snapshot.name.contains(name),
            Self::ByVendor(vendor) => snapshot.vendor == *vendor,
            Self::ByIndex(i) => index == *i,
            Self::First => index == 0,
            Self::All => true,
        }
    }
}

/// Metrics to include in updates.
#[derive(Debug, Clone, Copy)]
pub struct MetricFlags {
    pub vram: bool,
    pub compute: bool,
    pub power: bool,
}

impl MetricFlags {
    pub const ALL: Self = Self {
        vram: true,
        compute: true,
        power: true,
    };

    pub const VRAM: Self = Self {
        vram: true,
        compute: false,
        power: false,
    };

    pub const COMPUTE: Self = Self {
        vram: false,
        compute: true,
        power: false,
    };

    pub const VRAM_COMPUTE: Self = Self {
        vram: true,
        compute: true,
        power: false,
    };
}

/// Filtered GPU metrics update.
#[derive(Debug, Clone)]
pub struct GpuUpdate {
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_used_mb: Option<u64>,
    pub vram_total_mb: Option<u64>,
    pub compute_pct: Option<f64>,
    pub power_watts: Option<f64>,
    pub timestamp: std::time::Instant,
}

impl GpuUpdate {
    fn from_snapshot(snapshot: &GpuSnapshot, flags: MetricFlags) -> Self {
        Self {
            name: snapshot.name.clone(),
            vendor: snapshot.vendor,
            vram_used_mb: if flags.vram { Some(snapshot.vram.used_mb) } else { None },
            vram_total_mb: if flags.vram { Some(snapshot.vram.total_mb) } else { None },
            compute_pct: if flags.compute { Some(snapshot.compute_pct) } else { None },
            power_watts: if flags.power { snapshot.power_watts } else { None },
            timestamp: snapshot.timestamp,
        }
    }
}

/// Builder for GPU metric listeners.
pub struct GpuListenerBuilder {
    selector: GpuSelector,
    metrics: MetricFlags,
    interval: Duration,
    buffer_size: usize,
}

impl GpuListenerBuilder {
    /// Create a builder for the specified GPU.
    pub fn for_gpu(selector: GpuSelector) -> Self {
        Self {
            selector,
            metrics: MetricFlags::ALL,
            interval: Duration::from_secs(1),
            buffer_size: 32,
        }
    }

    /// Set which metrics to include.
    pub fn metrics(mut self, flags: MetricFlags) -> Self {
        self.metrics = flags;
        self
    }

    /// Set polling interval.
    pub fn interval(mut self, interval: Duration) -> Self {
        self.interval = interval;
        self
    }

    /// Set channel buffer size (default: 32).
    pub fn buffer_size(mut self, size: usize) -> Self {
        self.buffer_size = size;
        self
    }

    /// Build and start the listener.
    pub fn build(self) -> Result<GpuListener> {
        let backends = crate::discover_backends();
        if backends.is_empty() {
            anyhow::bail!("No GPU backends available");
        }

        let (tx, rx) = mpsc::channel(self.buffer_size);
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = shutdown.clone();

        let selector = self.selector;
        let metrics = self.metrics;
        let interval = self.interval;

        let handle = tokio::task::spawn_blocking(move || {
            poll_and_push(backends, selector, metrics, interval, tx, &shutdown_flag);
        });

        Ok(GpuListener {
            rx,
            shutdown,
            _handle: handle,
        })
    }
}

fn poll_and_push(
    mut backends: Vec<Box<dyn MetricsBackend>>,
    selector: GpuSelector,
    metrics: MetricFlags,
    interval: Duration,
    tx: mpsc::Sender<GpuUpdate>,
    shutdown: &AtomicBool,
) {
    while !shutdown.load(Ordering::Relaxed) {
        let mut all_snapshots = Vec::new();

        for backend in &mut backends {
            if let Ok(mut snapshots) = backend.poll() {
                all_snapshots.append(&mut snapshots);
            }
        }

        // Apply selector and convert to updates
        for (index, snapshot) in all_snapshots.iter().enumerate() {
            if selector.matches(snapshot, index) {
                let update = GpuUpdate::from_snapshot(snapshot, metrics);
                // Try send, don't block if receiver is gone
                if tx.try_send(update).is_err() {
                    return; // Receiver dropped
                }
            }
        }

        std::thread::sleep(interval);
    }
}

/// GPU metric listener that receives push updates.
pub struct GpuListener {
    rx: mpsc::Receiver<GpuUpdate>,
    shutdown: Arc<AtomicBool>,
    _handle: JoinHandle<()>,
}

impl GpuListener {
    /// Receive the next GPU update (async).
    pub async fn recv(&mut self) -> Option<GpuUpdate> {
        self.rx.recv().await
    }

    /// Try to receive without blocking.
    pub fn try_recv(&mut self) -> Result<GpuUpdate, mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}

impl Drop for GpuListener {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }
}
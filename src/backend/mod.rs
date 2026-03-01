use crate::types::GpuSnapshot;
use anyhow::Result;

/// A backend that polls GPU metrics from a vendor-specific driver API.
///
/// Each backend owns its driver handles and produces snapshots for
/// all GPUs it manages. Backends are polled from a dedicated thread,
/// so they must be `Send` but do NOT need to be `Sync`.
pub trait MetricsBackend: Send {
    /// Poll current metrics for all GPUs managed by this backend.
    fn poll(&mut self) -> Result<Vec<GpuSnapshot>>;
}

#[cfg(not(target_os = "macos"))]
pub mod nvidia;

#[cfg(target_os = "windows")]
pub mod amd;

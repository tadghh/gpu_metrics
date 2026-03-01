pub mod backend;
pub mod builder;
pub mod monitor;
pub mod types;

pub use monitor::{GpuMonitor, MonitorConfig};
pub use types::{GpuSnapshot, GpuVendor, VramInfo};

pub use builder::{GpuListener, GpuListenerBuilder, GpuSelector, GpuUpdate, MetricFlags};
use anyhow::Result;
use backend::MetricsBackend;

/// Discover all available GPU backends at runtime.
///
/// Tries each vendor-specific driver API and collects the ones
/// that initialize successfully. Backends that fail (e.g. driver
/// not installed, no compatible hardware) are silently skipped.
pub fn discover_backends() -> Vec<Box<dyn MetricsBackend>> {
    let mut backends: Vec<Box<dyn MetricsBackend>> = Vec::new();

    #[cfg(not(target_os = "macos"))]
    {
        match backend::nvidia::NvmlBackend::new() {
            Ok(b) => {
                log::info!("NVML backend initialized");
                backends.push(Box::new(b));
            }
            Err(e) => log::debug!("NVML unavailable: {e}"),
        }
    }

    #[cfg(target_os = "windows")]
    {
        match backend::amd::AdlxBackend::new() {
            Ok(b) => {
                log::info!("ADLX backend initialized");
                backends.push(Box::new(b));
            }
            Err(e) => log::debug!("ADLX unavailable: {e}"),
        }
    }

    backends
}

/// Convenience: discover backends and start the monitor in one call.
pub fn start(config: MonitorConfig) -> Result<GpuMonitor> {
    let backends = discover_backends();
    GpuMonitor::start(backends, config)
}

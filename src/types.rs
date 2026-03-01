use std::fmt;
use std::time::Instant;

/// Snapshot of a single GPU's metrics at a point in time.
#[derive(Debug, Clone)]
pub struct GpuSnapshot {
    pub name: String,
    pub vendor: GpuVendor,
    pub vram: VramInfo,
    pub compute_pct: f64,
    pub power_watts: Option<f64>,
    pub timestamp: Instant,
}

/// GPU hardware vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => write!(f, "NVIDIA"),
            Self::Amd => write!(f, "AMD"),
            Self::Intel => write!(f, "Intel"),
        }
    }
}

/// VRAM usage information.
#[derive(Debug, Clone, Copy)]
pub struct VramInfo {
    pub used_mb: u64,
    pub total_mb: u64,
}

impl VramInfo {
    pub fn usage_pct(&self) -> f64 {
        if self.total_mb == 0 {
            return 0.0;
        }
        (self.used_mb as f64 / self.total_mb as f64) * 100.0
    }
}

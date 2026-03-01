use super::MetricsBackend;
use crate::types::{GpuSnapshot, GpuVendor, VramInfo};
use anyhow::{Context, Result};
use nvml_wrapper::Nvml;
use std::time::Instant;

pub struct NvmlBackend {
    nvml: Nvml,
}

impl NvmlBackend {
    pub fn new() -> Result<Self> {
        let nvml = Nvml::init().context("NVML init failed")?;
        let count = nvml.device_count().context("NVML device count failed")?;
        if count == 0 {
            anyhow::bail!("No NVIDIA devices found");
        }
        Ok(Self { nvml })
    }
}

impl MetricsBackend for NvmlBackend {
    fn poll(&mut self) -> Result<Vec<GpuSnapshot>> {
        let count = self.nvml.device_count()?;
        let now = Instant::now();
        let mut out = Vec::with_capacity(count as usize);

        for i in 0..count {
            let device = match self.nvml.device_by_index(i) {
                Ok(d) => d,
                Err(e) => {
                    log::warn!("NVML: skipping device {i}: {e}");
                    continue;
                }
            };

            let name = device.name().unwrap_or_else(|_| format!("NVIDIA GPU {i}"));

            let mem = device.memory_info().context("NVML memory_info")?;
            let util = device
                .utilization_rates()
                .context("NVML utilization_rates")?;

            let power_watts = device.power_usage().ok().map(|mw| mw as f64 / 1000.0);

            out.push(GpuSnapshot {
                name,
                vendor: GpuVendor::Nvidia,
                vram: VramInfo {
                    used_mb: mem.used / (1024 * 1024),
                    total_mb: mem.total / (1024 * 1024),
                },
                compute_pct: util.gpu as f64,
                power_watts,
                timestamp: now,
            });
        }

        Ok(out)
    }
}

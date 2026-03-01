use super::MetricsBackend;
use crate::types::{GpuSnapshot, GpuVendor, VramInfo};
use adlx::helper::AdlxHelper;
use anyhow::{Context, Result};
use std::sync::Mutex;
use std::time::Instant;

// ADLX singleton - ADLX doesn't support multiple concurrent instances
static ADLX_HELPER: Mutex<Option<AdlxHelper>> = Mutex::new(None);

pub struct AdlxBackend {
    _marker: std::marker::PhantomData<()>,
}

impl AdlxBackend {
    pub fn new() -> Result<Self> {
        // Initialize singleton if not already done
        let mut guard = ADLX_HELPER.lock().unwrap();
        if guard.is_none() {
            let helper = AdlxHelper::new().context("ADLX init failed")?;
            let system = helper.system();
            let gpus = system.gpus().context("ADLX GPU enumeration failed")?;
            if gpus.size() == 0 {
                anyhow::bail!("No AMD GPUs found via ADLX");
            }
            *guard = Some(helper);
        }
        drop(guard);

        Ok(Self {
            _marker: std::marker::PhantomData,
        })
    }
}

impl MetricsBackend for AdlxBackend {
    fn poll(&mut self) -> Result<Vec<GpuSnapshot>> {
        let guard = ADLX_HELPER.lock().unwrap();
        let helper = guard.as_ref().expect("ADLX not initialized");
        let system = helper.system();
        let gpu_list = system.gpus()?;
        let pms = system.performance_monitoring_services()?;
        let now = Instant::now();
        let mut out = Vec::with_capacity(gpu_list.size() as usize);

        for i in 0..gpu_list.size() {
            let gpu = match gpu_list.at(i) {
                Ok(g) => g,
                Err(e) => {
                    log::warn!("ADLX: skipping GPU {i}: {e}");
                    continue;
                }
            };

            let name = gpu
                .name()
                .map(|s| s.to_string())
                .unwrap_or_else(|_| format!("AMD GPU {i}"));

            let total_vram_mb = gpu.total_vram().unwrap_or(0) as u64;

            let metrics = pms
                .current_gpu_metrics(&gpu)
                .context("ADLX current_gpu_metrics")?;

            let used_vram_mb = metrics.vram().unwrap_or(0).max(0) as u64;
            let compute = metrics.usage().unwrap_or(0.0);
            let power = metrics.power().ok();

            out.push(GpuSnapshot {
                name,
                vendor: GpuVendor::Amd,
                vram: VramInfo {
                    used_mb: used_vram_mb,
                    total_mb: total_vram_mb,
                },
                compute_pct: compute,
                power_watts: power,
                timestamp: now,
            });
        }

        Ok(out)
    }
}

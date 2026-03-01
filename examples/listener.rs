use gpu_metrics::{GpuListenerBuilder, GpuSelector, GpuVendor, MetricFlags};
use std::time::Duration;

/// Example: Monitor VRAM and compute for all NVIDIA GPUs
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();

    println!("Starting GPU listener for NVIDIA GPUs...\n");

    // Build listener for NVIDIA GPUs, only VRAM and compute metrics
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByVendor(GpuVendor::Nvidia))
        .metrics(MetricFlags::VRAM_COMPUTE)
        .interval(Duration::from_secs(1))
        .build()?;

    println!("Listening for updates (Ctrl+C to stop)...\n");

    // Receive updates in a loop
    while let Some(update) = listener.recv().await {
        println!("GPU: {}", update.name);
        
        if let (Some(used), Some(total)) = (update.vram_used_mb, update.vram_total_mb) {
            let pct = (used as f64 / total as f64) * 100.0;
            println!("  VRAM: {}/{}MB ({:.1}%)", used, total, pct);
        }

        if let Some(compute) = update.compute_pct {
            println!("  Compute: {:.1}%", compute);
        }

        println!();
    }

    Ok(())
}
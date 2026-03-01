use gpu_metrics::{GpuListenerBuilder, GpuSelector, MetricFlags};
use std::time::Duration;

/// Example: Different listeners for different metrics
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();

    println!("Starting selective metric monitoring...\n");

    // Create multiple listeners with different configurations
    
    // 1. Fast VRAM monitoring for first GPU
    let mut vram_listener = GpuListenerBuilder::for_gpu(GpuSelector::First)
        .metrics(MetricFlags::VRAM)
        .interval(Duration::from_millis(250)) // Fast polling
        .build()?;

    // 2. Slower power monitoring for AMD GPU
    let mut power_listener = GpuListenerBuilder::for_gpu(GpuSelector::ByVendor(gpu_metrics::GpuVendor::Amd))
        .metrics(MetricFlags {
            vram: false,
            compute: false,
            power: true,
        })
        .interval(Duration::from_secs(2)) // Slower polling
        .build()?;

    // Spawn tasks for each listener
    let vram_task = tokio::spawn(async move {
        println!("[VRAM Monitor] Started");
        while let Some(update) = vram_listener.recv().await {
            if let (Some(used), Some(total)) = (update.vram_used_mb, update.vram_total_mb) {
                println!("[VRAM] {}: {}/{}MB", update.name, used, total);
            }
        }
    });

    let power_task = tokio::spawn(async move {
        println!("[Power Monitor] Started");
        while let Some(update) = power_listener.recv().await {
            if let Some(power) = update.power_watts {
                println!("[POWER] {}: {:.1}W", update.name, power);
            }
        }
    });

    // Wait for tasks (they'll run until Ctrl+C)
    tokio::select! {
        _ = vram_task => println!("VRAM monitor stopped"),
        _ = power_task => println!("Power monitor stopped"),
    }

    Ok(())
}
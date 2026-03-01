use gpu_metrics::{GpuListenerBuilder, GpuSelector, MetricFlags};
use std::collections::HashMap;
use std::time::Duration;

/// Example: Monitor all GPUs and track metrics per GPU
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();

    println!("Starting multi-GPU monitor...\n");

    // Monitor ALL GPUs with ALL metrics
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::All)
        .metrics(MetricFlags::ALL)
        .interval(Duration::from_millis(500))
        .buffer_size(64) // Larger buffer for multiple GPUs
        .build()?;

    // Track latest metrics per GPU
    let mut gpu_states = HashMap::new();

    println!("Monitoring all GPUs (Ctrl+C to stop)...\n");

    while let Some(update) = listener.recv().await {
        gpu_states.insert(update.name.clone(), update);

        // Clear screen and show all GPUs
        print!("\x1B[2J\x1B[1;1H"); // Clear screen
        println!("=== GPU Monitor ===\n");

        for (name, state) in &gpu_states {
            println!("{} [{}]", name, state.vendor);
            
            if let (Some(used), Some(total)) = (state.vram_used_mb, state.vram_total_mb) {
                let pct = (used as f64 / total as f64) * 100.0;
                print!("  VRAM: {}/{}MB ({:.1}%) ", used, total, pct);
            }

            if let Some(compute) = state.compute_pct {
                print!("| Compute: {:.1}% ", compute);
            }

            if let Some(power) = state.power_watts {
                print!("| Power: {:.1}W", power);
            }

            println!("\n");
        }
    }

    Ok(())
}
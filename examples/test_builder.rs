/// Manual test for builder API - run with: cargo run -p gpu_metrics --example test_builder
use gpu_metrics::{GpuListenerBuilder, GpuSelector, MetricFlags, GpuVendor};
use std::time::Duration;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();
    println!("=== GPU Listener Builder API Test ===\n");

    // Test 1: First GPU with all metrics
    println!("Test 1: First GPU, all metrics");
    {
        let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::First)
            .interval(Duration::from_millis(500))
            .build()?;
        
        if let Some(update) = listener.recv().await {
            println!("✓ {}: VRAM {}MB, Compute {:.1}%, Power {:?}W\n",
                update.name,
                update.vram_used_mb.unwrap_or(0),
                update.compute_pct.unwrap_or(0.0),
                update.power_watts
            );
        }
    }

    // Test 2: NVIDIA GPU with VRAM only
    println!("Test 2: NVIDIA GPU, VRAM only");
    {
        let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByVendor(GpuVendor::Nvidia))
            .metrics(MetricFlags::VRAM)
            .interval(Duration::from_millis(500))
            .build()?;
        
        if let Some(update) = listener.recv().await {
            assert!(update.compute_pct.is_none(), "Compute should be None");
            assert!(update.power_watts.is_none(), "Power should be None");
            println!("✓ {}: VRAM {}/{}MB\n",
                update.name,
                update.vram_used_mb.unwrap_or(0),
                update.vram_total_mb.unwrap_or(0)
            );
        }
    }

    // Test 3: AMD GPU with compute and power
    println!("Test 3: AMD GPU, compute and power");
    {
        let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByVendor(GpuVendor::Amd))
            .metrics(MetricFlags {
                vram: false,
                compute: true,
                power: true,
            })
            .interval(Duration::from_millis(500))
            .build()?;
        
        if let Some(update) = listener.recv().await {
            assert!(update.vram_used_mb.is_none(), "VRAM should be None");
            println!("✓ {}: Compute {:.1}%, Power {:?}W\n",
                update.name,
                update.compute_pct.unwrap_or(0.0),
                update.power_watts
            );
        }
    }

    // Test 4: All GPUs
    println!("Test 4: All GPUs");
    {
        let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::All)
            .interval(Duration::from_millis(200))
            .buffer_size(64)
            .build()?;
        
        let mut seen = std::collections::HashSet::new();
        let timeout = tokio::time::Instant::now() + Duration::from_secs(2);
        
        while tokio::time::Instant::now() < timeout {
            if let Ok(Some(update)) = tokio::time::timeout(
                Duration::from_millis(300),
                listener.recv()
            ).await {
                seen.insert(update.name.clone());
            }
        }
        
        println!("✓ Found {} GPU(s):", seen.len());
        for name in seen {
            println!("  - {}", name);
        }
        println!();
    }

    // Test 5: By name selector
    println!("Test 5: By name (partial match 'Radeon')");
    {
        let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByName("Radeon".to_string()))
            .interval(Duration::from_millis(500))
            .build()?;
        
        if let Ok(Some(update)) = tokio::time::timeout(
            Duration::from_secs(2),
            listener.recv()
        ).await {
            println!("✓ Found: {}\n", update.name);
        } else {
            println!("✗ No Radeon GPU found (expected if only NVIDIA present)\n");
        }
    }

    println!("=== All tests completed ===");
    Ok(())
}
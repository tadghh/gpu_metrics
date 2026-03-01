use serial_test::serial;
use gpu_metrics::{GpuListenerBuilder, GpuSelector, MetricFlags, GpuVendor};
use std::time::Duration;

#[tokio::test]
async fn listener_receives_updates_for_specific_gpu() {
    // Select first NVIDIA GPU
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByVendor(GpuVendor::Nvidia))
        .metrics(MetricFlags::VRAM_COMPUTE)
        .interval(Duration::from_millis(100))
        .build()
        .expect("Failed to build listener");

    // Should receive at least 2 updates in 250ms
    let update1 = listener.recv().await.expect("First update");
    assert_eq!(update1.vendor, GpuVendor::Nvidia);
    assert!(update1.vram_used_mb.is_some());
    assert!(update1.vram_total_mb.is_some());
    assert!(update1.compute_pct.is_some());
    assert!(update1.power_watts.is_none()); // We didn't request power

    let update2 = listener.recv().await.expect("Second update");
    assert_eq!(update2.vendor, GpuVendor::Nvidia);
    assert!(update2.vram_used_mb.is_some());
}

#[serial(adlx)]
#[tokio::test]
async fn listener_for_amd_gpu() {
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByVendor(GpuVendor::Amd))
        .metrics(MetricFlags::ALL)
        .interval(Duration::from_millis(100))
        .build()
        .expect("Failed to build listener");

    let update = listener.recv().await.expect("AMD update");
    assert_eq!(update.vendor, GpuVendor::Amd);
    assert!(update.vram_used_mb.is_some());
    assert!(update.compute_pct.is_some());
    // AMD should have power
    assert!(update.power_watts.is_some());
}

#[tokio::test]
async fn listener_by_name_partial_match() {
    // Partial match on "2080" for NVIDIA RTX 2080
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::ByName("2080".to_string()))
        .metrics(MetricFlags::VRAM)
        .interval(Duration::from_millis(100))
        .build()
        .expect("Failed to build listener");

    let update = listener.recv().await.expect("Named GPU update");
    assert!(update.name.contains("2080"));
    assert!(update.vram_used_mb.is_some());
    assert!(update.vram_total_mb.is_some());
    assert!(update.compute_pct.is_none()); // Only requested VRAM
    assert!(update.power_watts.is_none());
}

#[serial(adlx)]
#[tokio::test]
async fn listener_all_gpus() {
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::All)
        .metrics(MetricFlags::COMPUTE)
        .interval(Duration::from_millis(100))
        .buffer_size(64) // Larger buffer for multiple GPUs
        .build()
        .expect("Failed to build listener");

    // Should get updates for both NVIDIA and AMD
    let mut nvidia_seen = false;
    let mut amd_seen = false;

    for _ in 0..10 {
        if let Some(update) = listener.recv().await {
            match update.vendor {
                GpuVendor::Nvidia => nvidia_seen = true,
                GpuVendor::Amd => amd_seen = true,
                _ => {}
            }
            assert!(update.compute_pct.is_some());
            assert!(update.vram_used_mb.is_none()); // Only requested compute
        }

        if nvidia_seen && amd_seen {
            break;
        }
    }

    assert!(nvidia_seen, "Should have seen NVIDIA GPU");
    assert!(amd_seen, "Should have seen AMD GPU");
}

#[serial(adlx)]
#[tokio::test]
async fn listener_first_gpu() {
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::First)
        .metrics(MetricFlags::ALL)
        .build()
        .expect("Failed to build listener");

    let update = listener.recv().await.expect("First GPU update");
    // First GPU should be consistent
    let first_name = update.name.clone();

    let update2 = listener.recv().await.expect("Second update");
    assert_eq!(update2.name, first_name, "Should always be same GPU");
}

#[serial(adlx)]
#[tokio::test]
async fn listener_drops_cleanly() {
    let listener = GpuListenerBuilder::for_gpu(GpuSelector::First)
        .interval(Duration::from_millis(50))
        .build()
        .expect("Failed to build listener");

    // Drop immediately
    drop(listener);
    // Should not panic or hang
}

#[serial(adlx)]
#[tokio::test]
async fn try_recv_non_blocking() {
    let mut listener = GpuListenerBuilder::for_gpu(GpuSelector::First)
        .interval(Duration::from_secs(10)) // Long interval
        .build()
        .expect("Failed to build listener");

    // Immediate try_recv should be empty
    match listener.try_recv() {
        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {} // Expected
        _ => panic!("Should be empty"),
    }

    // Wait a bit for first update
    tokio::time::sleep(Duration::from_millis(100)).await;
    
    // Now should have something
    let update = listener.try_recv().expect("Should have update after wait");
    assert!(!update.name.is_empty());
}
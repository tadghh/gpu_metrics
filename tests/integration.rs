//! Integration tests for gpu_metrics — requires real GPU hardware.
//!
//! Run with: `cargo test -p gpu_metrics -- --nocapture`

use std::time::Duration;

use gpu_metrics::backend::MetricsBackend;
use gpu_metrics::{GpuSnapshot, GpuVendor, MonitorConfig, VramInfo};
use serial_test::serial;

// ── Helpers ─────────────────────────────────────────────────────────

fn init_logger() {
    let _ = env_logger::builder().is_test(true).try_init();
}

/// Validate that a snapshot contains sane, physically possible values.
fn assert_snapshot_sane(snap: &GpuSnapshot) {
    assert!(!snap.name.is_empty(), "GPU name must not be empty");

    assert!(
        matches!(
            snap.vendor,
            GpuVendor::Nvidia | GpuVendor::Amd | GpuVendor::Intel
        ),
        "Unknown vendor: {:?}",
        snap.vendor
    );

    // Every discrete GPU has VRAM.
    assert!(
        snap.vram.total_mb > 0,
        "VRAM total must be > 0, got {}",
        snap.vram.total_mb
    );

    assert!(
        snap.vram.used_mb <= snap.vram.total_mb,
        "VRAM used ({}) exceeds total ({})",
        snap.vram.used_mb,
        snap.vram.total_mb
    );

    assert!(
        (0.0..=100.0).contains(&snap.compute_pct),
        "Compute % out of range: {}",
        snap.compute_pct
    );

    // Power watts, if present, must be non-negative and reasonable.
    if let Some(watts) = snap.power_watts {
        assert!(watts >= 0.0, "Power must be >= 0, got {}", watts);
        assert!(watts < 1000.0, "Power unreasonably high: {}W", watts);
    }
}

fn print_snapshots(label: &str, snapshots: &[GpuSnapshot]) {
    eprintln!("{label} ({} GPU(s)):", snapshots.len());
    for snap in snapshots {
        eprintln!(
            "  [{}] {} — VRAM {}/{}MB ({:.1}%), Compute {:.1}%, Power {}",
            snap.vendor,
            snap.name,
            snap.vram.used_mb,
            snap.vram.total_mb,
            snap.vram.usage_pct(),
            snap.compute_pct,
            match snap.power_watts {
                Some(w) => format!("{w:.1}W"),
                None => "N/A".into(),
            },
        );
    }
}

// ── NVIDIA Backend ──────────────────────────────────────────────────

#[cfg(not(target_os = "macos"))]
mod nvidia {
    use super::*;
    use gpu_metrics::backend::nvidia::NvmlBackend;

    #[test]
    fn backend_init() {
        init_logger();
        let backend = NvmlBackend::new();
        assert!(
            backend.is_ok(),
            "NvmlBackend::new() failed: {:?}",
            backend.err()
        );
    }

    #[test]
    fn backend_poll_returns_snapshots() {
        init_logger();
        let mut backend = NvmlBackend::new().expect("NVML init failed");
        let snapshots = backend.poll().expect("poll() failed");

        assert!(!snapshots.is_empty(), "NVML poll returned no snapshots");

        for snap in &snapshots {
            assert_eq!(snap.vendor, GpuVendor::Nvidia);
            assert_snapshot_sane(snap);
        }

        print_snapshots("NVIDIA", &snapshots);
    }

    #[test]
    fn backend_poll_is_repeatable() {
        init_logger();
        let mut backend = NvmlBackend::new().expect("NVML init failed");

        let first = backend.poll().expect("first poll failed");
        std::thread::sleep(Duration::from_millis(100));
        let second = backend.poll().expect("second poll failed");

        assert_eq!(
            first.len(),
            second.len(),
            "GPU count changed between polls"
        );

        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.name, b.name, "GPU name changed between polls");
            assert_eq!(a.vendor, b.vendor);
            assert_eq!(
                a.vram.total_mb, b.vram.total_mb,
                "VRAM total changed between polls"
            );
        }
    }
}

// ── AMD Backend ─────────────────────────────────────────────────────

#[cfg(target_os = "windows")]
mod amd {
    use super::*;
    use gpu_metrics::backend::amd::AdlxBackend;

    #[serial(adlx)]
    #[test]
    fn backend_init() {
        init_logger();
        let backend = AdlxBackend::new();
        assert!(
            backend.is_ok(),
            "AdlxBackend::new() failed: {:?}",
            backend.err()
        );
    }

    #[serial(adlx)]
    #[test]
    fn backend_poll_returns_snapshots() {
        init_logger();
        let mut backend = AdlxBackend::new().expect("ADLX init failed");
        let snapshots = backend.poll().expect("poll() failed");

        assert!(!snapshots.is_empty(), "ADLX poll returned no snapshots");

        for snap in &snapshots {
            assert_eq!(snap.vendor, GpuVendor::Amd);
            assert_snapshot_sane(snap);
        }

        print_snapshots("AMD", &snapshots);
    }

    #[serial(adlx)]
    #[test]
    fn backend_poll_is_repeatable() {
        init_logger();
        let mut backend = AdlxBackend::new().expect("ADLX init failed");

        let first = backend.poll().expect("first poll failed");
        std::thread::sleep(Duration::from_millis(100));
        let second = backend.poll().expect("second poll failed");

        assert_eq!(
            first.len(),
            second.len(),
            "GPU count changed between polls"
        );

        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.vendor, b.vendor);
            assert_eq!(a.vram.total_mb, b.vram.total_mb);
        }
    }
}

// ── Discovery ───────────────────────────────────────────────────────

#[serial(adlx)]
#[test]
fn discover_finds_both_vendors() {
    init_logger();
    let backends = gpu_metrics::discover_backends();

    // System has both NVIDIA + AMD.
    assert!(
        backends.len() >= 2,
        "Expected at least 2 backends (NVIDIA + AMD), found {}",
        backends.len()
    );
}

#[serial(adlx)]
#[test]
fn discover_all_backends_poll_successfully() {
    init_logger();
    let mut backends = gpu_metrics::discover_backends();

    let mut total_gpus = 0;
    for backend in &mut backends {
        let snapshots = backend.poll().expect("backend poll failed");
        assert!(!snapshots.is_empty());
        for snap in &snapshots {
            assert_snapshot_sane(snap);
        }
        total_gpus += snapshots.len();
    }

    assert!(
        total_gpus >= 2,
        "Expected at least 2 GPUs total, found {}",
        total_gpus
    );
}

#[serial(adlx)]
#[test]
fn discover_covers_nvidia_and_amd() {
    init_logger();
    let mut backends = gpu_metrics::discover_backends();

    let mut vendors = std::collections::HashSet::new();
    for backend in &mut backends {
        let snapshots = backend.poll().expect("poll failed");
        for snap in &snapshots {
            vendors.insert(snap.vendor);
        }
    }

    assert!(
        vendors.contains(&GpuVendor::Nvidia),
        "No NVIDIA GPU found, vendors: {:?}",
        vendors
    );
    assert!(
        vendors.contains(&GpuVendor::Amd),
        "No AMD GPU found, vendors: {:?}",
        vendors
    );
}

// ── Monitor ─────────────────────────────────────────────────────────

#[serial(adlx)]
#[tokio::test]
async fn monitor_returns_snapshots() {
    init_logger();
    let config = MonitorConfig {
        interval: Duration::from_millis(200),
    };

    let monitor = gpu_metrics::start(config).expect("monitor start failed");

    // Give the poll loop time to complete at least one cycle.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let snapshots = monitor.latest();
    assert!(
        !snapshots.is_empty(),
        "Monitor returned no snapshots after 500ms"
    );

    for snap in &snapshots {
        assert_snapshot_sane(snap);
    }

    print_snapshots("Monitor", &snapshots);
}

#[serial(adlx)]
#[tokio::test]
async fn monitor_subscribe_receives_updates() {
    init_logger();
    let config = MonitorConfig {
        interval: Duration::from_millis(200),
    };

    let monitor = gpu_metrics::start(config).expect("monitor start failed");
    let mut rx = monitor.subscribe();

    // Wait for first non-empty update via the watch channel.
    let result = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            rx.changed().await.expect("watch channel closed unexpectedly");
            let snaps = rx.borrow().clone();
            if !snaps.is_empty() {
                return snaps;
            }
        }
    })
    .await;

    let snapshots = result.expect("Timed out waiting for monitor update");
    assert!(!snapshots.is_empty());

    for snap in &snapshots {
        assert_snapshot_sane(snap);
    }
}

#[serial(adlx)]
#[tokio::test]
async fn monitor_polls_repeatedly() {
    init_logger();
    let config = MonitorConfig {
        interval: Duration::from_millis(200),
    };

    let monitor = gpu_metrics::start(config).expect("monitor start failed");

    // Wait for first poll.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let first = monitor.latest();

    // Wait for another cycle.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let second = monitor.latest();

    assert!(!first.is_empty(), "First snapshot empty");
    assert!(!second.is_empty(), "Second snapshot empty");

    // GPU count and identity should be stable.
    assert_eq!(
        first.len(),
        second.len(),
        "GPU count changed between monitor polls"
    );

    for (a, b) in first.iter().zip(second.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.vendor, b.vendor);
        assert_eq!(a.vram.total_mb, b.vram.total_mb);
    }
}

#[serial(adlx)]
#[tokio::test]
async fn monitor_shuts_down_on_drop() {
    init_logger();
    let config = MonitorConfig {
        interval: Duration::from_millis(100),
    };

    let monitor = gpu_metrics::start(config).expect("monitor start failed");
    tokio::time::sleep(Duration::from_millis(300)).await;

    // Drop the monitor — should signal shutdown to the poll thread.
    drop(monitor);

    // If the thread ignores shutdown, the test process will hang on exit.
    // Give it a moment to clean up.
    tokio::time::sleep(Duration::from_millis(300)).await;
}

// ── VramInfo unit tests ─────────────────────────────────────────────

#[test]
fn vram_usage_pct_basic() {
    let half = VramInfo {
        used_mb: 4096,
        total_mb: 8192,
    };
    assert!(
        (half.usage_pct() - 50.0).abs() < 0.01,
        "Expected ~50%, got {}",
        half.usage_pct()
    );

    let empty = VramInfo {
        used_mb: 0,
        total_mb: 8192,
    };
    assert!((empty.usage_pct() - 0.0).abs() < 0.01);

    let full = VramInfo {
        used_mb: 8192,
        total_mb: 8192,
    };
    assert!((full.usage_pct() - 100.0).abs() < 0.01);
}

#[test]
fn vram_usage_pct_zero_total() {
    let vram = VramInfo {
        used_mb: 0,
        total_mb: 0,
    };
    let pct = vram.usage_pct();
    // Should handle divide-by-zero gracefully.
    assert!(
        pct.is_nan() || pct == 0.0,
        "Expected NaN or 0.0 for 0/0, got {}",
        pct
    );
}

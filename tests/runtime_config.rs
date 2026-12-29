//! Isolated binary because setting the CPU thread count affects the entire process.
use rusttorch::{Result, reproducibility::RuntimeConfig};

#[test]
fn startup_rejects_bad_thread_count_before_modifying_runtime() -> Result<()> {
    let settings = RuntimeConfig {
        seed: 42,
        threads: Some(1),
    };
    rusttorch::reproducibility::RuntimeConfig::apply(settings)?;
    assert_eq!(tch::get_num_threads(), 1);
    let invalid = RuntimeConfig {
        threads: Some(0),
        ..settings
    };
    assert!(invalid.apply().is_err());
    assert_eq!(tch::get_num_threads(), 1);
    Ok(())
}

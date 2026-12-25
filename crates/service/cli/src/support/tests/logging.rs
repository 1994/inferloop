//! Which records dependencies build under a log filter.
use super::super::logging::dependency_level;
use log::LevelFilter;
use tracing_subscriber::EnvFilter;

/// A dependency's records are dropped at the call site unless some directive would print them.
#[test]
fn dependencies_log_no_finer_than_the_filter_prints() {
    for (directives, level) in [
        ("info", LevelFilter::Info),
        ("warn", LevelFilter::Warn),
        ("off", LevelFilter::Off),
        ("warn,tokenizers=trace", LevelFilter::Trace),
    ] {
        assert_eq!(
            dependency_level(&EnvFilter::new(directives)),
            level,
            "{directives}"
        );
    }
}

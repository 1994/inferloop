use super::super::slot_batch::recurrent::{ValueDevice, value_split};
use std::error::Error;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[test]
fn wave_split_uses_actual_head_grid_and_value_dimension() -> TestResult {
    for (sm, heads, dim, slots, expected) in [
        (32, 48, 128, 1, 4),
        (80, 48, 128, 1, 4),
        (170, 48, 128, 1, 4),
        (170, 48, 128, 2, 4),
        (170, 48, 128, 4, 4),
        (170, 48, 128, 16, 4),
        (170, 192, 128, 1, 4),
        (170, 16, 32, 1, 8),
        (170, 4, 32, 1, 32),
    ] {
        assert_eq!(
            value_split(
                ValueDevice {
                    multiprocessors: sm,
                    warp_size: 32
                },
                heads,
                dim,
                slots
            )?,
            expected
        );
    }
    Ok(())
}

#[test]
fn wave_split_minimizes_global_grid_distance() -> TestResult {
    for sm in [1, 32, 80, 170, 512] {
        for heads in [1, 4, 16, 48, 192] {
            for dim in [1, 32, 128] {
                for slots in [1, 2, 4, 16] {
                    let split = value_split(
                        ValueDevice {
                            multiprocessors: sm,
                            warp_size: 32,
                        },
                        heads,
                        dim,
                        slots,
                    )?;
                    assert!(split.is_power_of_two());
                    assert_eq!(dim % split, 0);
                    let target = usize::try_from(sm)?;
                    let distance = (slots * heads * split).abs_diff(target);
                    assert!(dim / split <= 32);
                    let mut alternative = (dim / 32).max(1);
                    while alternative <= dim {
                        assert!(distance <= (slots * heads * alternative).abs_diff(target));
                        alternative *= 2;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn wave_split_rejects_invalid_graph_or_device_geometry() {
    for (sm, heads, dim, slots) in [
        (0, 48, 128, 1),
        (170, 0, 128, 1),
        (170, 48, 0, 1),
        (170, 48, 3, 1),
        (170, 48, 128, 0),
        (170, usize::MAX, 128, 2),
    ] {
        assert!(
            value_split(
                ValueDevice {
                    multiprocessors: sm,
                    warp_size: 32
                },
                heads,
                dim,
                slots
            )
            .is_err()
        );
    }
    for warp_size in [0, 3] {
        assert!(
            value_split(
                ValueDevice {
                    multiprocessors: 170,
                    warp_size
                },
                48,
                128,
                1
            )
            .is_err()
        );
    }
}

mod staging;

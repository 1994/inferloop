use super::super::stem::{ConvStem, StemActivation, StemLayer, StemPositions};
use infer_core::Result;

fn layer(in_channels: usize, index: usize) -> StemLayer {
    StemLayer {
        in_channels,
        out_channels: 480,
        kernel: [3, 3],
        stride: [2, 2],
        padding: [1, 1],
        weight: format!("conv2d{index}.weight"),
        bias: format!("conv2d{index}.bias"),
    }
}

/// The Qwen3-Omni audio tower stem: 128 mel bins, 100-frame chunks, three stride-2 layers.
fn audio() -> ConvStem {
    ConvStem {
        height: 128,
        chunk_frames: 100,
        layers: vec![layer(1, 1), layer(480, 2), layer(480, 3)],
        activation: StemActivation::GeluErf,
        projection: "conv_out.weight".into(),
        width: 1280,
        positions: Some(StemPositions {
            max_timescale: 10_000.0,
        }),
    }
}

#[test]
fn each_layer_halves_both_axes_and_rows_flatten_channels_by_height() -> Result<()> {
    let stem = audio();
    assert_eq!(stem.shapes(100)?, [[64, 50], [32, 25], [16, 13]]);
    assert_eq!(stem.flattened()?, 480 * 16);
    Ok(())
}

#[test]
fn rows_match_the_reference_processor_token_counts() -> Result<()> {
    // `_get_feat_extract_output_lengths` of the Qwen3-Omni processor for these frame counts.
    for (frames, rows) in [
        (1, 1),
        (37, 5),
        (99, 13),
        (100, 13),
        (101, 14),
        (250, 33),
        (3001, 391),
    ] {
        assert_eq!(audio().rows(frames)?, rows, "{frames} frames");
    }
    Ok(())
}

#[test]
fn short_inputs_are_one_chunk_and_longer_ones_pad_the_last() -> Result<()> {
    let stem = audio();
    assert_eq!(stem.chunks(37)?, (37, 1));
    assert_eq!(stem.chunks(100)?, (100, 1));
    assert_eq!(stem.chunks(250)?, (100, 3));
    assert!(stem.chunks(0).is_err());
    let mut broken = audio();
    broken.layers[1].in_channels = 1;
    assert!(
        broken.shapes(100).is_err(),
        "channels must chain between layers"
    );
    Ok(())
}

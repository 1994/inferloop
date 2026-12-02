//! MLX affine-quantized tensors decoded to F32: the reference every device packer is checked
//! against.
use infer_core::{Error, Result};
use infer_ir::AffineFormat;

/// Bytes of one packed 32-bit code word.
const WORD_BYTES: usize = 4;

/// Decode a `[rows, columns]` affine-quantized matrix to F32 values, `scale * code + bias`.
///
/// `codes` holds each row's little-endian 32-bit words, and `scales` and `biases` one value per
/// group of each row, already widened to F32.
/// # Errors
/// Rejects a column count that is not whole groups or buffers whose lengths disagree with it.
pub fn dequantize_affine(
    format: AffineFormat,
    codes: &[u8],
    scales: &[f32],
    biases: &[f32],
    columns: usize,
    out: &mut [f32],
) -> Result<()> {
    let group = format.group() as usize;
    let per_word = format.codes_per_word() as usize;
    if columns == 0 || !columns.is_multiple_of(group) || !out.len().is_multiple_of(columns) {
        return Err(Error::invalid("affine columns must be whole groups"));
    }
    let rows = out.len() / columns;
    let groups = columns / group;
    if codes.len() != rows * columns / per_word * WORD_BYTES
        || scales.len() != rows * groups
        || biases.len() != rows * groups
    {
        return Err(Error::invalid(
            "affine payload sizes disagree with the matrix shape",
        ));
    }
    let mask = (1u32 << format.bits()) - 1;
    for (index, value) in out.iter_mut().enumerate() {
        let word = index / per_word * WORD_BYTES;
        let packed = u32::from_le_bytes([
            codes[word],
            codes[word + 1],
            codes[word + 2],
            codes[word + 3],
        ]);
        let slot = u32::try_from(index % per_word).map_err(|_| Error::invariant("code slot"))?;
        let shift = slot * format.bits();
        #[expect(
            clippy::cast_precision_loss,
            reason = "codes are at most 8 bits wide and convert to F32 exactly"
        )]
        let code = ((packed >> shift) & mask) as f32;
        let row_group = index / columns * groups + index % columns / group;
        *value = scales[row_group].mul_add(code, biases[row_group]);
    }
    Ok(())
}

//! Prints the generated GGML codebook header to stdout.
use infer_kernel_api::abi::codebook_header;

fn main() {
    print!("{}", codebook_header());
}

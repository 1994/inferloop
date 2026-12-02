//! Prints the generated kernel ABI header to stdout.
use infer_kernel_api::abi::header;

fn main() {
    print!("{}", header());
}

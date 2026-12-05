//! Package-level generation default loading.
mod read;
#[cfg(test)]
mod tests;

pub use read::load;

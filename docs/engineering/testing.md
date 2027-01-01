# 25. Test organization

English | [简体中文](../zh/engineering/testing.md)

A test can be recognized by its path. `tools/check/test-inventory.py` enforces the layout, the `#[ignore]` categories and collection, and its list of exceptions may only shrink.

## 25.1 Layout

```text
crates/<group>/<crate>/
  src/
    storage/gguf/
      mod.rs                  ends with #[cfg(test)] mod tests;
      arch.rs
      tests/
        mod.rs                private unit tests of gguf; declares mod arch;
        arch.rs               private unit tests of arch
  tests/
    integration.rs            the only host integration target (or integration/main.rs with submodules by domain); public API only
    device/main.rs            when needed: device scenarios through the public API
    fixtures/                 test data that is not Rust
crates/testing/               cases and doubles shared between crates (dev-only)
```

1. **Private unit tests** follow Tokio's layout. They live in `tests/` inside the directory of an existing production module (`src/<module>/tests/mod.rs` and `<topic>.rs`), mounted by one line of `#[cfg(test)] mod tests;` in that module. Not allowed: `#[test]` inside a production file, standalone `tests.rs`, `*_tests.rs` or `*_check.rs` files, test directories without production code, `#[path]` mounts for tests, and `../` includes.
2. **Tests that need only the public API** go in the crate's `tests/` integration target. As a rule each crate has one host integration target, which Cargo discovers by itself.
3. **Cases and doubles shared between crates** go in dev-only crates under `crates/testing/` and are used as dev-dependencies: the backend and storage conformance suites, CPU reference operators and protocol doubles.
4. **Visibility is not raised for tests**, and no public API or product feature is added for them. Delete cases that only mirror implementation branches and have no value for behavior.
5. **`#[ignore]` needs a category prefix**, `#[ignore = "<category>: <detail>"]`, for example `cuda-device`, `cuda-model`, `cuda-bench`, `attention-gate`, `linux-numa` or `postgres`. `python3 tools/check/test-inventory.py --list-category <category>` prints the filter list for a resource.

Tests of Python tools live with their tool and are collected by discovery, with a check on how many were collected.

## 25.2 Categories by resource

| Category | Content | Requirement |
|---|---|---|
| Host | Configuration, graphs, sampling, pure algorithms, state machines, network protocols | No GPU, toolkit or external model |
| Device | CUDA and Metal kernels, state, graph capture, small models | The platform is chosen explicitly; missing hardware or fixtures is a failure, not a skip |
| Model acceptance | The real CLI or service with a real checkpoint | Takes an explicit model, golden file and device |
| Performance | Timing, allocation, throughput, tail latency | A separate release harness that records hardware and baseline |

Zero tests, or only ignored ones, are not a successful device run. Tests that share a GPU, global environment variables or process-wide state run serially or in separate processes; CUDA device tests run one per process. Network tests use random ports, bounded waits and reliable cleanup. `examples/` holds only programs that demonstrate the public API; anything that asserts correctness is a test.

## 25.3 Writing tests

- To fix a bug, first write a failing test that reproduces it.
- Test observable behavior, properties, and failure and cleanup paths. A test that restates a constant or recomputes the expected value with the code under test is not coverage.
- Check numerics against an independent scalar reference (`crates/testing/cpu/reference-ops`). Cover tails, padding, masks, fully masked cases and finite output, and verify the complete output and resource cleanup, not just the first few tokens.
- Host tests and CUDA compilation without a device prove neither GPU support nor throughput. Use Miri for the host unsafe abstractions it applies to.

# Contributing

English | [简体中文](docs/zh/CONTRIBUTING.md)

Thank you for your interest in inferloop. Before you start, read the [README](README.md) and the [overview](docs/introduction.md). The [code layout](docs/architecture/layout.md) and [backend contracts](docs/backends/overview.md) *(both Chinese)* describe module boundaries in detail, and [AGENTS.md](AGENTS.md) has the full engineering rules in English.

Issues and pull requests are welcome in English or Chinese.

**Want to add a model?** [Adding a model](docs/models/adding-a-model.md) is a step-by-step guide. Most models need one file and no GPU kernel.

## Set up

1. Install Rust 1.101.0, the version in `rust-toolchain.toml` and also the oldest supported, and a C compiler.
2. Clone the repository. Without a GPU, `make test` runs the protocol and unit checks. To run models on your machine, use `make local-build`, which enables CUDA on Linux and Metal on macOS. On Windows, where GPU inference is a preview and still unverified, follow the [Windows section](docs/getting-started.md#windows-preview).
3. The full gates also need Python 3.12 or newer, `uv`, Go, `cargo-deny` and `cargo-audit`; see [Quality gates](docs/engineering/quality-gates.md).

## Workflow

1. Branch from the latest `main`, and solve one clearly stated problem per branch.
2. Change the crate that owns the feature, and add a regression test for any change in behavior.
3. Update the documentation and examples you affect, following the [documentation rules](AGENTS.md#documentation). Do not add session logs or progress documents.
4. Run the relevant gates locally before you push.

```sh
cargo fmt --all --check
make check-rust
```

`make check-rust` is the minimum before a pull request. Changes to tools, dependencies, Linux, CUDA or Metal also need [their own gates](docs/engineering/quality-gates.md).

## Code and commits

- Keep the existing crate groups and dependency directions. Implementation layers do not depend on service entry points, and the engine depends on the backend contract rather than on a concrete executor.
- Do not get around a problem by relaxing a lint, adding `allow` or `expect`, or raising a threshold. If a local exception is really needed, state the reason.
- Bring item paths in with `use`; do not write paths of three or more segments in code. `check-rust` enforces this through `clippy::absolute_paths`.
- A pull request states the behavior before and after, its performance impact, the commands used to verify it and their results. Give the reason for any hardware or tool check you did not run.
- "It compiles" is not production support. CPU tests do not replace validation on a Metal or CUDA device.
- Keep `Cargo.lock` and the tiny test assets. Do not commit full models, credentials, `target/` or `artifacts/`.
- Explain what a new dependency is for. Describe the effect on compatibility when you change devices, state ownership or a public protocol.

## Reporting problems

A bug report should include:

- operating system, Rust version, backend and hardware; `infer diagnose` prints most of this;
- the complete command;
- what you expected and what happened;
- the smallest steps or sample package that reproduce it.

For a problem with a model, add its configuration, precision and input size. Remove credentials and private content from logs first.

A feature request should describe the use case, the missing behavior and how to verify it. For a large architectural change, open an issue first to agree on its boundaries and acceptance criteria.

## Security

Do not report a vulnerability in a public issue. Follow the [security policy](SECURITY.md).

## License

By contributing you agree to publish your contribution under [Apache-2.0](LICENSE).

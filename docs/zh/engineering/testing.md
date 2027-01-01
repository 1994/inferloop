# 第 25 章 测试组织

[English](../../engineering/testing.md) | 简体中文

测试从路径就能识别。布局、`#[ignore]` 分类与收集由 `tools/check/test-inventory.py` 强制，清单只允许收缩。

## 25.1 布局

```text
crates/<group>/<crate>/
  src/
    storage/gguf/
      mod.rs                  末尾一行 #[cfg(test)] mod tests;
      arch.rs
      tests/
        mod.rs                gguf 的私有单元测试，并声明 mod arch;
        arch.rs               arch 的私有单元测试
  tests/
    integration.rs            唯一的 host 集成 target（或 integration/main.rs + 按域子模块），只用公开 API
    device/main.rs            需要时：公开接口的设备场景
    fixtures/                 非 Rust 测试数据
crates/testing/               跨 crate 共享的用例与替身（dev-only）
```

1. **私有单元测试**沿用 Tokio 风格，放在已存在的生产模块目录下的 `tests/`（`src/<module>/tests/mod.rs` 与 `<topic>.rs`），由生产模块用一行 `#[cfg(test)] mod tests;` 挂载。禁止在生产文件中内联 `#[test]`、独立的 `tests.rs` / `*_tests.rs` / `*_check.rs`、没有生产代码的空壳测试目录、测试 `#[path]` 挂载与 `../` 引用。
2. **只用公开 API 的测试**放在该 crate 的 `tests/` 集成 target；每个 crate 原则上一个 host 集成 target，由 Cargo 自动发现。
3. **跨 crate 共用的用例与替身**放在 `crates/testing/` 的 dev-only crate，以 dev-dependency 引入：后端一致性套件、存储一致性套件、CPU 参考算子、协议替身。
4. **不为测试提升可见性**，也不为测试增加公开 API 或产品 feature。只镜像实现分支、没有行为价值的用例删除。
5. **`#[ignore]` 必须带分类前缀** `#[ignore = "<category>: <detail>"]`（如 `cuda-device`、`cuda-model`、`cuda-bench`、`attention-gate`、`linux-numa`、`postgres`），用 `python3 tools/check/test-inventory.py --list-category <category>` 按资源导出过滤清单。

Python 工具测试放在所属工具的 `tests/` 下，通过 discovery 收集并检查收集数量。

## 25.2 按资源分类

| 类别 | 内容 | 要求 |
|---|---|---|
| Host | 配置、图、采样、纯算法、状态机、网络协议 | 不需要 GPU、Toolkit 或外部模型 |
| Device | CUDA / Metal kernel、状态、图捕获、小模型 | 显式选择平台；缺硬件或 fixture 是失败，不是跳过 |
| Model acceptance | 正式 CLI / 服务与实际 checkpoint | 接受明确的模型、golden 与设备参数 |
| Performance | 计时、分配、吞吐、尾延迟 | 独立 release harness，记录硬件与基线 |

零用例或全部 ignored 不算设备验收成功。共享同一 GPU、全局环境变量或进程级状态的测试串行或进程隔离（CUDA 设备测试每个进程一个测试）；网络测试使用随机端口、有界等待与可靠清理。`examples/` 只保留演示公开 API 的程序，断言正确性的内容属于测试。

## 25.3 写测试的规则

- 修 bug 先写能复现的失败测试。
- 测可观察的行为、性质与失败 / 清理路径；重述常量或用被测代码重算期望值的测试不算覆盖。
- 数值检查使用独立的标量参考（`crates/testing/cpu/reference-ops`），覆盖尾块、padding、mask、全遮蔽与有限输出，并验证完整输出与资源清理，而不只是开头几个 token。
- 主机测试和无设备的 CUDA 编译不能证明 GPU 支持或吞吐；适用的主机 unsafe 抽象用 Miri。

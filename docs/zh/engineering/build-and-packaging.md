# 第 24 章 构建与打包

[English](../../engineering/build-and-packaging.md) | 简体中文

平台契约统一在 [`tools/build/src/plan/mod.rs`](../../../tools/build/src/plan/mod.rs) 与根目录 [`build.rs`](../../../build.rs)。CLI 的 Cargo manifest 将 `build.rs` 注册为 build script；本机构建工具 `infer-build` 直接在 Rust 中复用同一份 `Plan`，打包入口 `tools/package/package.py` 则将 `build.rs` 编译为宿主机工具获取同一份计划。不存在另一份 Python 平台矩阵。

`build.rs` 负责目标平台、glibc 参数、生产 feature 组合、macOS SDK 前置条件和 `OUT_DIR/infer-build.json`。它不递归启动 Cargo，也不在二进制链接前制作归档。Makefile 只传参数；`tools/package/package.py` 负责调用目标构建命令、核对 Cargo 回传的构建契约、组装归档和验证产物。

## 工具与目标

```sh
make setup-build                     # 安装 Makefile 固定版本的 cargo-zigbuild；检查 Zig
rustup target add aarch64-unknown-linux-gnu
# macOS 交叉目标：
rustup target add aarch64-apple-darwin x86_64-apple-darwin
```

需要仓库指定的 Rust、Python 3.12+、Git 和 Zig。`setup-build` 不替换系统 Zig；可通过 `CARGO_ZIGBUILD_ZIG_PATH` 选择已有版本。依赖和 ABI 机制见 [cargo-zigbuild 官方说明](https://github.com/rust-cross/cargo-zigbuild)。

| TARGET | 平台 | 生产 feature |
|---|---|---|
| `x86_64-unknown-linux-gnu[.<glibc>]` | Linux x86_64 / CUDA | `--no-default-features --features cuda` |
| `aarch64-unknown-linux-gnu[.<glibc>]` | Linux AArch64 / CUDA | 同上 |
| `x86_64-pc-windows-msvc` | Windows x86_64 / CUDA | 同上 |
| `x86_64-apple-darwin` | macOS Intel / Metal；可构建，但不能运行模型 | `--no-default-features` |
| `aarch64-apple-darwin` | macOS Apple Silicon / Metal | 同上 |

Windows 包只能在 Windows 上用 MSVC 构建，不经过 Zig：直接运行 `python tools/package/package.py package`，不需要 Make。环境要求见[构建与运行](../getting-started.md#windows预览)。GNU ABI、ARM64 与从其他系统交叉构建都在启动 Cargo 前报错。

省略 `TARGET` 使用 Rust host；显式指定时**允许跨 OS/架构**。平台别名和 target 冲突时失败，不修改 target 迁就宿主机。Linux 默认 glibc 请求基线为 2.28，可显式选择 2.17 / 2.28 / 2.31 / 2.34 / 2.35 / 2.36 / 2.39 / 2.41；不接受未知版本，避免 Zig 静默回退。musl、universal2 暂未提供生产打包契约。

## 一键流程

```sh
make package
make package-linux-cuda TARGET=x86_64-unknown-linux-gnu.2.28
make package-linux-cuda TARGET=aarch64-unknown-linux-gnu.2.28
SDKROOT=/path/to/MacOSX.sdk make package-macos-metal TARGET=aarch64-apple-darwin
make package-macos-metal TARGET=x86_64-apple-darwin

# 单独执行阶段；同样支持 TARGET
make build TARGET=aarch64-unknown-linux-gnu
make test-package TARGET=aarch64-unknown-linux-gnu
```

流程：契约/SDK 预检 → 目标检查 → release 编译 → ELF/Mach-O/PE 架构核对 → 归档 → 解压完整性校验 → 本地产物目录。

宿主套件（布局、策略、格式、Clippy 与工作区测试）由 CI 的 Rust 与 tools job 负责，`make package` 不重复执行。`make test-package` 是打包流程的显式宿主套件入口；仓库自身的测试入口是 `make test`。

- target 等于 host 时：启动解压后的 CLI `--version` / `--help`。
- 交叉 target：用目标构建命令**编译目标 CLI 测试，但不运行**；归档后验证文件摘要和实际机器码架构，不尝试在宿主机执行异构程序。manifest 明确记录 `cross-cli-tests-compiled-not-executed`、`smoke_executed: false`，以及这份包
依赖的 `source_checks`（`make check-rust`/`make check-tools`）与 `commit`/`dirty`。
- 在目标机器上再运行 `verify-package` 即可执行启动检查。GPU 推理需要下面的独立 `accept`。

`CARGO_TARGET_DIR`、`CARGO_BUILD_JOBS` 和 CUDA 工具链变量仍有效；工具从 Cargo JSON artifact 读取真实二进制路径，不猜测输出目录。显式保留 `--target`，不注入 `target-cpu=native`。macOS 主机构建 Apple Silicon 或 Intel macOS 目标时使用 `cargo build` 和 Apple 链接器，避免 Zig 对依赖动态库导出符号参数的处理错误；其他目标继续使用 `cargo zigbuild`，保留 Linux glibc 基线。

## 本机开发构建

`make local-build`、`make build`、`make check-env` 与 `make check-hopper` 由 [`infer-build`](../../../tools/build/Cargo.toml) 直接执行，与 `build.rs` 共享同一份 [`Plan`](../../../tools/build/src/plan/mod.rs)，因此本机构建与同 target 的包在 target、backend 与 features 上一致。默认 `local-build` 构建多架构 release fatbin；传入 `CUDA_ARCH=native`（经 `nvidia-smi` 探测本机 SM）或 `CUDA_ARCH=sm_90a`（或 `90` / `9.0`）会切换为单架构 `dev` 预设以显著缩短本机编译时间。Linux CUDA fatbin 编译需要 CUDA Toolkit 12.4+、CMake 3.20+、Ninja（或 Make 自动回退）、宿主 C++ 编译器（`nvcc` 不兼容默认 `g++` 时自动探测 `g++-13`/`g++-12`/`clang++`，或显式设置 `CUDAHOSTCXX`）与 Python 3（CUDA 13.2+ 仅用于 Blackwell 完整支持与可选 `cuda-tile`）；`make check-env` 会逐项检查这些依赖。非标准安装路径只需设置 `CUDA_HOME=/path/to/cuda`，`infer-build`、`build.rs` 与 `CMakeLists.txt` 会同步查找 `include/` 和 `targets/*/include/`。直接调用 Cargo 也可设置 `INFER_CUDA_ARCH=native`（或 `sm_90a`）跳过全架构构建；需要固定 glibc 基线或 Linux `x86_64`→`aarch64` 交叉构建时，使用 `make build TARGET=x86_64-unknown-linux-gnu.2.28 CUDA_ARCH=sm_90a`（或 `aarch64-unknown-linux-gnu.2.28`），由 `cargo-zigbuild` 负责 Rust/C 主机代码与 glibc 链接，宿主 `nvcc` 负责架构无关的 `.fatbin` 编译。环境探测见[构建与运行](../getting-started.md#21-构建)。

## CUDA 与 Metal 的边界

Zig 提供 C/C++ 交叉编译和链接，不提供 NVIDIA 或 Apple SDK。CUDA build 仍需可用的 CUDA Toolkit；必要时以 `CUDA_TOOLKIT_TARGET_DIR` 选择目标 Toolkit 的 `targets/` 子树。运行设备需要驱动与 cuBLAS 动态库。驱动必须支持编译 kernel 所用的 CUDA 版本：发布包使用 CUDA 13.2，较旧的驱动需要用匹配的 Toolkit 从源码构建。cuBLAS 从 CUDA Toolkit 目录或启动时激活的 Python 环境（`pip install nvidia-cublas`；在只支持 CUDA 12 的驱动上从源码构建时用 `nvidia-cublas-cu12`）自动查找。缺少 cuBLAS 时聊天模型改用自带 kernel，速度较慢；图像、视频与音频编码器、嵌入模型和语音输出没有自带的矩阵乘 kernel，加载会明确报错。nvJPEG 可选，缺少时在 CPU 上解码 JPEG。具体设置见 [CUDA 后端说明](../../../crates/backend/cuda/README.md)。不把构建机的 CUDA 动态库复制进包。

从非 macOS 主机构建 Metal，必须设置有效的 `SDKROOT`，其中需有 Metal/Foundation frameworks；缺少 SDK 会在启动 Cargo 前明确失败。macOS 主机可使用 Xcode Command Line Tools 自动发现 SDK。SDK 链接成功也不等于已经在目标 GPU 完成验收。

## 产物与验证

默认输出 `artifacts/packages/infer-<version>-<zig-target>-<backend>/`，包含 `.tar.gz`、`SHA256SUMS` 与外部 `manifest.json`。包内包含 `bin/infer`（Windows 为 `bin/infer.exe`）、独立运行说明、LICENSE、第三方声明、Cargo.lock 和 manifest；CUDA 包另在 `licenses/` 附上编入 kernel 的各第三方库许可证。

manifest schema 2 合并 `build.rs` 生成的 target/arch/backend/features/ABI 请求，附加宿主信息、Rust/Zig/cargo-zigbuild 版本、Git commit/dirty 状态、文件摘要和实际验证范围。target 字段来自 Cargo 目标，不使用宿主 `platform.machine()` 冒充目标架构。

已有同名产物拒绝覆盖；用新的 `DIST_DIR` 保存再次构建。临时文件失败即清理，成功后原子移动产物目录。不会上传到外部服务。

```sh
make verify-package PACKAGE_FILE=/path/to/infer-....tar.gz
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
```

校验器拒绝路径穿越、链接、重名文件、遗漏文件、摘要不符和实际架构错误。同 target 上的启动验证在仓库外进行。校验和不是发行者签名；只对可信包运行启动验证。

在**目标机器**上以包内二进制做 GPU golden 验收。golden 是 F32 参考，因此 Metal 以 F32 KV 缓存验收：

```sh
make accept PACKAGE_FILE=/path/to/infer-....tar.gz \
  MODEL=/path/to/model GOLDEN=/path/to/golden.json
```

异构宿主、缺失模型/golden、设备不支持均报错。Linux CUDA 继续通过 `safe-run.sh` 的内存和互斥保护运行，需要 systemd user session；Metal 与 Windows 直接运行，没有这层保护。打包不自动修改 `gpu_inference_accepted: false`，不把未执行的检查写成通过。完整 Rust 门禁与 attention 性能仍分别执行 `make check-rust` / `make check-attention`。

## GitHub CI

- [ci.yml](../../../.github/workflows/ci.yml) 在 PR、merge queue、版本标签与手动触发时运行 Linux 与 macOS 的 Rust 检查、密钥扫描与 CUDA 头文件门禁，并在 Windows 上用 MSVC 与 `nvcc` 编译 kernel、CUDA 后端和 CLI，运行不需要 GPU 的测试；打包矩阵只在版本标签与手动触发时运行。最终的 `quality-gate` job 汇总全部检查，用作分支保护的必需检查。
- [security.yml](../../../.github/workflows/security.yml) 在依赖变更、每周与手动触发时运行 cargo-deny 与 cargo-audit；[dependency-review.yml](../../../.github/workflows/dependency-review.yml) 在 PR 变更依赖清单时拦截已知漏洞。
- 推送与 workspace 版本一致的标签（`v<version>`）运行完整门禁，通过后创建 GitHub Release 并附上 Linux 与 Windows 的 CUDA 归档和 Apple Silicon 的 Metal 归档，各带校验和与 manifest；发布前由 `package.py release` 核对每个包都来自该标签的提交。已有同名 Release 不覆盖。Windows 归档以预览发布：在 Windows GPU 上通过 golden 验收前，包内说明与发布说明都须写明 GPU 执行未经验证。Apple Silicon 归档只有链接器的 ad-hoc 签名，没有 Developer ID 签名，也没有公证，用浏览器下载的副本会被 Gatekeeper 拦截（`curl` 不会加隔离标记）。Intel macOS 归档只作为 CI 产物：Metal 后端打开设备时会编译全部 pipeline，而 `simdgroup_matrix` 需要 Apple7（M1）及以上的 GPU，Intel Mac 无法加载模型。README 安装命令里的版本号须与 workspace 版本一致，由 `layout.py` 检查。
- hosted CI 不证明真实 GPU 的正确性或性能，manifest 保留 `gpu_inference_accepted: false`；设备验收使用 `make accept`、`test-cuda` / `test-metal` 与 attention 门禁。

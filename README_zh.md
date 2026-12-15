# RSInfer 公开包仓库

[English](README.md) | [简体中文](README_zh.md)

[RSInfer](https://github.com/open-agent-infra/RSInfer) 官方开源模块化包目录。

`packages/` 下的每个包都是自包含单元包（包含 `package.toml`、`units/`、可选的 `recipe.py` 与内置 `tests/`），可通过 `rsinfer pkg install` 干净装配到裸核心 RSInfer 工作区中，无需修改引擎核心。

## 当前包含的包（23 个）

| 类别 | 包名 |
| --- | --- |
| **模型（3）** | `qwen38`、`ds1017`、`ergo` |
| **特性（1）** | `hicache`（worker 侧 L2 主机内存前缀缓存 + Mooncake L3 共享缓存） |
| **状态（4）** | `state-kv-paged`、`state-gdn-slots`、`state-swa-slots`、`state-expert-placement` |
| **层（2）** | `layers-common`、`layers-std` |
| **策略（4）** | `policy-fcfs`、`policy-lpm`、`policy-prefill-first`、`policy-eplb` |
| **算子库（10）** | `kernels-reference`、`kernels-cuda`、`kernels-triton`、`kernels-flashinfer`、`kernels-torch-graph`、`kernels-ds1017`、`kernels-ergo`、`kernels-ergo-gpu`、`kernels-tilelang`、`kernels-deepinfer` |

## 使用方式

### 从公开静态源直接安装（推荐）

```sh
# 在 RSInfer 主仓库目录下：
./deploy/bin/rsinfer pkg config set-registry https://open-agent-infra.github.io/rsinfer-packages
./deploy/bin/rsinfer pkg search
./deploy/bin/rsinfer pkg install qwen38 hicache -w ./ws --mode copy
./deploy/bin/rsinfer pkg verify -w ./ws --pyright --pytest
```

### 从本地 clone 直接安装

```sh
./deploy/bin/rsinfer pkg install qwen38 -w ./ws --registry /path/to/rsinfer-packages/packages
./deploy/bin/rsinfer pkg verify -w ./ws --pyright --pytest
```

### 构建并预览静态 HTTP 包仓库（兼容 GitHub Pages / CDN）

```sh
# 生成自包含静态站（v1/index.json + 压缩包 + 搜索 Web UI）：
./deploy/bin/rsinfer pkg build-static /path/to/rsinfer-packages/packages \
  --out ./_site \
  --public-url https://open-agent-infra.github.io/rsinfer-packages

# 本地预览：
python3 -m http.server 8900 --directory ./_site

# 从 HTTP 源安装：
RSINFER_REGISTRY=http://127.0.0.1:8900 ./deploy/bin/rsinfer pkg install qwen38 hicache -w ./ws
./deploy/bin/rsinfer pkg verify -w ./ws --pytest
```

### 多源分层（私有源优先 + 官方公开源兜底）

```sh
# 私有源排第一，官方 GitHub Pages 源排第二：
./deploy/bin/rsinfer pkg config set-registry http://your-internal-registry:8900
./deploy/bin/rsinfer pkg config add-registry https://open-agent-infra.github.io/rsinfer-packages
```

## 贡献流程与安全模型

- 官方目录（`https://open-agent-infra.github.io/rsinfer-packages`）由本仓库通过 GitHub Actions 自动构建并发布为**只读、版本不可变的静态包源**。
- 所有新增或更新均通过 **Pull Request** 提交，由自动化 CI 门禁（`verify-packages`：清单与边界安全检查、对照已发布版本的不可变校验、静态安全与合规审计、基于裸核心的 `pkg verify --pyright --pytest` 集成测试）与 `CODEOWNERS` 人工审校共同把关。
- 已发布的 `(name, version, variant)` 压缩包**永久不可变**——修改任何已有包都必须递增 `[package].version`，发布流水线会通过 `--merge-index` 完整保留所有历史版本。
- 完整贡献清单与自建第三方源指南请阅读 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)。

# strata-qwen4-35b-4060ti

[English (README.md)](README.md)

在 **16 GB 显存 + 慢速 PCIe 3.0 x8** 平台上，用 [Strata](https://github.com/Niko1221/Strata) `q4_lite` 引擎 + **DFlash2 投机解码** + **热点专家显存缓存**，把 **Qwen4-35B-A3B**（35B MoE，激活约 3B）跑出 **~120 tok/s** 解码速度。

> 本仓库提供现成的运行配置、启动脚本、桌面快捷方式和真实测试数据，**不包含模型权重**。权重的获取和本地生成方法见 [docs/model-preparation.md](docs/model-preparation.md)。

## 亮点

- **约 120 tok/s 解码**：16 GB 显卡上 17 次定长 400-token 生成的**中位速度为 121.5 tok/s**，峰值 **133.2 tok/s**。
- **约 3,706 tok/s 预填充**：31,938 token 的长提示仅用 **8.6 秒**读完。
- **老平台 / 慢 PCIe 也能跑**：显卡只跑在 **PCIe 3.0 x8（实测链路约 6.1 GB/s）** 上，CPU 是 2014 年的 Xeon E5-2698B v3（16 核 32 线程、AVX2），内存为普通 DDR4——不需要 PCIe 4.0/5.0，也不需要 DDR5。
- **热点专家常驻显存**：10,240 个专家中有 **4,857 个常驻显存**（约占 9.0 GiB），利用仓库附带的 81 KB 路由画像在 1.6 秒内预填完毕，解码命中率高达 **85%–95%**。
- **弹性 256K 上下文**：`int8` KV 缓存按需增长，显存不足时自动从专家缓存借槽位（`--kv-grow`），不用重载模型。
- 提供 OpenAI（`/v1/chat/completions`）和 Anthropic（`/v1/messages`）兼容接口，支持视觉输入（可选）。

## 实测性能

环境：Fedora Linux 45 + Strata CLI `0.2.41` / 引擎 `0.1.93`。

| 硬件 | 规格 |
|---|---|
| 显卡 | RTX 4060 Ti 16 GB（Ada Lovelace，`sm_89`） |
| PCIe 链路 | PCIe 3.0 x8（实测约 6.1 GB/s） |
| CPU | Xeon E5-2698B v3 @ 2.0 GHz（Haswell-EP，仅 AVX2） |
| 内存 | 62.7 GiB DDR4 |

| 负载场景 | 样本数 | 平均解码 | 中位解码 | 峰值预填充 | 草稿接受率 |
|---|---:|---:|---:|---:|---:|
| 定长 400-token 生成 | 17 | **119.4 tok/s** | **121.5 tok/s** | — | 66.2% |
| 常规对话（输出 ≥100、输入 ≤2K） | 19 | **115.8 tok/s** | **117.6 tok/s** | — | 65.1% |
| 长上下文（输入 ≥20K token） | 4 | **94.6 tok/s** | **92.5 tok/s** | **3,706 tok/s** | 63.8% |

完整 70 条请求的数值数据（CSV，不含任何提示词）和脱敏日志见 [`benchmarks/`](benchmarks/README.md)。

## 为什么 16 GB 显存 + PCIe 3.0 能跑这么快

1. **主干与 PLE 表分离**：把 40 层主干拆成 `trunk40.gguf`（Q4_K_M 约 22 GB），庞大的逐层 token embedding / PLE（Engram）表留在原始 GGUF 分片里通过 `mmap` 按需映射（`--ple-io mmap`），不占常驻显存。
2. **用专家缓存代替全模型常驻**：不需要 4090 那样的 23 GB 显存。`--expert-cache auto` 会把剩余约 9 GiB 显存填满最常用的专家（由 `expert-profile-40x256.bin` 指定），未命中的冷门专家由 CPU 线程池（`CpuMoeMissPool`，按实测 6.1 GB/s PCIe 带宽自动校准）并行计算或流式传输。
3. **调好的 DFlash2 投机解码**：`--draft-model ... --spec 8 --draft-conf 0.4 --draft-tap block-input`，配合 Q4_0 DFlash2 包（保留 BF16 选择器码本以维持草稿接受率），以及提示词缓存（多轮对话复用 KV）。
4. **高速预填充**：`auto:16384` 分块、W8A8 INT8 Tensor Core GEMM、融合 INT8 专家核，并在慢 PCIe 链路上自动让 CPU 分担一部分专家的预填充计算。

## 目录结构

```text
.
├── README.md                      # 英文说明
├── README.zh-CN.md                # 中文说明（本文件）
├── assets/icon.png                # 桌面启动图标
├── benchmarks/                    # 实测基准汇总、requests.csv、脱敏日志
├── config/
│   └── strata-qwen4.example.json  # 通用化运行配置模板（路径用占位符）
├── docs/
│   └── model-preparation.md       # trunk40.gguf、pack/、DFlash2 包的生成方法
├── profiles/
│   └── expert-profile-40x256.bin  # 81 KB 专家路由频率画像（40 层 × 256 专家）
├── scripts/
│   ├── start.sh                   # 通用启动脚本（自动替换路径、检测端口和文件）
│   └── install-desktop.sh         # 安装 GNOME 桌面快捷方式与图标
└── desktop/                       # 参考用 .desktop 模板
```

## 快速开始

### 1. 前置条件

- Linux 系统（在 Fedora 45 上验证；其他装有 NVIDIA 驱动的发行版同样可用）。
- 已安装 [Strata](https://github.com/Niko1221/Strata)（`strata` 在 `PATH` 中或位于 `~/.local/bin/strata`），并已安装 `strata-q4-lite` 组件：
  ```bash
  strata --version
  strata components
  ```
- Python 3（仅 `start.sh` 用来把模板里的占位路径替换为真实路径）。
- 按 **[docs/model-preparation.md](docs/model-preparation.md)** 准备好模型目录（生成 `trunk40.gguf`、`pack/` 以及 DFlash2 草稿包）。默认还需要原始 GGUF 的第 2 个分片（`*-00002-of-00002.gguf`，提供 PLE 表）以及可选的视觉投影 `*mmproj*.gguf`。

### 2. 启动服务

```bash
git clone https://github.com/ThomasOffice/strata-qwen4-35b-4060ti.git
cd strata-qwen4-35b-4060ti
chmod +x scripts/*.sh

MODEL_DIR=/你的/模型目录 DRAFT_DIR=/你的/dflash2目录 ./scripts/start.sh 8080
```

启动后可访问：
- OpenAI 兼容接口：`http://127.0.0.1:8080/v1`
- Anthropic 兼容接口：`http://127.0.0.1:8080/v1/messages`
- 内置 Web 聊天页面：`http://127.0.0.1:8080/`

### 3. 可选：安装桌面一键启动图标

```bash
./scripts/install-desktop.sh /你的/模型目录 /你的/dflash2目录
```

之后在系统应用列表里搜索 **“启动 Qwen4-35B-A3B (Strata)”** 即可点击启动。

## 调优建议

- **桌面环境报显存不足（OOM）**：把 `config/strata-qwen4.example.json` 里的 `--vram-reserve-mib` 从 `1024` 调到 `1536` 或 `2048`，或先关掉占用显存的浏览器硬件加速标签页。`--expert-cache auto` 会自动按剩余显存缩减专家槽位数。
- **8–12 GB 显存显卡**：本配置针对 16 GB 调优。小显存卡建议把 `--max-context` 降到 `32768`，并考虑用 `dflash2_pack.py --q4_0 --q4_0-selector` 生成草稿包以再省约 174 MiB 显存（代价是草稿接受率略降约 4%）。
- **中文生成接受率低**：默认草稿词表偏英文和代码，可以用 Strata 自带 `tools/draft_vocab.py --add cjk` 给 `draft_vocab.bin` 补充汉字词元（命令见 `docs/model-preparation.md`）。
- **上下文长度**：默认上限 `262,144`（256K），KV 类型 `int8` 且按需增长。继续调大上限会挤占专家缓存空间，反而降低解码速度。

## 关于引擎选择（Strata vs Seppia 等）

在 24 GB 显存的 RTX 3090/4090 上，模型能完整放进显存，Seppia 配合 NVFP4 和 DFlash2 确实能跑到 500–800+ tok/s。但在 **16 GB 显存 + PCIe 3.0 x8** 的机器上，权重跨 PCIe 搬运才是最大瓶颈。这套配置靠 Strata 的画像专家缓存和 PCIe 自适应 CPU 专家池，在老至强 + DDR4 上做到了约 120 tok/s 的持续解码。

## 许可证与致谢

- 脚本、配置模板与文档采用 **MIT** 许可证（见 [LICENSE](LICENSE)）。模型权重与推理引擎本身不受本许可证约束，请遵守各自原始许可证。
- 基于 **[Strata](https://github.com/Niko1221/Strata)** 构建。
- 草稿模型使用 **DFlash2**；基础模型为 Qwen 团队的 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)，实测权重来自 **[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)**（`AD-Q4_K_M` 量化，Apache-2.0 许可证）。

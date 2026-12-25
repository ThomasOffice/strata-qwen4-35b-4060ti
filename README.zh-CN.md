# strata-qwen4-35b-4060ti

[English (README.md)](README.md)

在 **16 GB 显存 + 慢速 PCIe 3.0 x8** 平台上，用 [Strata](https://github.com/Niko1221/Strata) `q4_lite` 引擎 + **DFlash2 投机解码** + **热点专家显存缓存**，把 **Qwen4-35B-A3B**（35B MoE，激活约 3B）跑出 **~120 tok/s** 解码速度。

> 本仓库提供现成的运行配置、启动脚本、桌面快捷方式和真实测试数据，**不包含模型权重**。权重的获取和本地生成方法见 [docs/model-preparation.md](docs/model-preparation.md)。

## 亮点

- **约 120 tok/s 解码**：16 GB 显卡上 17 次定长 400-token 生成的**中位速度为 121.5 tok/s**，峰值 **133.2 tok/s**（充分预热后的 ABBA 测试整体中位可达 ~140 tok/s）。
- **3,706–3,833 tok/s 预填充**：32K token 冷提示最快 **8.36 秒**从零读完（32,033 token）。
- **老平台 / 慢 PCIe 也能跑**：显卡只跑在 **PCIe 3.0 x8（实测链路约 6.1 GB/s）** 上，CPU 是 2014 年的 Xeon E5-2698B v3（16 核 32 线程、AVX2），内存为普通 DDR3——不需要 PCIe 4.0/5.0，也不需要 DDR4/DDR5。
- **热点专家常驻显存 + 桌面显存余量充足**：约 **4,760–4,857 个**专家常驻显存（~9.0 GiB），利用仓库附带的 81 KB 路由画像在 1.6 秒内预填完毕，解码命中率 **85%–95%**。`--vram-reserve-mib 1024` 在运行期间给日常桌面软件留出 **超过 1 GiB 空闲显存**（实测服务空闲时 `nvidia-smi` 剩 1,135 MiB，跑完 32K 提示后剩 ~1,052 MiB），避开驱动 <512 MiB 换页掉速悬崖。
- **弹性 256K 上下文**：`int8` KV 缓存按需增长，显存不足时自动从专家缓存借槽位（`--kv-grow`），不用重载模型。
- **磁盘会话水合**：长会话落盘约 1 秒，跨进程/跨重启恢复仅约 **0.7–1.6 秒**（免去 8.5–26 秒冷读 prompt），通过 `slot_save_path` 和 `scripts/qwen4-session.sh` 使用。
- 提供 OpenAI（`/v1/chat/completions`）和 Anthropic（`/v1/messages`）兼容接口；已开启视觉输入（读图编码器跑在 CPU 上，不占专家缓存显存）。

## 实测性能

环境：Fedora Linux 45 + Strata CLI `0.2.41` / 引擎 `0.1.93`。

| 硬件 | 规格 |
|---|---|
| 显卡 | RTX 4060 Ti 16 GB（Ada Lovelace，`sm_89`） |
| PCIe 链路 | PCIe 3.0 x8（实测约 6.1 GB/s） |
| CPU | Xeon E5-2698B v3 @ 2.0 GHz（Haswell-EP，仅 AVX2） |
| 内存 | 62.7 GiB DDR3 |

| 负载场景 | 样本数 | 平均解码 | 中位解码 | 峰值预填充 | 草稿接受率 |
|---|---:|---:|---:|---:|---:|
| 定长 400-token 生成 | 17 | **119.4 tok/s** | **121.5 tok/s** | — | 66.2% |
| 常规对话（输出 ≥100、输入 ≤2K） | 19 | **115.8 tok/s** | **117.6 tok/s** | — | 65.1% |
| 长上下文（输入 ≥20K token） | 4 | **94.6 tok/s** | **92.5 tok/s** | **3,706 tok/s** | 63.8% |

最新正式配置验收：32,033 token 冷提示 **8.36 秒**读完（**3,833.3 tok/s**），随后正文解码 **125.0 tok/s**。完整 70 条请求的数值数据（CSV，不含任何提示词）、脱敏日志，以及 **ABBA 调优对照实验表**（显存预留、草稿窗口/置信度、PCIe 分流、PLE I/O、会话水合）见 [`benchmarks/`](benchmarks/README.md)。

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
├── oc/                            # 可选：GPU 超频持久化（nvidia-oc + systemd 服务 + 休眠恢复钩子）
├── scripts/
│   ├── start.sh                   # 通用启动脚本（自动替换路径、检测端口和文件）
│   ├── install-desktop.sh         # 安装 GNOME 桌面快捷方式与图标
│   └── qwen4-session.sh           # 通过 HTTP 保存 / 恢复 / 列出 / 删除磁盘会话
└── desktop/                       # 参考用 .desktop 模板
```

## 快速开始

### 1. 前置条件

- Linux 系统（在 Fedora 45 上验证；其他装有 NVIDIA 驱动的发行版同样可用）。
- 已安装 [Strata](https://github.com/Niko1221/Strata)（`strata` 在 `PATH` 中或位于 `~/.local/bin/strata`），并已安装 `strata-q4-lite` 组件：
  ```bash
  strata --version
  strata components engines
  ```
- Python 3（`start.sh` 用来替换模板占位路径，`qwen4-session.sh` 用来发 HTTP 请求）。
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

## 磁盘会话水合（长会话存盘与跨重启恢复）

配置模板已开启 Strata 原生会话文件功能（`"slot_save_path": "sessions"`，相对于 `cwd` 即 `MODEL_DIR` 解析，文件落在 `MODEL_DIR/sessions/`）。不调用时不产生任何运行开销；会话文件不是模型权重（32K token 约 0.5 GB，服务端提示 63K token 约 1.2 GB）。

| 阶段 | 32K 会话 | 100K 会话 |
|---|---:|---:|
| 冷读 prompt（`reused=0` 全量重算） | **~8.4–8.5 秒** | **~25.8 秒** |
| 存盘耗时 | **~0.38–0.67 秒** | **~1.04 秒** |
| 全新服务进程恢复耗时 | **~0.67 秒** | **~1.5–1.65 秒** |
| 恢复后首轮续问（前缀完全一致，含思考块） | 复用 31,859 / 31,880 token（仅新读 21 个、0.31 秒） | — |

用自带脚本操作（非 8080 端口就把端口写在后面）：

```bash
# 需先通过 scripts/start.sh 启动模型
./scripts/qwen4-session.sh save myproject 8080      # 保存当前活动会话
MODEL_DIR=/你的/模型目录 ./scripts/qwen4-session.sh list   # 列出已存 .bin 文件（list/delete 需要 MODEL_DIR 定位目录）
./scripts/qwen4-session.sh restore myproject 8080   # 支持服务完全重启后恢复
./scripts/qwen4-session.sh delete myproject         # 删除存档文件
```

也可以直接调 HTTP：`POST /slots/0?action=save`，请求体 `{"filename":"myproject.bin"}`（恢复改成 `action=restore`）。

**两个必须知道的注意点（引擎 0.1.93 实测）：**
1. **要从原对话末尾接着问。** 会话文件只保存 **1 个检查点**，位置在存盘时的对话最末尾。恢复后直接基于这段已恢复的对话追加新问题，复用率最高；往回退到更早的 prompt 位置（或多次分叉驻留后）可能匹配不上该检查点而触发全量重读（见上游 issue #10451）。
2. **跨重启恢复后，历史思考块决定首轮能否免重读。** Strata 靠**服务进程内存里的映射表**为省略 `reasoning_content` 的客户端补回思考内容，服务重启后这张表就清空了：
   - 客户端回传思考内容时（**Anthropic `/v1/messages` 带 `thinking` 块**，或保留 `reasoning_content` 的客户端），token 前缀与保存序列完全一致，恢复后第一轮就能复用 ~99.9% 的 KV。
   - 客户端丢弃思考块时，恢复后的**第一轮会全量重读一次 prompt**（例如 100K 约 26 秒），随后缓存恢复正常（下一轮实测 `99,618 reused + 17 read`）。两种情况都不会报错。

模板里同时加了 `--conversation-cache-min-tokens 2048`：几十 token 的短侧边问答不再占用内存驻留槽去挤掉长会话的快照。

## 调优建议

- **给日常桌面留显存**：`--vram-reserve-mib` 已对 `384 / 768 / 1024 / 1536` 做过 A/B。旧的 `384` 让请求开始时只剩 **494 MiB** 空闲（低于引擎 512 MiB 警戒线）；提到 `1024` 只少约 336 个专家槽（缓存的 ~6.6%），实测解码和预读均无可见损失，换来 >1 GiB 稳定空闲。要跑 Blender/剪辑等吃显存的软件，可调到 `1536`（同样实测无代价），或**先打开这些软件再启动模型**让 `--expert-cache auto` 自动按剩余显存分配槽位。
- **思考耗尽 `max_tokens` 导致没正文？** 配置默认 `"effort": "high"`、`"thinking": "on"`。若请求写死 `temperature: 0` 且 `max_tokens` 太小（如 600），思考可能把预算全部用完、`content` 为空。建议沿用模型卡采样（thinking 模式下服务端默认 `temperature=1.0, top_p=0.95, top_k=20`）、调大 `max_tokens`，或在请求里加 `"reasoning_budget_tokens": 2000`（引擎会按时收尾思考并输出答案）。
- **草稿词表说明（已勘误）**：Strata `drafting fetch` 自带的 `draft_vocab.bin` **本身就是 CJK 词表子集**（106,299 个 token），中文草稿无需重新生成。纯英文/代码场景可以把 `--mtp-draft-vocab` 指向 Strata 附带的 `draft_vocab_en.bin`（~40,525 token，Strata 实测英文提示解码 +3.1%）。详见 `docs/model-preparation.md`。
- **8–12 GB 显存显卡**：本配置针对 16 GB 调优。小显存卡建议把 `--max-context` 降到 `32768`，并考虑用 `dflash2_pack.py --q4_0 --q4_0-selector` 生成草稿包以再省约 174 MiB 显存（代价是草稿接受率略降约 4%）。
- **上下文长度**：默认上限 `262,144`（256K），KV 类型 `int8` 且按需增长（初始仅 16,384 格 / 0.20 GiB；32K 时 0.35 GiB / 约 85 个槽；256K 满配共 2.58 GiB）。继续调大上限到 512K/1M 才会在长上下文挤占专家缓存。

### 已实测并明确否决的参数（本机 ABBA 对照）

测试先跑预热丢弃、负载交错、ABBA 排序——同一配置仅因页缓存冷热和桌面负载不同，跨次漂移就能达到 **+21.9%**，因此绝不拿单次对比下结论。完整数据表见 [`benchmarks/README.md`](benchmarks/README.md) 和 `benchmarks/tuning-ab.csv`。

| 候选参数 | 实测结果 | 不采用原因 |
|---|---|---|
| `--draft-conf 0.7`（Control 按 3,000–7,500 槽分档的规则值） | 接受率 **71% → 86%**，但 Python 代码解码 **142.7 → 126.9 tok/s（-10.9%）** | 每轮送验草稿变少、平均接受长度下降；典型的“接受率升但变慢” |
| `--spec 6 --draft-conf 0.35`（Control 通用 Qwen4 GGUF 配方） | 散文 +4.8%（p10–p90 重叠），代码 -0.1%，**重复代码编辑 -6.7%**（218.8 → 203.2） | 本配置下窗口 8 更适合带前文查找草稿的重复/编辑类负载 |
| `--pcie-frac 0.35` | 解码 **110.4 tok/s**（基线 125.2–127.8） | 6.1 GB/s 的 PCIe 链路喂不饱更多 DMA 专家流量 |
| `STRATA_CPU_EXPERTS=0` | 解码 **67.6 tok/s（-46%）** | 本机 CPU 专家池对未命中专家至关重要，不能关 |
| `--pcie-frac 0` / `--draft-conf 0.35` / `0.5` / `STRATA_HC_SOA128` + `STRATA_GDN_PIPE_T8` | 差异均落在跨次噪声带内 | “未证明有差异”不等于提升 |
| `--ple-io direct` | 引擎实测未缓冲 4K 随机读仅 **~57 MB/s**（13,844 行/秒），提示可能卡顿 | 无独立缓存（DRAM-less）NVMe 更适合走页缓存 `mmap` |
| `--ple-io ram` | 13.1 GiB `mlock` 失败（硬 `RLIMIT_MEMLOCK` 仅 **8 MiB**），退化为可回收预填页且启动慢 12.4 秒 | 非 root 锁不住内存；页缓存热后 `mmap` 速度相当 |
| `--kv-resident` KV 内存分层 / `--kv q4_0` 4-bit KV | 32K KV 仅占 0.35 GiB（85 槽），`--kv-grow` 已按需借还槽位 | 没有容量墙要解决，反而增加 PCIe 读取或精度代价 |
| `nvidia-oc` 核心 `+200 MHz`（早期配置里的默认值） | INT8 attention kernel 有 **0.64%~2.4%** 的迭代算错；+165 MHz 仍有 0.94%，+175 MHz 为 0.27%~0.38% | 静默算错——表现为 `CUDA error: an illegal memory access was encountered` 或直接输出错误结果，而不是变慢 |
| `nvidia-oc` 显存 `+4000` / `+5000 MT/s` | +4000：bf16 GEMM **每次**都算错、10 GB 图案校验失败；+5000：GPU 锁死、驱动看门狗触发、必须重启 | 拿不到可用收益，直接硬件级故障 |

## 可选：GPU 超频持久化（`oc/`）

`oc/` 提供一个基于 NVML 的小工具（`nvidia-oc`），以及让它在重启和休眠后依然生效的 systemd 服务与恢复钩子。它通过 ctypes 直接调 NVML，**不需要 X 显示、也不需要 `nvidia-settings`**，无头环境可用。

```bash
sudo bash oc/install.sh              # 安装脚本 + 服务 + 恢复钩子；已存在的 /etc/nvidia-oc.conf 不会被覆盖
sudo systemctl start nvidia-oc.service
nvidia-oc status                     # 查看当前真正生效的值
sudo nvidia-oc reset                 # 随时恢复出厂
```

采用的参数（`oc/nvidia-oc.conf`）：**核心 +150 MHz、显存 +3500 MT/s（18 → 21 Gbps）、功耗墙 182 W**。

按 [`benchmarks/README.md`](benchmarks/README.md) 里的 ABBA 方法在本机实测——12 个 arm、48 次请求、同一引擎进程、arm 之间在线切换超频：

| | 出厂 | 超频 | 变化 |
|---|---:|---:|---:|
| 解码中位 | 100.7 tok/s | 118.2 tok/s | **+17.4%**（Mann-Whitney p = 0.0106） |
| 预填充中位 | 171.3 tok/s | 177.8 tok/s | +3.8% |
| 草稿接受率 | 62.9% | 62.7% | 无变化 |

解码受显存带宽限制，跟随显存时钟（+20.0%，8,751 → 10,501 MHz）；预填充受算力限制，跟随核心频率（+4.7%，2,804 → 2,935 MHz）。原始数据：[`benchmarks/oc-abba.csv`](benchmarks/oc-abba.csv)。

**这组参数是受稳定性限制，而不是受性能限制。** `oc/nvidia-oc.conf` 里记录了实测边界：核心 ≥ +165 MHz 会让 INT8 kernel 静默算错，显存 ≥ +4000 MT/s 会让 GEMM 结果直接损坏，+5000 MT/s 会把 GPU 锁死到必须重启。这一点对本仓库尤其重要——预填充走的是 W8A8 INT8 Tensor Core GEMM，**算错比崩溃更危险**。

## 许可证与致谢

- 脚本、配置模板与文档采用 **MIT** 许可证（见 [LICENSE](LICENSE)）。模型权重与推理引擎本身不受本许可证约束，请遵守各自原始许可证。
- 基于 **[Strata](https://github.com/Niko1221/Strata)** 构建。
- 草稿模型使用 **DFlash2**；基础模型为 Qwen 团队的 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)，实测权重来自 **[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)**（`AD-Q4_K_M` 量化，Apache-2.0 许可证）。

# InternVLA-A1.5 + VLASH Jetson AGX Orin 推理性能优化报告（FlashRT v2）

本报告记录 **InternVLA-A1.5 + VLASH**（ViT 331.4M + Qwen3.5-2B VLM 1373.3M + Action Expert 460.4M）在 **Jetson AGX Orin 64GB（SM 8.7）** 上从原版 PyTorch 到 **FlashRT v1 (`274 ms`)** 再到 **FlashRT v2 (`192 ms` / 真机带载端到端 `204.6 ms`)** 的全链路深度优化思路、真实微调权重精度验证、架构修复与真机部署方案。

在 **3 路相机、`256×256`（256 patches/视角）、`chunk_size=30`、10 步流匹配去噪** 的真实微调权重（`dynamic_rigid_internvla_a15_vlash_12500`）条件下：
- **纯模型延迟**从原版 **16,297.8 ms**（基线修复 **1,792.8 ms** / FlashRT v1 **274.1 ms**）压降至 **`bf16` 无损档 `223.3 ms`**、**`int8_balanced` 均衡极限档 `192.3 ms`（`5.20 Hz`，8 步 `175.2 ms`，6 步 `157.0 ms`）**，多样本最低余弦相似度 **`min_cos = 0.999678`**（`>= 0.9995` 精度红线）；
- **真机 Galbot G1 实时采图 + 关节读取 + GPU 图像预处理 + 10 步推理端到端**实测 **`204.6 ms`（P50 `205.3 ms`，`4.89 Hz`）**，比同机 Pi0.5 `int8_full` 负载端到端（`257.5 ms`）快 **`52 ms`**。

---

## 1. 硬件环境与运行栈

- **目标平台**：Jetson AGX Orin 64GB（L4T `5.10.216-tegra` aarch64，12 核 ARM CPU，16 SMs，`MAXN` 模式，GPU `1300.5 MHz`）。
- **独立隔离运行时**：Python 3.11 + CUDA 11.8 + Orin PyTorch `2.4.0a0` + OpenCV 5.0 + 修复版 `transformers==5.2.0` + `FlashRT` SM87 算子库（`flash_rt_kernels.so` + 自编译精简 `hd=64;256` `flash_rt_fa2.so`）+ 自研 `internvla_orin_ops.so` v2。**与宿主机 Pi0.5 `flash_pyrt311` 环境彻底解耦，零侵入改动。**
- **验证权重**：真实真机微调权重 `dynamic_rigid_internvla_a15_vlash_12500`（Galbot G1 双臂 16 维 delta-arm / abs-gripper 0~100%，`chunk=30`，`vlash_delay=4..12`）。

---

## 2. 全链路演进与实测性能汇总

| 阶段 | 核心优化动作 | 10 步 Mean / P50 | 吞吐率 | 精度（vs `standard`） |
|---|---|---:|---:|---:|
| 0. 原版开箱 | 原始 `optimized`（无 cuDNN `Conv3d` 回退） | `16,297.8 ms` | `0.06 Hz` | `1.0000` |
| 1. 基线修复 | `PatchEmbed` `Conv3d → F.linear`（`13,218 ms → 0.19 ms`） | `1,792.8 ms` | `0.56 Hz` | `1.0000` |
| 2. 纯 PyTorch 向量化 | TF32 + GDN 三角逆向量化 + Action Expert BF16 | `833.6 ms` | `1.20 Hz` | `0.9999+` |
| 3. FlashRT v1 引擎 | FlashRT WY GDN + `hd=256` FA2 + 50-LT 缓存 + W8A16 + `L=384` 分桶 + 双 CUDA Graph | `274.1 ms` / `274.5 ms` | `3.64 Hz` | `0.999885`（基座权重） |
| 4. **FlashRT v2 `bf16` 无损档** | 精简 `hd=64` ViT FA2 + 两阶段+BMM 只读态 GDN + 寄存器滑窗 Strided Conv1d + `int4` 融合算子 + `cuBLASLt BF16` | **`223.3 ms` / `223.7 ms`** | **`4.47 Hz`** | **`min_cos = 0.999781`**（12500 3 样本） |
| 5. **FlashRT v2 `int8_balanced`（推荐）** | 在 v2 基础上启用 ViT + VLM Gate/Up + Action Expert 分形态 CUTLASS INT8（VLM QKV/GDN/Down 严格守 BF16） | **`192.3 ms` / `192.5 ms`** | **`5.20 Hz`** | **`min_cos = 0.999678`**（12500 3 样本） |
| 5b. FlashRT v2 `int8_balanced`（8 步） | `--num-inference-steps 8` | **`175.2 ms` / `175.0 ms`** | **`5.72 Hz`** | **`min_cos = 0.999628`** |
| 5c. FlashRT v2 `int8_balanced`（6 步） | `--num-inference-steps 6` | **`157.0 ms` / `157.2 ms`** | **`6.36 Hz`** | `min_cos = 0.999246` |
| 6. **洁净便携包实测（`env -i`）** | 脱离宿主机环境加载 `12500` 权重 + 30 MB 轻量分词器（无 4 GB 基座 VLM） | **`197.2 ms` / `197.3 ms`**（P99 `199.4 ms`） | **`5.07 Hz`** | **`cos = 0.999840`**（`MAE=0.00488`） |
| 7. **真机 Galbot G1 只读探针** | 真实 3 路相机采图+读关节（`6.2 ms`）+ GPU BGR 预处理（`0.03 ms`）+ FlashRT v2 10 步 | **纯推理 `199.5 ms` / 端到端 `204.6 ms`**（P50 `205.3 ms`） | **`4.89 Hz`** | 首步输出全有限、物理量纲正常 |

---

## 3. FlashRT v2 深度优化核心突破（从 `274 ms` 压至 `192 ms`）

基于对官方 `FlashRT` 仓库的算子调研与真实 `12500` 权重逐模块 Profile，v2 在 6 个层面实现了决定性提速：

### 3.1 修复真实微调权重上的 Qwen3.5 GDN `NaN` 数值溢出（Phase 0）
- **根因**：此前 6 步幂零倍增 $(I+A)(I+A^2)\cdots(I+A^{32})$ 在真实微调权重（视觉相邻 token 键高度对齐，下三角严格主对角外元素接近 $-1$）上产生 $A^{32}$ 浮点溢出，导致 `standard` 路径在 VLM 第 8 层即出现 `NaN`。
- **修复**：在 [`modeling_qwen3_5.py`](../src/lerobot/policies/internvla_a1_5/transformers_replace/models/qwen3_5/modeling_qwen3_5.py) 替换为 **5 步块 Schur 补求逆**（2→4→8→16→32→64），全对齐极端输入下残差 `|(I-A)@inv - I|_max = 2.96e-7`，零 LAPACK 依赖且完美兼容 CUDA Graph。

### 3.2 自编译精简 SM87 `flash_rt_fa2`（`hd=64;256`, `bf16`）加速 ViT（Phase 1）
- 原版 `flash_rt_fa2` 仅含 `hd=256`，导致 ViT 24 层 `hd=64` 回退至 PyTorch Math SDPA（耗时 `10.02 ms`）。
- 仅编译 SM87 `hd=64` 与 `hd=256` 两个 BF16 模板（产物体积仅 `6.7 MB`），搭配零转置 BSHD 融合算子 `vit_qkv_rope_bshd_d64_bf16`，ViT 24 层 Attention 从 `10.02 ms` 降至 **`1.14 ms`（`9.4×` 加速，`cos=0.999986`）**。

### 3.3 全面重写 Action Expert GDN 与 Conv1d 算子（Phase 2）
- **两阶段零溢出 + Tensor Core BMM 只读态 GDN**（`gdn_ro_stage1_d128_bf16` + `torch.bmm` + `gdn_ro_stage2_gated_d128_bf16`）：
  - 针对 10 步去噪中 50-LT 隐状态只读复用特性，消除每步 18 层的 `state.clone()`、5 阶段 WY 展开与独立门控 RMSNorm；
  - 采用 256 线程 warp-per-row 零寄存器溢出排布，将 18 层 × 10 步 GDN 总耗时从 **`48.14 ms` + 状态拷贝 + 门控归一化 压降至 `18.74 ms`**（`cos=0.999988`）。
- **寄存器滑窗 Strided Conv1d+SiLU**（`causal_conv1d_strided_bf16`）与 **Strided 门控归一化**（`rms_norm_gated_silu_strided_z_bf16`）：
  - 直接按步长读取合并后的 `QKVZBA` 缓冲，彻底消除全网 `split_qkvz` 内存拷贝；Action Expert 180 次 Conv1d 从 `13.46 ms` 降至 **`1.49 ms`（`9×` 加速）**，VLM 18 层从 `6.06 ms` 降至 **`1.53 ms`**。
- **`int4` 向量化单遍归约与量化融合**：`residual_add_layernorm{_int8_rowwise}_bf16`、`gelu_tanh_int8_rowwise_bf16`、`silu_mul_split_bf16`，全部合并进 [`csrc/internvla_orin_ops.cu`](../src/lerobot/policies/internvla_a1_5/csrc/internvla_orin_ops.cu)。

### 3.4 实证驱动的 Orin SM87 混合精度量化甜点（`int8_balanced`, Phase 3）
在真实 `12500` 权重上进行 5 组消融实测，明确了 Orin SM87 的精度-延迟边界：
- **通过（`min_cos = 0.999678 >= 0.9995`，`192.3 ms`）**：
  - **ViT 24L**：全层 CUTLASS INT8 W8A8；
  - **VLM 24L**：仅 MLP `gate_up_proj` 启用 INT8，**`down_proj`、QKV、GDN、O 投影严格保留 `cuBLASLt BF16`**（消融证实 Qwen3.5 SwiGLU 激活存在尖峰，量化 `down_proj` 会将 `min_cos` 拉低至 `0.99877`）；
  - **Action Expert 24L × 10 步**：按矩阵形状分档派发 CUTLASS INT8（`128×128` tile 用于 QKVZ/MLP Down，`64×128` tile 用于 FullQKV/MLP GU/GDN Out/FullO），相比 v1 `w8a16_skinny_gemm` 更快且精度更高（相比之下 W4A16-g128 会使物理 MAE 恶化 `14×`、`cos=0.99686`，已否决）。
- **双 CUDA Graph vs 单 CUDA Graph 实证**：实测 Graph 1 与 Graph 2 之间仅隔 `0.001 ms`（`1 μs`），强行合并单图反而因统一上下文略慢 `2.6 ms`；保留双图既无损延迟，又天然支持 `--num-steps {10, 8, 6}` 动态切换。

### 3.5 GPU 端原生图像预处理 + 零 4 GB 基座依赖极速启动
- **GPU 预处理算子**（`preprocess_rgb_letterbox_patchify_bf16`）：直接接收相机原始 `uint8 BGR/RGB` 帧，在 GPU 单内核内完成 `resize_with_pad`（对齐 Qwen3.5 `256×256` / `16×16=256 patches`）+ 归一化 + Patch 重排，3 路 `640×480` 仅耗时 **`0.029 ms`**（`cos=0.999943` vs CPU `Qwen3VLProcessor`）；搭配纯文本位精确分词缓存，真机采图+读关节总耗时仅 **`6.2 ms`**。
- **免 4 GB 基座 VLM 极速加载**：在 [`modeling_internvla_a1_5.py`](../src/lerobot/policies/internvla_a1_5/modeling_internvla_a1_5.py) 新增配置建图分支（`no_init_weights()` + 显式 `tie_weights()` 保护 `embed_tokens <-> lm_head` 共享权重），部署仅需 `30 MB` 轻量分词器目录即可加载微调权重，Orin 模型启动耗时从 `125 s` 缩短至 **`24.5–31.1 s`**。

---

## 4. 真机 Galbot G1 端到端部署指南（VLASH 零丢帧直切）

已在 `/home/galbot/jiangxirui/deploy` 完成完整适配（自动路由 InternVLA / Pi0.5，零修改 `flash_pyrt311`），关键安全对齐：
- **双臂顺序自动对称重排**：Galbot SDK 为 `[右臂(7), 右爪(%), 左臂(7), 左爪(%)]`，InternVLA 训练数据为 `[左臂(7), 左爪(%), 右臂(7), 右爪(%)]`，由 `deploy/local/g1_internvla_adapter.py` 在边界统一转换，并保持 `delta-arm (rad) + abs-gripper (0~100%)` 与全部包络/急停/限幅护栏兼容。
- **VLASH 真机异步调度**：闭环控制（`run_g1_loop_traj.py`）自动关闭 `skip_frames`、`ref_offset`、`entry_match` 与滞后 `seam_overlap_alpha`，根据稳态推理耗时动态计算 `delay_steps`（`~6` 步 @ `30 Hz`）并从当前活跃轨迹前推未来条件状态 $s_{t+\Delta}$，新块落地直接从 `index=0` 接管。

### 常用命令

```bash
cd /home/galbot/jiangxirui/deploy

# 1. 真机只读推理探针（真实采图 + 读关节 + FlashRT v2 测速，绝不驱动机械臂）
./run_internvla.sh local/run_g1_inference.py \
    /home/galbot/jiangxirui/ckpts/dynamic_rigid_internvla_a15_vlash_12500 \
    --prompt "Flip the parcel so the label faces up" \
    --tier int8_balanced --num-steps 10 --rounds 10 --hold 10

# 2. VLASH 闭环干跑演练（不加 --exec，安全验证前推状态与包络检查）
./run_internvla.sh local/run_g1_loop_traj.py \
    /home/galbot/jiangxirui/ckpts/dynamic_rigid_internvla_a15_vlash_12500 \
    --prompt "Flip the parcel so the label faces up" \
    --tier int8_balanced --num-steps 10

# 3. VLASH 真机闭环执行（先复位起始位姿并需人工回车确认；亦可通过 ./run.sh 自动路由）
./run_internvla.sh local/run_g1_loop_traj.py \
    /home/galbot/jiangxirui/ckpts/dynamic_rigid_internvla_a15_vlash_12500 \
    --prompt "Flip the parcel so the label faces up" \
    --tier int8_balanced --num-steps 10 --exec
```

---

## 5. 便携压缩包与跨机开箱即用

已构建并通过 `env -i PATH=/usr/bin:/bin HOME=/tmp` 洁净实测的 Orin 便携部署包：
- **路径**：`/home/galbot/jiangxirui/internvla_a15_vlash_orin_flashrt_bundle.tar.gz`（压缩后 `1.4 GB`，解压 `2.8 GB`）
- **内容**：Python 3.11 + 82 个必需 CUDA/系统运行库 + Orin PyTorch 2.4 + OpenCV 5.0 + 修复版 `transformers==5.2.0` + `flash_rt_kernels.so` + 自编译精简 `hd=64;256` `flash_rt_fa2.so` + `internvla_orin_ops.so` v2 + `30 MB` Qwen3.5 分词器 + 完整 `InternVLA-A1.5-VLASH` 代码。

在任意同型号 Orin 机器人解压即可运行：

```bash
tar -xzf internvla_a15_vlash_orin_flashrt_bundle.tar.gz
cd internvla_a15_vlash_orin_flashrt_bundle

# 一键环境与全部 SM87 v2 算子自检
./run.sh verify_orin_env.py

# 使用真实微调权重实测延迟与精度（无需 4 GB 基座 VLM）
./run.sh InternVLA-A1.5-VLASH/tools/parcel_flip/benchmark_orin_latency.py \
    --ckpt-path /path/to/dynamic_rigid_internvla_a15_vlash_12500 \
    --vlm-path ./qwen35_tokenizer \
    --backend flashrt --tier int8_balanced --verify-parity \
    --num-views 3 --chunk-size 30 --num-inference-steps 10 --fps 30.0
```

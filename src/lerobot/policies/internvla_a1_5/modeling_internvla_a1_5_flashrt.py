"""FlashRT v2 accelerated InternVLA-A1.5 inference backend for Jetson AGX Orin (SM87).

End-to-end Orin SM87 acceleration stack (targeting ~145-165 ms idle @ 10 steps, cos >= 0.9995):
  1. Vision Tower (Qwen3.5 ViT, 24 layers):
     - Slim SM87 flash_rt_fa2 (hd=64, BSHD layout -> zero transpose, 1.14 ms vs 10.69 ms SDPA).
     - Single-pass int4-vectorized Residual+LayerNorm (fusing proj_b/fc2_b & INT8 rowwise quant),
       fused QKV+bias+2D-RoPE -> BSHD, fused GELU+bias+INT8 rowwise quant.
     - Optional GPU-side uint8 HWC -> resize_with_pad -> normalize -> Qwen3.5 patchify (0.03 ms / 3 views).
  2. VLM Language Backbone (Qwen3.5-2B, 24 layers = 18 GDN + 6 FullAttn):
     - 128-aligned sequence bucketing (valid_len <= 384 -> L=384) to hit peak SM87 Tensor-Core tiles.
     - VLM QKV/GDN/O strictly BF16 (protects KV cache & GDN state) using autotuned bf16_matmul_cublaslt_bf16.
     - Zero-copy strided register-tiled Causal Conv1d + strided-Z RMSNorm-Gated-SiLU (eliminates split_qkvz).
     - VLM 24L FFN (gate/up/down) dynamic per-token rowwise INT8 (cutlass_int8_rowwise_bf16out) in int8_balanced tier.
  3. Action Expert (460M, 24 layers = 18 GDN + 6 FullAttn):
     - Mathematically exact 50-Learnable-Token KV + Conv1d + GDN state caching (runs once, not 10x).
     - Custom zero-spill 2-stage + Tensor-Core BMM read-only-state GDN for M <= 32 (eliminates
       180 tmp_gdn_state copies, 180 wasted chunk_h updates, and 1,080 WY launches: 48.1 ms -> 18.7 ms).
     - Read-only strided Causal Conv1d (13.5 ms -> 1.5 ms) + FA2 split-KV (num_sms=16, 2.9 ms -> 1.0 ms).
     - Per-shape optimal CUTLASS INT8 rowwise (128x128 / 64x128) in int8_balanced tier or W8A16 in bf16 tier.
  4. Dual CUDA Graphs + Zero-Sync Host Fast-Path:
     - Graph 1: ViT + prefix embedding + VLM 24L + 50-LT Action-Expert prefill.
     - Graph 2: N flow-matching denoising steps unrolled (gap between graphs = 0.001 ms; preserves
       runtime num_steps switching & prefix reuse).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from lerobot.policies.internvla_a1_5.configuration_internvla_a1_5 import InternVLAA15Config
from lerobot.policies.internvla_a1_5.modeling_internvla_a1_5 import (
    InternVLAA15,
    create_sinusoidal_pos_embedding,
)

logger = logging.getLogger(__name__)


def _import_flash_rt():
    try:
        from flash_rt import flash_rt_kernels as fk
    except Exception as exc:
        raise RuntimeError(
            "inference_backend='flashrt' requires FlashRT compiled CUDA extension (flash_rt.flash_rt_kernels)."
        ) from exc

    fa2_has_hd64 = False
    try:
        # Prefer our slim SM87 build with head_dim=64;256 + bf16 compiled in
        from lerobot.policies.internvla_a1_5 import flash_rt_fa2 as fa2
        fa2_has_hd64 = True
    except Exception:
        try:
            from flash_rt import flash_rt_fa2 as fa2
        except Exception as exc:
            raise RuntimeError(
                "inference_backend='flashrt' requires compiled flash_rt_fa2 CUDA extension."
            ) from exc

    try:
        from lerobot.policies.internvla_a1_5 import internvla_orin_ops as orin_ops
    except Exception as exc:
        raise RuntimeError(
            "inference_backend='flashrt' requires compiled internvla_orin_ops SM87 CUDA extension."
        ) from exc
    return fk, fa2, orin_ops, fa2_has_hd64


def _quantize_int8_rowwise_weight(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric per-output-channel INT8 weight quantization."""
    w_f32 = weight.detach().float()
    scale = w_f32.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    w_i8 = (w_f32 / scale[:, None]).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, scale.to(torch.float32).contiguous()


def _select_w8a16_cfg(M: int, N: int, K: int) -> tuple[int, int] | None:
    """Select tuned (variant, split_k) for SM87 w8a16_skinny_gemm, or None to fallback to BF16."""
    if M <= 0 or M > 64:
        return None
    if N % 64 != 0 or K % 64 != 0:
        return None
    if N >= 5120 and N % 128 == 0 and K <= 1024:
        return (4, 1) if N != 6144 else (0, 1)
    if N == 1024 and K == 2048:
        return (4, 4) if (N % 128 == 0 and K % 256 == 0) else (0, 4)
    if N == 1024 and K == 3072:
        return (0, 4)
    variant = 4 if (N % 128 == 0 and N >= 2048) else 0
    bn = 128 if variant == 4 else 64
    blocks_n = N // bn
    split_k = 1
    if blocks_n < 32:
        for cand in (4, 2):
            if K % (64 * cand) == 0 and blocks_n * cand <= 128:
                split_k = cand
                break
    return (variant, split_k)


def _prefer_int8_t64x128(M: int, N: int) -> bool:
    """Per-shape optimal tile dispatch on 16-SM Orin SM87 (verified by microbenchmark)."""
    if M <= 64:
        return N in (1024, 5120, 6144)
    return 2048 < N <= 4096


class _Int8RowwiseLinear:
    """SM87 CUTLASS dynamic per-token / per-channel INT8 GEMM writing BF16 output."""

    __slots__ = ("N", "K", "w_i8", "w_scale", "use_t64")

    def __init__(self, weight: Tensor, *, ref_m: int) -> None:
        self.N, self.K = int(weight.shape[0]), int(weight.shape[1])
        self.w_i8, self.w_scale = _quantize_int8_rowwise_weight(weight)
        self.use_t64 = _prefer_int8_t64x128(ref_m, self.N)

    def forward(self, fk, a_i8: Tensor, a_scale: Tensor, out_bf16: Tensor, stream: int) -> Tensor:
        M = int(a_i8.shape[0])
        if self.use_t64:
            rc = fk.cutlass_int8_rowwise_bf16out_t64x128(
                a_i8.data_ptr(), self.w_i8.data_ptr(), a_scale.data_ptr(), self.w_scale.data_ptr(),
                out_bf16.data_ptr(), M, self.N, self.K, stream,
            )
        else:
            rc = fk.cutlass_int8_rowwise_bf16out(
                a_i8.data_ptr(), self.w_i8.data_ptr(), a_scale.data_ptr(), self.w_scale.data_ptr(),
                out_bf16.data_ptr(), M, self.N, self.K, stream,
            )
        if rc != 0:
            raise RuntimeError(
                f"cutlass_int8_rowwise failed (rc={rc}) for M={M}, N={self.N}, K={self.K}, t64={self.use_t64}"
            )
        return out_bf16


class _PackedLinear:
    """BF16 or SM87 W8A16 weight-only linear operator writing into a preallocated output buffer."""

    __slots__ = ("N", "K", "use_w8a16", "w_bf16", "w_i8", "scale", "variant", "split_k")

    def __init__(self, weight: Tensor, *, use_w8a16: bool = False, max_m: int = 30) -> None:
        self.N, self.K = int(weight.shape[0]), int(weight.shape[1])
        cfg = _select_w8a16_cfg(max_m, self.N, self.K) if use_w8a16 else None
        if cfg is not None:
            self.use_w8a16 = True
            self.w_i8, self.scale = _quantize_int8_rowwise_weight(weight)
            self.w_bf16 = None
            self.variant, self.split_k = cfg
        else:
            self.use_w8a16 = False
            self.w_bf16 = weight.detach().to(torch.bfloat16).contiguous()
            self.w_i8 = None
            self.scale = None
            self.variant, self.split_k = -1, 1

    def forward(self, fk, a_bf16: Tensor, out_bf16: Tensor, partials: Tensor | None, stream: int) -> Tensor:
        if self.use_w8a16:
            M = int(a_bf16.shape[0])
            rc = fk.w8a16_skinny_gemm(
                a_bf16.data_ptr(),
                self.w_i8.data_ptr(),
                self.scale.data_ptr(),
                out_bf16.data_ptr(),
                partials.data_ptr() if partials is not None else 0,
                M,
                self.N,
                self.K,
                self.variant,
                self.split_k,
                stream,
            )
            if rc != 0:
                raise RuntimeError(
                    f"w8a16_skinny_gemm failed (rc={rc}) for M={M}, N={self.N}, K={self.K}, "
                    f"variant={self.variant}, split_k={self.split_k}"
                )
            return out_bf16
        fk.bf16_matmul_cublaslt_bf16(
            a_bf16.data_ptr(), self.w_bf16.data_ptr(), out_bf16.data_ptr(),
            int(a_bf16.shape[0]), self.N, self.K, stream, 64,
        )
        return out_bf16


def _bf16_mm(fk, a_bf16: Tensor, w_bf16: Tensor, out_bf16: Tensor, stream: int) -> Tensor:
    """Autotuned SM87 cuBLASLt BF16 GEMM (A @ W^T -> out), ~1.18x faster than torch.matmul on Qwen shapes."""
    fk.bf16_matmul_cublaslt_bf16(
        a_bf16.data_ptr(),
        w_bf16.data_ptr(),
        out_bf16.data_ptr(),
        int(a_bf16.shape[0]),
        int(w_bf16.shape[0]),
        int(w_bf16.shape[1]),
        stream,
        64,
    )
    return out_bf16


class InternVLAA15FlashRT(InternVLAA15):
    """Extreme Orin SM87 FlashRT v2 backend for InternVLA-A1.5."""

    def __init__(self, config: InternVLAA15Config):
        if not config.action_loss_only:
            raise ValueError(
                "InternVLAA15FlashRT requires action_loss_only=True so the WAN branch is not loaded."
            )
        super().__init__(config)
        self._fk, self._fa2, self._ops, self._fa2_has_hd64 = _import_flash_rt()
        self._packed: bool = False
        self._vit_static_cache: dict[tuple[tuple[int, int, int], ...], dict[str, Any]] = {}
        self._pos_ids_cache: dict[tuple, tuple[Tensor, Tensor]] = {}
        self._valid_len_idx_cache: dict[tuple[int, int, int], tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        self._pipelines: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}
        self._gpu_preproc_cache: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}

    def train(self, mode: bool = True):
        if mode:
            raise RuntimeError("InternVLAA15FlashRT is an inference-only backend.")
        return super().train(False)

    def invalidate_packed_weights(self) -> None:
        self._packed = False
        self._vit_static_cache.clear()
        self._pos_ids_cache.clear()
        self._valid_len_idx_cache.clear()
        self._pipelines.clear()
        self._gpu_preproc_cache.clear()

    def _resolve_precision_flags(self) -> tuple[str, bool, bool, bool]:
        tier = str(getattr(self.config, "flashrt_precision_tier", "int8_balanced")).lower()
        if tier not in ("bf16", "int8_balanced"):
            raise ValueError(f"Unsupported flashrt_precision_tier={tier!r}; expected 'bf16' or 'int8_balanced'.")
        default_int8 = tier == "int8_balanced"
        int8_vit = getattr(self.config, "flashrt_int8_vit", None)
        int8_vlm_ffn = getattr(self.config, "flashrt_int8_vlm_ffn", None)
        int8_act = getattr(self.config, "flashrt_int8_action_expert", None)
        return (
            tier,
            default_int8 if int8_vit is None else bool(int8_vit),
            default_int8 if int8_vlm_ffn is None else bool(int8_vlm_ffn),
            default_int8 if int8_act is None else bool(int8_act),
        )

    def prepare_flashrt(self, device: torch.device | None = None) -> None:
        """Pack & fuse weights for ViT, VLM LM, and Action Expert on the target CUDA device."""
        if device is None:
            device = next(self.parameters()).device
        if device.type != "cuda":
            raise RuntimeError("InternVLAA15FlashRT requires a CUDA device.")

        torch.backends.cuda.matmul.allow_tf32 = True
        self._tier, self._use_int8_vit, self._use_int8_vlm_ffn, self._use_int8_act = self._resolve_precision_flags()

        vlm = self.qwen3_5_with_expert.qwen3_5
        lm = vlm.language_model
        act = self.qwen3_5_with_expert.action_expert
        vis = vlm.visual
        vlm_cfg = vlm.config.text_config
        act_cfg = act.config

        self._vlm_hidden = int(vlm_cfg.hidden_size)
        self._vlm_inter = int(vlm_cfg.intermediate_size)
        self._act_hidden = int(act_cfg.hidden_size)
        self._act_inter = int(act_cfg.intermediate_size)
        self._num_layers = int(vlm_cfg.num_hidden_layers)
        self._layer_types = [layer.layer_type for layer in lm.layers]
        self._rms_eps = float(vlm_cfg.rms_norm_eps)
        self._head_dim = int(vlm_cfg.head_dim)
        self._num_q_heads = int(vlm_cfg.num_attention_heads)
        self._num_kv_heads = int(vlm_cfg.num_key_value_heads)
        self._rope_dim = int(self._head_dim * float(vlm_cfg.rope_parameters.get("partial_rotary_factor", 1.0)))
        self._lin_num_k_heads = int(vlm_cfg.linear_num_key_heads)
        self._lin_num_v_heads = int(vlm_cfg.linear_num_value_heads)
        self._lin_head_dim = int(vlm_cfg.linear_key_head_dim)
        self._lin_conv_dim = self._lin_num_k_heads * self._lin_head_dim * 2 + self._lin_num_v_heads * self._lin_head_dim
        self._lin_qk_group = self._lin_num_v_heads // self._lin_num_k_heads
        self._image_token_id = int(vlm.config.image_token_id)

        # ---- 1. Pack ViT weights ----
        self._vit_depth = len(vis.blocks)
        self._vit_hidden = int(vis.config.hidden_size)
        self._vit_inter = int(vis.config.intermediate_size)
        self._vit_heads = int(vis.config.num_heads)
        self._vit_head_dim = self._vit_hidden // self._vit_heads
        self._vit_patch_w = vis.patch_embed.proj.weight.detach().to(device, torch.bfloat16).view(self._vit_hidden, -1).contiguous()
        self._vit_patch_b = vis.patch_embed.proj.bias.detach().to(device, torch.bfloat16).contiguous()
        self._vit_blocks = []
        for blk in vis.blocks:
            qkv_w = blk.attn.qkv.weight.detach().to(device, torch.bfloat16).contiguous()
            proj_w = blk.attn.proj.weight.detach().to(device, torch.bfloat16).contiguous()
            fc1_w = blk.mlp.linear_fc1.weight.detach().to(device, torch.bfloat16).contiguous()
            fc2_w = blk.mlp.linear_fc2.weight.detach().to(device, torch.bfloat16).contiguous()
            b_ent: dict[str, Any] = {
                "n1_w": blk.norm1.weight.detach().to(device, torch.bfloat16).contiguous(),
                "n1_b": blk.norm1.bias.detach().to(device, torch.bfloat16).contiguous(),
                "qkv_b": blk.attn.qkv.bias.detach().to(device, torch.bfloat16).contiguous(),
                "proj_b": blk.attn.proj.bias.detach().to(device, torch.bfloat16).contiguous(),
                "n2_w": blk.norm2.weight.detach().to(device, torch.bfloat16).contiguous(),
                "n2_b": blk.norm2.bias.detach().to(device, torch.bfloat16).contiguous(),
                "fc1_b": blk.mlp.linear_fc1.bias.detach().to(device, torch.bfloat16).contiguous(),
                "fc2_b": blk.mlp.linear_fc2.bias.detach().to(device, torch.bfloat16).contiguous(),
            }
            if self._use_int8_vit:
                b_ent["qkv_i8"] = _Int8RowwiseLinear(qkv_w, ref_m=768)
                b_ent["proj_i8"] = _Int8RowwiseLinear(proj_w, ref_m=768)
                b_ent["fc1_i8"] = _Int8RowwiseLinear(fc1_w, ref_m=768)
                b_ent["fc2_i8"] = _Int8RowwiseLinear(fc2_w, ref_m=768)
            else:
                b_ent["qkv_w"] = qkv_w
                b_ent["proj_w"] = proj_w
                b_ent["fc1_w"] = fc1_w
                b_ent["fc2_w"] = fc2_w
            self._vit_blocks.append(b_ent)

        self._vit_merger = {
            "norm_w": vis.merger.norm.weight.detach().to(device, torch.bfloat16).contiguous(),
            "norm_b": vis.merger.norm.bias.detach().to(device, torch.bfloat16).contiguous(),
            "fc1_w": vis.merger.linear_fc1.weight.detach().to(device, torch.bfloat16).contiguous(),
            "fc1_b": vis.merger.linear_fc1.bias.detach().to(device, torch.bfloat16).contiguous(),
            "fc2_w": vis.merger.linear_fc2.weight.detach().to(device, torch.bfloat16).contiguous(),
            "fc2_b": vis.merger.linear_fc2.bias.detach().to(device, torch.bfloat16).contiguous(),
            "merge_hidden": int(vis.merger.hidden_size),
        }
        self._embed_tokens_w = vlm.get_input_embeddings().weight.detach().to(device, torch.bfloat16).contiguous()

        # ---- 2. Pack VLM LM layers (QKV/GDN strictly BF16; FFN optionally dynamic rowwise INT8) ----
        self._vlm_layers = []
        full_idx = 0
        lin_idx = 0
        for layer_idx, layer in enumerate(lm.layers):
            ltype = self._layer_types[layer_idx]
            gu_w = torch.cat(
                [layer.mlp.gate_proj.weight.detach(), layer.mlp.up_proj.weight.detach()], dim=0
            ).to(device, torch.bfloat16).contiguous()
            down_w = layer.mlp.down_proj.weight.detach().to(device, torch.bfloat16).contiguous()
            entry: dict[str, Any] = {
                "type": ltype,
                "in_norm_w1": (1.0 + layer.input_layernorm.weight.detach().float()).to(device, torch.bfloat16).contiguous(),
                "post_norm_w1": (1.0 + layer.post_attention_layernorm.weight.detach().float()).to(device, torch.bfloat16).contiguous(),
            }
            if self._use_int8_vlm_ffn:
                # Gate+Up (384x12288x2048, 2/3 of MLP FLOPs, 2.45x speedup) in dynamic rowwise INT8;
                # Down projection stays BF16 cuBLASLt to protect Qwen3.5 SwiGLU activation outliers (cos >= 0.9996).
                entry["mlp_gu_i8"] = _Int8RowwiseLinear(gu_w, ref_m=384)
                entry["mlp_down_w"] = down_w
            else:
                entry["mlp_gu_w"] = gu_w
                entry["mlp_down_w"] = down_w

            if ltype == "linear_attention":
                la = layer.linear_attn
                entry["lin_idx"] = lin_idx
                lin_idx += 1
                entry["qkvzba_w"] = (
                    torch.cat(
                        [
                            la.in_proj_qkv.weight.detach(),
                            la.in_proj_z.weight.detach(),
                            la.in_proj_b.weight.detach(),
                            la.in_proj_a.weight.detach(),
                        ],
                        dim=0,
                    )
                    .to(device, torch.bfloat16)
                    .contiguous()
                )
                entry["conv_w"] = la.conv1d.weight.detach().squeeze(1).to(device, torch.bfloat16).contiguous()
                entry["neg_A_exp"] = (-la.A_log.detach().float().exp()).to(device).contiguous()
                entry["dt_bias"] = la.dt_bias.detach().float().to(device).contiguous()
                entry["gdn_norm_w"] = la.norm.weight.detach().to(device, torch.bfloat16).contiguous()
                entry["out_proj_w"] = la.out_proj.weight.detach().to(device, torch.bfloat16).contiguous()
            else:
                sa = layer.self_attn
                entry["full_idx"] = full_idx
                full_idx += 1
                entry["qkv_w"] = (
                    torch.cat(
                        [sa.q_proj.weight.detach(), sa.k_proj.weight.detach(), sa.v_proj.weight.detach()], dim=0
                    )
                    .to(device, torch.bfloat16)
                    .contiguous()
                )
                entry["q_norm_w1"] = (1.0 + sa.q_norm.weight.detach().float()).to(device, torch.bfloat16).contiguous()
                entry["k_norm_w1"] = (1.0 + sa.k_norm.weight.detach().float()).to(device, torch.bfloat16).contiguous()
                entry["o_proj_w"] = sa.o_proj.weight.detach().to(device, torch.bfloat16).contiguous()
            self._vlm_layers.append(entry)
        self._num_full_layers = full_idx
        self._num_lin_layers = lin_idx

        # ---- 3. Pack Action Expert layers (CUTLASS INT8 rowwise in int8_balanced, or W8A16 in bf16) ----
        use_w8 = bool(getattr(self.config, "flashrt_w8a16_action_expert", True))
        chunk_m = int(self.config.chunk_size)
        lt_m = self.config.num_learnable_tokens + (0 if self.config.tokenize_state else 1)
        self._act_layers = []
        full_idx = 0
        lin_idx = 0
        for layer_idx, layer in enumerate(act.layers):
            ltype = self._layer_types[layer_idx]
            gu_w = torch.cat([layer.mlp.gate_proj.weight.detach(), layer.mlp.up_proj.weight.detach()], dim=0).to(
                device, torch.bfloat16
            )
            down_w = layer.mlp.down_proj.weight.detach().to(device, torch.bfloat16)
            entry = {
                "type": ltype,
                "in_norm_w1": (1.0 + layer.input_layernorm.weight.detach().float()).to(device, torch.bfloat16).contiguous(),
                "post_norm_w1": (1.0 + layer.post_attention_layernorm.weight.detach().float()).to(device, torch.bfloat16).contiguous(),
            }
            if self._use_int8_act:
                entry["mlp_gu_i8"] = _Int8RowwiseLinear(gu_w, ref_m=chunk_m)
                entry["mlp_down_i8"] = _Int8RowwiseLinear(down_w, ref_m=chunk_m)
            else:
                entry["mlp_gu_den"] = _PackedLinear(gu_w, use_w8a16=use_w8, max_m=max(chunk_m, lt_m))
                entry["mlp_down_den"] = _PackedLinear(down_w, use_w8a16=use_w8, max_m=max(chunk_m, lt_m))

            if ltype == "linear_attention":
                la = layer.linear_attn
                entry["lin_idx"] = lin_idx
                lin_idx += 1
                qkvz_w = torch.cat([la.in_proj_qkv.weight.detach(), la.in_proj_z.weight.detach()], dim=0).to(
                    device, torch.bfloat16
                )
                ba_w = torch.cat([la.in_proj_b.weight.detach(), la.in_proj_a.weight.detach()], dim=0).to(
                    device, torch.bfloat16
                )
                out_w = la.out_proj.weight.detach().to(device, torch.bfloat16)
                if self._use_int8_act:
                    entry["qkvz_i8"] = _Int8RowwiseLinear(qkvz_w, ref_m=chunk_m)
                    entry["out_i8"] = _Int8RowwiseLinear(out_w, ref_m=chunk_m)
                else:
                    entry["qkvz_den"] = _PackedLinear(qkvz_w, use_w8a16=use_w8, max_m=max(chunk_m, lt_m))
                    entry["out_den"] = _PackedLinear(out_w, use_w8a16=use_w8, max_m=max(chunk_m, lt_m))
                entry["ba_w"] = ba_w.contiguous()
                entry["conv_w"] = la.conv1d.weight.detach().squeeze(1).to(device, torch.bfloat16).contiguous()
                entry["neg_A_exp"] = (-la.A_log.detach().float().exp()).to(device).contiguous()
                entry["dt_bias"] = la.dt_bias.detach().float().to(device).contiguous()
                entry["gdn_norm_w"] = la.norm.weight.detach().to(device, torch.bfloat16).contiguous()
            else:
                sa = layer.self_attn
                entry["full_idx"] = full_idx
                full_idx += 1
                qkv_w = torch.cat(
                    [sa.q_proj.weight.detach(), sa.k_proj.weight.detach(), sa.v_proj.weight.detach()], dim=0
                ).to(device, torch.bfloat16)
                o_w = sa.o_proj.weight.detach().to(device, torch.bfloat16)
                if self._use_int8_act:
                    entry["qkv_i8"] = _Int8RowwiseLinear(qkv_w, ref_m=chunk_m)
                    entry["o_i8"] = _Int8RowwiseLinear(o_w, ref_m=chunk_m)
                else:
                    entry["qkv_den"] = _PackedLinear(qkv_w, use_w8a16=use_w8, max_m=max(chunk_m, lt_m))
                    entry["o_den"] = _PackedLinear(o_w, use_w8a16=use_w8, max_m=max(chunk_m, lt_m))
                entry["q_norm_w1"] = (1.0 + sa.q_norm.weight.detach().float()).to(device, torch.bfloat16).contiguous()
                entry["k_norm_w1"] = (1.0 + sa.k_norm.weight.detach().float()).to(device, torch.bfloat16).contiguous()
            self._act_layers.append(entry)

        self._act_final_norm_w1 = (1.0 + act.norm.weight.detach().float()).to(device, torch.bfloat16).contiguous()

        with torch.no_grad():
            self._lt_emb_const = (
                F.linear(
                    self.learnable_tokens.detach().to(device, torch.float32),
                    self.learnable_tokens_in_proj.weight.detach().to(device, torch.float32),
                    self.learnable_tokens_in_proj.bias.detach().to(device, torch.float32)
                    if self.learnable_tokens_in_proj.bias is not None
                    else None,
                )
                .to(torch.bfloat16)
                .contiguous()
            )

        self._act_in_w = self.action_in_proj.weight.detach().to(device, torch.bfloat16).contiguous()
        self._act_in_b = (
            self.action_in_proj.bias.detach().to(device, torch.bfloat16).contiguous()
            if self.action_in_proj.bias is not None
            else None
        )
        self._time_mlp_in_w = self.action_time_mlp_in.weight.detach().to(device, torch.bfloat16).contiguous()
        self._time_mlp_in_b = (
            self.action_time_mlp_in.bias.detach().to(device, torch.bfloat16).contiguous()
            if self.action_time_mlp_in.bias is not None
            else None
        )
        self._time_mlp_out_w = self.action_time_mlp_out.weight.detach().to(device, torch.bfloat16).contiguous()
        self._time_mlp_out_b = (
            self.action_time_mlp_out.bias.detach().to(device, torch.bfloat16).contiguous()
            if self.action_time_mlp_out.bias is not None
            else None
        )
        self._act_out_w_f32 = self.action_out_proj.weight.detach().to(device, torch.float32).contiguous()
        self._act_out_b_f32 = (
            self.action_out_proj.bias.detach().to(device, torch.float32).contiguous()
            if self.action_out_proj.bias is not None
            else None
        )
        if not self.config.tokenize_state:
            self._state_proj_w = self.state_proj.weight.detach().to(device, torch.bfloat16).contiguous()
            self._state_proj_b = (
                self.state_proj.bias.detach().to(device, torch.bfloat16).contiguous()
                if self.state_proj.bias is not None
                else None
            )

        self._packed = True
        logger.info(
            "Prepared InternVLA-A1.5 FlashRT v2 (tier=%s, int8_vit=%s, int8_vlm_ffn=%s, int8_act=%s, "
            "fa2_hd64=%s, cuda_graph=%s, chunk=%d)",
            self._tier,
            self._use_int8_vit,
            self._use_int8_vlm_ffn,
            self._use_int8_act,
            self._fa2_has_hd64,
            getattr(self.config, "flashrt_use_cuda_graph", True),
            chunk_m,
        )

    def preprocess_views_gpu(
        self,
        raw_hwc_views: list[np.ndarray],
        *,
        is_bgr: bool = False,
        grid_h: int = 16,
        grid_w: int = 16,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor, tuple[tuple[int, int, int], ...]]:
        """Zero-CPU-resize GPU image preprocessor (uint8 HWC -> Qwen3.5 [nv*grid_h*grid_w, 1536] BF16).

        Uses persistent pinned host buffers + non_blocking H2D + single fused SM87 CUDA kernel
        (resize_with_pad bilinear -> normalize -> temporal=2 patchify), cutting ~13-14 ms CPU
        preprocessing down to ~0.5-1.5 ms total (kernel itself is 0.03 ms for 3 views).
        """
        if device is None:
            device = next(self.parameters()).device
        nv = len(raw_hwc_views)
        target_h = grid_h * 16
        target_w = grid_w * 16
        patches_per_view = grid_h * grid_w
        stream = int(torch.cuda.current_stream(device).cuda_stream)

        first = np.ascontiguousarray(raw_hwc_views[0])
        src_h, src_w = int(first.shape[0]), int(first.shape[1])
        same_shape = all(v.shape[0] == src_h and v.shape[1] == src_w for v in raw_hwc_views)

        if same_shape:
            key = (nv, src_h, src_w, grid_h, grid_w)
            entry = self._gpu_preproc_cache.get(key)
            if entry is None:
                scale = min(target_h / src_h, target_w / src_w)
                new_h, new_w = int(round(src_h * scale)), int(round(src_w * scale))
                pad_top, pad_left = (target_h - new_h) // 2, (target_w - new_w) // 2
                entry = {
                    "pinned": torch.empty(nv, src_h, src_w, 3, dtype=torch.uint8, pin_memory=True),
                    "gpu_u8": torch.empty(nv, src_h, src_w, 3, device=device, dtype=torch.uint8),
                    "out_pv": torch.empty(nv * patches_per_view, 1536, device=device, dtype=torch.bfloat16),
                    "thw": torch.tensor([[1, grid_h, grid_w]] * nv, device=device, dtype=torch.long),
                    "grid_list": tuple((1, grid_h, grid_w) for _ in range(nv)),
                    "new_h": new_h,
                    "new_w": new_w,
                    "pad_top": pad_top,
                    "pad_left": pad_left,
                }
                self._gpu_preproc_cache[key] = entry
            pinned_np = entry["pinned"].numpy()
            for i, img in enumerate(raw_hwc_views):
                np.copyto(pinned_np[i], img)
            entry["gpu_u8"].copy_(entry["pinned"], non_blocking=True)
            out_pv = entry["out_pv"]
            for i in range(nv):
                self._ops.preprocess_rgb_letterbox_patchify_bf16(
                    entry["gpu_u8"][i].data_ptr(),
                    out_pv[i * patches_per_view].data_ptr(),
                    src_h, src_w, grid_h, grid_w,
                    entry["new_h"], entry["new_w"], entry["pad_top"], entry["pad_left"],
                    is_bgr, stream,
                )
            return out_pv, entry["thw"], entry["grid_list"]

        # Mixed-resolution cameras (e.g. 640x480 head + 320x240 wrist)
        out_pv = torch.empty(nv * patches_per_view, 1536, device=device, dtype=torch.bfloat16)
        for i, img in enumerate(raw_hwc_views):
            arr = np.ascontiguousarray(img, dtype=np.uint8)
            sh, sw = int(arr.shape[0]), int(arr.shape[1])
            scale = min(target_h / sh, target_w / sw)
            nh_i, nw_i = int(round(sh * scale)), int(round(sw * scale))
            pt_i, pl_i = (target_h - nh_i) // 2, (target_w - nw_i) // 2
            k1 = (1, sh, sw, grid_h, grid_w)
            buf = self._gpu_preproc_cache.get(k1)
            if buf is None:
                buf = {
                    "pinned": torch.empty(sh, sw, 3, dtype=torch.uint8, pin_memory=True),
                    "gpu_u8": torch.empty(sh, sw, 3, device=device, dtype=torch.uint8),
                }
                self._gpu_preproc_cache[k1] = buf
            np.copyto(buf["pinned"].numpy(), arr)
            buf["gpu_u8"].copy_(buf["pinned"], non_blocking=True)
            self._ops.preprocess_rgb_letterbox_patchify_bf16(
                buf["gpu_u8"].data_ptr(),
                out_pv[i * patches_per_view].data_ptr(),
                sh, sw, grid_h, grid_w, nh_i, nw_i, pt_i, pl_i, is_bgr, stream,
            )
        thw = torch.tensor([[1, grid_h, grid_w]] * nv, device=device, dtype=torch.long)
        grid_list = tuple((1, grid_h, grid_w) for _ in range(nv))
        return out_pv, thw, grid_list

    def _get_vit_static(
        self,
        image_grid_thw: Tensor,
        device: torch.device,
        grid_list: tuple[tuple[int, int, int], ...] | None = None,
    ) -> dict[str, Any]:
        if grid_list is None:
            grid_list = tuple(tuple(int(x) for x in row) for row in image_grid_thw.view(-1, 3).tolist())
        cached = self._vit_static_cache.get(grid_list)
        if cached is not None:
            return cached

        vis = self.qwen3_5_with_expert.qwen3_5.visual
        with torch.no_grad():
            pos_embeds = vis.fast_pos_embed_interpolate(image_grid_thw.view(-1, 3)).to(device, torch.bfloat16).contiguous()
            rotary = vis.rot_pos_emb(image_grid_thw.view(-1, 3)).to(device, torch.float32)
            emb = torch.cat((rotary, rotary), dim=-1)
            cos = emb.cos().to(torch.bfloat16).contiguous()
            sin = emb.sin().to(torch.bfloat16).contiguous()

        per_view = [t * h * w for t, h, w in grid_list]
        uniform = len(set(per_view)) == 1
        num_views = len(grid_list)
        patches_per_view = per_view[0]
        entry = {
            "grid_list": grid_list,
            "pos_embeds": pos_embeds,
            "cos": cos,
            "sin": sin,
            "uniform": uniform,
            "num_views": num_views,
            "patches_per_view": patches_per_view,
            "per_view": per_view,
        }
        self._vit_static_cache[grid_list] = entry
        return entry

    def _vit_forward(self, pipe: dict[str, Any], vit_static: dict[str, Any], stream: int) -> Tensor:
        fk = self._fk
        fa2 = self._fa2
        ops = self._ops
        nv = vit_static["num_views"]
        p = vit_static["patches_per_view"]
        total_p = nv * p
        nh = self._vit_heads
        hd = self._vit_head_dim
        scale = hd**-0.5

        x = pipe["vit_x"]  # [total_p, vit_hidden]
        torch.addmm(self._vit_patch_b, pipe["pixel_values"], self._vit_patch_w.t(), out=x)
        x.add_(vit_static["pos_embeds"])

        vit_norm = pipe["vit_norm"]
        vit_qkv = pipe["vit_qkv"]
        vit_q = pipe["vit_q"]
        vit_k = pipe["vit_k"]
        vit_v = pipe["vit_v"]
        vit_attn_o = pipe["vit_attn_o"]
        vit_lse = pipe["vit_lse"]
        vit_proj_out = pipe["vit_proj_out"]
        vit_fc1_out = pipe["vit_fc1_out"]
        vit_fc2_out = pipe["vit_fc2_out"]
        cos_ptr = vit_static["cos"].data_ptr()
        sin_ptr = vit_static["sin"].data_ptr()

        if vit_static["uniform"] and hd == 64:
            use_fa2 = self._fa2_has_hd64
            if self._use_int8_vit:
                vit_in_i8 = pipe["vit_in_i8"]
                vit_in_sc = pipe["vit_in_sc"]
                vit_fc1_i8 = pipe["vit_fc1_i8"]
                vit_fc1_sc = pipe["vit_fc1_sc"]

                b0 = self._vit_blocks[0]
                ops.residual_add_layernorm_int8_rowwise_bf16(
                    x.data_ptr(), 0, 0, b0["n1_w"].data_ptr(), b0["n1_b"].data_ptr(),
                    vit_in_i8.data_ptr(), vit_in_sc.data_ptr(), total_p, 1e-6, stream,
                )
                for idx, blk in enumerate(self._vit_blocks):
                    blk["qkv_i8"].forward(fk, vit_in_i8, vit_in_sc, vit_qkv, stream)
                    if use_fa2:
                        ops.vit_qkv_rope_bshd_d64_bf16(
                            vit_qkv.data_ptr(), blk["qkv_b"].data_ptr(), cos_ptr, sin_ptr,
                            vit_q.data_ptr(), vit_k.data_ptr(), vit_v.data_ptr(),
                            nv, p, nh, stream,
                        )
                        fa2.fwd_bf16(
                            vit_q.data_ptr(), vit_k.data_ptr(), vit_v.data_ptr(),
                            vit_attn_o.data_ptr(), vit_lse.data_ptr(), 0, 0,
                            nv, p, p, nh, nh, hd,
                            vit_q.stride()[:3], vit_k.stride()[:3], vit_v.stride()[:3], vit_attn_o.stride()[:3],
                            scale, 0, stream,
                        )
                        attn_flat = vit_attn_o.view(total_p, self._vit_hidden)
                    else:
                        ops.vit_qkv_rope_transpose_d64_bf16(
                            vit_qkv.data_ptr(), cos_ptr, sin_ptr,
                            vit_q.data_ptr(), vit_k.data_ptr(), vit_v.data_ptr(),
                            nv, p, nh, stream, blk["qkv_b"].data_ptr(),
                        )
                        attn_flat = F.scaled_dot_product_attention(vit_q, vit_k, vit_v, scale=scale).transpose(1, 2).reshape(total_p, self._vit_hidden)

                    fk.quantize_int8_rowwise(
                        attn_flat.data_ptr(), vit_in_i8.data_ptr(), vit_in_sc.data_ptr(),
                        total_p, self._vit_hidden, stream,
                    )
                    blk["proj_i8"].forward(fk, vit_in_i8, vit_in_sc, vit_proj_out, stream)

                    ops.residual_add_layernorm_int8_rowwise_bf16(
                        x.data_ptr(), vit_proj_out.data_ptr(), blk["proj_b"].data_ptr(),
                        blk["n2_w"].data_ptr(), blk["n2_b"].data_ptr(),
                        vit_in_i8.data_ptr(), vit_in_sc.data_ptr(), total_p, 1e-6, stream,
                    )
                    blk["fc1_i8"].forward(fk, vit_in_i8, vit_in_sc, vit_fc1_out, stream)
                    ops.gelu_tanh_int8_rowwise_bf16(
                        vit_fc1_out.data_ptr(), blk["fc1_b"].data_ptr(),
                        vit_fc1_i8.data_ptr(), vit_fc1_sc.data_ptr(),
                        total_p, self._vit_inter, stream,
                    )
                    blk["fc2_i8"].forward(fk, vit_fc1_i8, vit_fc1_sc, vit_fc2_out, stream)

                    if idx + 1 < self._vit_depth:
                        bn = self._vit_blocks[idx + 1]
                        ops.residual_add_layernorm_int8_rowwise_bf16(
                            x.data_ptr(), vit_fc2_out.data_ptr(), blk["fc2_b"].data_ptr(),
                            bn["n1_w"].data_ptr(), bn["n1_b"].data_ptr(),
                            vit_in_i8.data_ptr(), vit_in_sc.data_ptr(), total_p, 1e-6, stream,
                        )
                    else:
                        m = self._vit_merger
                        ops.residual_add_layernorm_bf16(
                            x.data_ptr(), vit_fc2_out.data_ptr(),
                            m["norm_w"].data_ptr(), m["norm_b"].data_ptr(),
                            vit_norm.data_ptr(), total_p, self._vit_hidden, 1e-6, stream,
                            blk["fc2_b"].data_ptr(),
                        )
            else:
                b0 = self._vit_blocks[0]
                ops.residual_add_layernorm_bf16(
                    x.data_ptr(), 0, b0["n1_w"].data_ptr(), b0["n1_b"].data_ptr(),
                    vit_norm.data_ptr(), total_p, self._vit_hidden, 1e-6, stream, 0,
                )
                for idx, blk in enumerate(self._vit_blocks):
                    _bf16_mm(fk, vit_norm, blk["qkv_w"], vit_qkv, stream)
                    if use_fa2:
                        ops.vit_qkv_rope_bshd_d64_bf16(
                            vit_qkv.data_ptr(), blk["qkv_b"].data_ptr(), cos_ptr, sin_ptr,
                            vit_q.data_ptr(), vit_k.data_ptr(), vit_v.data_ptr(),
                            nv, p, nh, stream,
                        )
                        fa2.fwd_bf16(
                            vit_q.data_ptr(), vit_k.data_ptr(), vit_v.data_ptr(),
                            vit_attn_o.data_ptr(), vit_lse.data_ptr(), 0, 0,
                            nv, p, p, nh, nh, hd,
                            vit_q.stride()[:3], vit_k.stride()[:3], vit_v.stride()[:3], vit_attn_o.stride()[:3],
                            scale, 0, stream,
                        )
                        attn_flat = vit_attn_o.view(total_p, self._vit_hidden)
                    else:
                        ops.vit_qkv_rope_transpose_d64_bf16(
                            vit_qkv.data_ptr(), cos_ptr, sin_ptr,
                            vit_q.data_ptr(), vit_k.data_ptr(), vit_v.data_ptr(),
                            nv, p, nh, stream, blk["qkv_b"].data_ptr(),
                        )
                        attn_flat = F.scaled_dot_product_attention(vit_q, vit_k, vit_v, scale=scale).transpose(1, 2).reshape(total_p, self._vit_hidden)

                    _bf16_mm(fk, attn_flat, blk["proj_w"], vit_proj_out, stream)
                    ops.residual_add_layernorm_bf16(
                        x.data_ptr(), vit_proj_out.data_ptr(),
                        blk["n2_w"].data_ptr(), blk["n2_b"].data_ptr(),
                        vit_norm.data_ptr(), total_p, self._vit_hidden, 1e-6, stream,
                        blk["proj_b"].data_ptr(),
                    )
                    _bf16_mm(fk, vit_norm, blk["fc1_w"], vit_fc1_out, stream)
                    ops.gelu_tanh_bias_inplace_bf16(
                        vit_fc1_out.data_ptr(), blk["fc1_b"].data_ptr(), total_p, self._vit_inter, stream
                    )
                    _bf16_mm(fk, vit_fc1_out, blk["fc2_w"], vit_fc2_out, stream)

                    if idx + 1 < self._vit_depth:
                        bn = self._vit_blocks[idx + 1]
                        ops.residual_add_layernorm_bf16(
                            x.data_ptr(), vit_fc2_out.data_ptr(),
                            bn["n1_w"].data_ptr(), bn["n1_b"].data_ptr(),
                            vit_norm.data_ptr(), total_p, self._vit_hidden, 1e-6, stream,
                            blk["fc2_b"].data_ptr(),
                        )
                    else:
                        m = self._vit_merger
                        ops.residual_add_layernorm_bf16(
                            x.data_ptr(), vit_fc2_out.data_ptr(),
                            m["norm_w"].data_ptr(), m["norm_b"].data_ptr(),
                            vit_norm.data_ptr(), total_p, self._vit_hidden, 1e-6, stream,
                            blk["fc2_b"].data_ptr(),
                        )
            m = self._vit_merger
            merged = vit_norm.view(-1, m["merge_hidden"])
            return F.linear(F.gelu(F.linear(merged, m["fc1_w"], m["fc1_b"])), m["fc2_w"], m["fc2_b"])

        # Fallback for non-uniform grids
        x_out = x
        per_view = vit_static["per_view"]
        cos_u = vit_static["cos"].unsqueeze(1)
        sin_u = vit_static["sin"].unsqueeze(1)
        vis_blocks = self.qwen3_5_with_expert.qwen3_5.visual.blocks
        for blk in vis_blocks:
            h = F.layer_norm(x_out, (self._vit_hidden,), blk.norm1.weight.to(torch.bfloat16), blk.norm1.bias.to(torch.bfloat16), 1e-6)
            qkv = F.linear(h, blk.attn.qkv.weight.to(torch.bfloat16), blk.attn.qkv.bias.to(torch.bfloat16)).view(total_p, 3, nh, hd)
            q0, k0, v0 = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q = q0 * cos_u + torch.cat((-q0[..., hd // 2 :], q0[..., : hd // 2]), dim=-1) * sin_u
            k = k0 * cos_u + torch.cat((-k0[..., hd // 2 :], k0[..., : hd // 2]), dim=-1) * sin_u
            qs = torch.split(q.transpose(0, 1).unsqueeze(0), per_view, dim=2)
            ks = torch.split(k.transpose(0, 1).unsqueeze(0), per_view, dim=2)
            vs = torch.split(v0.transpose(0, 1).unsqueeze(0), per_view, dim=2)
            outs = [F.scaled_dot_product_attention(qi, ki, vi, scale=scale) for qi, ki, vi in zip(qs, ks, vs)]
            attn_out = torch.cat(outs, dim=2).squeeze(0).transpose(0, 1).reshape(total_p, self._vit_hidden)
            x_out = x_out + F.linear(attn_out, blk.attn.proj.weight.to(torch.bfloat16), blk.attn.proj.bias.to(torch.bfloat16))
            h2 = F.layer_norm(x_out, (self._vit_hidden,), blk.norm2.weight.to(torch.bfloat16), blk.norm2.bias.to(torch.bfloat16), 1e-6)
            x_out = x_out + F.linear(
                F.gelu(F.linear(h2, blk.mlp.linear_fc1.weight.to(torch.bfloat16), blk.mlp.linear_fc1.bias.to(torch.bfloat16)), approximate="tanh"),
                blk.mlp.linear_fc2.weight.to(torch.bfloat16), blk.mlp.linear_fc2.bias.to(torch.bfloat16),
            )
        m = self._vit_merger
        x_out = F.layer_norm(x_out, (self._vit_hidden,), m["norm_w"], m["norm_b"], 1e-6).view(-1, m["merge_hidden"])
        return F.linear(F.gelu(F.linear(x_out, m["fc1_w"], m["fc1_b"])), m["fc2_w"], m["fc2_b"])

    def _run_wy_gdn_fused(
        self,
        conv_out: Tensor,
        ba_in: Tensor,
        neg_A_exp: Tensor,
        dt_bias: Tensor,
        state_io: Tensor,
        wy: dict[str, Tensor],
        S: int,
        ba_stride: int,
        b_col_offset: int,
        stream: int,
    ) -> Tensor:
        """Fused gdn_prep_wy_bf16 + FlashRT 5-stage cuBLASLt Tensor-Core WY GDN (for S > 32 or state-writing)."""
        fk = self._fk
        ops = self._ops
        H = self._lin_num_v_heads
        Hk = self._lin_num_k_heads
        D = self._lin_head_dim
        qk_g = self._lin_qk_group
        chunks = (S + 63) // 64

        q_l2 = wy["q_l2"][:S]
        k_l2 = wy["k_l2"][:S]
        v_buf = wy["v_buf"][:S]
        beta = wy["beta"][:S]
        g_cs = wy["g_cs"][:S]

        ops.gdn_prep_wy_bf16(
            conv_out.data_ptr(), ba_in.data_ptr(), neg_A_exp.data_ptr(), dt_bias.data_ptr(),
            q_l2.data_ptr(), k_l2.data_ptr(), v_buf.data_ptr(), beta.data_ptr(), g_cs.data_ptr(),
            S, H, D, ba_stride, b_col_offset, 1e-6, stream,
        )

        k_pack = wy["k_pack"][:chunks]
        kkt_base = wy["kkt_base"][:chunks]
        A = wy["A"][:chunks]
        Ai_pack = wy["Ai_pack"][:chunks]
        rhs_w = wy["rhs_w"][:chunks]
        rhs_u = wy["rhs_u"][:chunks]
        w_pack = wy["w_pack"][:chunks]
        u_pack = wy["u_pack"][:chunks]
        q_pack = wy["q_pack"][:chunks]
        h0 = wy["h0"][:chunks]
        out = wy["out"][:S]

        fk.linear_attn_gdn_wy_kkt_b64_bf16_cublaslt(
            k_l2.data_ptr(), beta.data_ptr(), g_cs.data_ptr(),
            k_pack.data_ptr(), kkt_base.data_ptr(), A.data_ptr(),
            S, Hk, H, D, qk_g, stream,
        )
        fk.linear_attn_gdn_wy_solve_tril_b64_f32_fused_pack_only(
            A.data_ptr(), Ai_pack.data_ptr(), S, H, stream,
        )
        fk.linear_attn_gdn_wy_recompute_wu_b64_bf16_cublaslt_packed_rhs(
            k_l2.data_ptr(), v_buf.data_ptr(), beta.data_ptr(), g_cs.data_ptr(),
            Ai_pack.data_ptr(), rhs_w.data_ptr(), rhs_u.data_ptr(),
            w_pack.data_ptr(), u_pack.data_ptr(), S, Hk, H, D, qk_g, stream,
        )
        fk.linear_attn_gdn_wy_chunk_h_b64_bf16_cublaslt_packed_wu(
            k_l2.data_ptr(), w_pack.data_ptr(), u_pack.data_ptr(), g_cs.data_ptr(),
            state_io.data_ptr(), h0.data_ptr(), 0,
            rhs_w.data_ptr(), rhs_u.data_ptr(), w_pack.data_ptr(),
            S, Hk, H, D, qk_g, stream,
        )
        fk.linear_attn_gdn_wy_output_o_b64_bf16_cublaslt_packed_kv(
            q_l2.data_ptr(), rhs_w.data_ptr(), rhs_u.data_ptr(), h0.data_ptr(), g_cs.data_ptr(),
            q_pack.data_ptr(), kkt_base.data_ptr(), Ai_pack.data_ptr(), w_pack.data_ptr(), u_pack.data_ptr(),
            out.data_ptr(), S, Hk, H, D, qk_g, stream,
        )
        return out

    def _alloc_wy_scratch(self, max_s: int, device: torch.device) -> dict[str, Tensor]:
        H = self._lin_num_v_heads
        Hk = self._lin_num_k_heads
        D = self._lin_head_dim
        chunks = (max_s + 63) // 64
        bf = torch.bfloat16
        f32 = torch.float32
        return {
            "q_l2": torch.empty(max_s, H, D, device=device, dtype=bf),
            "k_l2": torch.empty(max_s, Hk, D, device=device, dtype=bf),
            "v_buf": torch.empty(max_s, H, D, device=device, dtype=bf),
            "beta": torch.empty(max_s, H, device=device, dtype=bf),
            "g_cs": torch.empty(max_s, H, device=device, dtype=bf),
            "k_pack": torch.empty(chunks, Hk, 64, D, device=device, dtype=bf),
            "kkt_base": torch.empty(chunks, Hk, 64, 64, device=device, dtype=f32),
            "A": torch.empty(chunks, H, 64, 64, device=device, dtype=f32),
            "Ai_pack": torch.empty(chunks, H, 64, 64, device=device, dtype=bf),
            "rhs_w": torch.empty(chunks, H, 64, D, device=device, dtype=bf),
            "rhs_u": torch.empty(chunks, H, 64, D, device=device, dtype=bf),
            "w_pack": torch.empty(chunks, H, 64, D, device=device, dtype=bf),
            "u_pack": torch.empty(chunks, H, 64, D, device=device, dtype=bf),
            "q_pack": torch.empty(chunks, H, 64, D, device=device, dtype=bf),
            "h0": torch.empty(chunks, H, D, D, device=device, dtype=bf),
            "out": torch.empty(max_s, H, D, device=device, dtype=bf),
        }

    def _run_prefix_and_lt(self, pipe: dict[str, Any], vit_static: dict[str, Any], stream: int) -> None:
        """Graph 1 body: ViT -> Prefix Embeds -> VLM LM (24L, 128-aligned) -> 50-LT Action Expert (24L)."""
        fk = self._fk
        fa2 = self._fa2
        ops = self._ops
        L = pipe["prefix_len"]
        L_lt = pipe["lt_len"]
        eps = self._rms_eps
        H = self._lin_num_v_heads
        D = self._lin_head_dim
        vdim = H * D
        cdim = self._lin_conv_dim
        nh_q = self._num_q_heads
        nh_kv = self._num_kv_heads
        hd = self._head_dim
        rdim = self._rope_dim
        scale_fa = hd**-0.5
        qkv_full_stride = nh_q * 2 * hd + 2 * nh_kv * hd
        qkvzba_stride = cdim + vdim + 2 * H

        # 1. ViT + Prefix embeddings
        img_embs = self._vit_forward(pipe, vit_static, stream)
        x = pipe["vlm_x"]
        x.copy_(F.embedding(pipe["input_ids"][0], self._embed_tokens_w))
        x.index_copy_(0, pipe["img_pos_idx"], img_embs)

        # Compute RoPE cos/sin for prefix, LT, and action tokens inside graph
        lm_rot = self.qwen3_5_with_expert.qwen3_5.language_model.rotary_emb
        act_rot = self.qwen3_5_with_expert.action_expert.rotary_emb
        pref_cos, pref_sin = lm_rot(x.unsqueeze(0), pipe["prefix_pos_ids"])
        pref_cos = pref_cos[0].to(torch.bfloat16).contiguous()
        pref_sin = pref_sin[0].to(torch.bfloat16).contiguous()

        lt_pos = pipe["lt_pos_offsets"] + pipe["max_prefix_pos"]
        act_pos = pipe["act_pos_offsets"] + pipe["max_prefix_pos"]
        lt_cos, lt_sin = act_rot(pipe["lt_cos_dummy"], lt_pos)
        pipe["lt_cos"].copy_(lt_cos[0].to(torch.bfloat16))
        pipe["lt_sin"].copy_(lt_sin[0].to(torch.bfloat16))
        act_cos, act_sin = act_rot(pipe["act_cos_dummy"], act_pos)
        pipe["act_cos"].copy_(act_cos[0].to(torch.bfloat16))
        pipe["act_sin"].copy_(act_sin[0].to(torch.bfloat16))

        # 2. VLM LM 24 layers (QKV/GDN strictly BF16, zero split_qkvz; FFN optionally INT8 rowwise)
        vlm_norm = pipe["vlm_norm"]
        vlm_qkvzba = pipe["vlm_qkvzba"]
        vlm_conv_out = pipe["vlm_conv_out"]
        vlm_gdn_norm_out = pipe["vlm_gdn_norm_out"]
        vlm_full_qkv = pipe["vlm_full_qkv"]
        vlm_q_rot = pipe["vlm_q_rot"]
        vlm_attn_o = pipe["vlm_attn_o"]
        vlm_gated_o = pipe["vlm_gated_o"]
        vlm_lse = pipe["vlm_lse"]
        vlm_attn_out = pipe["vlm_attn_out"]
        vlm_mlp_gu = pipe["vlm_mlp_gu"]
        vlm_mlp_mid = pipe["vlm_mlp_mid"]
        vlm_mlp_down = pipe["vlm_mlp_down"]
        vlm_mlp_in_i8 = pipe["vlm_mlp_in_i8"]
        vlm_mlp_in_sc = pipe["vlm_mlp_in_sc"]
        vlm_mlp_mid_i8 = pipe["vlm_mlp_mid_i8"]
        vlm_mlp_mid_sc = pipe["vlm_mlp_mid_sc"]
        vlm_state = pipe["vlm_gdn_state"]
        wy_vlm = pipe["wy_vlm"]
        mask_bf = pipe["prefix_mask_bf16"]
        kv_k_list = pipe["kv_k"]
        kv_v_list = pipe["kv_v"]

        fk.rms_norm(x.data_ptr(), self._vlm_layers[0]["in_norm_w1"].data_ptr(), vlm_norm.data_ptr(), L, self._vlm_hidden, eps, stream)
        for idx, lw in enumerate(self._vlm_layers):
            if lw["type"] == "linear_attention":
                vlm_norm.mul_(mask_bf)
                _bf16_mm(fk, vlm_norm, lw["qkvzba_w"], vlm_qkvzba, stream)
                ops.causal_conv1d_strided_bf16(
                    vlm_qkvzba.data_ptr(), lw["conv_w"].data_ptr(), 0,
                    vlm_conv_out.data_ptr(), 0, L, cdim, qkvzba_stride, stream,
                )
                vlm_state.zero_()
                gdn_o = self._run_wy_gdn_fused(
                    vlm_conv_out, vlm_qkvzba, lw["neg_A_exp"], lw["dt_bias"],
                    vlm_state, wy_vlm, L, qkvzba_stride, cdim + vdim, stream,
                )
                ops.rms_norm_gated_silu_strided_z_bf16(
                    gdn_o.data_ptr(), vlm_qkvzba.data_ptr(), lw["gdn_norm_w"].data_ptr(),
                    vlm_gdn_norm_out.data_ptr(), L, H, qkvzba_stride, cdim, eps, stream,
                )
                _bf16_mm(fk, vlm_gdn_norm_out.view(L, vdim), lw["out_proj_w"], vlm_attn_out, stream)
            else:
                fidx = lw["full_idx"]
                _bf16_mm(fk, vlm_norm, lw["qkv_w"], vlm_full_qkv, stream)
                kv_k = kv_k_list[fidx]
                kv_v = kv_v_list[fidx]
                ops.qkv_split_norm_rope_kvwrite_bf16(
                    vlm_full_qkv.data_ptr(), lw["q_norm_w1"].data_ptr(), lw["k_norm_w1"].data_ptr(),
                    pref_cos.data_ptr(), pref_sin.data_ptr(), 0,
                    vlm_q_rot.data_ptr(), kv_k.data_ptr(), kv_v.data_ptr(),
                    L, nh_q, nh_kv, hd, rdim, eps, stream,
                )
                fa2.fwd_bf16_causal(
                    vlm_q_rot.data_ptr(), kv_k.data_ptr(), kv_v.data_ptr(),
                    vlm_attn_o.data_ptr(), vlm_lse.data_ptr(), 0, 0,
                    1, L, L, nh_q, nh_kv, hd,
                    (L * nh_q * hd, nh_q * hd, hd),
                    kv_k.stride()[:3], kv_v.stride()[:3],
                    (L * nh_q * hd, nh_q * hd, hd),
                    scale_fa, 0, stream,
                )
                ops.attn_gate_sigmoid_from_qkv_bf16(
                    vlm_attn_o.data_ptr(), vlm_full_qkv.data_ptr(), vlm_gated_o.data_ptr(),
                    L, nh_q, hd, qkv_full_stride, stream,
                )
                _bf16_mm(fk, vlm_gated_o, lw["o_proj_w"], vlm_attn_out, stream)

            if self._use_int8_vlm_ffn:
                fk.residual_add_rms_norm_int8_rowwise(
                    x.data_ptr(), vlm_attn_out.data_ptr(), lw["post_norm_w1"].data_ptr(),
                    vlm_mlp_in_i8.data_ptr(), vlm_mlp_in_sc.data_ptr(),
                    L, self._vlm_hidden, eps, stream,
                )
                lw["mlp_gu_i8"].forward(fk, vlm_mlp_in_i8, vlm_mlp_in_sc, vlm_mlp_gu, stream)
                ops.silu_mul_split_bf16(vlm_mlp_gu.data_ptr(), vlm_mlp_mid.data_ptr(), L, self._vlm_inter, stream)
                _bf16_mm(fk, vlm_mlp_mid, lw["mlp_down_w"], vlm_mlp_down, stream)
            else:
                fk.residual_add_rms_norm(
                    x.data_ptr(), vlm_attn_out.data_ptr(), lw["post_norm_w1"].data_ptr(),
                    vlm_norm.data_ptr(), L, self._vlm_hidden, eps, stream,
                )
                _bf16_mm(fk, vlm_norm, lw["mlp_gu_w"], vlm_mlp_gu, stream)
                ops.silu_mul_split_bf16(vlm_mlp_gu.data_ptr(), vlm_mlp_mid.data_ptr(), L, self._vlm_inter, stream)
                _bf16_mm(fk, vlm_mlp_mid, lw["mlp_down_w"], vlm_mlp_down, stream)

            if idx + 1 < self._num_layers:
                fk.residual_add_rms_norm(
                    x.data_ptr(), vlm_mlp_down.data_ptr(), self._vlm_layers[idx + 1]["in_norm_w1"].data_ptr(),
                    vlm_norm.data_ptr(), L, self._vlm_hidden, eps, stream,
                )
            else:
                x.add_(vlm_mlp_down)

        # 3. 50-Learnable-Token Action-Expert Prefill (ONCE per inference)
        x_lt = pipe["lt_x_buf"]
        if self.config.tokenize_state:
            x_lt.copy_(self._lt_emb_const)
        else:
            st_emb = F.linear(pipe["state_bf16"], self._state_proj_w, self._state_proj_b)
            x_lt[0:1].copy_(st_emb)
            x_lt[1:].copy_(self._lt_emb_const)

        lt_norm = pipe["lt_norm"]
        lt_qkvz = pipe["lt_qkvz"]
        lt_ba = pipe["lt_ba"]
        lt_conv_out = pipe["lt_conv_out"]
        lt_gdn_norm_out = pipe["lt_gdn_norm_out"]
        lt_full_qkv = pipe["lt_full_qkv"]
        lt_q_rot = pipe["lt_q_rot"]
        lt_attn_o = pipe["lt_attn_o"]
        lt_gated_o = pipe["lt_gated_o"]
        lt_lse = pipe["lt_lse"]
        lt_lse_acc = pipe["lt_lse_acc"]
        lt_o_acc = pipe["lt_o_acc"]
        lt_attn_out = pipe["lt_attn_out"]
        lt_mlp_gu = pipe["lt_mlp_gu"]
        lt_mlp_mid = pipe["lt_mlp_mid"]
        lt_mlp_down = pipe["lt_mlp_down"]
        lt_in_i8 = pipe["lt_in_i8"]
        lt_in_sc = pipe["lt_in_sc"]
        lt_vdim_i8 = pipe["lt_vdim_i8"]
        lt_vdim_sc = pipe["lt_vdim_sc"]
        lt_mid_i8 = pipe["lt_mid_i8"]
        lt_mid_sc = pipe["lt_mid_sc"]
        wy_lt = pipe["wy_lt"]
        lt_conv_states = pipe["lt_conv_states"]
        lt_gdn_states = pipe["lt_gdn_states"]
        lt_dst_idx = pipe["lt_dst_idx"]
        seqused_lt = pipe["seqused_lt"]
        max_kv_len = pipe["max_kv_len"]
        partials = pipe["w8_partials"]

        fk.rms_norm(x_lt.data_ptr(), self._act_layers[0]["in_norm_w1"].data_ptr(), lt_norm.data_ptr(), L_lt, self._act_hidden, eps, stream)
        for idx, lw in enumerate(self._act_layers):
            if lw["type"] == "linear_attention":
                lidx = lw["lin_idx"]
                if self._use_int8_act:
                    fk.quantize_int8_rowwise(lt_norm.data_ptr(), lt_in_i8.data_ptr(), lt_in_sc.data_ptr(), L_lt, self._act_hidden, stream)
                    lw["qkvz_i8"].forward(fk, lt_in_i8, lt_in_sc, lt_qkvz, stream)
                else:
                    lw["qkvz_den"].forward(fk, lt_norm, lt_qkvz, partials, stream)
                torch.matmul(lt_norm, lw["ba_w"].t(), out=lt_ba)

                cs = lt_conv_states[lidx]
                ops.causal_conv1d_strided_bf16(
                    lt_qkvz.data_ptr(), lw["conv_w"].data_ptr(), 0,
                    lt_conv_out.data_ptr(), cs.data_ptr(),
                    L_lt, cdim, cdim + vdim, stream,
                )
                gs = lt_gdn_states[lidx]
                gs.zero_()
                gdn_o = self._run_wy_gdn_fused(
                    lt_conv_out, lt_ba, lw["neg_A_exp"], lw["dt_bias"],
                    gs, wy_lt, L_lt, 2 * H, 0, stream,
                )
                ops.rms_norm_gated_silu_strided_z_bf16(
                    gdn_o.data_ptr(), lt_qkvz.data_ptr(), lw["gdn_norm_w"].data_ptr(),
                    lt_gdn_norm_out.data_ptr(), L_lt, H, cdim + vdim, cdim, eps, stream,
                )
                if self._use_int8_act:
                    fk.quantize_int8_rowwise(lt_gdn_norm_out.data_ptr(), lt_vdim_i8.data_ptr(), lt_vdim_sc.data_ptr(), L_lt, vdim, stream)
                    lw["out_i8"].forward(fk, lt_vdim_i8, lt_vdim_sc, lt_attn_out, stream)
                else:
                    lw["out_den"].forward(fk, lt_gdn_norm_out.view(L_lt, vdim), lt_attn_out, partials, stream)
            else:
                fidx = lw["full_idx"]
                if self._use_int8_act:
                    fk.quantize_int8_rowwise(lt_norm.data_ptr(), lt_in_i8.data_ptr(), lt_in_sc.data_ptr(), L_lt, self._act_hidden, stream)
                    lw["qkv_i8"].forward(fk, lt_in_i8, lt_in_sc, lt_full_qkv, stream)
                else:
                    lw["qkv_den"].forward(fk, lt_norm, lt_full_qkv, partials, stream)
                kv_k = kv_k_list[fidx]
                kv_v = kv_v_list[fidx]
                ops.qkv_split_norm_rope_kvwrite_bf16(
                    lt_full_qkv.data_ptr(), lw["q_norm_w1"].data_ptr(), lw["k_norm_w1"].data_ptr(),
                    pipe["lt_cos"].data_ptr(), pipe["lt_sin"].data_ptr(), lt_dst_idx.data_ptr(),
                    lt_q_rot.data_ptr(), kv_k.data_ptr(), kv_v.data_ptr(),
                    L_lt, nh_q, nh_kv, hd, rdim, eps, stream,
                )
                fa2.fwd_bf16_seqused(
                    lt_q_rot.data_ptr(), kv_k.data_ptr(), kv_v.data_ptr(),
                    lt_attn_o.data_ptr(), lt_lse.data_ptr(),
                    seqused_lt.data_ptr(),
                    1, L_lt, max_kv_len, nh_q, nh_kv, hd,
                    (L_lt * nh_q * hd, nh_q * hd, hd),
                    kv_k.stride()[:3], kv_v.stride()[:3],
                    (L_lt * nh_q * hd, nh_q * hd, hd),
                    scale_fa, 0, stream,
                )
                ops.attn_gate_sigmoid_from_qkv_bf16(
                    lt_attn_o.data_ptr(), lt_full_qkv.data_ptr(), lt_gated_o.data_ptr(),
                    L_lt, nh_q, hd, qkv_full_stride, stream,
                )
                if self._use_int8_act:
                    fk.quantize_int8_rowwise(lt_gated_o.data_ptr(), lt_vdim_i8.data_ptr(), lt_vdim_sc.data_ptr(), L_lt, nh_q * hd, stream)
                    lw["o_i8"].forward(fk, lt_vdim_i8, lt_vdim_sc, lt_attn_out, stream)
                else:
                    lw["o_den"].forward(fk, lt_gated_o, lt_attn_out, partials, stream)

            if self._use_int8_act:
                fk.residual_add_rms_norm_int8_rowwise(
                    x_lt.data_ptr(), lt_attn_out.data_ptr(), lw["post_norm_w1"].data_ptr(),
                    lt_in_i8.data_ptr(), lt_in_sc.data_ptr(), L_lt, self._act_hidden, eps, stream,
                )
                lw["mlp_gu_i8"].forward(fk, lt_in_i8, lt_in_sc, lt_mlp_gu, stream)
                ops.silu_mul_split_bf16(lt_mlp_gu.data_ptr(), lt_mlp_mid.data_ptr(), L_lt, self._act_inter, stream)
                fk.quantize_int8_rowwise(lt_mlp_mid.data_ptr(), lt_mid_i8.data_ptr(), lt_mid_sc.data_ptr(), L_lt, self._act_inter, stream)
                lw["mlp_down_i8"].forward(fk, lt_mid_i8, lt_mid_sc, lt_mlp_down, stream)
            else:
                fk.residual_add_rms_norm(
                    x_lt.data_ptr(), lt_attn_out.data_ptr(), lw["post_norm_w1"].data_ptr(),
                    lt_norm.data_ptr(), L_lt, self._act_hidden, eps, stream,
                )
                lw["mlp_gu_den"].forward(fk, lt_norm, lt_mlp_gu, partials, stream)
                ops.silu_mul_split_bf16(lt_mlp_gu.data_ptr(), lt_mlp_mid.data_ptr(), L_lt, self._act_inter, stream)
                lw["mlp_down_den"].forward(fk, lt_mlp_mid, lt_mlp_down, partials, stream)

            if idx + 1 < self._num_layers:
                fk.residual_add_rms_norm(
                    x_lt.data_ptr(), lt_mlp_down.data_ptr(), self._act_layers[idx + 1]["in_norm_w1"].data_ptr(),
                    lt_norm.data_ptr(), L_lt, self._act_hidden, eps, stream,
                )
            else:
                x_lt.add_(lt_mlp_down)

    def _run_denoise_loop(self, pipe: dict[str, Any], num_steps: int, stream: int) -> None:
        """Graph 2 body: All N flow-matching denoising steps unrolled with read-only 50-LT state."""
        fk = self._fk
        fa2 = self._fa2
        ops = self._ops
        M = pipe["chunk_size"]
        eps = self._rms_eps
        H = self._lin_num_v_heads
        D = self._lin_head_dim
        vdim = H * D
        cdim = self._lin_conv_dim
        nh_q = self._num_q_heads
        nh_kv = self._num_kv_heads
        hd = self._head_dim
        rdim = self._rope_dim
        scale_fa = hd**-0.5
        qkv_full_stride = nh_q * 2 * hd + 2 * nh_kv * hd
        use_ro_gdn = M <= 32 and D == 128

        x_t = pipe["x_t"]
        x_t.copy_(pipe["noise"])
        dt = -1.0 / float(num_steps)

        act_norm = pipe["act_norm"]
        act_qkvz_buf = pipe["act_qkvz_buf"]
        act_ba = pipe["act_ba"]
        act_full_qkv_buf = pipe["act_full_qkv_buf"]
        act_attn_out_buf = pipe["act_attn_out_buf"]
        act_mlp_gu_buf = pipe["act_mlp_gu_buf"]
        act_mlp_down_buf = pipe["act_mlp_down_buf"]
        act_mlp_mid = pipe["act_mlp_mid"]
        act_conv_out = pipe["act_conv_out"]
        act_gdn_norm_out = pipe["act_gdn_norm_out"]
        act_q_rot = pipe["act_q_rot"]
        act_attn_o = pipe["act_attn_o"]
        act_gated_o = pipe["act_gated_o"]
        act_lse = pipe["act_lse"]
        act_lse_acc = pipe["act_lse_acc"]
        act_o_acc = pipe["act_o_acc"]
        act_in_i8 = pipe["act_in_i8"]
        act_in_sc = pipe["act_in_sc"]
        act_vdim_i8 = pipe["act_vdim_i8"]
        act_vdim_sc = pipe["act_vdim_sc"]
        act_mid_i8 = pipe["act_mid_i8"]
        act_mid_sc = pipe["act_mid_sc"]
        ro_wq_cat = pipe["ro_wq_cat"]
        ro_wqs_out = pipe["ro_wqs_out"]
        ro_u_buf = pipe["ro_u_buf"]
        ro_qk_tril = pipe["ro_qk_tril"]
        ro_exp_g = pipe["ro_exp_g"]
        wy_act = pipe["wy_act"]
        tmp_gdn_state = pipe["tmp_gdn_state"]
        partials = pipe["w8_partials"]

        lt_conv_states = pipe["lt_conv_states"]
        lt_gdn_states = pipe["lt_gdn_states"]
        kv_k_list = pipe["kv_k"]
        kv_v_list = pipe["kv_v"]
        act_dst_idx = pipe["act_dst_idx"]
        seqused_act = pipe["seqused_act"]
        max_kv_len = pipe["max_kv_len"]
        step_time_embs = pipe["step_time_embs"]

        for s_idx in range(num_steps):
            act_emb = F.linear(x_t.to(torch.bfloat16), self._act_in_w, self._act_in_b)
            at_in = torch.cat([act_emb, step_time_embs[s_idx]], dim=-1)
            x = F.linear(F.silu(F.linear(at_in, self._time_mlp_in_w, self._time_mlp_in_b)), self._time_mlp_out_w, self._time_mlp_out_b)

            fk.rms_norm(x.data_ptr(), self._act_layers[0]["in_norm_w1"].data_ptr(), act_norm.data_ptr(), M, self._act_hidden, eps, stream)
            for idx, lw in enumerate(self._act_layers):
                if lw["type"] == "linear_attention":
                    lidx = lw["lin_idx"]
                    if self._use_int8_act:
                        fk.quantize_int8_rowwise(act_norm.data_ptr(), act_in_i8.data_ptr(), act_in_sc.data_ptr(), M, self._act_hidden, stream)
                        lw["qkvz_i8"].forward(fk, act_in_i8, act_in_sc, act_qkvz_buf, stream)
                    else:
                        lw["qkvz_den"].forward(fk, act_norm, act_qkvz_buf, partials, stream)
                    torch.matmul(act_norm, lw["ba_w"].t(), out=act_ba)

                    # Read-only lt_conv_states + zero-copy strided qkvz input!
                    ops.causal_conv1d_strided_bf16(
                        act_qkvz_buf.data_ptr(), lw["conv_w"].data_ptr(), lt_conv_states[lidx].data_ptr(),
                        act_conv_out.data_ptr(), 0, M, cdim, cdim + vdim, stream,
                    )

                    if use_ro_gdn:
                        # Zero-spill 2-stage + Tensor-Core BMM read-only-state GDN + fused RMSNorm*SiLU(z)
                        ops.gdn_ro_stage1_d128_bf16(
                            act_conv_out.data_ptr(), act_ba.data_ptr(),
                            lw["neg_A_exp"].data_ptr(), lw["dt_bias"].data_ptr(),
                            ro_wq_cat.data_ptr(), ro_u_buf.data_ptr(),
                            ro_qk_tril.data_ptr(), ro_exp_g.data_ptr(),
                            M, H, 2 * H, 0, 1e-6, stream,
                        )
                        torch.bmm(ro_wq_cat, lt_gdn_states[lidx], out=ro_wqs_out)
                        ops.gdn_ro_stage2_gated_d128_bf16(
                            ro_u_buf.data_ptr(), ro_wqs_out.data_ptr(),
                            ro_qk_tril.data_ptr(), ro_exp_g.data_ptr(),
                            act_qkvz_buf.data_ptr(), lw["gdn_norm_w"].data_ptr(),
                            act_gdn_norm_out.data_ptr(),
                            M, H, cdim + vdim, cdim, eps, stream,
                        )
                    else:
                        tmp_gdn_state.copy_(lt_gdn_states[lidx])
                        gdn_o = self._run_wy_gdn_fused(
                            act_conv_out, act_ba, lw["neg_A_exp"], lw["dt_bias"],
                            tmp_gdn_state, wy_act, M, 2 * H, 0, stream,
                        )
                        ops.rms_norm_gated_silu_strided_z_bf16(
                            gdn_o.data_ptr(), act_qkvz_buf.data_ptr(), lw["gdn_norm_w"].data_ptr(),
                            act_gdn_norm_out.data_ptr(), M, H, cdim + vdim, cdim, eps, stream,
                        )

                    if self._use_int8_act:
                        fk.quantize_int8_rowwise(act_gdn_norm_out.data_ptr(), act_vdim_i8.data_ptr(), act_vdim_sc.data_ptr(), M, vdim, stream)
                        lw["out_i8"].forward(fk, act_vdim_i8, act_vdim_sc, act_attn_out_buf, stream)
                    else:
                        lw["out_den"].forward(fk, act_gdn_norm_out.view(M, vdim), act_attn_out_buf, partials, stream)
                else:
                    fidx = lw["full_idx"]
                    if self._use_int8_act:
                        fk.quantize_int8_rowwise(act_norm.data_ptr(), act_in_i8.data_ptr(), act_in_sc.data_ptr(), M, self._act_hidden, stream)
                        lw["qkv_i8"].forward(fk, act_in_i8, act_in_sc, act_full_qkv_buf, stream)
                    else:
                        lw["qkv_den"].forward(fk, act_norm, act_full_qkv_buf, partials, stream)
                    kv_k = kv_k_list[fidx]
                    kv_v = kv_v_list[fidx]
                    ops.qkv_split_norm_rope_kvwrite_bf16(
                        act_full_qkv_buf.data_ptr(), lw["q_norm_w1"].data_ptr(), lw["k_norm_w1"].data_ptr(),
                        pipe["act_cos"].data_ptr(), pipe["act_sin"].data_ptr(), act_dst_idx.data_ptr(),
                        act_q_rot.data_ptr(), kv_k.data_ptr(), kv_v.data_ptr(),
                        M, nh_q, nh_kv, hd, rdim, eps, stream,
                    )
                    fa2.fwd_bf16_seqused(
                        act_q_rot.data_ptr(), kv_k.data_ptr(), kv_v.data_ptr(),
                        act_attn_o.data_ptr(), act_lse.data_ptr(),
                        seqused_act.data_ptr(),
                        1, M, max_kv_len, nh_q, nh_kv, hd,
                        (M * nh_q * hd, nh_q * hd, hd),
                        kv_k.stride()[:3], kv_v.stride()[:3],
                        (M * nh_q * hd, nh_q * hd, hd),
                        scale_fa, 0, stream,
                    )
                    ops.attn_gate_sigmoid_from_qkv_bf16(
                        act_attn_o.data_ptr(), act_full_qkv_buf.data_ptr(), act_gated_o.data_ptr(),
                        M, nh_q, hd, qkv_full_stride, stream,
                    )
                    if self._use_int8_act:
                        fk.quantize_int8_rowwise(act_gated_o.data_ptr(), act_vdim_i8.data_ptr(), act_vdim_sc.data_ptr(), M, nh_q * hd, stream)
                        lw["o_i8"].forward(fk, act_vdim_i8, act_vdim_sc, act_attn_out_buf, stream)
                    else:
                        lw["o_den"].forward(fk, act_gated_o, act_attn_out_buf, partials, stream)

                if self._use_int8_act:
                    fk.residual_add_rms_norm_int8_rowwise(
                        x.data_ptr(), act_attn_out_buf.data_ptr(), lw["post_norm_w1"].data_ptr(),
                        act_in_i8.data_ptr(), act_in_sc.data_ptr(), M, self._act_hidden, eps, stream,
                    )
                    lw["mlp_gu_i8"].forward(fk, act_in_i8, act_in_sc, act_mlp_gu_buf, stream)
                    ops.silu_mul_split_bf16(act_mlp_gu_buf.data_ptr(), act_mlp_mid.data_ptr(), M, self._act_inter, stream)
                    fk.quantize_int8_rowwise(act_mlp_mid.data_ptr(), act_mid_i8.data_ptr(), act_mid_sc.data_ptr(), M, self._act_inter, stream)
                    lw["mlp_down_i8"].forward(fk, act_mid_i8, act_mid_sc, act_mlp_down_buf, stream)
                else:
                    fk.residual_add_rms_norm(
                        x.data_ptr(), act_attn_out_buf.data_ptr(), lw["post_norm_w1"].data_ptr(),
                        act_norm.data_ptr(), M, self._act_hidden, eps, stream,
                    )
                    lw["mlp_gu_den"].forward(fk, act_norm, act_mlp_gu_buf, partials, stream)
                    ops.silu_mul_split_bf16(act_mlp_gu_buf.data_ptr(), act_mlp_mid.data_ptr(), M, self._act_inter, stream)
                    lw["mlp_down_den"].forward(fk, act_mlp_mid, act_mlp_down_buf, partials, stream)

                next_w = self._act_layers[idx + 1]["in_norm_w1"] if idx + 1 < self._num_layers else self._act_final_norm_w1
                fk.residual_add_rms_norm(
                    x.data_ptr(), act_mlp_down_buf.data_ptr(), next_w.data_ptr(),
                    act_norm.data_ptr(), M, self._act_hidden, eps, stream,
                )

            v_t = F.linear(act_norm.float(), self._act_out_w_f32, self._act_out_b_f32)
            x_t.add_(v_t, alpha=dt)

    def _get_or_build_pipeline(
        self,
        *,
        pv_rows: int,
        pv_cols: int,
        prefix_len: int,
        num_img_tokens: int,
        num_steps: int,
        vit_static: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        key = (pv_rows, pv_cols, prefix_len, num_img_tokens, num_steps)
        cached = self._pipelines.get(key)
        if cached is not None:
            return cached

        bf = torch.bfloat16
        f32 = torch.float32
        i8 = torch.int8
        L = prefix_len
        L_lt = self.config.num_learnable_tokens + (0 if self.config.tokenize_state else 1)
        M = int(self.config.chunk_size)
        max_kv_len = L + L_lt + M
        H = self._lin_num_v_heads
        D = self._lin_head_dim
        vdim = H * D
        cdim = self._lin_conv_dim
        nh_q = self._num_q_heads
        nh_kv = self._num_kv_heads
        hd = self._head_dim
        rdim = self._rope_dim
        nv = vit_static["num_views"]
        ppv = vit_static["patches_per_view"]
        max_splits = 32

        dt = -1.0 / float(num_steps)
        step_embs = []
        for s_idx in range(num_steps):
            t_val = torch.tensor([1.0 + s_idx * dt], dtype=f32, device=device)
            te = create_sinusoidal_pos_embedding(
                t_val, self._act_hidden, self.config.min_period, self.config.max_period, device=device
            ).to(bf)
            step_embs.append(te.expand(M, self._act_hidden).contiguous())
        step_time_embs = torch.stack(step_embs, dim=0).contiguous()

        # ViT Q/K/V layout: BSHD when FA2 hd=64 is available, else BHSD for SDPA fallback
        vit_qkv_shape = (nv, ppv, self._vit_heads, self._vit_head_dim) if self._fa2_has_hd64 else (nv, self._vit_heads, ppv, self._vit_head_dim)

        pipe: dict[str, Any] = {
            "prefix_len": L,
            "lt_len": L_lt,
            "chunk_size": M,
            "max_kv_len": max_kv_len,
            "num_steps": num_steps,
            # Static inputs
            "pixel_values": torch.empty(pv_rows, pv_cols, device=device, dtype=bf),
            "input_ids": torch.empty(1, L, device=device, dtype=torch.long),
            "img_pos_idx": torch.empty(num_img_tokens, device=device, dtype=torch.long),
            "prefix_mask_bf16": torch.ones(L, 1, device=device, dtype=bf),
            "prefix_pos_ids": torch.zeros(3, 1, L, device=device, dtype=torch.long),
            "max_prefix_pos": torch.zeros(3, 1, 1, device=device, dtype=torch.long),
            "lt_pos_offsets": torch.arange(1, L_lt + 1, device=device, dtype=torch.long).view(1, 1, L_lt).expand(3, 1, L_lt).contiguous(),
            "act_pos_offsets": torch.arange(L_lt + 1, L_lt + M + 1, device=device, dtype=torch.long).view(1, 1, M).expand(3, 1, M).contiguous(),
            "lt_cos_dummy": torch.empty(1, L_lt, self._act_hidden, device=device, dtype=bf),
            "act_cos_dummy": torch.empty(1, M, self._act_hidden, device=device, dtype=bf),
            "lt_cos": torch.empty(L_lt, rdim, device=device, dtype=bf),
            "lt_sin": torch.empty(L_lt, rdim, device=device, dtype=bf),
            "act_cos": torch.empty(M, rdim, device=device, dtype=bf),
            "act_sin": torch.empty(M, rdim, device=device, dtype=bf),
            "state_bf16": torch.zeros(1, self.config.max_state_dim, device=device, dtype=bf),
            "lt_dst_idx": torch.arange(L, L + L_lt, device=device, dtype=torch.long),
            "act_dst_idx": torch.arange(L + L_lt, L + L_lt + M, device=device, dtype=torch.long),
            "seqused_lt": torch.tensor([L + L_lt], device=device, dtype=torch.int32),
            "seqused_act": torch.tensor([L + L_lt + M], device=device, dtype=torch.int32),
            "noise": torch.zeros(M, self.config.max_action_dim, device=device, dtype=f32),
            "x_t": torch.zeros(M, self.config.max_action_dim, device=device, dtype=f32),
            "step_time_embs": step_time_embs,
            # ViT scratch
            "vit_x": torch.empty(pv_rows, self._vit_hidden, device=device, dtype=bf),
            "vit_norm": torch.empty(pv_rows, self._vit_hidden, device=device, dtype=bf),
            "vit_qkv": torch.empty(pv_rows, 3 * self._vit_hidden, device=device, dtype=bf),
            "vit_q": torch.empty(*vit_qkv_shape, device=device, dtype=bf),
            "vit_k": torch.empty(*vit_qkv_shape, device=device, dtype=bf),
            "vit_v": torch.empty(*vit_qkv_shape, device=device, dtype=bf),
            "vit_attn_o": torch.empty(nv, ppv, self._vit_heads, self._vit_head_dim, device=device, dtype=bf),
            "vit_lse": torch.empty(nv, self._vit_heads, ppv, device=device, dtype=f32),
            "vit_proj_out": torch.empty(pv_rows, self._vit_hidden, device=device, dtype=bf),
            "vit_fc1_out": torch.empty(pv_rows, self._vit_inter, device=device, dtype=bf),
            "vit_fc2_out": torch.empty(pv_rows, self._vit_hidden, device=device, dtype=bf),
            "vit_in_i8": torch.empty(pv_rows, self._vit_hidden, device=device, dtype=i8),
            "vit_in_sc": torch.empty(pv_rows, device=device, dtype=f32),
            "vit_fc1_i8": torch.empty(pv_rows, self._vit_inter, device=device, dtype=i8),
            "vit_fc1_sc": torch.empty(pv_rows, device=device, dtype=f32),
            # Shared KV cache across VLM + LT + Action Expert (6 full-attn layers)
            "kv_k": [torch.empty(1, max_kv_len, nh_kv, hd, device=device, dtype=bf) for _ in range(self._num_full_layers)],
            "kv_v": [torch.empty(1, max_kv_len, nh_kv, hd, device=device, dtype=bf) for _ in range(self._num_full_layers)],
            # VLM scratch
            "vlm_x": torch.empty(L, self._vlm_hidden, device=device, dtype=bf),
            "vlm_norm": torch.empty(L, self._vlm_hidden, device=device, dtype=bf),
            "vlm_qkvzba": torch.empty(L, cdim + vdim + 2 * H, device=device, dtype=bf),
            "vlm_conv_out": torch.empty(L, cdim, device=device, dtype=bf),
            "vlm_gdn_norm_out": torch.empty(L * H, D, device=device, dtype=bf),
            "vlm_full_qkv": torch.empty(L, nh_q * hd * 2 + 2 * nh_kv * hd, device=device, dtype=bf),
            "vlm_q_rot": torch.empty(L, nh_q, hd, device=device, dtype=bf),
            "vlm_attn_o": torch.empty(L, nh_q, hd, device=device, dtype=bf),
            "vlm_gated_o": torch.empty(L, nh_q * hd, device=device, dtype=bf),
            "vlm_lse": torch.empty(1, nh_q, L, device=device, dtype=f32),
            "vlm_attn_out": torch.empty(L, self._vlm_hidden, device=device, dtype=bf),
            "vlm_mlp_gu": torch.empty(L, self._vlm_inter * 2, device=device, dtype=bf),
            "vlm_mlp_mid": torch.empty(L, self._vlm_inter, device=device, dtype=bf),
            "vlm_mlp_down": torch.empty(L, self._vlm_hidden, device=device, dtype=bf),
            "vlm_mlp_in_i8": torch.empty(L, self._vlm_hidden, device=device, dtype=i8),
            "vlm_mlp_in_sc": torch.empty(L, device=device, dtype=f32),
            "vlm_mlp_mid_i8": torch.empty(L, self._vlm_inter, device=device, dtype=i8),
            "vlm_mlp_mid_sc": torch.empty(L, device=device, dtype=f32),
            "vlm_gdn_state": torch.zeros(H, D, D, device=device, dtype=bf),
            "wy_vlm": self._alloc_wy_scratch(L, device),
            # LT prefill scratch + cached states (18 linear-attn layers)
            "lt_x_buf": torch.empty(L_lt, self._act_hidden, device=device, dtype=bf),
            "lt_norm": torch.empty(L_lt, self._act_hidden, device=device, dtype=bf),
            "lt_qkvz": torch.empty(L_lt, cdim + vdim, device=device, dtype=bf),
            "lt_ba": torch.empty(L_lt, 2 * H, device=device, dtype=bf),
            "lt_conv_out": torch.empty(L_lt, cdim, device=device, dtype=bf),
            "lt_gdn_norm_out": torch.empty(L_lt * H, D, device=device, dtype=bf),
            "lt_full_qkv": torch.empty(L_lt, nh_q * hd * 2 + 2 * nh_kv * hd, device=device, dtype=bf),
            "lt_q_rot": torch.empty(L_lt, nh_q, hd, device=device, dtype=bf),
            "lt_attn_o": torch.empty(L_lt, nh_q, hd, device=device, dtype=bf),
            "lt_gated_o": torch.empty(L_lt, nh_q * hd, device=device, dtype=bf),
            "lt_lse": torch.empty(1, nh_q, L_lt, device=device, dtype=f32),
            "lt_lse_acc": torch.empty(max_splits, 1, nh_q, L_lt, device=device, dtype=f32),
            "lt_o_acc": torch.empty(max_splits, 1, nh_q, L_lt, hd, device=device, dtype=f32),
            "lt_attn_out": torch.empty(L_lt, self._act_hidden, device=device, dtype=bf),
            "lt_mlp_gu": torch.empty(L_lt, self._act_inter * 2, device=device, dtype=bf),
            "lt_mlp_mid": torch.empty(L_lt, self._act_inter, device=device, dtype=bf),
            "lt_mlp_down": torch.empty(L_lt, self._act_hidden, device=device, dtype=bf),
            "lt_in_i8": torch.empty(L_lt, self._act_hidden, device=device, dtype=i8),
            "lt_in_sc": torch.empty(L_lt, device=device, dtype=f32),
            "lt_vdim_i8": torch.empty(L_lt, max(vdim, nh_q * hd), device=device, dtype=i8),
            "lt_vdim_sc": torch.empty(L_lt, device=device, dtype=f32),
            "lt_mid_i8": torch.empty(L_lt, self._act_inter, device=device, dtype=i8),
            "lt_mid_sc": torch.empty(L_lt, device=device, dtype=f32),
            "wy_lt": self._alloc_wy_scratch(L_lt, device),
            "lt_conv_states": [torch.zeros(3, cdim, device=device, dtype=bf) for _ in range(self._num_lin_layers)],
            "lt_gdn_states": [torch.zeros(H, D, D, device=device, dtype=bf) for _ in range(self._num_lin_layers)],
            # Action Expert denoise scratch
            "act_norm": torch.empty(M, self._act_hidden, device=device, dtype=bf),
            "act_qkvz_buf": torch.empty(M, cdim + vdim, device=device, dtype=bf),
            "act_ba": torch.empty(M, 2 * H, device=device, dtype=bf),
            "act_full_qkv_buf": torch.empty(M, nh_q * hd * 2 + 2 * nh_kv * hd, device=device, dtype=bf),
            "act_attn_out_buf": torch.empty(M, self._act_hidden, device=device, dtype=bf),
            "act_mlp_gu_buf": torch.empty(M, self._act_inter * 2, device=device, dtype=bf),
            "act_mlp_down_buf": torch.empty(M, self._act_hidden, device=device, dtype=bf),
            "act_mlp_mid": torch.empty(M, self._act_inter, device=device, dtype=bf),
            "act_conv_out": torch.empty(M, cdim, device=device, dtype=bf),
            "act_gdn_norm_out": torch.empty(M * H, D, device=device, dtype=bf),
            "act_q_rot": torch.empty(M, nh_q, hd, device=device, dtype=bf),
            "act_attn_o": torch.empty(M, nh_q, hd, device=device, dtype=bf),
            "act_gated_o": torch.empty(M, nh_q * hd, device=device, dtype=bf),
            "act_lse": torch.empty(1, nh_q, M, device=device, dtype=f32),
            "act_lse_acc": torch.empty(max_splits, 1, nh_q, M, device=device, dtype=f32),
            "act_o_acc": torch.empty(max_splits, 1, nh_q, M, hd, device=device, dtype=f32),
            "act_in_i8": torch.empty(M, self._act_hidden, device=device, dtype=i8),
            "act_in_sc": torch.empty(M, device=device, dtype=f32),
            "act_vdim_i8": torch.empty(M, max(vdim, nh_q * hd), device=device, dtype=i8),
            "act_vdim_sc": torch.empty(M, device=device, dtype=f32),
            "act_mid_i8": torch.empty(M, self._act_inter, device=device, dtype=i8),
            "act_mid_sc": torch.empty(M, device=device, dtype=f32),
            "ro_wq_cat": torch.empty(H, 2 * M, D, device=device, dtype=bf),
            "ro_wqs_out": torch.empty(H, 2 * M, D, device=device, dtype=bf),
            "ro_u_buf": torch.empty(H, M, D, device=device, dtype=bf),
            "ro_qk_tril": torch.empty(H, 32, 32, device=device, dtype=f32),
            "ro_exp_g": torch.empty(H, 32, device=device, dtype=f32),
            "wy_act": self._alloc_wy_scratch(M, device),
            "tmp_gdn_state": torch.zeros(H, D, D, device=device, dtype=bf),
            "w8_partials": torch.empty(8, max(M, L_lt), max(cdim + vdim, self._act_inter * 2), device=device, dtype=f32),
            "graph_prefix": None,
            "graph_denoise": None,
            "vit_static": vit_static,
        }

        self._pipelines[key] = pipe
        return pipe

    def _capture_graphs(self, pipe: dict[str, Any], vit_static: dict[str, Any], num_steps: int) -> None:
        cap_stream = torch.cuda.Stream()
        torch.cuda.synchronize()

        with torch.amp.autocast(device_type="cuda", enabled=False):
            with torch.cuda.stream(cap_stream):
                s_ptr = int(cap_stream.cuda_stream)
                # Eager warmup triggers cuBLASLt autotuning & CUTLASS workspaces before capture
                for _ in range(2):
                    self._run_prefix_and_lt(pipe, vit_static, s_ptr)
                    self._run_denoise_loop(pipe, num_steps, s_ptr)
            cap_stream.synchronize()

            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, stream=cap_stream):
                self._run_prefix_and_lt(pipe, vit_static, int(cap_stream.cuda_stream))

            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2, stream=cap_stream):
                self._run_denoise_loop(pipe, num_steps, int(cap_stream.cuda_stream))

        torch.cuda.synchronize()
        pipe["graph_prefix"] = g1
        pipe["graph_denoise"] = g2
        logger.info(
            "Captured InternVLA-A1.5 FlashRT v2 CUDA Graphs (tier=%s, prefix_len=%d, lt=%d, chunk=%d, steps=%d)",
            self._tier,
            pipe["prefix_len"],
            pipe["lt_len"],
            pipe["chunk_size"],
            num_steps,
        )

    def _get_cached_position_ids(
        self,
        lang_tokens_eff: Tensor,
        thw: Tensor,
        pad_masks_eff: Tensor,
        grid_list: tuple[tuple[int, int, int], ...],
        valid_len: int,
        img_first: int,
        img_last: int,
    ) -> tuple[Tensor, Tensor]:
        key = (int(lang_tokens_eff.shape[1]), valid_len, img_first, img_last, grid_list)
        cached = self._pos_ids_cache.get(key)
        if cached is not None:
            return cached
        pos_ids, _ = self.get_position_ids(lang_tokens_eff, thw, pad_masks_eff)
        max_pos = pos_ids.max(dim=-1, keepdim=True).values
        self._pos_ids_cache[key] = (pos_ids, max_pos)
        return pos_ids, max_pos

    def _get_cached_valid_len_tensors(
        self, valid_len: int, L_lt: int, M: int, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        key = (valid_len, L_lt, M)
        cached = self._valid_len_idx_cache.get(key)
        if cached is not None:
            return cached
        seq_lt = torch.tensor([valid_len + L_lt], device=device, dtype=torch.int32)
        seq_act = torch.tensor([valid_len + L_lt + M], device=device, dtype=torch.int32)
        lt_dst = torch.arange(valid_len, valid_len + L_lt, device=device, dtype=torch.long)
        act_dst = torch.arange(valid_len + L_lt, valid_len + L_lt + M, device=device, dtype=torch.long)
        entry = (seq_lt, seq_act, lt_dst, act_dst)
        self._valid_len_idx_cache[key] = entry
        return entry

    @torch.no_grad()
    def sample_actions(
        self,
        pixel_values,
        image_grid_thw,
        lang_tokens,
        lang_masks,
        state,
        fast_token_mask: Tensor | None = None,
        noise=None,
        num_steps=None,
        *,
        valid_len: int | None = None,
        img_pos_idx: Tensor | None = None,
        img_first: int | None = None,
        img_last: int | None = None,
        grid_list: tuple[tuple[int, int, int], ...] | None = None,
        right_padded: bool = False,
    ) -> Tensor:
        if not state.is_cuda:
            raise RuntimeError("InternVLAA15FlashRT requires CUDA.")
        if num_steps is None:
            num_steps = int(self.config.num_inference_steps)
        else:
            num_steps = int(num_steps)

        if int(state.shape[0]) != 1:
            return super().sample_actions(
                pixel_values, image_grid_thw, lang_tokens, lang_masks, state,
                fast_token_mask=fast_token_mask, noise=noise, num_steps=num_steps,
            )

        if (
            self.config.block_action_attend_fast_tokens
            and fast_token_mask is not None
            and bool(fast_token_mask.any().item())
        ):
            return super().sample_actions(
                pixel_values, image_grid_thw, lang_tokens, lang_masks, state,
                fast_token_mask=fast_token_mask, noise=noise, num_steps=num_steps,
            )

        device = state.device
        if not self._packed:
            self.prepare_flashrt(device)

        pv = pixel_values.view(-1, pixel_values.shape[-1])
        thw = image_grid_thw.view(-1, 3)
        vit_static = self._get_vit_static(thw, device, grid_list=grid_list)

        pad_masks_full = lang_masks if lang_masks.dtype == torch.bool else lang_masks.to(torch.bool)
        raw_len = int(lang_tokens.shape[1])

        # Fast-path: caller provides valid_len & right_padded=True -> ZERO GPU syncs!
        if valid_len is None:
            valid_len = int(pad_masks_full[0].sum().item())
            is_right_padded = bool(pad_masks_full[0, :valid_len].all().item())
        else:
            is_right_padded = right_padded or bool(pad_masks_full[0, :valid_len].all().item())

        aligned_len = max(128, ((valid_len + 127) // 128) * 128)
        if aligned_len <= raw_len and is_right_padded:
            lang_tokens_eff = lang_tokens[:, :aligned_len]
            pad_masks_eff = pad_masks_full[:, :aligned_len]
            prefix_len = aligned_len
        elif aligned_len > raw_len:
            pad_extra = aligned_len - raw_len
            lang_tokens_eff = F.pad(lang_tokens, (0, pad_extra), value=0)
            pad_masks_eff = F.pad(pad_masks_full, (0, pad_extra), value=False)
            prefix_len = aligned_len
        else:
            lang_tokens_eff = lang_tokens
            pad_masks_eff = pad_masks_full
            prefix_len = raw_len

        if img_pos_idx is None:
            img_pos = (lang_tokens_eff[0] == self._image_token_id).nonzero(as_tuple=True)[0]
            num_img_tokens = int(img_pos.numel())
            img_first = int(img_pos[0].item()) if num_img_tokens > 0 else -1
            img_last = int(img_pos[-1].item()) if num_img_tokens > 0 else -1
        else:
            img_pos = img_pos_idx
            num_img_tokens = int(img_pos.numel())
            if img_first is None:
                img_first = int(img_pos[0].item()) if num_img_tokens > 0 else -1
            if img_last is None:
                img_last = int(img_pos[-1].item()) if num_img_tokens > 0 else -1

        pipe = self._get_or_build_pipeline(
            pv_rows=int(pv.shape[0]),
            pv_cols=int(pv.shape[1]),
            prefix_len=prefix_len,
            num_img_tokens=num_img_tokens,
            num_steps=num_steps,
            vit_static=vit_static,
            device=device,
        )

        if pv.dtype == torch.bfloat16:
            pipe["pixel_values"].copy_(pv)
        else:
            pipe["pixel_values"].copy_(pv.to(torch.bfloat16))
        pipe["input_ids"].copy_(lang_tokens_eff)
        pipe["img_pos_idx"].copy_(img_pos)
        pipe["prefix_mask_bf16"].copy_(pad_masks_eff[0, :, None].to(torch.bfloat16))

        L_lt = pipe["lt_len"]
        M = pipe["chunk_size"]
        seq_lt, seq_act, lt_dst, act_dst = self._get_cached_valid_len_tensors(valid_len, L_lt, M, device)
        pipe["seqused_lt"].copy_(seq_lt)
        pipe["seqused_act"].copy_(seq_act)
        pipe["lt_dst_idx"].copy_(lt_dst)
        pipe["act_dst_idx"].copy_(act_dst)

        prefix_pos_ids, max_pos = self._get_cached_position_ids(
            lang_tokens_eff, thw, pad_masks_eff, vit_static["grid_list"], valid_len, img_first, img_last
        )
        pipe["prefix_pos_ids"].copy_(prefix_pos_ids)
        pipe["max_prefix_pos"].copy_(max_pos)

        if not self.config.tokenize_state:
            pipe["state_bf16"].copy_(state.to(torch.bfloat16))

        if noise is None:
            pipe["noise"].normal_(0.0, 1.0)
        else:
            pipe["noise"].copy_(noise[0].float())

        use_cg = bool(getattr(self.config, "flashrt_use_cuda_graph", True))
        if use_cg:
            if pipe["graph_prefix"] is None:
                self._capture_graphs(pipe, vit_static, num_steps)
            pipe["graph_prefix"].replay()
            pipe["graph_denoise"].replay()
        else:
            s_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                self._run_prefix_and_lt(pipe, vit_static, s_ptr)
                self._run_denoise_loop(pipe, num_steps, s_ptr)

        return pipe["x_t"].unsqueeze(0).clone()

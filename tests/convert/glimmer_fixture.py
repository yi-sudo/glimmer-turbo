"""Tiny Muse Glimmer 1.5 ModelOpt checkpoint with the real package's on-disk quirks.

Quirks reproduced: F32 `(1,)` `weight_scale_2` on attention, vocabulary and Vision `fc1` but `()` on
the text MLP and the drafter; Vision MXFP8 scales named `weight_scale_inv`; a vocabulary whose row
count is not a multiple of 128; matrices that share one `weight_scale_2` per fused parent.
"""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from tools.convert.sources.safetensors import SafetensorsSource

H, INTER, VOCAB, LAYERS = 128, 128, 192, 2
HEADS, KV_HEADS, HEAD_DIM = 2, 1, 64
VISION_H, VISION_INTER, VISION_LAYERS = 128, 256, 2
PATCH, TEMPORAL = 14, 2


def _text_config():
    return dict(
        model_type="muse_glimmer_text",
        hidden_size=H,
        intermediate_size=INTER,
        vocab_size=VOCAB,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        max_position_embeddings=4096,
        sliding_window=16,
        hidden_activation="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.25,
        final_logit_softcapping=20.0,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        bos_token_id=190,
        eos_token_id=191,
        pad_token_id=191,
    )


def _vision_config():
    return dict(
        model_type="muse_glimmer_vision",
        hidden_size=VISION_H,
        intermediate_size=VISION_INTER,
        num_attention_heads=2,
        num_hidden_layers=VISION_LAYERS,
        patch_size=PATCH,
        patch_temporal=TEMPORAL,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        video_compression_ratio=4,
        hidden_act="gelu",
        use_ij_pos_encoding=True,
        layer_norm_eps=1e-5,
        layer_types=["window_attention", "full_attention"],
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
    )


class _Writer:
    def __init__(self, seed):
        self.tensors: dict[str, torch.Tensor] = {}
        self.generator = torch.Generator().manual_seed(seed)

    def bf16(self, name, *shape, scale=1.0):
        value = torch.randn(shape, generator=self.generator) * scale
        self.tensors[name] = value.to(torch.bfloat16)

    def multiplier(self, shape):
        value = torch.rand((), generator=self.generator) * 0.01 + 0.001
        return value.to(torch.float32).reshape(shape)

    def nvfp4(self, prefix, n, k, multiplier, *, input_scale=None):
        codes = torch.randint(0, 256, (n, k // 2), generator=self.generator, dtype=torch.int32)
        words = torch.randint(1, 0x7F, (n, k // 16), generator=self.generator, dtype=torch.int32)
        self.tensors[prefix + ".weight"] = codes.to(torch.uint8)
        self.tensors[prefix + ".weight_scale"] = words.to(torch.uint8).view(torch.float8_e4m3fn)
        self.tensors[prefix + ".weight_scale_2"] = multiplier.clone()
        if input_scale is not None:
            self.tensors[prefix + ".input_scale"] = torch.tensor(input_scale, dtype=torch.float32)

    def mxfp8(self, prefix, n, k):
        codes = torch.randint(0, 0x7F, (n, k), generator=self.generator, dtype=torch.int32)
        signs = torch.randint(0, 2, (n, k), generator=self.generator, dtype=torch.int32) * 0x80
        self.tensors[prefix + ".weight"] = (codes | signs).to(torch.uint8).view(torch.float8_e4m3fn)
        scales = torch.randint(112, 120, (n, k // 32), generator=self.generator, dtype=torch.int32)
        self.tensors[prefix + ".weight_scale_inv"] = scales.to(torch.uint8)


def build_checkpoint(path: Path) -> SafetensorsSource:
    path.mkdir(parents=True, exist_ok=True)
    w = _Writer(7)
    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    t = "model.language_model."
    w.nvfp4(t + "embed_tokens", VOCAB, H, w.multiplier((1,)))
    w.nvfp4("lm_head", VOCAB, H, w.multiplier((1,)))
    w.bf16(t + "norm.weight", H)
    for i in range(LAYERS):
        p = f"{t}layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            w.bf16(p + norm + ".weight", H, scale=0.1)
        shared = w.multiplier((1,))  # q/k/v/gate share one multiplier
        for role, rows in (("q", q), ("k", kv), ("v", kv), ("gate", q)):
            w.nvfp4(p + f"self_attn.{role}_proj", rows, H, shared)
        w.nvfp4(p + "self_attn.o_proj", H, q, w.multiplier((1,)))
        shared, activation = w.multiplier(()), 0.02 + 0.01 * i
        for role in ("gate", "up"):
            w.nvfp4(p + f"mlp.{role}_proj", INTER, H, shared, input_scale=activation)
        w.nvfp4(p + "mlp.down_proj", H, INTER, w.multiplier(()), input_scale=0.1 + 0.05 * i)
    v = "model.vision_tower."
    patch = TEMPORAL * 3 * PATCH * PATCH
    w.bf16(v + "patch_embedder.patch_embedding.weight", VISION_H, patch, scale=0.05)
    w.bf16(v + "patch_embedder.position_embedding_table.weight", 16, VISION_H)
    for norm in ("ln_pre", "ln_post"):
        for kind in ("weight", "bias"):
            w.bf16(f"{v}{norm}.{kind}", VISION_H)
    for i in range(VISION_LAYERS):
        p = f"{v}layers.{i}."
        for norm in ("norm1", "norm2"):
            for kind in ("weight", "bias"):
                w.bf16(f"{p}{norm}.{kind}", VISION_H)
        for role in ("q_proj", "k_proj", "v_proj", "proj"):
            w.mxfp8(p + "attn." + role, VISION_H, VISION_H)
            w.bf16(p + "attn." + role + ".bias", VISION_H)
        w.nvfp4(p + "mlp.fc1", VISION_INTER, VISION_H, w.multiplier((1,)))
        w.bf16(p + "mlp.fc1.bias", VISION_INTER)
        w.mxfp8(p + "mlp.fc2", VISION_H, VISION_INTER)
        w.bf16(p + "mlp.fc2.bias", VISION_H)
    w.bf16("model.vision_adapter.fc1.weight", 128, 4 * VISION_H)
    w.bf16("model.vision_adapter.fc2.weight", 128, 128)
    w.bf16("model.vision_projection.weight", H, 128)
    save_file(w.tensors, path / "model.safetensors")
    config = dict(
        architectures=["MuseGlimmerForConditionalGeneration"],
        model_type="muse_glimmer",
        image_token_id=188,
        video_token_id=189,
        out_hidden_size=4 * VISION_H,
        projector_hidden_size=128,
        projector_hidden_act="gelu",
        text_config=_text_config(),
        vision_config=_vision_config(),
        quantization_config=dict(quant_method="modelopt", quant_algo="MIXED_PRECISION"),
    )
    (path / "config.json").write_text(json.dumps(config))
    tokenizer = dict(
        model=dict(vocab={f"t{i}": i for i in range(190)}, merges=[]),
        added_tokens=[
            dict(id=190, content="<s>", special=True),
            dict(id=191, content="<eos>", special=True),
        ],
    )
    processor = dict(patch_size=PATCH, temporal_patch_size=TEMPORAL, merge_size=2)
    for name, content in {
        "tokenizer.json": tokenizer,
        "tokenizer_config.json": {},
        "generation_config.json": {"eos_token_id": [191]},
        "processor_config.json": {
            "image_processor": processor,
            "video_processor": {**processor, "fps": 2.0},
        },
    }.items():
        (path / name).write_text(json.dumps(content))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    return SafetensorsSource(path)


def build_draft_checkpoint(path: Path) -> SafetensorsSource:
    path.mkdir(parents=True, exist_ok=True)
    w = _Writer(11)
    rank, taps, group = 32, 2, 16
    layers = 2
    config = dict(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=H,
        intermediate_size=INTER,
        num_hidden_layers=layers,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        vocab_size=VOCAB,
        max_position_embeddings=4096,
        hidden_act="silu",
        attention_bias=False,
        is_causal=False,
        num_target_layers=LAYERS,
        layer_types=["sliding_attention"] * layers,
        sliding_window=16,
        dflash_config=dict(
            block_size=4,
            mask_token_id=100,
            target_layer_ids=[0, 1],
            conv_kernel_size=2,
            conv_group_size=group,
            selector_rank=rank,
            selector_top_k=4,
        ),
    )
    w.nvfp4("fc", H, taps * H, w.multiplier(()))
    w.bf16("hidden_norm.weight", H)
    w.bf16("norm.weight", H)
    q = HEADS * HEAD_DIM
    for i in range(layers):
        p = f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            w.bf16(p + norm + ".weight", H)
        shared = w.multiplier(())
        for role in ("q", "k", "v"):
            w.nvfp4(p + f"self_attn.{role}_proj", q, H, shared)
        w.nvfp4(p + "self_attn.o_proj", H, q, w.multiplier(()))
        for role in ("q", "k"):
            w.bf16(p + f"self_attn.{role}_norm.weight", HEAD_DIM)
        shared = w.multiplier(())
        for role in ("gate", "up"):
            w.nvfp4(p + f"mlp.{role}_proj", INTER, H, shared)
        w.nvfp4(p + "mlp.down_proj", H, INTER, w.multiplier(()))
        for branch in ("attention_conv", "mlp_conv"):
            w.bf16(p + branch + ".base_kernel", 2, 2, H)
            w.bf16(p + branch + ".kernel_projection.weight", 2 * 2 * (H // group), H)
    w.bf16("candidate_selector.hidden_projection.weight", rank, H)
    for role in ("predecessor_codebook", "successor_codebook"):
        w.bf16("candidate_selector." + role, VOCAB, rank)
    save_file(w.tensors, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config))
    return SafetensorsSource(path)

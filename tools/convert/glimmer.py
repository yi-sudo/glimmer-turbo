"""Muse Glimmer 1.5 (MuseGlimmerForConditionalGeneration) logical model.

Maps Meta's ModelOpt MIXED_PRECISION serving package and its DFlash-2 companion onto NInfer
logical parameters. Text, Vision and DFlash2 binding names and the text configuration schema
follow `notes/artifact-contract.md` of the Glimmer port; the C++ parser rejects unknown text
members, so `text_config` emits exactly the members that contract lists.

Representation decisions made here (the recipe `glimmer_1_5_nvfp4` completes them):

* Token embedding: BF16 holding the exact E2M1 x E4M3 products. Each product has at most six
  significant bits, so BF16 is lossless; the per-tensor FP32 multiplier stays out of the table and
  is carried as `token_embedding_multiplier` in the text configuration.
* Output head: native NVFP4, 64 zero rows appended (202048 -> 202112, a multiple of 128). The
  text configuration records the padded `vocab_size` and the true `unpadded_vocab_size`.
* Everything quantized in the checkpoint keeps its published codes and scales.
* Vision follows the engine contract: the adapter `fc1` columns are stored token-major (see
  `token_major_columns`), the weightless post-projection RMSNorm is a stored all-ones gain, and the
  vision configuration forwards `use_ij_pos_encoding` and `video_compression_ratio`.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import struct
from typing import Mapping

import torch

from tools.artifact.formats import valid_positive_fp32_word

from .config import expect_value, positive_float, positive_integer
from .dflash import add_draft, draft_config
from .model import Model, Parameter
from .resources import TEXT_RESOURCES, load_resources
from .sources.logical import EncodedRows, LogicalSource, array_source
from .sources.modelopt import ModelOptSource
from .sources.safetensors import SafetensorsSource, tensor_source

TEXT_ARCHITECTURE = "MuseGlimmerForCausalLM"
TEXT_MODEL_TYPE = "muse_glimmer_text"
VISION_MODEL_TYPE = "muse_glimmer_vision"
SOURCE_ARCHITECTURES = ("MuseGlimmerForConditionalGeneration",)
VISION_RESOURCES = ("processor_config.json",)
VOCABULARY_ALIGNMENT = 128

_E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)


class GlimmerModelOptSource(ModelOptSource):
    """`ModelOptSource` plus the two on-disk deviations of the Glimmer package.

    * `weight_scale_2` is F32 `(1,)` for text attention, the vocabulary and Vision `fc1`, but
      `()` for the text MLP and the drafter. The base reader accepts only `()`.
    * Vision MXFP8 stores its UE8M0 K32 scales as `weight_scale_inv` (U8 `[N, K/32]`). The bytes
      are multipliers 2^(e-127), exactly NInfer's `mxfp8` words, despite the name.

    This is a subclass rather than a change of `ModelOptSource` so that the GLM and Inkling
    importers and their tests cannot change behaviour; the deviations are checkpoint-specific.
    """

    @lru_cache(maxsize=None)
    def scalar(self, name: str) -> bytes:
        info = self.store.describe(name)
        if info.dtype != "F32" or info.shape not in ((), (1,)):
            raise ValueError(f"{name}: expected an FP32 scalar multiplier, () or (1,)")
        raw = self.store.read_flat(name).view(torch.uint8).numpy().tobytes()
        if not valid_positive_fp32_word(struct.unpack("<I", raw)[0]):
            raise ValueError(f"{name}: multiplier must be positive finite")
        return raw

    def names(self, prefix: str) -> tuple[str, ...]:
        if self.store.has(prefix + ".weight_scale_inv"):
            return (prefix + ".weight", prefix + ".weight_scale_inv")
        return super().names(prefix)

    def matrix(self, prefix: str, shape: tuple[int, int]) -> LogicalSource:
        if self.store.has(prefix + ".weight_scale_inv"):
            return self._mxfp8_inverse_named(prefix, shape)
        return super().matrix(prefix, shape)

    def _mxfp8_inverse_named(self, prefix: str, shape: tuple[int, int]) -> LogicalSource:
        n, k = shape
        if k % 32:
            raise ValueError(f"{prefix}: MXFP8 requires K divisible by 32")
        for suffix, dims, dtype in (
            ("weight", (n, k), "F8_E4M3"),
            ("weight_scale_inv", (n, k // 32), "U8"),
        ):
            info = self.store.describe(prefix + "." + suffix)
            if info.shape != dims or info.dtype != dtype:
                raise ValueError(
                    f"{prefix}.{suffix}: expected {dtype}{dims}, got {info.dtype}{info.shape}"
                )
        if self.store.has(prefix + ".input_scale") or self.store.has(
            prefix + ".weight_scale"
        ):
            raise ValueError(f"{prefix}: unexpected additional MXFP8 scale tensors")

        def encoded(first, last):
            if not 0 <= first < last <= n:
                raise ValueError(f"{prefix}: encoded row range exceeds matrix")
            codes = self.store.read_flat(prefix + ".weight", first * k, last * k)
            scales = self.store.read_flat(
                prefix + ".weight_scale_inv", first * (k // 32), last * (k // 32)
            )
            return EncodedRows(
                "mxfp8",
                codes.view(torch.uint8).reshape(last - first, k),
                scales.reshape(last - first, k // 32),
            )

        def values(begin, end):
            if begin == end:
                return torch.empty(0, dtype=torch.float32)
            first, last = begin // k, (end + k - 1) // k
            words = encoded(first, last)
            multipliers = torch.ldexp(
                torch.ones_like(words.scales, dtype=torch.float32),
                words.scales.int() - 127,
            ).repeat_interleave(32, 1)
            decoded = words.codes.view(torch.float8_e4m3fn).float() * multipliers
            return decoded.flatten()[begin - first * k : end - first * k]

        return LogicalSource(
            shape,
            f"{self.store.path}:{prefix} (mxfp8, weight_scale_inv)",
            values,
            encoded,
            encoded_format="mxfp8",
        )


def nvfp4_products(source: LogicalSource, label: str) -> LogicalSource:
    """E2M1 x E4M3 products without the FP32 matrix multiplier.

    A product has at most six significant bits and magnitude in [2^-10, 2688], so it is exact in
    FP32 and in BF16. The omitted multiplier is the consumer's to apply.
    """
    if source.encoding() != "nvfp4_mul" or source.read_encoded is None:
        raise ValueError(f"{label}: expected native multiplier NVFP4 rows")
    _, k = source.shape

    def read(begin, end):
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, (end + k - 1) // k
        words = source.read_encoded(first, last)
        codes = torch.stack((words.codes & 15, words.codes >> 4), -1).reshape(-1, k)
        scales = words.scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
        values = _E2M1[codes.long()] * scales
        return values.flatten()[begin - first * k : end - first * k]

    return LogicalSource(source.shape, f"products({source.label})", read)


def pad_nvfp4_rows(source: LogicalSource, rows: int) -> LogicalSource:
    """Append zero NVFP4 rows (code 0, scale word 0) so that N reaches `rows`.

    `block_scale_k16_m128x4_v1` requires N % 128 == 0. The padded rows decode to exactly zero and
    keep the source's FP32 matrix multiplier, so the matrix still has a single scalar.
    """
    n, k = source.shape
    if rows < n or source.read_encoded is None or source.weight_scale is None:
        raise ValueError("row padding needs native encoded rows and a larger row count")

    def encoded(first, last):
        if not 0 <= first < last <= rows:
            raise ValueError("padded encoded row range exceeds matrix")
        parts = []
        if first < n:
            parts.append(source.read_encoded(first, min(last, n)))
        if last > n:
            pad = last - max(first, n)
            parts.append(
                EncodedRows(
                    "nvfp4_mul",
                    torch.zeros((pad, k // 2), dtype=torch.uint8),
                    torch.zeros((pad, k // 16), dtype=torch.uint8),
                    source.weight_scale(),
                )
            )
        if len(parts) == 1:
            return parts[0]
        return EncodedRows(
            "nvfp4_mul",
            torch.cat([p.codes for p in parts]),
            torch.cat([p.scales for p in parts]),
            parts[0].weight_scale,
        )

    def values(begin, end):
        valid = n * k
        head = source.values(begin, min(end, valid)) if begin < valid else None
        tail = torch.zeros(max(0, end - max(begin, valid)), dtype=torch.float64)
        return tail if head is None else torch.cat((head.double(), tail))

    return LogicalSource(
        (rows, k),
        f"padded({source.label}, {rows} rows)",
        values,
        encoded,
        source.weight_scale,
        None,
        "nvfp4_mul",
    )


def padded_vocabulary(unpadded: int) -> int:
    return (unpadded + VOCABULARY_ALIGNMENT - 1) // VOCABULARY_ALIGNMENT * VOCABULARY_ALIGNMENT


def token_major_columns(source: LogicalSource, merge_squared: int, label: str) -> LogicalSource:
    """Reorder the merger input columns from channel-major to token-major, exactly.

    The checkpoint's pixel shuffle gives each merged token the columns `d * m + j` (`d` = channel,
    `j` = position inside the m = merge^2 block, block raster order). The engine keeps the m patches
    of a merged token adjacent and reads `j * width + d`:

        W_engine[:, j * width + d] = W_checkpoint[:, d * m + j]

    Values are gathered, never recomputed, so every element is bit-identical to the source.
    """
    if len(source.shape) != 2:
        raise ValueError(f"{label}: expected a matrix")
    n, k = source.shape
    if merge_squared < 1 or k % merge_squared:
        raise ValueError(f"{label}: columns must be a multiple of merge^2")
    width = k // merge_squared
    cache: list[torch.Tensor] = []

    def read(begin, end):
        if not cache:
            matrix = source.values().reshape(n, width, merge_squared)
            cache.append(matrix.permute(0, 2, 1).contiguous().reshape(-1))
        return cache[0][begin:end]

    return LogicalSource(
        source.shape, f"token_major({source.label}, merge^2={merge_squared})", read
    )


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def text_config(source: dict) -> dict:
    """Text decoder configuration; exactly the members the C++ parser knows."""
    if source.get("architectures") != list(SOURCE_ARCHITECTURES):
        raise ValueError(f"unsupported Glimmer architecture {source.get('architectures')!r}")
    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("Glimmer requires text_config")
    expect_value(raw, "model_type", TEXT_MODEL_TYPE, "text")
    expect_value(raw, "hidden_activation", "silu", "text")
    expect_value(raw, "attention_bias", False, "text")
    expect_value(raw, "tie_word_embeddings", False, "text")
    result = {"architectures": [TEXT_ARCHITECTURE], "model_type": TEXT_MODEL_TYPE}
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "max_position_embeddings",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "sliding_window",
    ):
        result[key] = positive_integer(raw.get(key), "text." + key)
    unpadded = positive_integer(raw.get("vocab_size"), "text.vocab_size")
    result["vocab_size"] = padded_vocabulary(unpadded)
    result["unpadded_vocab_size"] = unpadded
    if result["num_attention_heads"] % result["num_key_value_heads"] or result["head_dim"] % 2:
        raise ValueError("text attention geometry is invalid")
    result["tie_word_embeddings"] = False
    for key in (
        "rms_norm_eps",
        "post_norm_eps",
        "qk_scale_factor",
        "output_multiplier",
        "final_logit_softcapping",
    ):
        result[key] = positive_float(raw.get(key), "text." + key)
    layers = raw.get("layer_types")
    count = result["num_hidden_layers"]
    if (
        not isinstance(layers, list)
        or len(layers) != count
        or any(kind not in ("sliding_attention", "full_attention") for kind in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    result["layer_types"] = list(layers)
    thetas = raw.get("layer_rope_theta")
    if not isinstance(thetas, list) or len(thetas) != count:
        raise ValueError("text.layer_rope_theta must describe every block")
    rope = raw.get("rope_parameters", {})
    expect_value(rope, "rope_type", "default", "text.rope_parameters")
    base_theta = positive_float(rope.get("rope_theta"), "text.rope_theta")
    # A zero theta marks a NoPE layer; in this checkpoint they are the global layers.
    positional = []
    for i, theta in enumerate(thetas):
        if theta in (0, 0.0):
            positional.append(False)
        elif positive_float(theta, f"text.layer_rope_theta[{i}]") == base_theta:
            positional.append(True)
        else:
            raise ValueError("per-layer RoPE theta other than base/0 is not modelled")
    result["rope_parameters"] = {"rope_theta": base_theta, "rope_type": "default"}
    result["layer_uses_rope"] = positional
    # Informational members the contract accepts and the engine ignores.
    result["norm_semantics"] = {
        "decoder_norms": "centered_rmsnorm_one_plus_weight",
        "final_norm": "rmsnorm_weight",
        "embedding_norm": "weightless_rmsnorm",
        "qk_norm": "weightless_rmsnorm_query_times_qk_scale_factor",
        "perception_norm": "weightless_rmsnorm",
    }
    result["attention_output_gate"] = "sigmoid_gate_proj_elementwise"
    result["logits"] = "softcap*tanh(logits*output_multiplier/softcap)"
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if raw.get(key) is not None:
            result[key] = raw[key]
    for key in ("image_token_id", "video_token_id"):
        if key in source:
            result[key] = positive_integer(source[key], key)
    return result


def vision_config(source: dict, text: dict) -> dict:
    raw = source.get("vision_config")
    if not isinstance(raw, dict):
        raise ValueError("Vision requires vision_config")
    expect_value(raw, "model_type", VISION_MODEL_TYPE, "vision")
    expect_value(raw, "hidden_act", "gelu", "vision")
    # Glimmer 1.0 and 1.5 differ here, so the flag is required and forwarded, never assumed.
    use_ij = raw.get("use_ij_pos_encoding")
    if type(use_ij) is not bool:
        raise ValueError("vision.use_ij_pos_encoding must be a boolean")
    result = {"model_type": VISION_MODEL_TYPE}
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_hidden_layers",
        "patch_size",
        "patch_temporal",
        "merge_size",
        "pos_emb_height",
        "pos_emb_width",
        "video_compression_ratio",
    ):
        result[key] = positive_integer(raw.get(key), "vision." + key)
    if result["pos_emb_height"] != result["pos_emb_width"]:
        raise ValueError("Glimmer Vision position grid must be square")
    if result["hidden_size"] % result["num_attention_heads"]:
        raise ValueError("Vision heads must divide the width")
    if (result["hidden_size"] // result["num_attention_heads"]) % 4:
        raise ValueError("axial 2D RoPE needs head_dim divisible by 4")
    result["layer_norm_eps"] = positive_float(raw.get("layer_norm_eps"), "vision.layer_norm_eps")
    layers = raw.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(kind not in ("window_attention", "full_attention") for kind in layers)
    ):
        raise ValueError("vision.layer_types must describe every block")
    result["layer_types"] = list(layers)
    rope = raw.get("rope_parameters", {})
    # config.json says "default", but the reference rotary module only accepts "axial".
    result["rope_parameters"] = {
        "rope_theta": positive_float(rope.get("rope_theta"), "vision.rope_theta"),
        "rope_type": "axial",
    }
    result["window_size_pixels"] = result["pos_emb_height"] * result["patch_size"]
    for key in ("out_hidden_size", "projector_hidden_size"):
        result[key] = positive_integer(source.get(key), key)
    expect_value(source, "projector_hidden_act", "gelu", "vision")
    if result["out_hidden_size"] != result["merge_size"] ** 2 * result["hidden_size"]:
        raise ValueError("out_hidden_size must equal merge_size^2 x vision width")
    # The checkpoint's pixel shuffle is channel-major (column d * merge^2 + j); `Builder.vision`
    # permutes `vision/merger/fc1` to the engine's token-major order (column j * width + d).
    result["merger_input_order"] = "token_major"
    result["use_ij_pos_encoding"] = use_ij
    result["output_width"] = text["hidden_size"]
    return result


def load_glimmer_resources(root: Path, *, vocab_size, vision, overrides):
    roles = {"text": TEXT_RESOURCES}
    if vision is not None:
        roles["vision"] = VISION_RESOURCES
    refs, payloads, count, special = load_resources(
        root, vocab_size=vocab_size, roles=roles, overrides=overrides
    )
    if vision is not None:
        processor = json.loads(payloads[refs["vision"]["processor_config.json"]])
        for section in ("image_processor", "video_processor"):
            value = processor.get(section, {})
            for field, key in (
                ("patch_size", "patch_size"),
                ("temporal_patch_size", "patch_temporal"),
                ("merge_size", "merge_size"),
            ):
                if value.get(field) != vision[key]:
                    raise ValueError(f"processor_config.{section}.{field} differs from Vision")
    return refs, payloads, count, special


# --------------------------------------------------------------------------
# Logical parameters
# --------------------------------------------------------------------------


class Builder:
    def __init__(self, model: Model, base: SafetensorsSource, cfg: dict):
        self.model, self.base, self.cfg = model, base, cfg
        self.consumed: Counter = Counter()  # source tensor -> consuming parameters
        self.report: list[tuple[str, str, str, tuple]] = []  # (parameter, source, format, shape)

    def group(self, *names):
        self.model.packing_groups.append(tuple(names))

    def constant(self, name, shape, value=1.0):
        """A weightless norm expressed as a stored all-`value` BF16 gain."""
        shape = tuple(shape)
        source = array_source(torch.full(shape, value, dtype=torch.bfloat16), name)
        self.report.append((name, f"(constant {value})", "bf16", shape))
        self.model.add(Parameter(name, shape, source, None, (), "bf16", name.split("/", 1)[0]))

    def direct(self, name, field, shape, *, inputs=(), store=None, residency=None, counter=None):
        store = self.base if store is None else store
        counter = self.consumed if counter is None else counter
        shape = tuple(shape)
        info = store.describe(field)
        fmt = {"BF16": "bf16", "F32": "fp32"}.get(info.dtype)
        if fmt is None or info.shape != shape:
            raise ValueError(f"{field}: expected BF16/F32 {shape}, got {info.dtype}{info.shape}")

        def factory(selected, format=None):
            if format not in (None, fmt):
                raise ValueError(f"{name}: source representation is {fmt}")
            got = selected.describe(field)
            if got.shape != shape or got.dtype != info.dtype:
                raise ValueError(f"{field}: expected {info.dtype}{shape}")
            return tensor_source(selected, field, shape)

        counter[field] += 1
        self.report.append((name, field, fmt, shape))
        self.model.add(
            Parameter(
                name, shape, factory(store), factory, tuple(inputs), fmt,
                residency or name.split("/", 1)[0],
            )
        )

    def encoded(self, name, prefix, shape, *, inputs, store=None, residency=None, counter=None):
        store = self.base if store is None else store
        counter = self.consumed if counter is None else counter
        shape = tuple(shape)
        fmt = GlimmerModelOptSource(store).matrix(prefix, shape).encoding()

        def factory(selected, format=None):
            if format not in (None, fmt):
                raise ValueError(f"{name}: source representation is {fmt}")
            return GlimmerModelOptSource(selected).matrix(prefix, shape)

        for field in GlimmerModelOptSource(store).names(prefix):
            counter[field] += 1
        self.report.append((name, prefix + ".weight", fmt, shape))
        self.model.add(
            Parameter(
                name, shape, factory(store), factory, tuple(inputs), fmt,
                residency or name.split("/", 1)[0],
            )
        )

    # -- text ---------------------------------------------------------------

    def vocabulary(self, name, prefix, inputs, *, head):
        """Embedding: exact BF16 products. Head: native NVFP4 padded to the registered rows."""
        v, h = self.cfg["unpadded_vocab_size"], self.cfg["hidden_size"]
        native = GlimmerModelOptSource(self.base).matrix(prefix, (v, h))
        if native.encoding() != "nvfp4_mul":
            raise ValueError(f"{prefix}: expected NVFP4 vocabulary weights")
        for field in GlimmerModelOptSource(self.base).names(prefix):
            self.consumed[field] += 1
        if head:
            source, fmt = pad_nvfp4_rows(native, self.cfg["vocab_size"]), "nvfp4_mul"
        else:
            source, fmt = nvfp4_products(native, prefix), "bf16"

        def factory(selected, format=None):
            raise ValueError(f"{name}: vocabulary sources are fixed by build_model")

        self.report.append((name, prefix + ".weight", fmt, source.shape))
        self.model.add(Parameter(name, source.shape, source, factory, tuple(inputs), fmt, "text"))
        return native.weight_scale()

    def block(self, i):
        cfg = self.cfg
        h, d = cfg["hidden_size"], cfg["head_dim"]
        q, kv = cfg["num_attention_heads"] * d, cfg["num_key_value_heads"] * d
        inter = cfg["intermediate_size"]
        p, s = f"text/layers/{i}/", f"model.language_model.layers.{i}."
        for role, field in (
            ("input_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("pre_feedforward_norm", "pre_feedforward_layernorm"),
            ("post_feedforward_norm", "post_feedforward_layernorm"),
        ):
            # Raw gains; the engine applies (1 + w) (contract section 4).
            self.direct(p + role, s + field + ".weight", (h,))
        a = s + "self_attn."
        for role, field, rows in (
            ("query", "q_proj", q),
            ("key", "k_proj", kv),
            ("value", "v_proj", kv),
            ("gate", "gate_proj", q),  # a separate tensor, not interleaved into q_proj
        ):
            self.encoded(p + "attention/" + role, a + field, (rows, h), inputs=(p + "mixer_input",))
        # The weightless q/k head norms are stored as all-ones gains (contract section 5).
        self.constant(p + "attention/query_norm", (d,))
        self.constant(p + "attention/key_norm", (d,))
        self.encoded(
            p + "attention/output", a + "o_proj", (h, q), inputs=(p + "attention/gated_output",)
        )
        roles = [p + "attention/" + r for r in ("query", "key", "gate", "value")]
        self.group(*roles)  # one weight_scale_2 is shared by all four
        self.group(*roles[:2])
        self.group(*roles[2:])
        m = s + "mlp."
        for role in ("gate", "up"):
            self.encoded(p + "mlp/" + role, m + role + "_proj", (inter, h), inputs=(p + "ffn_input",))
        self.encoded(p + "mlp/down", m + "down_proj", (h, inter), inputs=(p + "mlp/product",))
        self.group(p + "mlp/gate", p + "mlp/up")

    # -- vision -------------------------------------------------------------

    def merger_fc1(self, name, field, shape, cfg):
        """Adapter `fc1` with its input columns permuted to token-major order (BF16, exact)."""
        shape = tuple(shape)
        info = self.base.describe(field)
        if info.dtype != "BF16" or info.shape != shape:
            raise ValueError(f"{field}: expected BF16 {shape}, got {info.dtype}{info.shape}")
        merge_squared = cfg["merge_size"] ** 2

        def factory(selected, format=None):
            if format not in (None, "bf16"):
                raise ValueError(f"{name}: source representation is bf16")
            got = selected.describe(field)
            if got.shape != shape or got.dtype != "BF16":
                raise ValueError(f"{field}: expected BF16 {shape}")
            return token_major_columns(tensor_source(selected, field, shape), merge_squared, field)

        self.consumed[field] += 1
        self.report.append((name, field + " (columns d*m+j -> j*width+d)", "bf16", shape))
        self.model.add(
            Parameter(
                name, shape, factory(self.base), factory, ("vision/merger/input",), "bf16", "vision"
            )
        )

    def vision(self, cfg):
        h, inter = cfg["hidden_size"], cfg["intermediate_size"]
        t = "model.vision_tower."
        patch = cfg["patch_temporal"] * 3 * cfg["patch_size"] ** 2
        self.direct(
            "vision/patch_embedding",
            t + "patch_embedder.patch_embedding.weight",
            (h, patch),
            inputs=("vision/patch_input",),
        )
        self.direct(
            "vision/position_embedding",
            t + "patch_embedder.position_embedding_table.weight",
            (cfg["pos_emb_height"] * cfg["pos_emb_width"], h),
        )
        for role, field in (("pre_norm", "ln_pre"), ("post_norm", "ln_post")):
            for kind in ("weight", "bias"):
                self.direct(f"vision/{role}_{kind}", t + f"{field}.{kind}", (h,))
        for i in range(cfg["num_hidden_layers"]):
            p, s = f"vision/layers/{i}/", t + f"layers.{i}."
            for role in ("norm1", "norm2"):
                for kind in ("weight", "bias"):
                    self.direct(p + f"{role}_{kind}", s + f"{role}.{kind}", (h,))
            for role, field in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
                self.encoded(
                    p + "attention/" + role, s + "attn." + field, (h, h),
                    inputs=(p + "attention_input",),
                )
                self.direct(p + "attention/" + role + "_bias", s + "attn." + field + ".bias", (h,))
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            self.group(*(p + "attention/" + r + "_bias" for r in ("query", "key", "value")))
            for role, field, dims, use in (
                ("attention/output", "attn.proj", (h, h), "attention_output"),
                ("mlp/fc1", "mlp.fc1", (inter, h), "mlp_input"),  # NVFP4
                ("mlp/fc2", "mlp.fc2", (h, inter), "mlp_activation"),  # MXFP8
            ):
                self.encoded(p + role, s + field, dims, inputs=(p + use,))
                self.direct(p + role + "_bias", s + field + ".bias", (dims[0],))
        out, mid = cfg["out_hidden_size"], cfg["projector_hidden_size"]
        self.merger_fc1("vision/merger/fc1", "model.vision_adapter.fc1.weight", (mid, out), cfg)
        self.direct(
            "vision/merger/fc2", "model.vision_adapter.fc2.weight", (mid, mid),
            inputs=("vision/merger/activation",),
        )
        self.direct(
            "vision/merger/projection", "model.vision_projection.weight",
            (cfg["output_width"], mid), inputs=("vision/merger/projection_input",),
        )
        # `perception_emb_norm` is a weightless RMSNorm; the engine runs it with a stored unit gain.
        self.constant("vision/output_norm_weight", (cfg["output_width"],))

    # -- DFlash-2 -----------------------------------------------------------

    def draft(self, store, config):
        counter: Counter = Counter()

        def add(name, selected, field, shape, *, inputs=()):
            # add_draft passes checkpoint names: U8 `.weight` tensors are ModelOpt NVFP4.
            if field.endswith(".weight") and store.describe(field).dtype == "U8":
                self.encoded(
                    name, field.removesuffix(".weight"), shape, inputs=inputs,
                    store=selected, residency="dflash2", counter=counter,
                )
            else:
                self.direct(
                    name, field, shape, inputs=inputs, store=selected,
                    residency="dflash2", counter=counter,
                )

        # The selector codebooks keep the checkpoint's unpadded token rows.
        target = {**self.cfg, "vocab_size": self.cfg["unpadded_vocab_size"]}
        add_draft(self.model, add, store, config, target, "dflash2")
        expected = set(store.weight_map)
        if set(counter) != expected:
            raise ValueError(
                f"DFlash2 coverage differs: missing {sorted(expected - set(counter))}, "
                f"extra {sorted(set(counter) - expected)}"
            )
        return counter


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
    report: dict | None = None,
) -> Model:
    selected = set(components)
    if "text" not in selected or selected - {"text", "vision", "dflash2"}:
        raise ValueError("Glimmer supports the text, vision and dflash2 components")
    companions = {} if companions is None else companions
    quant = base.config.get("quantization_config", {})
    if quant.get("quant_method") != "modelopt" or quant.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError("this adapter imports the ModelOpt MIXED_PRECISION package")
    cfg = text_config(base.config)
    records = {"text": {"config": cfg}}
    vcfg = None
    if "vision" in selected:
        vcfg = vision_config(base.config, cfg)
        records["vision"] = {"config": vcfg, "target": "text"}
    if "dflash2" in selected:
        if "dflash2" not in companions:
            raise ValueError("selected dflash2 requires its source")
        draft_target = {**cfg, "vocab_size": cfg["unpadded_vocab_size"]}
        records["dflash2"] = {
            "config": draft_config(companions["dflash2"].config, draft_target, "dflash2"),
            "target": "text",
        }
    refs, payloads, count, special = load_glimmer_resources(
        base.root, vocab_size=cfg["unpadded_vocab_size"], vision=vcfg, overrides=resource_overrides
    )
    if count > cfg["unpadded_vocab_size"]:
        raise ValueError("tokenizer public token count exceeds unpadded_vocab_size")
    for component, values in refs.items():
        records[component]["resources"] = values
    model = Model(
        records, resources=payloads, token_count=count, special_token_ids=special,
        proposal_domain="full",
    )
    b, h = Builder(model, base, cfg), cfg["hidden_size"]
    embedding_scale = b.vocabulary("text/token_embedding", "model.language_model.embed_tokens", (), head=False)
    # The engine multiplies the gathered rows before embed_norm; the DFlash2 drafter reads the
    # raw table, so it applies the same factor.
    cfg["token_embedding_multiplier"] = struct.unpack("<f", embedding_scale)[0]
    head_inputs = ("text/final_hidden",) + (("dflash2/final_hidden",) if "dflash2" in selected else ())
    b.vocabulary("text/output_head", "lm_head", head_inputs, head=True)
    b.constant("text/embed_norm", (h,))
    b.direct("text/final_norm", "model.language_model.norm.weight", (h,))
    for i in range(cfg["num_hidden_layers"]):
        b.block(i)
    if vcfg is not None:
        b.vision(vcfg)
    draft_counter = Counter()
    if "dflash2" in selected:
        draft = records["dflash2"]["config"]
        if draft["dflash_config"]["selector_top_k"] > count:
            raise ValueError("DFlash2 selector_top_k exceeds public token domain")
        draft_counter = b.draft(companions["dflash2"], draft)
    expected = {
        name
        for name in base.weight_map
        if not (
            name.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))
            and vcfg is None
        )
    }
    if set(b.consumed) != expected:
        raise ValueError(
            f"Glimmer source coverage differs: missing {sorted(expected - set(b.consumed))}, "
            f"extra {sorted(set(b.consumed) - expected)}"
        )
    if report is not None:
        report.update(consumed=b.consumed, draft_consumed=draft_counter, rows=b.report)
    return model

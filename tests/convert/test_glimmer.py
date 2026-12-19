from __future__ import annotations

from collections import Counter
import json
import struct

import pytest
import torch

from tools.artifact.codecs.direct import decode_direct
from tools.artifact.codecs.mxfp8 import decode_mxfp8_words
from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
from tools.artifact.codecs.row_split import dequantize_row_split
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.__main__ import main as convert_main
from tools.convert.glimmer import (
    GlimmerModelOptSource,
    build_model,
    nvfp4_products,
    pad_nvfp4_rows,
    padded_vocabulary,
)
from tools.convert.sources.modelopt import ModelOptSource

from .glimmer_fixture import build_checkpoint, build_draft_checkpoint

# Every member the C++ text-config parser accepts (artifact-contract.md section 2).
CONTRACT_MEMBERS = {
    "architectures", "model_type", "hidden_size", "vocab_size", "unpadded_vocab_size",
    "num_hidden_layers", "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps",
    "post_norm_eps", "num_attention_heads", "num_key_value_heads", "head_dim",
    "intermediate_size", "sliding_window", "layer_types", "layer_uses_rope", "rope_parameters",
    "qk_scale_factor", "output_multiplier", "final_logit_softcapping",
    "token_embedding_multiplier", "output_head_multiplier", "bos_token_id", "eos_token_id",
    "pad_token_id", "image_token_id", "video_token_id", "norm_semantics",
    "attention_output_gate", "logits",
}  # fmt: skip

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])


def parts(artifact, name):
    return binding_parts(artifact.directory.bindings[name], artifact.by_id)


def read(artifact, name):
    """Decode a logical parameter's bound region (rows for matrices) as its physical words."""
    (object_id, first, last), = parts(artifact, name)
    obj = artifact.object(object_id)
    data = artifact.read_object(object_id)
    if obj.format == "nvfp4_mul":
        codes, scales, scalar = decode_nvfp4_words(data, obj.shape, "nvfp4_mul")
        k = obj.shape[1]
        return codes[first // k : last // k], scales[first // k : last // k], scalar
    if obj.format == "mxfp8":
        codes, scales = decode_mxfp8_words(data, obj.shape)
        k = obj.shape[1]
        return codes[first // k : last // k], scales[first // k : last // k]
    return decode_direct(data, obj.format, obj.shape).flatten()[first:last]


def products(codes, scales, k):
    """E2M1 x E4M3 values, FP32, no matrix multiplier."""
    low = torch.stack((codes & 15, codes >> 4), -1).reshape(codes.shape[0], k).long()
    block = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return E2M1[low] * block


@pytest.fixture()
def sources(tmp_path):
    with build_checkpoint(tmp_path / "base") as base, build_draft_checkpoint(
        tmp_path / "draft"
    ) as draft:
        yield base, draft


def test_reader_accepts_glimmer_scalars_and_scale_inverse(sources):
    base, _ = sources
    reader = GlimmerModelOptSource(base)
    assert base.describe("lm_head.weight_scale_2").shape == (1,)
    assert base.describe("model.language_model.layers.0.mlp.gate_proj.weight_scale_2").shape == ()
    for name in (
        "lm_head.weight_scale_2",
        "model.language_model.layers.0.mlp.gate_proj.weight_scale_2",
    ):
        raw = reader.scalar(name)
        assert raw == base.read_flat(name).view(torch.uint8).numpy().tobytes()
    # The shared reader is untouched: it still refuses the (1,) shape.
    with pytest.raises(ValueError, match="FP32 scalar"):
        ModelOptSource(base).scalar("lm_head.weight_scale_2")
    prefix = "model.vision_tower.layers.0.attn.q_proj"
    assert reader.names(prefix) == (prefix + ".weight", prefix + ".weight_scale_inv")
    matrix = reader.matrix(prefix, (128, 128))
    assert matrix.encoding() == "mxfp8"
    words = matrix.read_encoded(1, 3)
    assert torch.equal(words.scales, base.read_flat(prefix + ".weight_scale_inv").reshape(128, 4)[1:3])
    # Values use the bytes as UE8M0 multipliers 2^(e-127), not as reciprocals.
    code = base.read_flat(prefix + ".weight").view(torch.float8_e4m3fn).float().reshape(128, 128)
    multiplier = torch.exp2(words.scales.float() - 127).repeat_interleave(32, 1)
    assert torch.equal(matrix.rows(1, 3), code[1:3] * multiplier)


def test_vocabulary_helpers_are_exact(sources):
    base, _ = sources
    reader = GlimmerModelOptSource(base)
    native = reader.matrix("model.language_model.embed_tokens", (192, 128))
    assert native.encoding() == "nvfp4_mul"
    exact = nvfp4_products(native, "embed")
    prefix = "model.language_model.embed_tokens"
    expected = products(
        base.read_flat(prefix + ".weight").reshape(192, 64),
        base.read_flat(prefix + ".weight_scale").view(torch.uint8).reshape(192, 8),
        128,
    )
    assert torch.equal(exact.rows(0, 192), expected)
    assert torch.equal(exact.rows(0, 192).bfloat16().float(), expected)  # lossless in BF16
    padded = pad_nvfp4_rows(native, padded_vocabulary(192))
    assert padded.shape == (256, 128) and padded.encoding() == "nvfp4_mul"
    words = padded.read_encoded(150, 256)
    assert torch.equal(words.codes[:42], native.read_encoded(150, 192).codes)
    assert not words.codes[42:].any() and not words.scales[42:].any()
    assert words.weight_scale == native.weight_scale()
    assert not padded.rows(192, 256).any()
    assert padded_vocabulary(202048) == 202112


def test_coverage_counts_each_source_once_except_drafter_aliases(sources):
    base, draft = sources
    report = {}
    model = build_model(
        base,
        components=("text", "vision", "dflash2"),
        companions={"dflash2": draft},
        report=report,
    )
    assert set(report["consumed"]) == set(base.weight_map)
    assert set(report["consumed"].values()) == {1}
    assert set(report["draft_consumed"]) == set(draft.weight_map)
    twice = {name for name, count in report["draft_consumed"].items() if count == 2}
    assert twice == {
        f"layers.{i}.self_attn.{role}_proj.{suffix}"
        for i in range(2)
        for role in "kv"
        for suffix in ("weight", "weight_scale", "weight_scale_2")
    }
    assert set(report["draft_consumed"].values()) == {1, 2}
    # Text-only builds leave the Vision tensors unconsumed.
    text = build_model(base, components=("text",))
    assert not [name for name in text.parameters if name.startswith("vision/")]
    # The draft's private vocabulary names are not emitted; it reuses the text bindings.
    assert not {"dflash2/token_embedding", "dflash2/output_head"} & set(model.parameters)
    assert model.parameters["text/output_head"].inputs == (
        "text/final_hidden",
        "dflash2/final_hidden",
    )
    assert model.parameters["text/output_head"].shape == (256, 128)
    assert model.parameters["text/token_embedding"].shape == (192, 128)


def test_text_config_matches_the_contract(sources):
    base, draft = sources
    model = build_model(base, components=("text", "dflash2"), companions={"dflash2": draft})
    cfg = model.config
    assert set(cfg) <= CONTRACT_MEMBERS
    assert cfg["architectures"] == ["MuseGlimmerForCausalLM"]
    assert cfg["model_type"] == "muse_glimmer_text"
    assert (cfg["vocab_size"], cfg["unpadded_vocab_size"]) == (256, 192)
    assert cfg["layer_uses_rope"] == [True, False]
    assert cfg["tie_word_embeddings"] is False
    multiplier = base.read_flat("model.language_model.embed_tokens.weight_scale_2").item()
    assert cfg["token_embedding_multiplier"] == multiplier
    assert "output_head_multiplier" not in cfg  # the head keeps its FP32 matrix scalar
    draft_cfg = model.components["dflash2"]["config"]
    assert draft_cfg["architectures"] == ["DFlash2DraftModel"]
    assert model.components["dflash2"]["target"] == "text"
    assert model.token_count == 192


def test_conversion_preserves_words_and_records_contract(tmp_path, sources):
    torch.set_num_threads(1)
    base, draft = sources
    output = tmp_path / "glimmer.ninfer"
    convert_main(
        [
            "--model", str(base.path),
            "--recipe", "glimmer_1_5_nvfp4",
            "--source", f"dflash2={draft.path}",
            "--components", "text,vision,dflash2",
            "--name", "tiny-glimmer",
            "--out", str(output),
            "--device", "cpu",
            "--rows-per-chunk", "128",
        ]
    )  # fmt: skip
    with Artifact(output) as art:
        bindings = art.directory.bindings
        # --- resources are the checkpoint's bytes, unmodified -----------------------------
        for component, role in (
            ("text", "tokenizer.json"),
            ("text", "tokenizer_config.json"),
            ("text", "chat_template.jinja"),
            ("text", "generation_config.json"),
            ("vision", "processor_config.json"),
        ):
            reference = art.directory.components[component]["resources"][role]
            assert art.read_object(reference) == (base.root / role).read_bytes()
        # --- vocabulary --------------------------------------------------------------------
        embedding = read(art, "text/token_embedding")
        prefix = "model.language_model.embed_tokens"
        expected = products(
            base.read_flat(prefix + ".weight").reshape(192, 64),
            base.read_flat(prefix + ".weight_scale").view(torch.uint8).reshape(192, 8),
            128,
        )
        assert art.object(parts(art, "text/token_embedding")[0][0]).format == "bf16"
        assert torch.equal(embedding.reshape(192, 128).float(), expected)
        config = art.directory.components["text"]["config"]
        assert config["token_embedding_multiplier"] == base.read_flat(prefix + ".weight_scale_2").item()
        codes, scales, scalar = read(art, "text/output_head")
        assert codes.shape == (256, 64) and scales.shape == (256, 8)
        assert torch.equal(codes[:192], base.read_flat("lm_head.weight").reshape(192, 64))
        assert torch.equal(scales[:192], base.read_flat("lm_head.weight_scale").view(torch.uint8).reshape(192, 8))
        assert not codes[192:].any() and not scales[192:].any()
        assert scalar.reshape(-1).tolist() == base.read_flat("lm_head.weight_scale_2").tolist()
        # --- fused parents: shared scalar, source words in contract order ------------------
        p, s = "text/layers/1/", "model.language_model.layers.1."
        group = [parts(art, p + "attention/" + r)[0] for r in ("query", "key", "gate", "value")]
        assert len({span[0] for span in group}) == 1
        assert [span[1] for span in group] == sorted(span[1] for span in group)
        for role, field in (("query", "q_proj"), ("key", "k_proj"), ("gate", "gate_proj"), ("value", "v_proj")):
            codes, scales, scalar = read(art, p + "attention/" + role)
            assert torch.equal(codes, base.read_flat(s + f"self_attn.{field}.weight").reshape(codes.shape))
            assert torch.equal(
                scales,
                base.read_flat(s + f"self_attn.{field}.weight_scale").view(torch.uint8).reshape(scales.shape),
            )
            assert scalar.item() == base.read_flat(s + f"self_attn.{field}.weight_scale_2").item()
        for name in ("mlp/gate", "mlp/up", "mlp/down"):
            field = {"mlp/gate": "gate_proj", "mlp/up": "up_proj", "mlp/down": "down_proj"}[name]
            codes, scales, scalar = read(art, p + name)
            assert torch.equal(codes, base.read_flat(s + f"mlp.{field}.weight").reshape(codes.shape))
            assert scalar.item() == base.read_flat(s + f"mlp.{field}.weight_scale_2").item()
        # --- constants, norms ------------------------------------------------------------------
        for name, size in (
            ("text/embed_norm", 128),
            ("text/layers/0/attention/query_norm", 64),
            ("text/layers/1/attention/key_norm", 64),
        ):
            value = read(art, name)
            assert value.dtype == torch.bfloat16 and value.numel() == size and bool((value == 1).all())
        assert torch.equal(
            read(art, "text/layers/0/post_attention_norm"),
            base.read_flat("model.language_model.layers.0.post_attention_layernorm.weight"),
        )
        # --- Vision: MXFP8 and NVFP4 copied unchanged ---------------------------------------------
        v = "model.vision_tower.layers.1."
        for role, field in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            codes, scales = read(art, f"vision/layers/1/attention/{role}")
            assert torch.equal(codes, base.read_flat(v + f"attn.{field}.weight").view(torch.uint8).reshape(codes.shape))
            assert torch.equal(scales, base.read_flat(v + f"attn.{field}.weight_scale_inv").reshape(scales.shape))
        codes, scales = read(art, "vision/layers/0/mlp/fc2")
        assert torch.equal(scales, base.read_flat("model.vision_tower.layers.0.mlp.fc2.weight_scale_inv").reshape(scales.shape))
        codes, scales, scalar = read(art, "vision/layers/1/mlp/fc1")
        assert torch.equal(codes, base.read_flat(v + "mlp.fc1.weight").reshape(codes.shape))
        assert scalar.item() == base.read_flat(v + "mlp.fc1.weight_scale_2").item()
        assert torch.equal(
            read(art, "vision/merger/projection"), base.read_flat("model.vision_projection.weight")
        )
        # --- DFlash2: native NVFP4 projections, K/V stored once --------------------------------------
        for i in range(2):
            d = f"dflash2/layers/{i}/attention/"
            for role in ("key", "value"):
                assert bindings[d + "context_" + role] == bindings[d + role]
        codes, _, scalar = read(art, "dflash2/feature_projection")
        assert torch.equal(codes, draft.read_flat("fc.weight").reshape(codes.shape))
        assert scalar.item() == draft.read_flat("fc.weight_scale_2").item()
        assert torch.equal(
            read(art, "dflash2/candidate_selector/predecessor_codebook"),
            draft.read_flat("candidate_selector.predecessor_codebook"),
        )
        assert "dflash2/token_embedding" not in bindings and "dflash2/output_head" not in bindings
        # --- Uses --------------------------------------------------------------------------------------
        uses = {(u["parameter"], u["input"]): u for u in art.directory.uses}
        policies = Counter(u["activation_policy"] for u in uses.values())
        assert policies["AllowA4"] == 6  # gate, up, down in two layers
        for i in range(2):
            for field, name in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                use = uses[(f"text/layers/{i}/mlp/{name}", f"text/layers/{i}/" + ("mlp/product" if name == "down" else "ffn_input"))]
                assert use["activation_policy"] == "AllowA4"
                expected = base.read_flat(f"model.language_model.layers.{i}.mlp.{field}.input_scale").numpy().tobytes()
                assert art.read_object(use["auxiliaries"]["activation_input_multiplier"]["object"]) == expected
        for name, use in uses.items():
            if name[0].startswith(("vision/", "dflash2/")) or "/attention/" in name[0]:
                assert use["activation_policy"] == "A16Only" and "auxiliaries" not in use
        assert {i for (n, i) in uses if n == "text/output_head"} == {"text/final_hidden", "dflash2/final_hidden"}
        assert uses[("text/output_head", "text/final_hidden")]["activation_policy"] == "A16Only"


def test_conversion_is_deterministic_in_words(tmp_path, sources):
    torch.set_num_threads(1)
    base, _ = sources
    outputs = []
    for run in range(2):
        output = tmp_path / f"text{run}.ninfer"
        convert_main(
            ["--model", str(base.path), "--recipe", "glimmer_1_5_nvfp4", "--out", str(output),
             "--device", "cpu"]
        )  # fmt: skip
        outputs.append(output)
    with Artifact(outputs[0]) as a, Artifact(outputs[1]) as b:
        assert a.directory.bindings == b.directory.bindings
        assert "vision/patch_embedding" not in a.directory.bindings
        assert a.payload_bytes == b.payload_bytes
        assert all(a.read_object(o.id) == b.read_object(o.id) for o in a.objects)


def test_recipe_rejects_other_architectures(tmp_path):
    from tools.convert.official_recipes import RECIPES

    class Fake:
        config = {"architectures": ["Qwen3_5ForCausalLM"]}

    with pytest.raises(ValueError, match="Glimmer"):
        RECIPES["glimmer_1_5_nvfp4"](Fake(), None, {})


# --------------------------------------------------------------------------------------------
# v2: Vision contract and Q8 drafter projections
# --------------------------------------------------------------------------------------------

CHANGED_BY_V2 = (
    "/attention/output",
    "/attention/context_key",
    "/attention/context_value",
    "/mlp/down",
)


def convert(tmp_path, base, draft, recipe, name, components="text,vision,dflash2"):
    torch.set_num_threads(1)
    output = tmp_path / name
    convert_main(
        [
            "--model", str(base.path),
            "--recipe", recipe,
            "--source", f"dflash2={draft.path}",
            "--components", components,
            "--name", name,
            "--out", str(output),
            "--device", "cpu",
            "--rows-per-chunk", "128",
        ]
    )  # fmt: skip
    return output


def nvfp4_dequant(store, prefix, n, k):
    """Exact (fp4 x block scale x weight_scale_2) values, FP64."""
    codes = store.read_flat(prefix + ".weight").reshape(n, k // 2)
    scales = store.read_flat(prefix + ".weight_scale").view(torch.uint8).reshape(n, k // 16)
    multiplier = store.read_flat(prefix + ".weight_scale_2").double().item()
    return products(codes, scales, k).double() * multiplier


def q8_decode_independent(data, n, k):
    """Row-split Q8_G32_FP16 decoded from the documented byte layout, not from the codec."""
    groups = k // 32
    assert k % 128 == 0
    scale_offset = (n * k + 255) // 256 * 256
    assert len(data) == scale_offset + n * groups * 2
    codes = torch.frombuffer(bytearray(data[: n * k]), dtype=torch.int8).reshape(n, groups, 32)
    scales = torch.frombuffer(bytearray(data[scale_offset:]), dtype=torch.float16).reshape(n, groups)
    return (codes.float() * scales.float().unsqueeze(-1)).reshape(n, k)


def test_vision_config_forwards_flags_and_declares_token_major(sources):
    from copy import deepcopy

    from tools.convert.glimmer import text_config, vision_config

    base, _ = sources
    text = text_config(base.config)
    config = vision_config(base.config, text)
    assert config["merger_input_order"] == "token_major"
    assert config["use_ij_pos_encoding"] is True
    assert config["video_compression_ratio"] == 4
    assert config["output_width"] == text["hidden_size"]
    for value in (True, False):
        changed = deepcopy(base.config)
        changed["vision_config"]["use_ij_pos_encoding"] = value
        assert vision_config(changed, text)["use_ij_pos_encoding"] is value
    for bad in (None, 1, "true"):
        changed = deepcopy(base.config)
        changed["vision_config"]["use_ij_pos_encoding"] = bad
        with pytest.raises(ValueError, match="use_ij_pos_encoding"):
            vision_config(changed, text)
    missing = deepcopy(base.config)
    del missing["vision_config"]["use_ij_pos_encoding"]
    with pytest.raises(ValueError, match="use_ij_pos_encoding"):
        vision_config(missing, text)


def test_token_major_columns_is_an_exact_gather():
    from tools.convert.glimmer import token_major_columns
    from tools.convert.sources.logical import array_source

    n, width, m = 5, 6, 4
    w = torch.arange(n * width * m, dtype=torch.float32).reshape(n, width * m)
    out = token_major_columns(array_source(w, "w"), m, "w")
    assert out.shape == w.shape
    got = out.rows(0, n)
    for j in range(m):
        for d in range(width):
            assert torch.equal(got[:, j * width + d], w[:, d * m + j])
    # Partial reads agree with the whole, and the inverse permutation restores the source.
    flat = out.values()
    assert torch.equal(out.values(7, 31), flat[7:31])
    assert torch.equal(got.reshape(n, m, width).permute(0, 2, 1).reshape(n, width * m), w)
    with pytest.raises(ValueError, match="multiple"):
        token_major_columns(array_source(torch.zeros(2, 10), "w"), 4, "w")


def test_vision_contract_in_the_artifact(tmp_path, sources):
    base, draft = sources
    output = convert(tmp_path, base, draft, "glimmer_1_5_nvfp4", "vision.ninfer", "text,vision")
    with Artifact(output) as art:
        config = art.directory.components["vision"]["config"]
        assert config["merger_input_order"] == "token_major"
        assert config["use_ij_pos_encoding"] is True
        assert config["video_compression_ratio"] == 4
        source = base.read_flat("model.vision_adapter.fc1.weight").reshape(128, 4 * 128)
        stored = read(art, "vision/merger/fc1").reshape(128, 4 * 128)
        assert stored.dtype == torch.bfloat16
        assert not torch.equal(stored, source)
        for j in range(4):
            for d in range(128):
                assert torch.equal(stored[:, j * 128 + d], source[:, d * 4 + j])
        # The inverse permutation restores the checkpoint exactly.
        restored = stored.reshape(128, 4, 128).permute(0, 2, 1).reshape(128, 4 * 128)
        assert torch.equal(restored, source)
        norm = read(art, "vision/output_norm_weight")
        assert norm.dtype == torch.bfloat16 and norm.numel() == 128 and bool((norm == 1).all())
        assert art.object(parts(art, "vision/output_norm_weight")[0][0]).shape == (128,)
        for name in ("vision/merger/fc2", "vision/merger/projection"):
            assert torch.equal(
                read(art, name), base.read_flat(
                    {"vision/merger/fc2": "model.vision_adapter.fc2.weight",
                     "vision/merger/projection": "model.vision_projection.weight"}[name]
                )
            )  # fmt: skip
        uses = {(u["parameter"], u["input"]) for u in art.directory.uses}
        assert ("vision/merger/fc1", "vision/merger/input") in uses
        # The weightless norm has no mathematical use: it is a direct tensor.
        assert not [u for u in uses if u[0] == "vision/output_norm_weight"]


def test_v2_recipe_requantizes_only_the_q8_only_drafter_projections(tmp_path, sources):
    base, draft = sources
    v1 = convert(tmp_path, base, draft, "glimmer_1_5_nvfp4", "v1.ninfer")
    v2 = convert(tmp_path, base, draft, "glimmer_1_5_nvfp4_v2", "v2.ninfer")
    with Artifact(v1) as a, Artifact(v2) as b:
        changed = {
            f"dflash2/layers/{i}{suffix}"
            for i in range(2)
            for suffix in CHANGED_BY_V2
        }
        assert set(a.directory.bindings) == set(b.directory.bindings)
        # --- every other parameter is bit-identical to v1 ------------------------------------
        same = 0
        for name in a.directory.bindings:
            if name in changed:
                continue
            x, y = read(a, name), read(b, name)
            x, y = (x, y) if isinstance(x, tuple) else ((x,), (y,))
            assert len(x) == len(y) and all(torch.equal(p, q) for p, q in zip(x, y)), name
            same += 1
        assert same == len(a.directory.bindings) - len(changed)
        # --- the changed ones are Q8 row-split and close to the dequantized NVFP4 source ------
        sources_of = {
            "/attention/output": ("self_attn.o_proj", 128, 128),
            "/attention/context_key": ("self_attn.k_proj", 128, 128),
            "/attention/context_value": ("self_attn.v_proj", 128, 128),
            "/mlp/down": ("mlp.down_proj", 128, 128),
        }
        for i in range(2):
            for suffix, (field, n, k) in sources_of.items():
                name = f"dflash2/layers/{i}{suffix}"
                (object_id, first, last), = parts(b, name)
                obj = b.object(object_id)
                assert obj.format == "q8_g32_fp16" and obj.shape == (n, k)
                assert (first, last) == (0, n * k)
                data = b.read_object(object_id)
                reference = nvfp4_dequant(draft, f"layers.{i}.{field}", n, k)
                decoded = dequantize_row_split(data, "q8_g32_fp16", (n, k), dtype=torch.float32)
                independent = q8_decode_independent(data, n, k)
                assert torch.equal(decoded, independent), name
                error = (independent.double() - reference).norm() / reference.norm()
                assert 0 < error < 0.01, (name, error)
                # Q8 is a distinct object from the NVFP4 words that stay in the fused parent.
                uses = {u["input"]: u["activation_policy"] for u in b.directory.uses if u["parameter"] == name}
                assert set(uses.values()) == {"A16Only"}
        for i in range(2):
            d = f"dflash2/layers/{i}/attention/"
            for role in ("key", "value"):
                assert b.directory.bindings[d + "context_" + role] != b.directory.bindings[d + role]
                assert b.object(parts(b, d + role)[0][0]).format == "nvfp4_mul"
                assert a.directory.bindings[d + "context_" + role] == a.directory.bindings[d + role]
            q, k, v = (parts(b, d + r)[0] for r in ("query", "key", "value"))
            assert q[0] == k[0] == v[0]  # query/key/value stay one fused NVFP4 parent
            assert parts(b, f"dflash2/layers/{i}/mlp/gate")[0][0] == parts(b, f"dflash2/layers/{i}/mlp/up")[0][0]
            assert b.object(parts(b, f"dflash2/layers/{i}/mlp/gate")[0][0]).format == "nvfp4_mul"
        assert b.object(parts(b, "dflash2/feature_projection")[0][0]).format == "nvfp4_mul"
        formats = Counter(getattr(o, "format", None) for o in b.objects)
        assert formats["q8_g32_fp16"] == 8

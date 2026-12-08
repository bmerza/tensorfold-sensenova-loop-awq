#!/usr/bin/env python3
"""Validate a SenseNova-Loop checkpoint against TensorFold's native tensor contract.

The engine reports only ``BadNativeTensor`` on a mismatch. This script derives the
expected names, dtypes, and shapes from ``config.json`` and compares them with the
safetensors headers, so the offending tensor is visible.

Exit status is 0 when there are no missing or mismatched tensors. Extra tensors are
reported but accepted: the checkpoint legitimately contains vision and loop-gate tensors
that the text-only path does not use.

Usage:
    python3 check_sensenova_tensors.py /path/to/SenseNova-Loop-9B-AWQ-tf

Healthy output for the corrected checkpoint:

    expected 925 actual 1262 missing 0 bad 0 extra 334
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

EMBED = "model.language_model.embed_tokens"
OLD_EMBED_PACKED = {EMBED + suffix for suffix in (".qweight", ".qzeros", ".scales")}


def load_checkpoint(checkpoint: str) -> tuple[dict, dict]:
    with open(os.path.join(checkpoint, "config.json")) as handle:
        config = json.load(handle)
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as handle:
        index = json.load(handle)
    return config, index


def config_geometry(config: dict) -> dict:
    text = config.get("text_config", config)
    heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    key_heads = int(text["linear_num_key_heads"])
    value_heads = int(text["linear_num_value_heads"])
    key_dim = int(text["linear_key_head_dim"])
    value_dim = int(text["linear_value_head_dim"])
    return {
        "hidden": int(text["hidden_size"]),
        "intermediate": int(text["intermediate_size"]),
        "vocab": int(text["vocab_size"]),
        "head_dim": head_dim,
        "q_dim": 2 * heads * head_dim,
        "kv_dim": kv_heads * head_dim,
        "q_out": heads * head_dim,
        "gdn_in": 2 * key_heads * key_dim + value_heads * value_dim,
        "gdn_value": value_heads * value_dim,
        "value_heads": value_heads,
        "value_head_dim": value_dim,
        "conv_kernel": int(text["linear_conv_kernel_dim"]),
        "layer_types": list(text["layer_types"]),
        "group": int(config["quantization_config"]["group_size"]),
        "skip": list(config["quantization_config"].get("modules_to_not_convert", [])),
    }


def read_headers(checkpoint: str, index: dict) -> dict[str, tuple[str, list[int]]]:
    actual: dict[str, tuple[str, list[int]]] = {}
    for shard in sorted(set(index["weight_map"].values())):
        path = os.path.join(checkpoint, shard)
        with open(path, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            actual[name] = (meta["dtype"], list(meta["shape"]))
    return actual


def is_quantized(name: str, skip: list[str]) -> bool:
    for module in skip:
        if (name == module or name.startswith(module + ".")
                or name.endswith("." + module) or ("." + module + ".") in name):
            return False
    return True


def build_expected(geometry: dict) -> dict[str, tuple[str, list[int]]]:
    hidden = geometry["hidden"]
    intermediate = geometry["intermediate"]
    vocab = geometry["vocab"]
    group = geometry["group"]
    skip = geometry["skip"]
    expected: dict[str, tuple[str, list[int]]] = {}

    def add_linear(name: str, out_features: int, in_features: int) -> None:
        """Add a linear layer in AWQ GEMM or BF16 form."""
        if is_quantized(name, skip):
            if in_features % group:
                raise ValueError(f"{name}: in_features not divisible by group_size")
            expected[name + ".qweight"] = ("I32", [in_features, out_features // 8])
            expected[name + ".qzeros"] = ("I32", [in_features // group, out_features // 8])
            expected[name + ".scales"] = ("F16", [in_features // group, out_features])
        else:
            expected[name + ".weight"] = ("BF16", [out_features, in_features])

    add_linear(EMBED, vocab, hidden)
    add_linear("lm_head", vocab, hidden)
    expected["model.language_model.norm.weight"] = ("BF16", [hidden])

    for index, layer_type in enumerate(geometry["layer_types"]):
        prefix = f"model.language_model.layers.{index}."
        expected[prefix + "input_layernorm.weight"] = ("BF16", [hidden])
        expected[prefix + "post_attention_layernorm.weight"] = ("BF16", [hidden])

        add_linear(prefix + "mlp.gate_proj", intermediate, hidden)
        add_linear(prefix + "mlp.up_proj", intermediate, hidden)
        add_linear(prefix + "mlp.down_proj", hidden, intermediate)

        if layer_type == "linear_attention":
            add_linear(prefix + "linear_attn.in_proj_qkv", geometry["gdn_in"], hidden)
            add_linear(prefix + "linear_attn.in_proj_z", geometry["gdn_value"], hidden)
            add_linear(prefix + "linear_attn.in_proj_b", geometry["value_heads"], hidden)
            add_linear(prefix + "linear_attn.in_proj_a", geometry["value_heads"], hidden)
            add_linear(prefix + "linear_attn.out_proj", hidden, geometry["gdn_value"])
            expected[prefix + "linear_attn.conv1d.weight"] = (
                "BF16", [geometry["gdn_in"], 1, geometry["conv_kernel"]])
            expected[prefix + "linear_attn.A_log"] = ("F32", [geometry["value_heads"]])
            expected[prefix + "linear_attn.dt_bias"] = ("F32", [geometry["value_heads"]])
            expected[prefix + "linear_attn.norm.weight"] = (
                "BF16", [geometry["value_head_dim"]])
        else:
            add_linear(prefix + "self_attn.q_proj", geometry["q_dim"], hidden)
            add_linear(prefix + "self_attn.k_proj", geometry["kv_dim"], hidden)
            add_linear(prefix + "self_attn.v_proj", geometry["kv_dim"], hidden)
            add_linear(prefix + "self_attn.o_proj", hidden, geometry["q_out"])
            expected[prefix + "self_attn.q_norm.weight"] = ("BF16", [geometry["head_dim"]])
            expected[prefix + "self_attn.k_norm.weight"] = ("BF16", [geometry["head_dim"]])

        if 4 <= index < 28:
            expected[prefix + "mhc_attn.weight"] = ("F32", [8, 2 * hidden])
            expected[prefix + "mhc_attn.bias"] = ("F32", [8])
            expected[prefix + "mhc_ffn.weight"] = ("F32", [8, 2 * hidden])
            expected[prefix + "mhc_ffn.bias"] = ("F32", [8])

    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", help="checkpoint directory to validate")
    parser.add_argument("--details", type=int, default=20,
                        help="maximum entries to print per category (default: 20)")
    args = parser.parse_args()

    checkpoint = os.path.abspath(args.checkpoint)
    try:
        config, index = load_checkpoint(checkpoint)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: cannot read checkpoint: {error}", file=sys.stderr)
        return 2

    try:
        geometry = config_geometry(config)
    except (KeyError, TypeError, ValueError) as error:
        print(f"error: config.json is missing model geometry: {error}", file=sys.stderr)
        return 2
    expected = build_expected(geometry)
    actual = read_headers(checkpoint, index)

    missing = [(name, spec) for name, spec in expected.items() if name not in actual]
    extra = [name for name in actual if name not in expected and name not in OLD_EMBED_PACKED]
    bad = [(name, spec, actual[name]) for name, spec in expected.items()
           if name in actual and actual[name] != spec]

    print(f"expected {len(expected)} actual {len(actual)} "
          f"missing {len(missing)} bad {len(bad)} extra {len(extra)}")
    for name, spec in missing[:args.details]:
        print("MISSING", name, spec)
    for name, spec, got in bad[:args.details]:
        print("MISMATCH expected", name, tuple(spec), "got", tuple(got))
    for name in extra[:args.details]:
        print("EXTRA", name)

    if len(missing) > args.details or len(bad) > args.details:
        print("... (use --details to show more)")

    return 1 if missing or bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

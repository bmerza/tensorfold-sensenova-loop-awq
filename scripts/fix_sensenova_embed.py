#!/usr/bin/env python3
"""Prepare a SenseNova-Loop-9B-AWQ checkpoint for TensorFold's native Metal engine.

This script performs the two config-level fixes and the one tensor-level fix that
TensorFold 1.3.7 requires before it will load the checkpoint:

1. YaRN: raise ``text_config.max_position_embeddings`` to
   ``original_max_position_embeddings * factor`` when the published value is too small
   (opt-in with ``--fix-yarn``).
2. Embedding: dequantize the row-major INT4 ``embed_tokens`` to a BF16 ``weight``
   tensor in a new safetensors shard, update the index, and add the module to
   ``quantization_config.modules_to_not_convert``.

The embedding is *not* standard AWQ GEMM layout. It is declared as
``"layout": "row_major"`` and must be unpacked with plain nibble shifts
``[0, 4, 8, 12, 16, 20, 24, 28]`` and signed ``(q - z) * scale``. Using AutoAWQ's
interleaved GEMM order ``[0, 16, 4, 20, 8, 24, 12, 28]`` here produces plausible
statistics and nonsensical text.

Backups (``config.json.bak``, ``model.safetensors.index.json.bak``) are created before
any file is modified.

Usage:
    python3 fix_sensenova_embed.py /path/to/SenseNova-Loop-9B-AWQ --fix-yarn

Requires numpy.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

EMBED = "model.language_model.embed_tokens"

# Plain row-major INT4 nibble order. Correct for this embedding; wrong for AWQ GEMM.
SHIFTS = [0, 4, 8, 12, 16, 20, 24, 28]
DEFAULT_OUTPUT_SHARD = "model-00004.safetensors"
DEFAULT_CHUNK_ROWS = 4096


def read_header(path: str) -> tuple[dict, int]:
    """Return (header, header_size) for a safetensors file."""
    with open(path, "rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(handle.read(header_len))
    return header, 8 + header_len


def read_tensor(header: dict, data_offset: int, path: str, name: str) -> bytes:
    if name not in header:
        raise KeyError(f"{path}: tensor {name!r} not found")
    start, end = header[name]["data_offsets"]
    with open(path, "rb") as handle:
        handle.seek(data_offset + start)
        return handle.read(end - start)


def f32_to_bf16(array):
    """Round float32 to BF16 bits with round-to-nearest-even."""
    import numpy as np

    bits = array.view("<u4")
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return bits.astype("<u2")


def data_size(path: str) -> int:
    """Number of tensor data bytes in a safetensors file (excluding header)."""
    header, header_size = read_header(path)
    end = 0
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        end = max(end, meta["data_offsets"][1])
    return end


def load_config(checkpoint: str) -> tuple[dict, str]:
    path = os.path.join(checkpoint, "config.json")
    with open(path) as handle:
        return json.load(handle), path


def fix_yarn(config: dict) -> bool:
    """Align max_position_embeddings with a static YaRN factor. Returns True if changed."""
    text = config.get("text_config", config)
    rope = text.get("rope_parameters", {})
    if rope.get("rope_type") != "yarn":
        return False
    factor = float(rope.get("factor", 1.0))
    original = rope.get("original_max_position_embeddings")
    if factor <= 1.0 or not original:
        return False
    wanted = int(original * factor)
    current = int(text.get("max_position_embeddings", 0))
    if current >= wanted:
        return False
    text["max_position_embeddings"] = wanted
    print(f"yarn: max_position_embeddings {current} -> {wanted}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", help="path to the AWQ checkpoint directory")
    parser.add_argument("--fix-yarn", action="store_true",
                        help="raise max_position_embeddings to original * factor")
    parser.add_argument("--output-shard", default=DEFAULT_OUTPUT_SHARD,
                        help=f"new shard filename (default: {DEFAULT_OUTPUT_SHARD})")
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS,
                        help=f"rows per dequantization chunk (default: {DEFAULT_CHUNK_ROWS})")
    parser.add_argument("--force", action="store_true",
                        help="regenerate even if the embedding already looks converted")
    args = parser.parse_args()

    try:
        import numpy as np
    except ImportError:
        print("error: numpy is required (pip install numpy)", file=sys.stderr)
        return 2

    checkpoint = os.path.abspath(args.checkpoint)
    index_path = os.path.join(checkpoint, "model.safetensors.index.json")
    config_path = os.path.join(checkpoint, "config.json")
    for path in (index_path, config_path):
        if not os.path.isfile(path):
            print(f"error: missing {path}", file=sys.stderr)
            return 2

    with open(index_path) as handle:
        index = json.load(handle)
    weight_map = index["weight_map"]

    config, _ = load_config(checkpoint)
    text = config.get("text_config", config)
    rows = int(text["vocab_size"])
    hidden = int(text["hidden_size"])
    quant = config["quantization_config"]
    group = int(quant["group_size"])
    if quant.get("bits") != 4 or not quant.get("zero_point"):
        print("error: this script expects 4-bit AWQ with zero points", file=sys.stderr)
        return 2
    if hidden % (group * 8) != 0:
        print(f"error: hidden_size {hidden} is not divisible by group*8", file=sys.stderr)
        return 2

    packed_names = [EMBED + suffix for suffix in (".qweight", ".qzeros", ".scales")]
    already = EMBED + ".weight"
    converted = already in weight_map and not all(name in weight_map for name in packed_names)

    if converted and not args.force:
        print(f"embedding already converted ({already} -> {weight_map[already]})")
        print("use --force to regenerate")
        return 0

    if converted:
        # The index no longer lists the packed tensors, but the original shard still
        # contains them. Locate the shard that physically holds qweight.
        source_shard = None
        for shard in sorted(set(weight_map.values())):
            candidate = os.path.join(checkpoint, shard)
            try:
                candidate_header, _ = read_header(candidate)
            except (OSError, ValueError):
                continue
            if EMBED + ".qweight" in candidate_header:
                source_shard = shard
                break
        if source_shard is None:
            print("error: --force was given but no shard contains the packed embedding; "
                  "the original tensors are gone", file=sys.stderr)
            return 2
    else:
        missing = [name for name in packed_names if name not in weight_map]
        if missing:
            print("error: index does not contain the packed embedding tensors:",
                  file=sys.stderr)
            for name in missing:
                print(f"  {name}", file=sys.stderr)
            print("the checkpoint may use a different quantization layout",
                  file=sys.stderr)
            return 2
        source_shards = {weight_map[name] for name in packed_names}
        if len(source_shards) != 1:
            print(f"error: packed embedding spans multiple shards: {sorted(source_shards)}",
                  file=sys.stderr)
            return 2
        source_shard = source_shards.pop()

    source_path = os.path.join(checkpoint, source_shard)
    header, data_offset = read_header(source_path)

    qweight_buf = read_tensor(header, data_offset, source_path, EMBED + ".qweight")
    qzeros_buf = read_tensor(header, data_offset, source_path, EMBED + ".qzeros")
    scales_buf = read_tensor(header, data_offset, source_path, EMBED + ".scales")

    groups = hidden // group
    qweight = np.frombuffer(qweight_buf, dtype="<u4").reshape(rows, hidden // 8)
    qzeros = np.frombuffer(qzeros_buf, dtype="<u4").reshape(rows, groups // 8)
    scales = np.frombuffer(scales_buf, dtype="<f2").reshape(rows, groups)

    expected = ((rows, hidden // 8), (rows, groups // 8), (rows, groups))
    actual = (qweight.shape, qzeros.shape, scales.shape)
    if actual != expected:
        print(f"error: unexpected packed shapes {actual}; expected {expected}", file=sys.stderr)
        return 2

    # Backups before touching config/index.
    for path in (config_path, index_path):
        backup = path + ".bak"
        if not os.path.exists(backup):
            with open(path, "rb") as src, open(backup, "wb") as dst:
                dst.write(src.read())
            print(f"backup: {backup}")

    shifts = np.array(SHIFTS, dtype=np.uint32)
    out_path = os.path.join(checkpoint, args.output_shard)
    if os.path.exists(out_path):
        owners = {name for name, shard in weight_map.items()
                  if shard == args.output_shard and name != already}
        if owners:
            print(f"error: {args.output_shard} already holds other tensors "
                  f"({sorted(owners)[:3]}); choose another --output-shard",
                  file=sys.stderr)
            return 2
    total_bytes = rows * hidden * 2
    out_header_obj = {
        EMBED + ".weight": {
            "dtype": "BF16",
            "shape": [rows, hidden],
            "data_offsets": [0, total_bytes],
        }
    }
    out_header = json.dumps(out_header_obj, separators=(",", ":")).encode()
    out_header += b" " * ((-len(out_header)) % 8)

    group_of_column = np.arange(hidden) // group

    print(f"dequantizing {EMBED}: {rows}x{hidden}, group {group}, shard {args.output_shard}")
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(out_header)))
        out.write(out_header)
        done = 0
        for start in range(0, rows, args.chunk_rows):
            stop = min(start + args.chunk_rows, rows)
            count = stop - start

            # [chunk, hidden/8, 8] -> [chunk, hidden]; column c = word*8 + nibble
            q = (((qweight[start:stop, :, None] >> shifts[None, None, :]) & 0xF)
                 .astype(np.int16)).reshape(count, hidden)
            z = (((qzeros[start:stop, :, None] >> shifts[None, None, :]) & 0xF)
                 .astype(np.int16)).reshape(count, groups)
            s = scales[start:stop].astype(np.float32)
            weight = (q - z[:, group_of_column]) * s[:, group_of_column]
            out.write(f32_to_bf16(weight.astype(np.float32)).tobytes())
            done += count
            if done == rows or done % (args.chunk_rows * 8) == 0:
                print(f"  {done}/{rows} rows", flush=True)
        if out.tell() != 8 + len(out_header) + total_bytes:
            raise RuntimeError("internal error: wrote an unexpected number of bytes")

    print(f"done: new shard {args.output_shard} size {os.path.getsize(out_path)}")

    for name in packed_names:
        weight_map.pop(name, None)
    weight_map[already] = args.output_shard

    shards = sorted(set(weight_map.values()))
    index.setdefault("metadata", {})["total_size"] = sum(
        data_size(os.path.join(checkpoint, shard)) for shard in shards
    )
    with open(index_path, "w") as out:
        json.dump(index, out, indent=2)
        out.write("\n")

    skip = config["quantization_config"].setdefault("modules_to_not_convert", [])
    if EMBED not in skip:
        skip.append(EMBED)
        print(f"config: added {EMBED} to modules_to_not_convert")

    if args.fix_yarn:
        fix_yarn(config)

    with open(config_path, "w") as out:
        json.dump(config, out, indent=2)
        out.write("\n")

    print("embedding converted; run build_sensenova_tf.py next")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

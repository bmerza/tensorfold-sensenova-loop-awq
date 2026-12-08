#!/usr/bin/env python3
"""Build a TensorFold-compatible copy of a prepared SenseNova-Loop AWQ checkpoint.

Expected input: a checkpoint already processed by ``fix_sensenova_embed.py`` (BF16
embedding, YaRN config fixed, embedding excluded from AWQ).

What this script changes:

* converts the 65 RMSNorm tensors from F32 to BF16 (round-to-nearest-even);
* rebuilds every safetensors shard with 16-byte aligned tensor data;
* writes a fresh ``model.safetensors.index.json`` with correct offsets and total size;
* symlinks (or copies) every non-shard file so the result is a complete directory.

All other tensors are copied byte-for-byte. The source checkpoint is never modified.

Usage:
    python3 build_sensenova_tf.py /path/to/SenseNova-Loop-9B-AWQ \
        /path/to/SenseNova-Loop-9B-AWQ-tf
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys

EMBED_WEIGHT = "model.language_model.embed_tokens.weight"
NORM_SUFFIXES = (".input_layernorm.weight", ".post_attention_layernorm.weight")
NORM_EXACT = "model.language_model.norm.weight"


def f32_to_bf16_bytes(raw: bytes) -> bytes:
    import numpy as np

    values = np.frombuffer(raw, dtype="<f4")
    bits = values.view("<u4")
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return bits.astype("<u2").tobytes()


def is_norm(name: str, dtype: str) -> bool:
    if dtype != "F32":
        return False
    return name == NORM_EXACT or name.endswith(NORM_SUFFIXES)


def convert(name: str, dtype: str, raw: bytes) -> tuple[str, bytes]:
    if is_norm(name, dtype):
        return "BF16", f32_to_bf16_bytes(raw)
    return dtype, raw


def rebuild_shard(source: str, destination: str) -> tuple[dict[str, str], int, int, int]:
    """Rewrite one shard. Returns (name -> shard map, data bytes, converted, tensors)."""
    with open(source, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        body = handle.read()

    out_header: dict[str, dict] = {}
    parts: list[bytes] = []
    offset = 0
    converted = 0
    names: dict[str, str] = {}

    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        dtype, raw = convert(name, meta["dtype"], body[start:end])
        if dtype != meta["dtype"]:
            converted += 1

        padding = (-offset) % 16
        if padding:
            parts.append(b"\0" * padding)
            offset += padding

        out_header[name] = {
            "dtype": dtype,
            "shape": meta["shape"],
            "data_offsets": [offset, offset + len(raw)],
        }
        parts.append(raw)
        offset += len(raw)
        names[name] = os.path.basename(destination)

    data = b"".join(parts)
    encoded = json.dumps(out_header, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)

    with open(destination, "wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        out.write(data)

    return names, len(data), converted, len(out_header)


def link_or_copy(source: str, destination: str, copy_files: bool) -> None:
    if os.path.lexists(destination):
        if os.path.isdir(destination) and not os.path.islink(destination):
            shutil.rmtree(destination)
        else:
            os.unlink(destination)
    if copy_files:
        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
    else:
        os.symlink(os.path.abspath(source), destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="prepared AWQ checkpoint directory")
    parser.add_argument("destination", help="output directory (created)")
    parser.add_argument("--copy-files", action="store_true",
                        help="copy non-shard files instead of symlinking them")
    args = parser.parse_args()

    source = os.path.abspath(args.source)
    destination = os.path.abspath(args.destination)
    if source == destination:
        print("error: source and destination must differ", file=sys.stderr)
        return 2
    if not os.path.isdir(source):
        print(f"error: {source} is not a directory", file=sys.stderr)
        return 2

    index_path = os.path.join(source, "model.safetensors.index.json")
    with open(index_path) as handle:
        index = json.load(handle)

    shards = sorted(set(index["weight_map"].values()))
    if not shards:
        print("error: index has an empty weight_map", file=sys.stderr)
        return 2
    if EMBED_WEIGHT not in index["weight_map"]:
        print(f"error: {EMBED_WEIGHT} is missing; run fix_sensenova_embed.py first",
              file=sys.stderr)
        return 2

    os.makedirs(destination, exist_ok=True)

    # Link/copy everything except shards and the index; those are rebuilt below.
    skip = set(shards) | {"model.safetensors.index.json"}
    for entry in sorted(os.listdir(source)):
        if entry in skip:
            continue
        link_or_copy(os.path.join(source, entry), os.path.join(destination, entry),
                     args.copy_files)

    new_map: dict[str, str] = {}
    total_data = 0
    total_converted = 0
    for shard in shards:
        names, size, converted, count = rebuild_shard(
            os.path.join(source, shard), os.path.join(destination, shard)
        )
        new_map.update(names)
        total_data += size
        total_converted += converted
        print(f"{shard} {size} bytes ({count} tensors, {converted} converted)", flush=True)

    index["weight_map"] = new_map
    index.setdefault("metadata", {})["total_size"] = total_data
    with open(os.path.join(destination, "model.safetensors.index.json"), "w") as out:
        json.dump(index, out, indent=2)
        out.write("\n")

    if total_converted != 65:
        print(f"warning: converted {total_converted} tensors, expected 65 norm tensors",
              file=sys.stderr)
    print(f"converted {total_converted} norm tensors; new checkpoint at {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

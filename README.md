# SenseNova-Loop-9B-AWQ on Apple Metal — TensorFold native AWQ

A reproducible path for loading the **SenseNova-Loop-9B-AWQ** checkpoint through
[TensorFold](https://github.com/ashhart/TensorFold)'s native Metal AWQ engine on a
**16 GB Apple M4** — no MLX conversion, no GGUF conversion, no re-quantization.

This repository documents the four blockers that prevent the published checkpoint from
loading, the exact checkpoint surgery required, the one-line TensorFold memory patch,
and a verified, OpenAI-compatible serving setup.

```text
$ curl -s http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"sense-nova","messages":[{"role":"user","content":"What is 17 plus 25? Answer briefly."}],"max_tokens":160,"temperature":0}'

{"content":"42","finish_reason":"stop","usage":{"prompt_tokens":25,"completion_tokens":3,"total_tokens":28},
 "tensorfold":{"token_sha":"93def17bbf14","tokens_per_second":12.865990550714766,"prefill_seconds":0.882413667}}
```

**Status:** working on macOS 27.2.1 / Apple M4 / 16 GiB / Metal, TensorFold 1.3.7.
**License:** GPL-3.0. **Model weights are not included.**

---

## Contents

- [Why this repository exists](#why-this-repository-exists)
- [Verified environment](#verified-environment)
- [Architecture at a glance](#architecture-at-a-glance)
- [What had to change](#what-had-to-change)
- [Quick start](#quick-start)
- [Serving and testing](#serving-and-testing)
- [Repository layout](#repository-layout)
- [Limitations and non-goals](#limitations-and-non-goals)
- [Documentation](#documentation)
- [Credits](#credits)

---

## Why this repository exists

The published `SenseNova-Loop-9B-AWQ` checkpoint is not directly loadable by TensorFold
1.3.7, and the failure modes are misleading: some look like model corruption, others like
a broken GPU. Each one is a configuration or packing mismatch, not a bad model.

| # | Blocker | Error seen | Real cause |
|---|---------|-----------|------------|
| 1 | YaRN context mismatch | `static YaRN (factor > 1) is supported … without conflicting factors` | `factor: 2.0` with `max_position_embeddings: 262144` instead of `524288` |
| 2 | Quantized text embedding | `UnqualifiedQwenFormat` | engine requires `model.language_model.embed_tokens` in BF16; the published checkpoint keeps it AWQ-packed |
| 3 | FP32 RMSNorm tensors | `BadNativeTensor` | 65 RMSNorm tensors are F32; the engine's `checked()` requires BF16 |
| 4 | Hard-coded 8 GiB margin | `0.0 GiB remains beside the weights and an 8 GiB margin` | `prompt_memory.zig` reserves a fixed 8 GiB, which does not fit 7.12 GiB of weights on a 16 GiB machine |
| 5 | Wrong embedding nibble order | coherent-looking but nonsensical output | the special row-major INT4 embedding uses `[0,4,8,…,28]`, not AutoAWQ's interleaved GEMM order |

Once those are fixed, the model runs comfortably: **7.12 GiB of weights**, **9.12 GiB
reported memory floor** (with the original margin), **4096-token context**, **1 stream**,
**~12.9 tok/s** on an M4.

---

## Verified environment

| Component | Version / value |
|---|---|
| Machine | Mac mini, Apple **M4**, **16 GiB** unified memory |
| OS | macOS **27.2.1** |
| Backend | **Metal** (`Apple metal version 32023.922`) |
| TensorFold | **1.3.7** (`tensorfold-native`), source build with one-line patch |
| Zig | 0.17.0 (matches `.zig-version`) |
| Metal Toolchain | 27B47 |
| Model family | `sensenova_loop` (`Qwen3_5LoopForConditionalGeneration`) |
| Quantization | AWQ, 4-bit, group size 128, zero-point, GEMM |
| Weights on disk | 7.12 GiB (7,641,939,687 bytes) |

> The Homebrew binary at `/opt/homebrew/bin/tensorfold-native` is **not modified**.
> The memory patch is applied to a separate source build. See
> [docs/MODIFICATIONS.md](docs/MODIFICATIONS.md).

---

## Architecture at a glance

SenseNova-Loop is a hybrid-attention model with a **looped transformer block**. It has
32 physical layers but executes **56 logical layers**: layers 4–27 are run twice, the
first four and last four layers once.

```mermaid
flowchart TD
    T[Tokens] --> E[BF16 embedding<br/>248320 × 4096]
    E --> L0[Layers 0–3<br/>3 GDN + 1 GQA]
    L0 --> LOOP[Layers 4–27 × 2 passes<br/>18 GDN + 6 GQA per pass]
    LOOP --> L1[Layers 28–31<br/>3 GDN + 1 GQA]
    L1 --> N[RMSNorm]
    N --> H[LM head<br/>248320]
```

| Property | Value |
|---|---|
| Hidden size | 4096 |
| Physical layers | 32 |
| Logical layer executions | **56** (24 looped layers × 2 + 8 outer layers) |
| Gated DeltaNet (linear attention) | 24 physical → **42 logical** |
| GQA (full attention) | 8 physical → **14 logical** |
| GQA shape | 16 query heads, 4 KV heads, head dim 256, QK-norm, partial RoPE 0.25 |
| Gated DeltaNet shape | 16 key heads × 128, 32 value heads × 128, conv1d kernel 4 |
| MLP | SwiGLU, 4096 → 12288 → 4096 |
| mHC routing | layers 4–27, 2 streams, 20 iterations, learned 8×2H gates for attention and FFN |
| RoPE | YaRN, factor 2.0, 262144 → **524288** positions, θ = 10,000,000 |
| Vocabulary | 248320 |
| Vision tower | 27 layers × 1152, present but **unused** in this text-only setup |

Full details, including the exact layer schedule and the interaction between loop
iterations and KV growth, are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## What had to change

All changes are limited to the checkpoint copy and a separate TensorFold build. The
original checkpoint is preserved with backups.

| Change | Where | Why |
|---|---|---|
| `max_position_embeddings` 262144 → 524288 | `config.json` | YaRN factor 2 doubles the effective window |
| Dequantize `embed_tokens` row-major INT4 → BF16 | new `model-00004.safetensors`, index, config | engine rejects quantized text embeddings |
| Plain nibble shifts `[0,4,8,12,16,20,24,28]` | embedding builder | this embedding is row-major; AWQ GEMM uses `[0,16,4,20,8,24,12,28]` |
| 65 × RMSNorm F32 → BF16 | rebuilt shards 1–4 | native engine requires BF16 norms |
| `margin` 8 GiB → 1 GiB | `prompt_memory.zig` in a source build | hard-coded reserve does not fit 16 GiB |
| Keep `--no-thinking --no-drafts` | serve command | local `mtp/` shards do not match TensorFold's expected `mtp.safetensors` |

Nothing else is altered: all remaining tensors are copied byte-for-byte.

The step-by-step investigation — including the wrong turn with interleaved nibble shifts
and the exact LightLLM kernel that documents the correct layout — is in
[docs/MODIFICATIONS.md](docs/MODIFICATIONS.md).

---

## Quick start

### 0. Prerequisites

- Apple Silicon Mac with Metal, macOS with the Metal Toolchain installed
  (`xcodebuild -downloadComponent MetalToolchain`)
- TensorFold 1.3.7 source and Zig 0.17.0 (for the memory patch)
- Python 3 with `numpy`
- ~22 GB free disk for the original and corrected checkpoints

Place the published checkpoint at a path of your choice:

```bash
export BASE_MODEL=/path/to/SenseNova-Loop-9B-AWQ
```

### 1. Fix the config and the embedding

The script dequantizes the row-major INT4 embedding into BF16, writes a new shard,
removes the old packed tensors from the index, adds the module to
`modules_to_not_convert`, and optionally repairs the YaRN window.

```bash
python3 scripts/fix_sensenova_embed.py "$BASE_MODEL" --fix-yarn
```

Expected output:

```text
  4096/248320 rows
 ...
  248320/248320 rows
done: new shard model-00004.safetensors size 2034237568
```

Backups are created as `config.json.bak` and `model.safetensors.index.json.bak` if they
do not already exist.

### 2. Build the TensorFold-ready checkpoint

This creates a **new directory** (`...-AWQ-tf`), symlinks unchanged files, rewrites the
four shards, and converts the 65 RMSNorm tensors to BF16.

```bash
python3 scripts/build_sensenova_tf.py "$BASE_MODEL" "${BASE_MODEL}-tf"
```

Expected output:

```text
model-00001.safetensors 2138846912 bytes
model-00002.safetensors 2146456128 bytes
model-00003.safetensors 1301988064 bytes
model-00004.safetensors 2034237440 bytes
converted 65 norm tensors; new checkpoint at /path/to/SenseNova-Loop-9B-AWQ-tf
```

### 3. Validate the tensors

```bash
python3 scripts/check_sensenova_tensors.py "${BASE_MODEL}-tf"
```

Expected result:

```text
expected 925 actual 1262 missing 0 bad 0 extra 334
```

The 334 extras are mostly vision-tower and loop-gate tensors. They are unused by the
text-only path and are harmless.

### 4. Build TensorFold with the reduced memory margin

```bash
export TENSORFOLD_SRC=/path/to/TensorFold-1.3.7
scripts/patch-tensorfold.sh "$TENSORFOLD_SRC"
scripts/build-tensorfold-custom.sh "$TENSORFOLD_SRC" /path/to/zig-0.17.0/zig
```

The patched binary ends up at:

```text
$TENSORFOLD_SRC/zig-out/native/bin/tensorfold-native
```

Verify it is a separate binary and that Homebrew is untouched:

```bash
cmp -s "$TENSORFOLD_SRC/zig-out/native/bin/tensorfold-native" /opt/homebrew/bin/tensorfold-native \
  && echo "same" || echo "different (expected)"
```

---

## Serving and testing

```bash
MODEL="${BASE_MODEL}-tf" \
TENSORFOLD_BIN="$TENSORFOLD_SRC/zig-out/native/bin/tensorfold-native" \
scripts/serve.sh
```

Equivalent command:

```bash
TF_Q27_KV_GROW=2048 \
  /path/to/TensorFold-1.3.7/zig-out/native/bin/tensorfold-native \
  serve /path/to/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 4096 --parallel 1 --no-thinking --no-drafts
```

Then:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
scripts/test-chat.sh
```

If you see `connection refused`, the server never started — almost always the memory
admission check. Read the error, not the HTTP client. See
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

---

## Repository layout

```text
.
├── README.md
├── LICENSE                      GPL-3.0
├── docs/
│   ├── ARCHITECTURE.md          model topology, loop schedule, attention design
│   ├── MODIFICATIONS.md         full investigation and rationale
│   ├── TROUBLESHOOTING.md       error → cause → fix
│   └── journal.ro.md            original Romanian engineering journal (source)
├── patches/
│   └── tensorfold-1.3.7-memory-margin.patch
└── scripts/
    ├── fix_sensenova_embed.py   row-major INT4 embedding → BF16
    ├── build_sensenova_tf.py    checkpoint rebuild + F32→BF16 norms
    ├── check_sensenova_tensors.py
    ├── patch-tensorfold.sh
    ├── build-tensorfold-custom.sh
    ├── serve.sh
    └── test-chat.sh
```

No model weights, logs, or binaries are tracked.

---

## Limitations and non-goals

- **Text only.** `--vision` is intentionally not enabled. The vision tower is present in
  the checkpoint but outside the scope of this setup.
- **No MTP / speculative drafts.** The local `mtp/` directory uses a different layout
  than TensorFold's expected `mtp.safetensors`. `--no-drafts` is required.
- **Single stream, 4096 context.** This is the stable configuration for 16 GiB. The
  1 GiB margin still leaves room for macOS; do not raise context until you measure.
- **No MLX or GGUF path.** The whole point is the native Metal AWQ lane.
- **No re-quantization.** Every non-norm tensor is preserved bit-for-bit.
- **Not an upstream patch.** The TensorFold change is local and minimal; the Homebrew
  installation remains clean.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — what the model actually executes.
- [docs/MODIFICATIONS.md](docs/MODIFICATIONS.md) — every change, with diffs and evidence.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — symptom-first debugging.
- [docs/journal.ro.md](docs/journal.ro.md) — the original Romanian journal, preserved
  verbatim as primary source material.

## Credits

- [TensorFold](https://github.com/ashhart/TensorFold) by ashhart — the native Metal
  inference engine, including the `sensenova_loop` family and AWQ kernels.
- [LightLLM PR #1747](https://github.com/ModelTC/LightLLM/pull/1747) — documents the
  row-major INT4 embedding kernel used by SenseNova Loop and the `(q - z) * scale`
  dequantization formula.
- SenseNova Loop model authors for the checkpoint and architecture.

This repository is independent documentation and tooling. It is not affiliated with or
endorsed by the TensorFold or SenseNova maintainers.

## License

GPL-3.0. See [LICENSE](LICENSE).

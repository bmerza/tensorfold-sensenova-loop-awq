# Architecture

This document describes what the checkpoint actually executes, with the numbers that
matter for a Metal inference engine. Values come from the checkpoint's `config.json`,
`loop_config.json`, and the model authors' architecture notes. Where TensorFold sees a
different number than the model card, the difference is called out.

## Identity

| Property | Value |
|---|---|
| Architecture class | `Qwen3_5LoopForConditionalGeneration` |
| Model type | `sensenova_loop` |
| Base model | `sensenova/SenseNova-Loop-9B` |
| Parameters | ~9B distinct, ~14.6B inference-equivalent (weights shared by the loop) |
| Input / output | text and images / text |
| Context length (model) | 512K tokens |
| Weight precision | BF16 backbone, FP32 mHC routing, AWQ 4-bit for linear layers |
| Vision tower | 27 layers, hidden 1152, intermediate 4304, output 4096 |

The vision tower is present in the checkpoint but unused here: the server is started
without `--vision`.

## The looped decoder

The decoder is not a plain 32-layer stack. It has 32 **distinct** layers whose middle
block is executed twice with shared weights:

```
layers 0–3      once        (4 executions)
layers 4–27     twice       (24 × 2 = 48 executions)
layers 28–31    once        (4 executions)
                            ─────────────────
                            56 layer executions
```

`loop_config.json`:

```json
{"start": 4, "end": 28, "counts": [2], "eval_count": 2, "use_gate": false}
```

If `B` is the looped block, the forward pass is `B(B(h))`. The first pass produces the
input to the second pass. This is why memory bandwidth scales with 56 layers while the
weight footprint stays at 32 layers.

The loop boundaries align with complete four-layer attention groups, so both passes see
the same pattern; there is no mid-group switch between attention types.

## Layer schedule

The full-attention layers are at indices `3, 7, 11, 15, 19, 23, 27, 31`. Every group of
four layers is `linear, linear, linear, full`. Layers 4–27 contain 18 linear and 6 full
layers; layers 0–3 and 28–31 contain 6 linear and 2 full.

| Segment | Physical | Logical |
|---|---:|---:|
| Layers 0–3 (once) | 3 linear + 1 full | 3 + 1 |
| Layers 4–27 (twice) | 18 linear + 6 full | 36 + 12 |
| Layers 28–31 (once) | 3 linear + 1 full | 3 + 1 |
| **Total** | **24 linear + 8 full = 32** | **42 linear + 14 full = 56** |

This is where the commonly quoted **42 Gated DeltaNet / 14 GQA executions** comes from.

## Attention designs

### Full attention (GQA)

| Property | Value |
|---|---|
| Query heads | 16 |
| KV heads | 4 |
| Head dim | 256 |
| QK RMSNorm | yes (`q_norm`, `k_norm`, per head dim) |
| RoPE | partial rotary factor 0.25, YaRN factor 2.0 |

The 4:1 query-to-KV ratio keeps the KV cache small. At the 4096-token context used here
the cache is modest; the 16 GiB constraint is dominated by weights and the engine's
reserved margin, not by KV.

### Linear attention (Gated DeltaNet)

The linear layers are gated delta-rule layers with a short causal convolution. The
tensor names are the contract the engine expects:

```text
linear_attn.in_proj_qkv   [2*16*128 + 32*128 = 8192, 4096]
linear_attn.in_proj_z     [32*128 = 4096, 4096]
linear_attn.in_proj_b     [32, 4096]
linear_attn.in_proj_a     [32, 4096]
linear_attn.out_proj      [4096, 32*128]
linear_attn.conv1d.weight [8192, 1, 4]
linear_attn.A_log         [32]      F32
linear_attn.dt_bias       [32]      F32
linear_attn.norm.weight   [128]     BF16
```

Key/value geometry: 16 key heads × 128 = 2048, 32 value heads × 128 = 4096. The packed
QKV projection is `2 × 2048 + 4096 = 8192` wide. The output projection consumes the
value width 4096. This asymmetric key/value head count is deliberate and is the most
common source of hand-written shape errors.

The recurrent state is per value head, so concurrency and context length interact with
linear-layer state differently than with GQA KV. TensorFold sizes its streams from the
engine's own admission model; do not estimate it from parameter count alone.

## MLP

Standard SwiGLU:

```text
gate_proj [12288, 4096]
up_proj   [12288, 4096]
down_proj [4096, 12288]
```

## Two-stream mHC

Within the looped block (layers 4–27), **manifold-constrained hyper-connections (mHC)**
carry two residual streams in parallel. Each looped layer reads from both streams,
applies attention or FFN work, and writes back with a learned routing map. The map is
constrained by row/column normalization (Sinkhorn) for 20 iterations.

Checkpoint parameters, per looped layer:

```text
mhc_attn.weight [8, 8192]  F32
mhc_attn.bias   [8]        F32
mhc_ffn.weight  [8, 8192]  F32
mhc_ffn.bias    [8]        F32
```

`config.json`:

```json
"mhc": {"start": 4, "end": 28, "streams": 2, "iterations": 20,
        "fixed_identity": false, "pre_scale": 1.0}
```

Two details matter for inference:

1. The 20 Sinkhorn iterations are **internal to mHC**, separate from the two loop passes.
2. The mHC tensors are intentionally FP32. A converter that "helpfully" casts everything
   to BF16 can change routing behavior; the builder in this repository leaves them
   untouched.

The two streams also mean the residual width inside the loop is `2 × 4096`; the
`[8, 8192]` mixing matrices are the concrete evidence of that.

## Position encoding and the YaRN fix

`text_config.rope_parameters` as published:

```json
{
  "rope_type": "yarn",
  "factor": 2.0,
  "original_max_position_embeddings": 262144,
  "rope_theta": 10000000,
  "partial_rotary_factor": 0.25,
  "mrope_interleaved": true,
  "mrope_section": [11, 11, 10]
}
```

The effective window of a YaRN rope is the original window multiplied by the factor:

```
262144 × 2 = 524288
```

The published config left `text_config.max_position_embeddings` at `262144`, which is
internally inconsistent and makes TensorFold reject the checkpoint before loading any
weights. The corrected value is `524288`.

`mrope_section` describes an interleaved multimodal RoPE split. For text-only serving,
the three sections still apply as configured; the engine handles the text positions.
The partial rotary factor 0.25 means only 64 of the 256 head dimensions are rotated in
the full-attention layers.

## Quantization layout

`quantization_config`:

```json
{
  "quant_method": "awq",
  "bits": 4,
  "group_size": 128,
  "zero_point": true,
  "version": "gemm",
  "lm_head": true,
  "modules_to_not_convert": ["model.visual", "in_proj_a", "in_proj_b",
                             "mhc_attn", "mhc_ffn",
                             "model.language_model.embed_tokens"],
  "embedding": {"bits": 4, "group_size": 128, "layout": "row_major",
                "zero_point": true}
}
```

Two different packing conventions coexist in this checkpoint:

| Tensor class | Layout | Nibble order |
|---|---|---|
| AWQ GEMM projections | `version: gemm` | interleaved `[0,16,4,20,8,24,12,28]` |
| Text embedding | `layout: row_major` | plain `[0,4,8,12,16,20,24,28]` |

For a GEMM projection the packed tensors have shapes:

```text
qweight [in_features, out_features/8]  uint32
qzeros  [in_features/128, out_features/8]  uint32
scales  [in_features/128, out_features]  float16
```

For the row-major embedding they are transposed relative to that convention:

```text
qweight [248320, 512]   uint32   (rows, hidden/8)
qzeros  [248320, 4]     uint32   (rows, hidden/group/8)
scales  [248320, 32]    float16  (rows, hidden/group)
```

Dequantization for the embedding:

```
for each row r and column c:
    q = nibble(qweight[r, c/8], shift = (c % 8) * 4)
    z = nibble(qzeros[r, c/128/8], shift = ((c/128) % 8) * 4)
    w[r, c] = (q - z) * scales[r, c/128]
```

Using the interleaved GEMM order here does not crash. It produces plausible-looking
statistics and garbage text, which is why this was the last bug found rather than the
first. See [MODIFICATIONS.md](MODIFICATIONS.md) for the full story.

`lm_head` stays AWQ-packed (`lm_head: true`), and its separate output permutation is an
engine concern. Only the embedding is special-cased in this repository.

## Memory profile

TensorFold's view of the corrected checkpoint:

```text
family: SenseNova Loop (sensenova_loop)
format: full precision
weights: 7.12 GiB (7641939687 bytes)
memory floor: 9.12 GiB (weights plus a 2.00 GiB runtime margin)
```

Why 7.12 GiB when the model card quotes ~4.9 GB for 4-bit weights?

- the text embedding is dequantized to BF16: `248320 × 4096 × 2 = 2.03 GB`;
- the 65 RMSNorm tensors are BF16;
- mHC tensors and `A_log` / `dt_bias` remain FP32;
- AWQ linear weights are 4-bit with FP16 scales and packed zeros;
- the vision tower is still on disk and still counted by size-based tooling, although it
  is not executed in text-only mode.

The original engine adds a fixed **8 GiB** runtime margin before admitting a model. On a
16 GiB Mac with ~10.7 GiB of recommended Metal working set, `7.12 + 8 + stream > 10.7`
admits nothing, not even a single 4096-token stream. The local patch reduces the margin
to 1 GiB; the server then starts with `--context 4096 --parallel 1`. The math and the
patch are in [MODIFICATIONS.md](MODIFICATIONS.md).

## What TensorFold requires

The native engine is strict about a small set of invariants:

- text embedding as a BF16 `weight` tensor, not AWQ-packed;
- RMSNorm weights in BF16;
- YaRN factor and declared maximum positions consistent;
- no unexpected dtype substitutions for the tensors it validates.

It is permissive about extra tensors: the corrected checkpoint validates as
`expected 925 actual 1262 missing 0 bad 0 extra 334`. The extras are primarily vision
and loop-gate tensors that the text path does not touch.

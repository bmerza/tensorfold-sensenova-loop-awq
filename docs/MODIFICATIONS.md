# Modifications and rationale

This is the engineering log behind the repository: what failed, what the failure actually
meant, what was changed, and how each change was verified. It is deliberately more
detailed than the README because most of these failures produce misleading symptoms.

The short version:

| Step | Symptom | Actual cause | Fix |
|---|---|---|---|
| 0 | YaRN conflict | inconsistent declared context | `max_position_embeddings = 524288` |
| 1 | `UnqualifiedQwenFormat` | packed text embedding | dequantize to BF16, exclude from AWQ |
| 2 | `BadNativeTensor` | FP32 RMSNorm | convert 65 norms to BF16 |
| 3 | memory admission refusal | hard-coded 8 GiB margin | patch to 1 GiB in a separate build |
| 4 | gibberish text | wrong nibble order for embedding | plain row-major shifts |
| 5 | coherent output | — | verified `42` |

All work was done on a copy. The published checkpoint keeps `.bak` files; the corrected
checkpoint is a separate directory; the Homebrew binary is never replaced.

---

## 0. Baseline

Environment:

- Mac mini, Apple M4, 16 GiB unified memory, macOS 27.2.1, Metal
- TensorFold `1.3.7` from Homebrew at `/opt/homebrew/bin/tensorfold-native`
- source checkpoint `/Volumes/LLM/models/tenserfold/SenseNova-Loop-9B-AWQ`
- `TF_Q27_KV_GROW=2048`

The `sensenova_loop` family in 1.3.7 supports `awq`, `bf16`, and MLX q4/q5/q6/q8. This
project uses the native AWQ lane only. The model is served from a local directory, not
through `tensorfold pull`, because it is not in the Hugging Face cache.

Initial serving was intentionally conservative: text only, no `--vision`, no draft/MTP.

---

## 1. YaRN context mismatch

Initial attempt (context 8192) failed before loading weights:

```text
--rope-yarn / rope_parameters: static YaRN (factor > 1) is supported on looped
SenseNova checkpoints without conflicting factors
```

The config contained:

```json
"rope_type": "yarn",
"factor": 2.0,
"original_max_position_embeddings": 262144
```

but also:

```json
"text_config": {
  "max_position_embeddings": 262144
}
```

For a static YaRN factor of 2, the declared maximum must be the original window times the
factor: `262144 × 2 = 524288`. The checkpoint was internally inconsistent.

**Change** in `config.json`:

```diff
@@
-    "max_position_embeddings": 262144,
+    "max_position_embeddings": 524288,
```

Only this field was changed. `original_max_position_embeddings` and `factor` already
described the intended behavior correctly.

Backup: `config.json.bak`.

---

## 2. `UnqualifiedQwenFormat`: packed text embedding

Next failure:

```text
tensorfold: the native SenseNova engine cannot load .../SenseNova-Loop-9B-AWQ
(UnqualifiedQwenFormat)
```

TensorFold 1.3.7 source (`zig/src/families/qwen27/widths.zig`) contains:

```zig
if (ac.isQuantized("model.language_model.embed_tokens")) return error.UnqualifiedQwenFormat;
```

The engine requires the text embedding to be a plain BF16 `weight` tensor. The official
TensorFold recipe for SenseNova Loop says the AWQ export must keep
`model.language_model.embed_tokens` in `modules_to_not_convert`. The published checkpoint
did not: it shipped `qweight`, `qzeros`, and `scales` for the embedding.

This is not a TensorFold limitation in practice. A 248320 × 4096 embedding is a lookup
table, not a GEMM; dequantizing it costs 2.03 GB but removes an entire special case from
the engine.

**Change:** dequantize the embedding to BF16 with
[`scripts/fix_sensenova_embed.py`](../scripts/fix_sensenova_embed.py).

The published embedding is not standard AWQ GEMM layout. It is declared as:

```json
"embedding": {"bits": 4, "group_size": 128, "layout": "row_major", "zero_point": true}
```

with packed tensors:

```text
qweight [248320, 512]   uint32
qzeros  [248320, 4]     uint32
scales  [248320, 32]    float16
```

The script:

1. locates the shard containing the embedding from the index;
2. reads and unpacks the three tensors;
3. reconstructs row-major INT4 with plain shifts `[0,4,8,12,16,20,24,28]` and signed
   `(q - z) * scale`;
4. rounds to BF16 with round-to-nearest-even;
5. writes `model.language_model.embed_tokens.weight` (`[248320, 4096]`, BF16) to a new
   shard;
6. removes the three packed entries from `weight_map` and adds the new tensor;
7. recomputes `metadata.total_size`;
8. adds the module to `quantization_config.modules_to_not_convert`.

Backups: `config.json.bak`, `model.safetensors.index.json.bak`.

### The nibble-order trap

The first version used the interleaved AutoAWQ GEMM order:

```python
SHIFTS = [0, 16, 4, 20, 8, 24, 12, 28]   # wrong for this embedding
```

That is correct for AWQ GEMM projections but wrong for the row-major embedding. The
correct kernel is documented by
[LightLLM PR #1747](https://github.com/ModelTC/LightLLM/pull/1747), in
`lightllm/models/sensenova_loop/triton_kernel/awq.py`: it uses `((dims % 8) * 4)`, i.e.

```python
SHIFTS = [0, 4, 8, 12, 16, 20, 24, 28]   # correct for row_major embedding
```

and decompresses zeros the same way. The reference test uses:

```python
value = (quantized - zero) * scale
```

with no `[0,4,1,5,2,6,3,7]` permutation. That permutation belongs to `lm_head`, not to the
embedding.

Why this was hard to find: both orders unpack 32 bits into eight 4-bit values. The wrong
order yields rows with plausible means and variances, so nothing looks corrupt. The model
still produces fluent-looking token soup, e.g.:

```json
{"content":"ieee太长ilent发出一条retkin近平cecitutlíaut花草_impl树人机髀igasxitokinQualifiedNameekylllund返过icipants...","finish_reason":"length"}
```

The fix was purely the shift table. The script also uses `int16` for `q - z` so that
negative differences cannot underflow.

Result after correcting the order:

```json
{"content":"42","finish_reason":"stop",
 "usage":{"prompt_tokens":25,"completion_tokens":3,"total_tokens":28},
 "tensorfold":{"token_sha":"93def17bbf14","tokens_per_second":12.865990550714766,
               "prefill_seconds":0.882413667}}
```

---

## 3. `BadNativeTensor`: FP32 RMSNorm

Next failure:

```text
tensorfold: the native SenseNova engine cannot load .../SenseNova-Loop-9B-AWQ
(BadNativeTensor)
```

A validator was written to compare every tensor the engine expects against the
checkpoint. It derives shapes from `config.json` and reproduces the engine's AWQ and
attention layout rules.

First result:

```text
expected 925 actual 1262 missing 0 bad 65 extra 334
MISMATCH expected model.language_model.norm.weight ('BF16', [4096]) got ('F32', [4096])
MISMATCH expected model.language_model.layers.0.input_layernorm.weight ('BF16', [4096]) got ('F32', [4096])
...
```

The 65 offending tensors:

- `model.language_model.norm.weight` (1)
- per-layer `input_layernorm.weight` (32)
- per-layer `post_attention_layernorm.weight` (32)

The engine's `checked()` in `loop.zig` requires BF16. A dedicated converter rewrites the
four shards and converts only these tensors, using round-to-nearest-even:

```python
u = a.view("<u4")
u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
bf16 = u.astype("<u2")
```

Everything else is copied byte-for-byte. The output is a **new** directory so the original
checkpoint remains usable for comparison:

```text
model-00001.safetensors 2138846912 bytes
model-00002.safetensors 2146456128 bytes
model-00003.safetensors 1301988064 bytes
model-00004.safetensors 2034237440 bytes
converted 65 norm tensors; new checkpoint at .../SenseNova-Loop-9B-AWQ-tf
```

Validator on the new directory:

```text
expected 925 actual 1262 missing 0 bad 0 extra 334
EXTRA model.language_model.loop_gate.logits
EXTRA model.visual.merger.linear_fc1.bias
...
```

The 334 extras are vision and loop-gate tensors. They are not consumed by the text-only
path and do not affect validation. `tensorfold info` reports:

```text
family: SenseNova Loop (sensenova_loop)
format: full precision
weights: 7.12 GiB (7641939687 bytes)
memory floor: 9.12 GiB (weights plus a 2.00 GiB runtime margin)
```

### Audit note

An early validation run appeared to still report `bad 65` because a `sed` command did not
replace the hard-coded path (the pattern used single quotes incorrectly). This was a test
harness error, not a checkpoint error. Always print the path the validator actually read.

---

## 4. Memory admission: the 8 GiB margin

Serving the corrected checkpoint failed with context 8192 and default parallelism:

```text
tensorfold: --parallel 8 needs 8.4 GiB for its streams and 512-row prompt scratch at a
8192-token context; 0.0 GiB remains beside the weights and an 8 GiB margin: no
wired-limit raise fits one stream and leaves 4 GiB of this Mac's 16.0 GiB of RAM to the
system: lower --context
```

Reducing context and parallelism:

```text
tensorfold: --parallel 1 needs 2.1 GiB for its streams and 512-row prompt scratch at a
4096-token context; 0.0 GiB remains beside the weights and an 8 GiB margin: no
wired-limit raise fits one stream and leaves 4 GiB of this Mac's 16.0 GiB of RAM to the
system: lower --context
```

`TENSORFOLD_MEMORY_RESERVE_GIB=2` changed nothing. The margin is a compile-time constant,
not an environment variable.

Source, `zig/src/families/qwen27/prompt_memory.zig`:

```zig
pub const margin: usize = 8 << 30;
/// RAM a suggested wired limit leaves outside the GPU for macOS and other processes.
const floor: usize = 4 << 30;

pub fn room(real: usize, used: usize, cap: ?[]const u8) !usize {
    return (try workingSet(real, cap)) -| used -| margin;
}

pub fn wiredRaise(used: usize, need: usize, ram: usize) ?usize {
    const total = used +| need +| margin;
    const mb = std.math.divCeil(usize, total, 1 << 20) catch unreachable;
    return if (mb *| (1 << 20) <= ram -| floor) mb else null;
}
```

On this Mac, Metal reports `recommendedMaxWorkingSetSize ≈ 10.7 GiB`:

```
7.12 GiB weights + 8 GiB margin + 2.1 GiB stream > 10.7 GiB  →  null  →  refusal
```

No CLI combination fixes this. `--context 2048` would still pay the same fixed margin.

**Change** in a temporary source tree, one line:

```diff
--- a/zig/src/families/qwen27/prompt_memory.zig
+++ b/zig/src/families/qwen27/prompt_memory.zig
@@
-pub const margin: usize = 8 << 30;
+pub const margin: usize = 1 << 30;
```

The installed Homebrew binary is untouched. The custom binary is built separately and
invoked by absolute path.

### Build

TensorFold 1.3.7 pins Zig in `.zig-version`: **0.17.0**. The first build failed for an
unrelated reason:

```text
error: cannot execute tool 'metal' due to missing Metal Toolchain;
use: xcodebuild -downloadComponent MetalToolchain
```

After `xcodebuild -downloadComponent MetalToolchain` (installed 27B47), the build
succeeded:

```bash
cd TensorFold-1.3.7
/path/to/zig build native -Dcpu=apple_m1
```

Result:

```text
TensorFold-1.3.7/zig-out/native/bin/tensorfold-native
```

Sanity check that it is a distinct binary:

```bash
cmp TensorFold-1.3.7/zig-out/native/bin/tensorfold-native /opt/homebrew/bin/tensorfold-native
# exit code 1 = files differ, as expected
```

`TF_Q27_KV_GROW=2048` remains a valid setting and was not the cause of any failure.

---

## 5. Final serving configuration

```bash
TF_Q27_KV_GROW=2048 \
  TensorFold-1.3.7/zig-out/native/bin/tensorfold-native \
  serve /path/to/SenseNova-Loop-9B-AWQ-tf \
  --name sense-nova --context 4096 --parallel 1 --no-thinking --no-drafts
```

Why each flag:

- `--context 4096` — stable fit on 16 GiB with the 1 GiB margin.
- `--parallel 1` — one request stream; avoids multiplying activation scratch.
- `--no-thinking` — deliberate low-latency serving; thinking mode is supported by the
  model but not needed for validation.
- `--no-drafts` — the local `mtp/` directory is a directory of shards, not the single
  `mtp.safetensors` layout TensorFold expects. Enabling drafts without converting it
  would fail at startup.
- no `--vision` — the vision tower exists but is out of scope.

`TF_Q27_KV_GROW=2048` controls KV growth granularity; it is unrelated to the memory
admission bug.

---

## 6. Exact on-disk changes

### 6.1 Original checkpoint `config.json`

```diff
@@
-    "max_position_embeddings": 262144,
+    "max_position_embeddings": 524288,
@@
       "in_proj_a",
       "in_proj_b",
       "mhc_attn",
-      "mhc_ffn"
+      "mhc_ffn",
+      "model.language_model.embed_tokens"
     ],
```

### 6.2 `model.safetensors.index.json`

- removed `model.language_model.embed_tokens.qweight`, `.qzeros`, `.scales`
- added `model.language_model.embed_tokens.weight` → `model-00004.safetensors`
- recomputed `metadata.total_size` from actual shard data lengths

### 6.3 `model-00004.safetensors`

A new shard containing exactly one tensor:

```text
model.language_model.embed_tokens.weight   BF16   [248320, 4096]
2,034,237,440 bytes of data (~2,034,237,568 bytes with header)
```

The values are the row-major reconstruction with plain shifts and
`(q - z) * scale`, rounded to BF16.

### 6.4 Corrected directory `SenseNova-Loop-9B-AWQ-tf/`

Not an overwrite:

- unchanged files (config, tokenizer, processor, `mtp/`, README, assets) are symlinks to
  the original directory;
- `model-00001..00004.safetensors` are real, rebuilt files;
- 65 RMSNorm tensors are BF16;
- `model.safetensors.index.json` has the same `weight_map` structure with updated shard
  assignments, offsets, and total size.

### 6.5 TensorFold source

Only `prompt_memory.zig` differs. A reproducible patch is in
[`patches/tensorfold-1.3.7-memory-margin.patch`](../patches/tensorfold-1.3.7-memory-margin.patch).

---

## 7. Verification checklist

```bash
# tensor expectations
python3 scripts/check_sensenova_tensors.py /path/to/SenseNova-Loop-9B-AWQ-tf
# expected 925 actual 1262 missing 0 bad 0 extra 334

# model info
tensorfold info /path/to/SenseNova-Loop-9B-AWQ-tf

# server up
curl -fsS http://127.0.0.1:8080/v1/models

# correctness smoke test
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sense-nova","messages":[{"role":"user","content":"What is 17 plus 25? Answer briefly."}],"max_tokens":160,"temperature":0}'
```

Final observed state:

- validator: `missing 0 bad 0`
- `/v1/models` returns `sense-nova`
- long-form answer to `What is 17 plus 25?` is coherent (token SHA `86fe71f97d2c`)
- short answer is exactly `42`, `finish_reason: stop`, token SHA `93def17bbf14`,
  ~12.87 tok/s
- Homebrew binary unmodified
- custom source has `margin = 1 << 30`

---

## 8. Things not to do

- Do not overwrite `config.json.bak` or `model.safetensors.index.json.bak`.
- Do not retry `tensorfold pull`; the model is local and already transformed.
- Do not enable `--vision` or MTP drafts without converting `mtp/` to the expected
  single-file layout.
- Do not apply the interleaved AWQ nibble order to the embedding.
- Do not replace `/opt/homebrew/bin/tensorfold-native`; keep the custom build separate.
- Do not assume a `connection refused` means the server crashed after binding. In this
  project it meant the server refused to start because of memory admission.

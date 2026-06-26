# Technical Spec — ropeyGPT

**Status:** Draft
**Companion to:** `docs/PRD.md`
**Baseline:** `train.py` (`MicroGPT`, learned-absolute positions)
**Last updated:** 2026-06-26

---

## 1. Scope

This spec describes the implementation of a RoPE-based micro-LLM that is a drop-in
sibling of `MicroGPT`. It changes the positional encoding and the attention inner
loop, and adds variant/knob plumbing. Everything else (data pipeline, tokenizer,
training loop, benchwarmer I/O) is inherited from `train.py` with minimal change.

---

## 2. Architecture overview

```
tokens ─▶ token_embedding ─▶ [ Block × n_layer ] ─▶ ln_f ─▶ lm_head ─▶ logits
                                  │
                                  ├─ pre-norm
                                  ├─ MultiHeadAttention   ← RoPE applied to Q,K here
                                  └─ FeedForward (GELU 4×)
```

Key difference vs baseline: **no `position_embedding_table`**. Positional
information enters only through rotation of Q and K inside each attention head.

### 2.1 Config (module globals / hyperparameters)

| Name | Default | Source | Notes |
|---|---|---|---|
| `n_embd` | 128 | global | d_model; held constant vs baseline |
| `n_head` | 4 | global | head_dim = n_embd / n_head = 32 |
| `n_layer` | 4 | global | |
| `block_size` | 128 | global / `max_seq_len` | training context |
| `dropout` | 0.1 | global | |
| `variant` | `"rope"` | hyperparameters | `rope` \| `learned` |
| `rope_theta` | 10000.0 | hyperparameters | RoPE base frequency |
| `rotary_pct` | 1.0 | hyperparameters | fraction of head_dim rotated |
| `eval_block_size` | = `block_size` | hyperparameters | for train-short/eval-long |

> **Constraint:** `head_dim` must be even (required by rotate-half). With
> `rotary_pct < 1.0`, the rotated sub-dimension (`round(head_dim * rotary_pct)`)
> must also be even.

---

## 3. RoPE design

### 3.1 Convention

Use the **rotate-half** formulation (GPT-NeoX / HF Llama style):

```
x            = [x1 ; x2]                 # split head_dim in two halves
rotate_half  = [-x2 ; x1]
x_roped      = x * cos + rotate_half(x) * sin
```

with frequencies

```
inv_freq[i] = 1 / (theta ^ (2i / head_dim)),   i = 0 .. head_dim/2 - 1
freqs       = outer(positions, inv_freq)        # [T, head_dim/2]
emb         = concat(freqs, freqs)              # [T, head_dim]
cos, sin    = emb.cos(), emb.sin()              # [T, head_dim]
```

### 3.2 Cache construction

- Build `(cos, sin)` once per forward for the **actual sequence length** being
  processed (`T`), not hardcoded to `block_size`. This is what enables eval-long.
- Caching strategy: compute on the fly from `torch.arange(T)`. At micro scale the
  cost is negligible and it avoids stale-buffer bugs across train/eval/generate.
- `positions` are absolute indices `0..T-1` for a contiguous window. During
  autoregressive `generate`, positions must continue increasing with the full
  running sequence length — **not** reset by a `block_size` crop.

### 3.3 Helper signatures

```python
def build_rope_cache(seq_len: int, head_dim: int, theta: float, device) -> tuple[Tensor, Tensor]:
    """Returns (cos, sin), each [seq_len, head_dim]."""

def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: [B, T, head_dim] -> rotated [B, T, head_dim]. Slices cos/sin to T."""
```

### 3.4 Partial rotary (`rotary_pct < 1.0`)

Split each head's channels: rotate the first `rot = round(head_dim * rotary_pct)`
(rounded to even), pass the remaining `head_dim - rot` channels through unrotated,
then concatenate before the attention score. `rope_theta` applies to the rotated
slice only.

---

## 4. Module-level changes vs `train.py`

### 4.1 `Head`

- Add `apply_rotary` to `q` and `k` after the linear projections and before the
  score `q @ k.transpose(-2, -1)`.
- `cos`/`sin` are passed into `forward(x, cos, sin)` (threaded from the top-level
  model forward) so all heads share one cache.
- `v` is **not** rotated.
- The causal `tril` mask remains, but must be sized to the runtime `T` (already
  sliced `self.tril[:T, :T]`); for `T > block_size` (eval-long) the registered
  buffer must be built at the max eval length, or the mask generated dynamically.

### 4.2 `MultiHeadAttention` / `Block`

- Thread `cos`/`sin` through `forward`. No other change.

### 4.3 `MicroGPT` → `RopeyGPT`

- Remove `self.position_embedding_table` and the `tok_emb + pos_emb` add; `x =
  tok_emb` directly.
- In `forward`, build `(cos, sin)` for the current `T` (head_dim resolution) and
  pass down through `blocks`. Because `nn.Sequential` can't take extra args, change
  `self.blocks` to an `nn.ModuleList` and loop, passing `cos`/`sin`.
- `generate`: drop the unconditional `idx[:, -block_size:]` crop when running the
  extrapolation experiment, or make the crop length configurable via
  `eval_block_size`. Positions must reflect true absolute index.

### 4.4 `variant == "learned"`

For an apples-to-apples control inside the same file, `learned` reproduces the
baseline (position table, no rotation). This lets a single codebase emit both arms
of the core experiment.

---

## 5. Benchwarmer integration

Inherits the existing `run_benchwarmer()` flow. Deltas:

### 5.1 Hyperparameter parsing

Extend the existing block that maps `hparams` → globals:

```python
variant         = str(hparams.get("variant", "rope"))
rope_theta      = float(hparams.get("rope_theta", 10000.0))
rotary_pct      = float(hparams.get("rotary_pct", 1.0))
eval_block_size = int(hparams.get("eval_block_size", block_size))
```

### 5.2 `architecture` block

- `name`: `"ropeygpt"` (or `f"ropeygpt-{variant}"`).
- `tokenizer`: `{"name": "char", "vocab_size": vocab_size}` (unchanged).
- `layers`: embedding + `n_layer × transformer_block` + lm_head (unchanged).
- `n_layers`, `d_model`: unchanged (drive FLOPs estimate).
- `total_params`: computed post-init. **Expect slightly fewer params than baseline**
  (no position table); report as-is.

### 5.3 Eval logprobs (length-extrapolation aware)

- Reuse the baseline sliding-window scoring, but window with `eval_block_size`
  instead of `block_size`.
- Per-token `byte_len = len(itos[token_id].encode("utf-8"))`; special tokens → 0.
  (Char tokenizer has no specials, so every token contributes its UTF-8 length.)
- Must satisfy byte-coverage ±0.5% — unchanged from baseline since tokenization is
  identical.

### 5.4 Output contract

`bench_output.json` identical in shape to baseline: `schema_version`, `run_id`,
`status`, `architecture`, `training`, `inference`. No derived metrics. Same
graceful-failure path (`status: "failed"`, traceback to stderr, nonzero exit).

---

## 6. Standalone path

Preserve `run_standalone()` for local debugging (reads `data/input.txt`, prints
loss + a sample generation). Wire the same `variant`/RoPE config via module globals
so local runs match bench runs.

---

## 7. Test & validation plan

| Check | How |
|---|---|
| Contract validity | `benchwarmer validate . --mode both --timeout 120` |
| RoPE shape correctness | unit: `apply_rotary` preserves shape; rotation of position 0 ≈ identity (sin=0) |
| Relative-position property | unit: score between positions depends on offset, not absolute index |
| Byte coverage | assert `sum(byte_len)` within ±0.5% of `len(eval.txt.encode())` |
| Extrapolation runs | `eval_block_size > block_size` runs without index errors |
| Determinism | same `seed` → identical loss trajectory |
| Param accounting | RoPE `total_params` == baseline minus `block_size*n_embd` |

---

## 8. Edge cases

- **Odd `head_dim`** → reject at init with a clear error.
- **`rotary_pct` producing odd rotated dim** → round down to nearest even.
- **`eval_block_size` larger than the causal mask buffer** → build mask/cache at
  max eval length, or generate the mask dynamically.
- **Empty/short eval text** → skip logprobs (as baseline does).
- **Prompt chars OOV** → filter as baseline does; fall back to a single token.

---

## 9. Rollout

1. Implement Phase 1 (RoPE drop-in) behind `variant=rope`; keep `variant=learned`
   as in-file control.
2. `benchwarmer validate` → `add --trust` → `run --seeds 3`.
3. Layer in Phase 2 (`eval_block_size`) and Phase 3/4 sweeps via `--set`.
4. Optional Phase 5/6 pairings and positional contrast set as separate variants.

---

## 10. File layout

```
ropeyGPT/
├── train.py              # entry point; baseline + RoPE variant (variant-switched)
├── benchwarmer.toml      # optional; defaults already match `python train.py`
├── data/input.txt        # standalone debugging corpus
├── docs/
│   ├── PRD.md
│   └── SPEC.md           # this file
└── (bench_input.json / bench_output.json / eval_logprobs.jsonl at runtime)
```

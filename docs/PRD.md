# PRD — ropeyGPT: A RoPE Micro-LLM for Architecture Benchmarking

**Status:** Draft
**Owner:** Benjamin Royston
**Last updated:** 2026-06-26

---

## 1. Summary

`ropeyGPT` is a micro language model whose purpose is to isolate and measure the
effect of **Rotary Position Embeddings (RoPE)** against the learned-absolute
positional baseline (`MicroGPT` in `train.py`). It is one entry in a family of
micro-LLM experiments designed to be run head-to-head inside the existing
`benchwarmer` harness, so that architectural changes are compared on a single,
consistent scoreboard.

The model deliberately keeps every dimension except positional encoding identical
to the baseline. The point is not to build the best possible model — it is to
produce a **clean, attributable measurement** of what RoPE buys you at micro scale.

---

## 2. Background & motivation

The current reference model (`MicroGPT`) uses a learned absolute position table
(`nn.Embedding(block_size, n_embd)`) added to token embeddings. This has two known
limitations worth measuring against:

1. **No length extrapolation.** The position table is indexed by absolute
   position, so the model cannot run on sequences longer than `block_size` without
   undefined behavior. RoPE encodes *relative* position via rotation and degrades
   gracefully past the training length.
2. **Spent parameters & weaker inductive bias.** The learned table consumes
   parameters and must learn positional structure from scratch, whereas RoPE bakes
   in a relative-position prior for free.

The `benchwarmer` contract already computes tokenizer-agnostic quality
(`bits_per_byte`), convergence (FLOPs-to-target-val_loss, generalization gap),
throughput/latency, and behavior metrics. This gives us the instrumentation to
turn "RoPE feels better" into measured deltas.

---

## 3. Goals

| # | Goal | Success signal |
|---|---|---|
| G1 | Drop-in RoPE variant that passes `benchwarmer validate --mode both` | Validation green |
| G2 | Quantify RoPE vs learned-absolute at equal compute | Δ `bits_per_byte`, Δ convergence over ≥3 seeds |
| G3 | Demonstrate length extrapolation (train short, eval long) | RoPE `bits_per_byte` degrades gracefully where baseline fails |
| G4 | Make every run fully reproducible from `bench_input.json` | Variant + RoPE knobs read from `hyperparameters` |
| G5 | Keep comparison fair: one variable per run | Only positional layer differs in core experiment |

---

## 4. Non-goals

- **Not** chasing absolute SOTA loss or a production-quality model.
- **Not** changing the tokenizer (stays char-level) for the core comparison —
  `bits_per_byte` tolerates cross-tokenizer comparison, but holding it fixed keeps
  deltas attributable.
- **Not** computing any derived metrics in-script (`perplexity`, `bits_per_byte`,
  `flops`, throughput). The harness owns those.
- **Not** introducing distributed training, mixed precision, or other scale-time
  concerns irrelevant at micro scale.

---

## 5. Users & use cases

- **Primary user:** the model author (you), running comparative experiments.
- **Consumer:** `benchwarmer`, which runs the model as an isolated subprocess and
  reads `bench_output.json` + `eval_logprobs.jsonl`.
- **Use case 1:** "How does RoPE compare to learned-absolute at the same param/FLOP
  budget on TinyStories-style char data?"
- **Use case 2:** "Train at context 128, evaluate at 256/512 — does RoPE hold up?"
- **Use case 3:** "Sweep `rope_theta` / `rotary_pct` and read quality off the
  leaderboard."

---

## 6. Requirements

### 6.1 Functional

- **FR1** — Reads `bench_input.json` and honors `run_id`, `seed`, `mode`,
  `dataset`, `hyperparameters`, `inference`.
- **FR2** — Supports a `variant` hyperparameter selecting at least `rope` and
  `learned` (baseline parity), defaulting to `rope`.
- **FR3** — Exposes RoPE knobs via `hyperparameters`: `rope_theta` (default 10000),
  `rotary_pct` (default 1.0), and an optional `eval_block_size` for the
  train-short/eval-long experiment.
- **FR4** — Writes a contract-valid `bench_output.json` (`status`, `architecture`,
  `training`, `inference`) and `eval_logprobs.jsonl`.
- **FR5** — Reports only raw artifacts; never derived metrics.
- **FR6** — Fails gracefully: writes `status: "failed"`, prints traceback to
  stderr, exits nonzero.
- **FR7** — Preserves a standalone run path (no `bench_input.json` present) for
  local debugging.

### 6.2 Quality / comparison

- **QR1** — Holds `d_model`, `n_layer`, `n_head`, `block_size` constant vs baseline
  in the core experiment.
- **QR2** — `eval_logprobs.jsonl` satisfies the byte-coverage rule (`sum(byte_len)`
  within ±0.5% of `eval.txt`).
- **QR3** — RoPE applied to Q and K only (not V); rotation correct under
  `rotate_half` convention.
- **QR4** — Length-extrapolation runs feed correct absolute positions; no silent
  `block_size` crop that invalidates the experiment.

### 6.3 Operational

- **OR1** — Single-file entry point `python train.py` (matches default
  `benchwarmer.toml`).
- **OR2** — Deterministic given `seed`.
- **OR3** — Runs on CPU or CUDA without code changes.

---

## 7. Experiment plan (what the PRD is ultimately for)

| Phase | Experiment | Primary metric |
|---|---|---|
| 1 | RoPE drop-in vs learned-absolute | `bits_per_byte`, convergence |
| 2 | Train@128 / eval@{256,512} | `bits_per_byte` under extrapolation |
| 3 | `rope_theta` sweep {1k,4k,10k,50k} | `bits_per_byte` |
| 4 | `rotary_pct` sweep {0.25,0.5,1.0} | quality-per-param |
| 5 (opt) | Pairings: RMSNorm / GQA / SwiGLU / QK-norm | latency, throughput, convergence |
| 6 (opt) | Positional contrast: absolute · RoPE · ALiBi · NoPE | extrapolation curve |

Priority by signal-per-hour: **1 → 2 → 3 → 5(GQA) → 6**.

---

## 8. Success metrics

- G2: A statistically meaningful `bits_per_byte` delta (larger than seed-to-seed
  variance across ≥3 seeds) between RoPE and baseline.
- G3: At eval length 2–4× train length, RoPE retains usable `bits_per_byte` while
  learned-absolute collapses or errors.
- All variants register and run in `benchwarmer` without contract warnings.

---

## 9. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Param drift skews FLOPs/quality-per-FLOP (RoPE removes the position table) | Document the small param delta; do not pad to match |
| RoPE `generate` crop silently breaks extrapolation | Build cos/sin cache to actual run length; feed true positions |
| Byte-coverage failure on eval logprobs | Reuse the baseline's per-token `byte_len` logic; validate first |
| Seed noise > effect size at micro scale | Run ≥3 seeds; report spread |
| Confounded comparisons | Enforce one-variable-per-run; tokenizer + dims held constant |

---

## 10. Open questions

- Single variant-switched `train.py` vs separate repos per variant for leaderboard
  separation? (Leaning single file.)
- Which eval lengths for Phase 2 — fixed {256, 512} or scaled to dataset size?
- Do we want ALiBi/NoPE in scope now, or defer Phase 6 until RoPE lands?

---

## 11. References

- `train.py` — baseline `MicroGPT` and the benchwarmer contract implementation.
- `MODEL_AUTHOR_GUIDE.md` — full contract: input/output schema, `eval_logprobs`
  rules, derived metrics.
- `docs/SPEC.md` — technical design for this model.

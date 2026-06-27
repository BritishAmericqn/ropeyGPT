import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F


# -------------------------
# hyperparameter defaults
# -------------------------
batch_size   = 32
block_size   = 128       # training context length
max_iters    = 200       # CPU-friendly default; benchwarmer overrides via hyperparameters.max_steps
eval_interval = 100
learning_rate = 1e-3
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters   = 20

n_embd   = 128
n_head   = 4
n_layer  = 4
dropout  = 0.1

rope_theta      = 10000.0   # RoPE base frequency
rotary_pct      = 1.0       # fraction of head_dim to rotate (must yield even dim)
eval_block_size = None      # if set, use wider window for eval logprobs (extrapolation)


# -------------------------
# tokenizer state
# -------------------------
stoi: dict = {}
itos: dict = {}
vocab_size: int = 0


def build_vocab(text: str) -> None:
    global stoi, itos, vocab_size
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}


def encode(s: str) -> list:
    return [stoi[c] for c in s]


def decode(ids) -> str:
    return "".join(itos[i] for i in ids)


# -------------------------
# data utilities
# -------------------------
def get_batch(source: torch.Tensor):
    ix = torch.randint(len(source) - block_size, (batch_size,))
    x = torch.stack([source[i : i + block_size] for i in ix])
    y = torch.stack([source[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: nn.Module, train_data: torch.Tensor, val_data: torch.Tensor) -> dict:
    out = {}
    model.eval()
    for split, source in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(source)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# -------------------------
# RoPE helpers
# -------------------------
def _rotated_dim(head_dim: int, pct: float) -> int:
    """Number of channels to rotate; forced even."""
    d = round(head_dim * pct)
    return d if d % 2 == 0 else d - 1


def build_rope_cache(seq_len: int, head_dim: int, theta: float, device) -> tuple:
    """
    Returns (cos, sin) each of shape [seq_len, head_dim].
    Uses the rotate-half convention (GPT-NeoX / Llama style).
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )                                                      # [head_dim/2]
    t = torch.arange(seq_len, device=device).float()      # [seq_len]
    freqs = torch.outer(t, inv_freq)                       # [seq_len, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)                # [seq_len, head_dim]
    return emb.cos(), emb.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x   : [B, T, head_dim]
    cos : [seq_len, head_dim]  (sliced to T inside)
    sin : [seq_len, head_dim]
    """
    T = x.size(1)
    cos = cos[:T].unsqueeze(0)   # [1, T, head_dim]
    sin = sin[:T].unsqueeze(0)
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


# -------------------------
# model pieces
# -------------------------
class Head(nn.Module):
    """One head of causal self-attention with RoPE."""

    def __init__(self, head_size: int):
        super().__init__()
        assert head_size % 2 == 0, f"head_size must be even for RoPE, got {head_size}"
        self.rot_dim = _rotated_dim(head_size, rotary_pct)
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, T, C = x.shape
        k = self.key(x)    # [B, T, head_size]
        q = self.query(x)
        v = self.value(x)

        # apply RoPE to the rotated slice of Q and K
        if self.rot_dim == self.head_size:
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
        else:
            q_rot, q_pass = q[..., :self.rot_dim], q[..., self.rot_dim:]
            k_rot, k_pass = k[..., :self.rot_dim], k[..., self.rot_dim:]
            q = torch.cat([apply_rotary(q_rot, cos[..., :self.rot_dim], sin[..., :self.rot_dim]), q_pass], dim=-1)
            k = torch.cat([apply_rotary(k_rot, cos[..., :self.rot_dim], sin[..., :self.rot_dim]), k_pass], dim=-1)

        # causal attention scores
        scale = self.head_size ** -0.5
        wei = q @ k.transpose(-2, -1) * scale                       # [B, T, T]
        causal_mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
        wei = wei.masked_fill(~causal_mask, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        out = wei @ v   # [B, T, head_size]
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        out = torch.cat([h(x, cos, sin) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x = x + self.sa(self.ln1(x), cos, sin)
        x = x + self.ffwd(self.ln2(x))
        return x


class RopeyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        assert head_size % 2 == 0, f"n_embd / n_head must be even, got {head_size}"
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f   = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def _rope(self, T: int):
        head_size = n_embd // n_head
        rot_dim = _rotated_dim(head_size, rotary_pct)
        return build_rope_cache(T, rot_dim if rotary_pct < 1.0 else head_size, rope_theta, device=self.token_embedding.weight.device)

    def forward(self, idx: torch.Tensor, targets=None):
        B, T = idx.shape
        x = self.token_embedding(idx)   # [B, T, n_embd]
        cos, sin = self._rope(T)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)        # [B, T, vocab_size]

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :] / temperature
            probs  = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


# -------------------------
# standalone run
# -------------------------
def run_standalone():
    torch.manual_seed(1337)

    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    build_vocab(text)
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = RopeyGPT().to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"device: {device}")
    print(f"vocab size: {vocab_size}")
    print(f"parameters: {num_params / 1e6:.2f}M")
    print(f"rope_theta: {rope_theta}  rotary_pct: {rotary_pct}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for it in range(max_iters):
        if it % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data)
            print(f"step {it}: train {losses['train']:.4f}  val {losses['val']:.4f}")

        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print("\n---- generated text ----")
    print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))


# -------------------------
# benchwarmer run
# -------------------------
def run_benchwarmer():
    global batch_size, block_size, max_iters, learning_rate
    global rope_theta, rotary_pct, eval_block_size

    bench_input   = json.loads(Path("bench_input.json").read_text(encoding="utf-8"))
    run_id        = bench_input["run_id"]
    seed          = bench_input["seed"]
    mode          = bench_input["mode"]
    dataset       = bench_input["dataset"]
    hparams       = bench_input.get("hyperparameters", {})
    inference_cfg = bench_input.get("inference", {})

    # --- apply hyperparameters ---
    if "lr"          in hparams: learning_rate   = float(hparams["lr"])
    if "batch_size"  in hparams: batch_size      = int(hparams["batch_size"])
    if "max_steps"   in hparams: max_iters       = int(hparams["max_steps"])
    if "max_seq_len" in hparams: block_size      = int(hparams["max_seq_len"])
    if "rope_theta"  in hparams: rope_theta      = float(hparams["rope_theta"])
    if "rotary_pct"  in hparams: rotary_pct      = float(hparams["rotary_pct"])
    if "eval_block_size" in hparams:
        eval_block_size = int(hparams["eval_block_size"])
    else:
        eval_block_size = block_size

    torch.manual_seed(seed)

    train_path   = dataset["train_path"]
    eval_path    = dataset.get("eval_path")
    prompts_path = dataset.get("prompts_path")

    with open(train_path, "r", encoding="utf-8") as f:
        train_text = f.read()
    eval_text = ""
    if eval_path:
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_text = f.read()

    build_vocab(train_text + eval_text)
    train_data = torch.tensor(encode(train_text), dtype=torch.long)
    eval_data  = torch.tensor(encode(eval_text),  dtype=torch.long) if eval_text else None

    if len(train_data) < block_size + 1:
        raise ValueError(
            f"train dataset too small: {len(train_data)} tokens, need {block_size + 1}"
        )

    architecture = {
        "name": "ropeygpt",
        "total_params": None,
        "tokenizer": {"name": "char", "vocab_size": vocab_size},
        "layers": (
            [{"type": "embedding"}]
            + [{"type": "transformer_block"}] * n_layer
            + [{"type": "lm_head"}]
        ),
        "n_layers": n_layer,
        "d_model":  n_embd,
    }

    training_output  = None
    inference_output = None
    status = "complete"

    try:
        model = RopeyGPT().to(device)
        num_params = sum(p.numel() for p in model.parameters())
        architecture["total_params"] = num_params

        print(f"device: {device}", flush=True)
        print(f"vocab_size: {vocab_size}  params: {num_params/1e6:.2f}M", flush=True)
        print(f"rope_theta: {rope_theta}  rotary_pct: {rotary_pct}", flush=True)

        # ---- training ----
        if mode in ("training", "both"):
            optimizer  = torch.optim.AdamW(model.parameters(), lr=learning_rate)
            steps_log  = []
            tokens_seen = 0
            eval_src   = eval_data if eval_data is not None else train_data
            t0 = time.perf_counter()

            for it in range(max_iters):
                do_eval = (it % eval_interval == 0) or (it == max_iters - 1)
                if do_eval:
                    losses = estimate_loss(model, train_data, eval_src)
                    print(f"step {it}: train {losses['train']:.4f}  val {losses['val']:.4f}", flush=True)

                xb, yb = get_batch(train_data)
                logits, loss = model(xb, yb)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                grad_norm = sum(
                    p.grad.data.norm(2).item() ** 2
                    for p in model.parameters()
                    if p.grad is not None
                ) ** 0.5

                optimizer.step()
                tokens_seen += batch_size * block_size

                step_record: dict = {
                    "step": it + 1,
                    "train_loss": loss.item(),
                    "grad_norm": grad_norm,
                    "lr": learning_rate,
                }
                if do_eval:
                    step_record["val_loss"] = losses["val"]
                steps_log.append(step_record)

            training_output = {
                "steps": steps_log,
                "tokens_seen": tokens_seen,
                "wall_clock_sec": time.perf_counter() - t0,
            }
            torch.save(model.state_dict(), "ropeygpt.pt")

        # ---- inference ----
        if mode in ("inference", "both"):
            if mode == "inference" and Path("ropeygpt.pt").exists():
                model.load_state_dict(torch.load("ropeygpt.pt", map_location=device))
                print("loaded from ropeygpt.pt", flush=True)

            # eval logprobs — slide window of eval_block_size for extrapolation support
            logprob_records = []
            if eval_data is not None and len(eval_data) > 1:
                model.eval()
                with torch.no_grad():
                    eval_tensor = eval_data.to(device)
                    win = eval_block_size
                    for i in range(0, len(eval_data) - 1, win):
                        chunk_x = eval_tensor[i : i + win].unsqueeze(0)      # [1, T]
                        chunk_y = eval_tensor[i + 1 : i + win + 1]           # [T]
                        logits, _ = model(chunk_x)
                        log_probs = F.log_softmax(logits[0], dim=-1)          # [T, V]
                        for t in range(len(chunk_y)):
                            token_id = chunk_y[t].item()
                            logprob  = log_probs[t, token_id].item()
                            byte_len = len(itos[token_id].encode("utf-8"))
                            logprob_records.append({
                                "token_id": token_id,
                                "logprob":  logprob,
                                "byte_len": byte_len,
                            })
                model.train()

                Path("eval_logprobs.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in logprob_records) + "\n",
                    encoding="utf-8",
                )

            # generations from prompts
            generations = []
            timing = None

            if prompts_path:
                prompts_text = Path(prompts_path).read_text(encoding="utf-8")
                prompts = [l.strip() for l in prompts_text.splitlines() if l.strip()]

                max_new_tokens    = inference_cfg.get("max_new_tokens", 100)
                samples_per_prompt = inference_cfg.get("samples_per_prompt", 1)

                total_prefill_sec = 0.0
                total_prefill_tokens = 0
                total_decode_sec  = 0.0
                total_tokens_gen  = 0

                model.eval()
                with torch.no_grad():
                    for prompt in prompts:
                        prompt_ids = [stoi[c] for c in prompt if c in stoi]
                        if not prompt_ids:
                            prompt_ids = [0]
                        prompt_tokens = len(prompt_ids)

                        for s in range(samples_per_prompt):
                            idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

                            t_pre = time.perf_counter()
                            _ = model(idx)
                            prefill_sec = time.perf_counter() - t_pre

                            t_dec = time.perf_counter()
                            idx_out = model.generate(idx, max_new_tokens)
                            decode_sec = time.perf_counter() - t_dec

                            generated_ids = idx_out[0, prompt_tokens:].tolist()
                            tokens_gen    = len(generated_ids)

                            generations.append({
                                "prompt": prompt,
                                "sample_index": s,
                                "output": decode(generated_ids),
                                "prompt_tokens": prompt_tokens,
                                "tokens_generated": tokens_gen,
                            })

                            total_prefill_sec    += prefill_sec
                            total_prefill_tokens += prompt_tokens
                            total_decode_sec     += decode_sec
                            total_tokens_gen     += tokens_gen

                timing = {
                    "prefill_sec": total_prefill_sec,
                    "prefill_tokens": total_prefill_tokens,
                    "decode_sec": total_decode_sec,
                    "tokens_generated": total_tokens_gen,
                }
                model.train()

            inference_output = {}
            if logprob_records:
                inference_output["eval_logprobs_path"] = "eval_logprobs.jsonl"
            if generations:
                inference_output["generations"] = generations
            if timing:
                inference_output["timing"] = timing

    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        status = "failed"

    output: dict = {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": status,
        "architecture": architecture,
    }
    if training_output  is not None: output["training"]   = training_output
    if inference_output is not None: output["inference"]  = inference_output

    Path("bench_output.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    sys.exit(0 if status == "complete" else 1)


# -------------------------
# entry point
# -------------------------
if __name__ == "__main__":
    if Path("bench_input.json").exists():
        run_benchwarmer()
    else:
        run_standalone()

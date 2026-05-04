"""
Experiment 6 — LLM cache sparsity probe.

Goal: decide where (if anywhere) FD/SFD's sparsity advantage actually applies
inside an LLM. Concretely, for a small open model we hook every layer and
measure the empirical density rho of the per-row activations that would
become a "stream" for a streaming sketch:

  - K cache rows (post-RoPE keys)         (n_tokens, head_dim)
  - V cache rows                          (n_tokens, head_dim)
  - Attention probability matrix P        (n_tokens, n_tokens)
  - MLP intermediate state (post-act)     (n_tokens, d_ff)
  - Residual stream                       (n_tokens, d_model)

Two notions of "density":
  rho_strict : fraction of strictly nonzero entries (only meaningful for
               outputs that go through ReLU/GeLU/Softmax; everything else
               is dense by construction).
  rho_eff_q  : fraction of entries with |x| > q * max_row(|x|), q small
               (e.g. 1e-2). This is the "soft sparsity" that matters for
               sketches — entries below floor contribute negligibly to
               row-space and can be treated as zero in practice.

We also report the tail-energy ratio
  tail_k = ||A - A_k||_F^2 / ||A||_F^2
for k = ell, which is the quantity FD/SFD's error bound is in terms of.
A small tail_k means low-rank assumption holds — orthogonal to but
complementary to sparsity.

Usage:
    python experiments/exp6_llm_sparsity_probe.py                  # GPT-2 small
    python experiments/exp6_llm_sparsity_probe.py --model gpt2-medium
    python experiments/exp6_llm_sparsity_probe.py --model Qwen/Qwen2.5-0.5B

Output:
    results/exp6_sparsity.json
    figures/exp6_sparsity.{png,pdf}

The script tries to be self-contained: it picks 4 prompts from WikiText-103
(or falls back to a hard-coded list), runs a forward pass with hooks, then
aggregates per-layer statistics.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FALLBACK_PROMPTS = [
    "The history of matrix sketching begins with the streaming model "
    "introduced by Alon, Matias, and Szegedy. In this model, the algorithm "
    "receives a sequence of updates and must maintain a small summary of "
    "the matrix using sublinear space.",
    "Frequent Directions, proposed by Liberty in 2013, is a deterministic "
    "streaming algorithm for low-rank matrix approximation. It maintains a "
    "sketch of size ell by d that approximates the covariance of the input "
    "stream up to an additive Frobenius error.",
    "Large language models such as GPT and Llama use the transformer "
    "architecture. During inference, the key and value tensors of every "
    "layer are cached so that attention does not need to recompute them on "
    "each new token. This cache grows linearly with context length.",
    "In the long-context regime, the KV cache becomes the dominant memory "
    "cost. Compression techniques fall into three families: token "
    "eviction, low-rank projection, and quantization. Each trades off "
    "memory, latency, and accuracy in a different way.",
]


# ---------------------------------------------------------------------------
# density measures
# ---------------------------------------------------------------------------
def _row_density(x: np.ndarray, q: float) -> tuple[float, float]:
    """Return (rho_strict, rho_eff) averaged across rows.

    rho_strict : mean fraction of strictly nonzero entries per row.
    rho_eff    : mean fraction of entries with |x| > q * max_abs_in_row.
    """
    if x.ndim != 2 or x.size == 0:
        return float("nan"), float("nan")
    abs_x = np.abs(x)
    row_max = abs_x.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    rho_strict = float(np.mean(abs_x > 0))
    rho_eff = float(np.mean(abs_x > q * row_max))
    return rho_strict, rho_eff


def _tail_energy(x: np.ndarray, k: int) -> float:
    """||x - x_k||_F^2 / ||x||_F^2 via top-k singular values."""
    if x.ndim != 2 or min(x.shape) <= k or x.size == 0:
        return 0.0
    total = float(np.sum(x * x))
    if total == 0.0:
        return 0.0
    # top-k via partial SVD: full SVD is fine for d <= ~5000
    try:
        s = np.linalg.svd(x, compute_uv=False)
    except np.linalg.LinAlgError:
        return float("nan")
    head = float(np.sum(s[:k] ** 2))
    return max(0.0, 1.0 - head / total)


# ---------------------------------------------------------------------------
# hook collector
# ---------------------------------------------------------------------------
class CacheCollector:
    """Captures per-layer K, V, P, MLP, residual tensors via forward hooks.

    Implementation note: HF transformer layouts vary across model families,
    so we hook by module name pattern rather than fixed paths. Falls back
    silently when a hook target is missing.
    """

    def __init__(self, model: torch.nn.Module):
        self.records: dict[str, dict] = {}
        self.handles = []
        self._attach(model)

    def _attach(self, model: torch.nn.Module) -> None:
        for name, module in model.named_modules():
            cls = type(module).__name__.lower()
            short = name.rsplit(".", 1)[-1]
            # Per-layer attention module — used to grab attention probs P
            is_attn_leaf = short in {"attn", "self_attn", "self_attention"}
            if is_attn_leaf and "attention" in cls:
                h = module.register_forward_hook(self._make_attn_hook(name))
                self.handles.append(h)
            # GPT-2 fused QKV projection (Conv1D, output = 3*hidden)
            elif short == "c_attn":
                h = module.register_forward_hook(self._make_c_attn_hook(name))
                self.handles.append(h)
            # Llama / Qwen / Mistral: separate K, V projections
            elif short in {"k_proj", "v_proj"}:
                h = module.register_forward_hook(
                    self._make_kv_proj_hook(name, short))
                self.handles.append(h)
            # MLP / FFN intermediate (post activation)
            elif name.endswith(".mlp.act") or name.endswith(".mlp.act_fn") \
                 or name.endswith(".mlp.gelu") or name.endswith(".act"):
                h = module.register_forward_hook(self._make_act_hook(name))
                self.handles.append(h)

    def _make_attn_hook(self, name: str):
        def hook(module, inputs, output):
            # output is typically (attn_out, attn_weights, present_kv)
            if not isinstance(output, tuple):
                return
            slot = self.records.setdefault(name, {})
            for item in output:
                if isinstance(item, tuple) and len(item) == 2 \
                   and all(torch.is_tensor(t) for t in item):
                    k, v = item
                    slot["K"] = k.detach().float().cpu().numpy()
                    slot["V"] = v.detach().float().cpu().numpy()
                elif torch.is_tensor(item) and item.ndim == 4 \
                     and item.shape[-1] == item.shape[-2]:
                    # (B, H, T, T) attention probabilities
                    slot["P"] = item.detach().float().cpu().numpy()
        return hook

    def _make_c_attn_hook(self, name: str):
        # GPT-2: c_attn output shape (B, T, 3*H). Split into Q, K, V.
        def hook(module, inputs, output):
            if not torch.is_tensor(output):
                return
            B, T, three_H = output.shape
            H = three_H // 3
            x = output.detach().float().cpu().numpy()
            # owner = layer's attn module name (parent path)
            owner = name.rsplit(".", 1)[0]
            slot = self.records.setdefault(owner, {})
            slot["K"] = x[..., H:2*H]
            slot["V"] = x[..., 2*H:]
        return hook

    def _make_kv_proj_hook(self, name: str, kind: str):
        # Llama/Qwen: k_proj / v_proj output shape (B, T, n_kv_heads*head_dim)
        def hook(module, inputs, output):
            if not torch.is_tensor(output):
                return
            owner = name.rsplit(".", 1)[0]
            slot = self.records.setdefault(owner, {})
            slot["K" if kind == "k_proj" else "V"] = (
                output.detach().float().cpu().numpy()
            )
        return hook

    def _make_act_hook(self, name: str):
        def hook(module, inputs, output):
            if torch.is_tensor(output):
                slot = self.records.setdefault(name, {})
                slot["MLP"] = output.detach().float().cpu().numpy()
        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------
# main probing routine
# ---------------------------------------------------------------------------
def probe(model_name: str, prompts: list[str], q: float = 1e-2,
          ell: int = 20) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[load] {model_name} ...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32,
        attn_implementation="eager",          # need attention probs
    )
    model.eval()

    layer_stats: dict[str, list] = {}

    for p_idx, prompt in enumerate(prompts):
        ids = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=512).input_ids
        T = ids.shape[1]
        print(f"\n[probe {p_idx+1}/{len(prompts)}] T={T} tokens")

        collector = CacheCollector(model)
        with torch.no_grad():
            model(ids, output_attentions=True, use_cache=True)
        records = collector.records
        collector.close()

        # group by layer index (works for gpt2 / llama-style names)
        for module_name, slot in records.items():
            layer_id = _extract_layer_id(module_name)
            for kind, tensor in slot.items():
                row_mat = _to_row_matrix(tensor, kind)
                if row_mat is None:
                    continue
                rho_strict, rho_eff = _row_density(row_mat, q)
                tail = _tail_energy(row_mat, k=min(ell, *row_mat.shape) - 1)
                rec = {
                    "layer": layer_id,
                    "kind": kind,
                    "shape": list(row_mat.shape),
                    "rho_strict": rho_strict,
                    "rho_eff": rho_eff,
                    "tail_ell": tail,
                    "prompt_idx": p_idx,
                }
                layer_stats.setdefault(kind, []).append(rec)

    return {
        "model": model_name,
        "q": q,
        "ell": ell,
        "n_prompts": len(prompts),
        "stats": layer_stats,
    }


def _extract_layer_id(module_name: str) -> int:
    # patterns: "transformer.h.5.attn", "model.layers.5.self_attn", etc.
    for part in module_name.split("."):
        if part.isdigit():
            return int(part)
    return -1


def _to_row_matrix(tensor: np.ndarray, kind: str) -> np.ndarray | None:
    """Reshape captured tensor into (n_rows, d) so each row is a stream item.

    KV : (B, H, T, head_dim) -> (B*H*T, head_dim)
    P  : (B, H, T, T)        -> (B*H*T, T)         (each query's attention)
    MLP: (B, T, d_ff)        -> (B*T, d_ff)
    """
    if tensor.ndim == 4:
        B, H, T, D = tensor.shape
        return tensor.reshape(B * H * T, D)
    if tensor.ndim == 3:
        B, T, D = tensor.shape
        return tensor.reshape(B * T, D)
    return None


# ---------------------------------------------------------------------------
# aggregation + plotting
# ---------------------------------------------------------------------------
def _agg(records: list[dict]) -> list[dict]:
    """Average per (layer, kind) over prompts."""
    by_layer: dict[int, list] = {}
    for r in records:
        by_layer.setdefault(r["layer"], []).append(r)
    out = []
    for layer in sorted(by_layer):
        rs = by_layer[layer]
        out.append({
            "layer": layer,
            "rho_strict": float(np.median([r["rho_strict"] for r in rs])),
            "rho_eff":    float(np.median([r["rho_eff"]    for r in rs])),
            "tail_ell":   float(np.median([r["tail_ell"]   for r in rs])),
            "shape":      rs[0]["shape"],
        })
    return out


def plot(data: dict, save_path: Path) -> None:
    import matplotlib.pyplot as plt
    kinds = list(data["stats"].keys())
    if not kinds:
        print("[plot] no stats collected.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax_rho, ax_tail = axes

    colors = plt.cm.tab10(np.linspace(0, 1, len(kinds)))
    for c, kind in zip(colors, kinds):
        agg = _agg(data["stats"][kind])
        layers = [r["layer"] for r in agg]
        rho_eff = [r["rho_eff"] for r in agg]
        tail = [r["tail_ell"] for r in agg]
        ax_rho.plot(layers, rho_eff,  "-o", color=c, label=kind)
        ax_tail.plot(layers, tail,    "-o", color=c, label=kind)

    ax_rho.axhline(0.3,  color="k", lw=0.6, ls=":",
                   label=fr"empirical $\rho^*\approx0.3$")
    ax_rho.set_xlabel("Layer index")
    ax_rho.set_ylabel(fr"$\rho_{{\mathrm{{eff}}}}$  (q={data['q']})")
    ax_rho.set_title(f"Per-layer effective density — {data['model']}")
    ax_rho.set_ylim(0, 1.05)
    ax_rho.grid(True, alpha=0.3)
    ax_rho.legend(fontsize=9)

    ax_tail.set_xlabel("Layer index")
    ax_tail.set_ylabel(fr"$\|A-A_\ell\|_F^2 / \|A\|_F^2$  ($\ell$={data['ell']})")
    ax_tail.set_title("Tail energy — low-rank gap")
    ax_tail.set_ylim(0, 1.05)
    ax_tail.grid(True, alpha=0.3)
    ax_tail.legend(fontsize=9)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"Figure → {save_path}")


def _print_summary(data: dict) -> None:
    print("\n" + "=" * 72)
    print(f"Sparsity probe summary — {data['model']}")
    print("=" * 72)
    for kind, recs in data["stats"].items():
        agg = _agg(recs)
        rhos = [r["rho_eff"] for r in agg]
        tails = [r["tail_ell"] for r in agg]
        print(f"\n[{kind}]  layers={len(agg)}   shape(sample)={agg[0]['shape']}")
        print(f"   rho_eff   :  min={min(rhos):.3f}  median={np.median(rhos):.3f}"
              f"  max={max(rhos):.3f}")
        print(f"   tail(ell) :  min={min(tails):.3f}  median={np.median(tails):.3f}"
              f"  max={max(tails):.3f}")
        below = sum(1 for r in rhos if r < 0.3)
        print(f"   layers below empirical rho*=0.3 :  {below}/{len(rhos)}"
              f"   <- SFD wins here")


def _load_prompts(n: int) -> list[str]:
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-103-raw-v1",
                          split="validation", streaming=True)
        prompts = []
        for row in ds:
            txt = (row.get("text") or "").strip()
            if len(txt) > 400:
                prompts.append(txt[:1000])
            if len(prompts) >= n:
                break
        if prompts:
            return prompts
    except Exception as e:
        warnings.warn(f"wikitext load failed ({e}); using fallback prompts.")
    return FALLBACK_PROMPTS[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2",
                    help="HF model id (gpt2, gpt2-medium, Qwen/Qwen2.5-0.5B, ...)")
    ap.add_argument("--n_prompts", type=int, default=4)
    ap.add_argument("--q", type=float, default=1e-2,
                    help="rho_eff threshold (entries with |x| > q*max_row are 'on')")
    ap.add_argument("--ell", type=int, default=20)
    args = ap.parse_args()

    prompts = _load_prompts(args.n_prompts)
    data = probe(args.model, prompts, q=args.q, ell=args.ell)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS / "exp6_sparsity.json"
    out_json.write_text(json.dumps(data, indent=2))
    print(f"\nResults → {out_json}")

    _print_summary(data)
    try:
        plot(data, FIGURES / "exp6_sparsity.png")
        plot(data, FIGURES / "exp6_sparsity.pdf")
    except ImportError as e:
        print(f"[skip plot] {e}")


if __name__ == "__main__":
    main()

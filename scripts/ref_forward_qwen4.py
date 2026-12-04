"""Independent NumPy forward pass for qwen4exp (Qwen4 MoE) GGUFs, to check the engine's logits.

usage: python scripts/ref_forward_qwen4.py <model.gguf> <comma-separated token ids> <engine_logits.f32> [ref_out.f32]
       (ref_forward.py hands qwen4exp files to this script; the path may be the first of split shards)

There is no PyTorch reference for this architecture, so this follows llama.cpp's
src/models/qwen4exp.cpp (merged 2026-12-03, PR 33626) and the ggml ops it uses, over the whole
prompt at once. The converter folds every zero-centred norm gamma to 1 + w and stores
ssm_a = -exp(A_log), and reorders the linear-attention V heads so V head h reads K head h % n_k.

Per layer: four residual streams (hyper-connections) are mixed into one input before the token
mixer and before the MoE, and its output is added back into each stream with its own weight.
Three of four layers are gated DeltaNet; the rest are QSA, gated attention over the key blocks
an indexer picks. Layer `ple.layers` first adds an n-gram hash embedding into the streams.
"""
import re
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

path, ids, engine_path = sys.argv[1], [int(t) for t in sys.argv[2].split(",")], sys.argv[3]

readers = [GGUFReader(path)]
kv = {f.name: f.contents() for f in readers[0].fields.values()}
n_split = kv.get("split.count", 1)
if n_split > 1:
    for i in range(2, n_split + 1):
        readers.append(GGUFReader(re.sub(r"-\d{5}-of-(\d{5})\.gguf$", rf"-{i:05d}-of-\g<1>.gguf", path)))
T = {t.name: t for r in readers for t in r.tensors}
arch = kv["general.architecture"]
A = arch + "."


def W(n):
    return dequantize(T[n].data, T[n].tensor_type).astype(np.float64).reshape(
        [int(d) for d in reversed(T[n].shape)])


def rows(n, idx):
    """Rows (or experts, for a stacked tensor) idx of a tensor, without dequantizing the rest."""
    t = T[n]
    return dequantize(t.data[idx], t.tensor_type).astype(np.float64).reshape(
        (len(idx),) + tuple(int(d) for d in reversed(t.shape[:-1])))


d = kv[A + "embedding_length"]
L = kv[A + "block_count"]
eps = kv[A + "attention.layer_norm_rms_epsilon"]
n_head, n_kv = kv[A + "attention.head_count"], kv[A + "attention.head_count_kv"]
hd = kv[A + "attention.key_length"]
rope_dim = kv[A + "rope.dimension_count"]
theta = kv[A + "rope.freq_base"]
hc = kv[A + "hyper_connection.count"]
recurrent = kv[A + "attention.recurrent_layers"]
ple_layers = kv.get(A + "ple.layers", [])
seq = len(ids)
pos = np.arange(seq)

sigmoid = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sigmoid(x)


def rms(x, w):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * w


def rope(x, p):
    """NeoX RoPE of the first rope_dim dims of x [seq, heads, dim] at positions p. Text tokens
    have the same position in every M-RoPE section, so interleaved M-RoPE is this."""
    inv = theta ** (-np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim)
    ang = p[:, None] * inv[None]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    half = rope_dim // 2
    a, b = x[..., :half], x[..., half:rope_dim]
    out = x.copy()
    out[..., :half], out[..., half:rope_dim] = a * cos - b * sin, a * sin + b * cos
    return out


def causal_conv(x, w, dil=1):
    """Depthwise causal conv of x [seq, ch] with w [ch, K]: out[t] = sum_k w[:, k] x[t - (K-1-k) dil]."""
    K = w.shape[1]
    out = np.zeros_like(x)
    for k in range(K):
        s = (K - 1 - k) * dil
        out[s:] += w[:, k] * x[:seq - s]
    return out


def hc_mix(x, p, inject=True):
    """x [seq, hc, d] -> (the mixed input [seq, d], the per-stream output weights [seq, hc])."""
    xn = rms(x, W(p + "norm.weight").reshape(hc, d)).reshape(seq, hc * d)
    if inject:
        lo_inj = xn @ W(p + "down_inject.weight").T / hc
        lo, inj = lo_inj[:, :-hc], lo_inj[:, -hc:]
    else:
        lo, inj = xn @ W(p + "down.weight").T / hc, None
    gate = silu(lo) @ W(p + "up.weight").T
    mixed = (xn * sigmoid(gate)).reshape(seq, hc, d).mean(1)
    return mixed, inj


def hc_combine(x, out, inj):
    return x + 2 * sigmoid(inj)[:, :, None] * out[:, None, :]


def ple_rows():
    """The n-gram hash of every position: ple_n_heads row indices into the shared table."""
    n_gram = kv[A + "ple.ngram_size"]
    per = kv[A + "ple.heads_per_ngram"]
    eos = kv[A + "ple.eos_token_id"]
    mult = kv[A + "ple.layer_multipliers"]
    off, size = kv[A + "ple.head_offsets"], kv[A + "ple.head_vocab_sizes"]
    m64 = (1 << 64) - 1
    out = []
    for t in range(seq):
        # an EOS (or the sequence start) cuts the window: it and everything before read as EOS
        ctx, cut = [ids[t]], False
        for s in range(1, n_gram):
            tok = ids[t - s] if t - s >= 0 and not cut else eos
            cut = cut or t - s < 0 or tok == eos
            ctx.append(eos if cut else tok)
        r = []
        for n in range(2, n_gram + 1):
            mixed = 0
            for j in range(n):
                mixed ^= (ctx[j] * mult[j]) & m64
            for g in range(per):
                h = (n - 2) * per + g
                r.append(mixed % size[h] + off[h])
        out.append(r)
    return out


def ple(p, x):
    idx = ple_rows()
    n_h = len(idx[0])
    emb = rows("per_layer_token_embd.weight", [i for r in idx for i in r]).reshape(seq, -1)
    assert emb.shape[1] == n_h * kv[A + "embedding_length_per_layer_input"]
    key = rms((emb @ W(p + "ple_key.weight").T).reshape(seq, hc, d), W(p + "ple_norm_key.weight").reshape(hc, d))
    value = emb @ W(p + "ple_value.weight").T
    query = rms(x, W(p + "ple_norm_query.weight").reshape(hc, d))
    s = (key * query).sum(-1) / np.sqrt(d)
    gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
    gated = value[:, None, :] * gate[:, :, None]
    normed = rms(gated, W(p + "ple_norm_conv.weight").reshape(hc, d)).reshape(seq, hc * d)
    conv = causal_conv(normed, W(p + "ple_conv1d.weight").reshape(hc * d, -1), kv[A + "ple.ngram_size"])
    return x + gated + silu(conv).reshape(seq, hc, d)


def delta_net(p, h):
    dk, n_k, n_v = kv[A + "ssm.state_size"], kv[A + "ssm.group_count"], kv[A + "ssm.time_step_rank"]
    kd, vd = dk * n_k, dk * n_v
    qkvz = h @ W(p + "attn_qkv_gate.weight").T
    qkv, z = qkvz[:, :2 * kd + vd], qkvz[:, 2 * kd + vd:].reshape(seq, n_v, dk)
    ba = h @ W(p + "ssm_beta_alpha.weight").T
    beta = sigmoid(ba[:, :n_v])
    g = np.log1p(np.exp(ba[:, n_v:] + W(p + "ssm_dt.bias"))) * W(p + "ssm_a")
    qkv = silu(causal_conv(qkv, W(p + "ssm_conv1d.weight")))
    l2 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)
    q, k = l2(qkv[:, :kd].reshape(seq, n_k, dk)), l2(qkv[:, kd:2 * kd].reshape(seq, n_k, dk))
    v = qkv[:, 2 * kd:].reshape(seq, n_v, dk)
    o = np.zeros((seq, n_v, dk))
    for vh in range(n_v):
        kh = vh % n_k
        S = np.zeros((dk, dk))  # S[i][j]: key dim i, value dim j
        for t in range(seq):
            S *= np.exp(g[t, vh])
            delta = (v[t, vh] - k[t, kh] @ S) * beta[t, vh]
            S += np.outer(k[t, kh], delta)
            o[t, vh] = q[t, kh] @ S / np.sqrt(dk)
    o = rms(o, W(p + "ssm_norm.weight")) * sigmoid(z)
    return o.reshape(seq, vd) @ W(p + "ssm_out.weight").T


def qsa_keep(p, h):
    """The key positions each query attends to [seq, seq], from the indexer's pick of blocks of
    `ratio` positions (the top `top_k / ratio` complete blocks) plus the query's incomplete block."""
    ratio, top_k = kv[A + "attention.compress_ratios"][int(p.split(".")[1])], kv[A + "attention.indexer.top_k"]
    ih, idim = kv[A + "attention.indexer.head_count"], kv[A + "attention.indexer.key_length"]
    k_raw = h @ W(p + "indexer.k_proj.weight").T
    n_blk = seq // ratio
    pk = rms(k_raw[:n_blk * ratio].reshape(n_blk, ratio, idim).mean(1), W(p + "indexer.k_norm.weight"))
    pk = rope(pk[:, None, :], np.arange(n_blk) * ratio)[:, 0]
    qi = rope(rms((h @ W(p + "indexer.q_proj.weight").T).reshape(seq, ih, idim), W(p + "indexer.q_norm.weight")), pos)
    score = np.maximum(np.einsum("thd,bd->tbh", qi, pk), 0).sum(-1) / np.sqrt(idim)
    keep = np.zeros((seq, seq), bool)
    for t in range(seq):
        nv = (t + 1) // ratio
        for b in np.argsort(-score[t, :nv], kind="stable")[:top_k // ratio]:
            keep[t, b * ratio:(b + 1) * ratio] = True
        keep[t, t + 1 - (t + 1) % ratio:t + 1] = True
    return keep


def attention(p, h):
    qg = (h @ W(p + "attn_q.weight").T).reshape(seq, n_head, 2 * hd)
    q, gate = rms(qg[..., :hd], W(p + "attn_q_norm.weight")), qg[..., hd:]
    k = rms((h @ W(p + "attn_k.weight").T).reshape(seq, n_kv, hd), W(p + "attn_k_norm.weight"))
    v = (h @ W(p + "attn_v.weight").T).reshape(seq, n_kv, hd)
    q, k = rope(q, pos), rope(k, pos)
    rep = n_head // n_kv
    k, v = np.repeat(k, rep, 1), np.repeat(v, rep, 1)
    keep = qsa_keep(p, h) if p + "indexer.k_proj.weight" in T else np.tril(np.ones((seq, seq), bool))
    att = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd) + np.where(keep, 0, -np.inf)
    att = np.exp(att - att.max(-1, keepdims=True))
    att /= att.sum(-1, keepdims=True)
    o = np.einsum("hqk,khd->qhd", att, v) * sigmoid(gate)
    return o.reshape(seq, -1) @ W(p + "attn_output.weight").T


def moe(p, h):
    k_used = kv[A + "expert_used_count"]
    logits = h @ W(p + "ffn_gate_inp.weight").T
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    swiglu = lambda h, g, u, dn: (silu(h @ g.T) * (h @ u.T)) @ dn.T
    out = np.zeros_like(h)
    for t in range(seq):
        top = list(np.argsort(-probs[t], kind="stable")[:k_used])
        ws = probs[t, top] / probs[t, top].sum()
        ge, ue, de = (rows(p + f"ffn_{n}_exps.weight", top) for n in ("gate", "up", "down"))
        for i, wt in enumerate(ws):
            out[t] += wt * swiglu(h[t], ge[i], ue[i], de[i])
    sg = sigmoid(h @ W(p + "ffn_gate_inp_shexp.weight").reshape(-1))
    return out + sg[:, None] * swiglu(h, W(p + "ffn_gate_shexp.weight"), W(p + "ffn_up_shexp.weight"),
                                      W(p + "ffn_down_shexp.weight"))


x = np.repeat(rows("token_embd.weight", ids)[:, None, :], hc, 1)  # [seq, hc, d]
for i in range(L):
    p = f"blk.{i}."
    if i in ple_layers:
        x = ple(p, x)
    h, inj = hc_mix(x, p + "hc_attn_")
    x = hc_combine(x, delta_net(p, h) if recurrent[i] else attention(p, h), inj)
    h, inj = hc_mix(x, p + "hc_ffn_")
    x = hc_combine(x, moe(p, h), inj)
    print(f"layer {i} done", file=sys.stderr, flush=True)

h, _ = hc_mix(x, "output_hc_", inject=False)
ref = (h[-1] @ W("output.weight").T).astype(np.float32)
if len(sys.argv) > 4:
    ref.tofile(sys.argv[4])
eng = np.fromfile(engine_path, dtype=np.float32)
err = np.abs(ref - eng).max()
top_ref, top_eng = np.argsort(-ref)[:5], np.argsort(-eng)[:5]
print(f"max|diff|={err:.4g}  logit range={ref.min():.2f}..{ref.max():.2f}  "
      f"top5 ref={top_ref.tolist()} engine={top_eng.tolist()}")
sys.exit(0 if top_ref[0] == top_eng[0] and err < 0.05 * np.abs(ref).max() else 1)

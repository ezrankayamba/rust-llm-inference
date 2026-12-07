//! Qwen4 (`qwen4exp`) on Metal: the leading layers over the residual streams, as the CPU runs
//! them (`model/qwen4.rs`), queued as one batch a pass. The MoE FFN is the one other models
//! run. A DeltaNet layer's state (a matrix per value head) and conv inputs stay on the GPU
//! between passes; the n-gram embedding's table rows are gathered on the CPU and uploaded.
//!
//! An attention layer with an indexer keeps its keys (each position's, and each complete
//! block's, pooled) on the GPU too; past `top_k` positions each query attends to the blocks
//! they pick, as on the CPU. The recurrent state is copied whenever the CPU's state takes a
//! checkpoint, and a pass that starts before what the state has taken in starts from the copy
//! at its position (what is indexed by position, the KV cache and the indexer's keys, is
//! simply written again).

use super::{KV_INITIAL, Kv, Metal, Scratch, ffn, gpu_expert_strides, gpu_routes, mm};
use crate::config::Qwen4 as Config4;
use crate::model::qwen4::{CHECKPOINTS, HcMix, Mixer, Weights};
use crate::model::{Ffn, Model, Weight};
use rli_core::metal::{
    At, AttnParams, Batch, BatchAttnParams, Blocks, DeltaShape, Gpu, GpuBuf, Heads, RopeArgs,
};
use std::any::Any;
use std::sync::Mutex;

enum Mixer4 {
    Delta {
        conv: GpuBuf,
        dt_bias: GpuBuf,
        a: GpuBuf,
        norm: GpuBuf,
        /// Lengths of the state and of the conv's tail.
        state: usize,
        tail: usize,
    },
    Attn {
        q_norm: GpuBuf,
        k_norm: GpuBuf,
        /// The indexer's query and key norms.
        index: Option<(GpuBuf, GpuBuf)>,
    },
}

struct Ple4 {
    norm_key: GpuBuf,
    norm_query: GpuBuf,
    norm_conv: GpuBuf,
    conv: GpuBuf,
    tail: usize,
}

struct Layer4 {
    hc_attn: GpuBuf,
    hc_ffn: GpuBuf,
    mixer: Mixer4,
    ple: Option<Ple4>,
    expert_strides: Option<[usize; 3]>,
}

pub(super) struct Q4Gpu {
    layers: Vec<Layer4>,
    /// The output's hyper-connection norm, when every layer is offloaded.
    out_hc: Option<GpuBuf>,
    /// Allocated for the longest pass seen.
    scratch: Mutex<Option<(Scratch, Bufs)>>,
}

impl Q4Gpu {
    pub(super) fn len(&self) -> usize {
        self.layers.len()
    }

    /// Each offloaded layer's KV row size: none for DeltaNet layers.
    pub(super) fn kv_dims(&self, kv_dim: usize) -> Vec<usize> {
        let dim = |l: &Layer4| match l.mixer {
            Mixer4::Attn { .. } => kv_dim,
            Mixer4::Delta { .. } => 0,
        };
        self.layers.iter().map(dim).collect()
    }
}

/// Qwen4's buffers beside [`Scratch`], for up to `cap` tokens.
struct Bufs {
    cap: usize,
    /// The residual streams, `hc * n_embd` a token.
    x: GpuBuf,
    /// The streams normed, and their mixing weights.
    xn: GpuBuf,
    g: GpuBuf,
    /// The low-rank map down (the streams' output weights last), and its activation.
    lo: GpuBuf,
    act: GpuBuf,
    /// The block's output, before it goes into the streams.
    out: GpuBuf,
    /// Three general buffers: DeltaNet's projection, conv output and recurrence output; the
    /// attention's queries and gates; the n-gram embedding's keys, normed gate and conv output.
    a: GpuBuf,
    b: GpuBuf,
    c: GpuBuf,
    ba: GpuBuf,
    emb: GpuBuf,
    val: GpuBuf,
    /// The indexer's queries, and the key blocks each keeps (u32).
    qi: GpuBuf,
    sel: GpuBuf,
}

impl Bufs {
    fn new(gpu: &Gpu, model: &Model, q: &Config4, cap: usize) -> Self {
        let c = &model.cfg;
        let (d, wide) = (c.n_embd, q.hc * c.n_embd);
        let (kd, vd) = (q.dk * q.n_k, q.dk * q.n_v);
        let ch = 2 * kd + vd;
        let n_in = q.ple.as_ref().map_or(0, |p| p.heads() * p.dim);
        Bufs {
            cap,
            x: gpu.alloc(cap * wide),
            xn: gpu.alloc(cap * wide),
            g: gpu.alloc(cap * wide),
            lo: gpu.alloc(cap * (q.hc_rank + q.hc)),
            act: gpu.alloc(cap * q.hc_rank),
            out: gpu.alloc(cap * d),
            a: gpu.alloc(cap * (ch + vd).max(2 * c.q_dim()).max(wide)),
            b: gpu.alloc(cap * ch.max(wide)),
            c: gpu.alloc(cap * vd.max(wide)),
            ba: gpu.alloc(cap * 2 * q.n_v),
            emb: gpu.alloc(cap * n_in),
            val: gpu.alloc(cap * d),
            qi: gpu.alloc(cap * q.idx_heads * q.idx_dim),
            sel: gpu.alloc(cap * keep_blocks(q).unwrap_or(0)),
        }
    }
}

/// The key blocks a query keeps: the most any layer's `top_k` holds.
fn keep_blocks(q: &Config4) -> Option<usize> {
    let ratios = q.ratio.iter().zip(&q.recurrent).filter(|(_, rec)| !**rec);
    ratios.map(|(&r, _)| q.top_k / r).max()
}

/// A session's state on the GPU: the attention layers' KV cache, each DeltaNet layer's state
/// and conv tail, and the n-gram conv's tail.
pub(super) struct State4 {
    kv: Kv,
    delta: Vec<Option<(GpuBuf, GpuBuf)>>,
    /// Each indexed layer's keys, a row per position and per complete block, for `index_cap`
    /// positions.
    index: Vec<Option<(GpuBuf, GpuBuf)>>,
    index_cap: usize,
    /// Every query's score of every block, in a pass that picks blocks.
    scores: Option<GpuBuf>,
    ple_tail: Option<GpuBuf>,
    /// Positions taken in.
    done: usize,
    /// Copies of the recurrent buffers (`recurrent`'s order) at earlier positions, oldest first.
    checkpoints: Vec<(usize, Vec<Vec<f32>>)>,
}

impl State4 {
    /// The buffers a checkpoint copies: each DeltaNet layer's state and conv tail, and the
    /// n-gram conv's tail.
    fn recurrent(&self) -> impl Iterator<Item = &GpuBuf> {
        let delta = self.delta.iter().flatten().flat_map(|(s, t)| [s, t]);
        delta.chain(&self.ple_tail)
    }

    /// Copies the recurrent state at `done`, keeping the latest [`CHECKPOINTS`], as
    /// `qwen4::State::checkpoint` does.
    pub(super) fn checkpoint(&mut self) {
        if self.checkpoints.last().is_some_and(|c| c.0 == self.done) {
            return;
        }
        if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        // SAFETY: every pass waits for the GPU, so none is in flight between calls.
        let copy = self.recurrent().map(|b| unsafe { b.as_slice() }.to_vec());
        self.checkpoints.push((self.done, copy.collect()));
    }

    /// Goes back to the checkpoint at `pos` (or to the start), the one the CPU's state went
    /// back to, dropping those after it.
    fn rewind(&mut self, pos: usize) {
        assert!(
            pos < self.done,
            "a pass at {pos} past the {} taken in",
            self.done
        );
        self.checkpoints.retain(|c| c.0 <= pos);
        let saved = match self.checkpoints.last() {
            Some((at, saved)) if *at == pos => Some(saved.clone()),
            None if pos == 0 => None,
            _ => panic!("no checkpoint of Qwen4's state on Metal at {pos}"),
        };
        for (i, b) in self.recurrent().enumerate() {
            // SAFETY: as in `checkpoint`.
            let to = unsafe { b.as_mut_slice() };
            match &saved {
                Some(s) => to.copy_from_slice(&s[i]),
                None => to.fill(0.0),
            }
        }
        self.done = pos;
    }

    /// Makes room for the indexer's keys at positions `0..need` and, for `n` queries that pick
    /// blocks, their scores, keeping what is there.
    fn reserve(&mut self, m: &Metal, q: &Config4, need: usize, n: usize) {
        if need > self.index_cap {
            let cap = need.max(2 * self.index_cap).min(self.kv.max_ctx);
            for (l, ix) in self.index.iter_mut().enumerate() {
                if let Some((raw, blocks)) = ix {
                    let new = (
                        m.gpu.alloc(cap * q.idx_dim),
                        m.gpu.alloc(cap / q.ratio[l] * q.idx_dim),
                    );
                    // SAFETY: every pass waits for the GPU, so none is in flight between calls.
                    unsafe {
                        new.0.as_mut_slice()[..raw.len()].copy_from_slice(raw.as_slice());
                        new.1.as_mut_slice()[..blocks.len()].copy_from_slice(blocks.as_slice());
                    }
                    *ix = Some(new);
                }
            }
            self.index_cap = cap;
        }
        let scores = (self.index.iter().enumerate())
            .filter(|(l, ix)| ix.is_some() && need / q.ratio[*l] > q.top_k / q.ratio[*l])
            .map(|(l, _)| n * (need / q.ratio[l]))
            .max()
            .unwrap_or(0);
        let have = self.scores.as_ref().map_or(0, |s| s.len());
        if have < scores {
            self.scores = Some(m.gpu.alloc(scores.max(2 * have)));
        }
    }
}

pub(super) fn new_state(m: &Metal, max_ctx: usize) -> State4 {
    let q4 = m.q4.as_ref().expect("Qwen4 offload");
    let delta = q4
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer4::Delta { state, tail, .. } => Some((m.gpu.alloc(state), m.gpu.alloc(tail))),
            Mixer4::Attn { .. } => None,
        })
        .collect();
    let index = q4
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer4::Attn { index: Some(_), .. } => Some((m.gpu.alloc(0), m.gpu.alloc(0))),
            _ => None,
        })
        .collect();
    let ple_tail = q4.layers.iter().find_map(|l| l.ple.as_ref());
    State4 {
        kv: Kv::new(m, KV_INITIAL.min(max_ctx), max_ctx),
        delta,
        index,
        index_cap: 0,
        scores: None,
        ple_tail: ple_tail.map(|p| m.gpu.alloc(p.tail)),
        done: 0,
        checkpoints: Vec::new(),
    }
}

/// Each layer's matrices the GPU reads.
pub(super) fn layer_weights(w: &Weights) -> Vec<Vec<&Weight>> {
    w.layers
        .iter()
        .map(|l| {
            let mut v = vec![&l.hc_attn.down, &l.hc_attn.up, &l.hc_ffn.down, &l.hc_ffn.up];
            match &l.mixer {
                Mixer::Delta(d) => v.extend([&d.qkvz, &d.ba, &d.out]),
                Mixer::Attn(a) => {
                    v.extend([&a.wq, &a.wk, &a.wv, &a.wo]);
                    if let Some(ix) = &a.indexer {
                        v.extend([&ix.q, &ix.k]);
                    }
                }
            }
            if let Some(p) = &l.ple {
                v.extend([&p.key, &p.value]);
            }
            v.extend(super::ffn_weights(&l.ffn));
            v
        })
        .collect()
}

/// The matrices before the output head.
pub(super) fn head_weights(w: &Weights) -> [&Weight; 2] {
    [&w.out_hc.down, &w.out_hc.up]
}

pub(super) fn attach(gpu: &Gpu, model: &Model, n: usize) -> Q4Gpu {
    let w = model.qwen4.as_deref().expect("Qwen4 weights");
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let ch = 2 * q.dk * q.n_k + q.dk * q.n_v;
    let layers = w.layers[..n]
        .iter()
        .map(|l| Layer4 {
            hc_attn: gpu.upload(&l.hc_attn.norm),
            hc_ffn: gpu.upload(&l.hc_ffn.norm),
            mixer: match &l.mixer {
                Mixer::Delta(d) => Mixer4::Delta {
                    conv: gpu.upload(&d.conv),
                    dt_bias: gpu.upload(&d.dt_bias),
                    a: gpu.upload(&d.a),
                    norm: gpu.upload(&d.norm),
                    state: q.n_v * q.dk * q.dk,
                    tail: (q.conv - 1) * ch,
                },
                Mixer::Attn(a) => Mixer4::Attn {
                    q_norm: gpu.upload(&a.q_norm),
                    k_norm: gpu.upload(&a.k_norm),
                    index: (a.indexer.as_ref())
                        .map(|ix| (gpu.upload(&ix.q_norm), gpu.upload(&ix.k_norm))),
                },
            },
            ple: l.ple.as_ref().zip(q.ple.as_ref()).map(|(p, pc)| Ple4 {
                norm_key: gpu.upload(&p.norm_key),
                norm_query: gpu.upload(&p.norm_query),
                norm_conv: gpu.upload(&p.norm_conv),
                conv: gpu.upload(&p.conv),
                tail: (pc.conv - 1) * pc.ngram * q.hc * c.n_embd,
            }),
            expert_strides: gpu_expert_strides(gpu, &l.ffn),
        })
        .collect();
    Q4Gpu {
        layers,
        out_hc: (n == c.n_layer).then(|| gpu.upload(&w.out_hc.norm)),
        scratch: Mutex::new(None),
    }
}

/// [`crate::model::Accelerator::forward_streams`].
pub(super) fn forward(
    m: &Metal,
    model: &Model,
    state: &mut (dyn Any + Send),
    xs: &mut Vec<f32>,
    ple: Option<&[f32]>,
    pos: usize,
    logits: Option<&mut [f32]>,
) -> bool {
    let q4 = m.q4.as_ref().expect("Qwen4 offload");
    let st: &mut State4 = state
        .downcast_mut()
        .expect("state created by this accelerator");
    if pos != st.done {
        st.rewind(pos);
    }
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let (d, wide) = (c.n_embd, q.hc * c.n_embd);
    let n = xs.len() / d;
    st.kv.reserve(m, pos + n);
    st.reserve(m, q, pos + n, n);
    let vocab = model.output.rows;
    let logits = logits.filter(|_| m.covers_all);
    let rows = logits.as_ref().map_or(0, |l| l.len() / vocab);
    let mut guard = q4.scratch.lock().unwrap_or_else(|p| p.into_inner());
    if guard
        .as_ref()
        .is_none_or(|(s, _)| s.cap < n || s.logit_rows < rows.max(1))
    {
        let (cap, have) = guard
            .as_ref()
            .map_or((0, 0), |(s, _)| (s.cap, s.logit_rows));
        let (cap, vocab) = (n.max(cap), if m.covers_all { vocab } else { 0 });
        let s = Scratch::new(&m.gpu, c, m.max_ff, vocab, cap, rows.max(1).max(have));
        *guard = Some((s, Bufs::new(&m.gpu, model, q, cap)));
    }
    let (s, bf) = guard.as_ref().expect("allocated above");
    assert!(n <= bf.cap);
    // SAFETY: the scratch lock is held and no GPU work is in flight.
    unsafe {
        let x = &mut bf.x.as_mut_slice()[..n * wide];
        for (streams, e) in x.chunks_exact_mut(wide).zip(xs.chunks_exact(d)) {
            streams
                .chunks_exact_mut(d)
                .for_each(|s| s.copy_from_slice(e));
        }
        if let Some(e) = ple {
            bf.emb.as_mut_slice()[..e.len()].copy_from_slice(e);
        }
    }
    run(m, q4, model, st, s, bf, n, pos, rows);
    st.done = pos + n;
    // SAFETY: `run` waited for the GPU.
    unsafe {
        if let Some(out) = logits {
            out.copy_from_slice(&s.logits.as_slice()[..out.len()]);
            return true;
        }
        xs.resize(n * wide, 0.0);
        xs.copy_from_slice(&bf.x.as_slice()[..n * wide]);
    }
    false
}

/// Mixes the streams of `n` tokens at `x` into one input each, at `h`, and zeroes `bf.out`;
/// `bf.lo` keeps each stream's output weight.
#[allow(clippy::too_many_arguments)]
fn hc_mix(
    b: &mut Batch<'_>,
    bf: &Bufs,
    mix: &HcMix,
    norm: &GpuBuf,
    x: At<'_>,
    h: At<'_>,
    n: usize,
    q: &Config4,
    d: usize,
    eps: f32,
) {
    let (xn, lo, act, g) = (At(&bf.xn, 0), At(&bf.lo, 0), At(&bf.act, 0), At(&bf.g, 0));
    b.rmsnorm_periodic(x, xn, norm, n * q.hc, d, q.hc, eps);
    mm(b, &mix.down, xn, lo, n);
    let rank = mix.up.cols;
    b.hc_silu(lo, act, n, rank, mix.down.rows, 1.0 / q.hc as f32);
    mm(b, &mix.up, act, g, n);
    b.hc_merge(xn, g, h, At(&bf.out, 0), n, d, q.hc);
}

#[allow(clippy::too_many_arguments)]
fn run(
    m: &Metal,
    q4: &Q4Gpu,
    model: &Model,
    st: &State4,
    s: &Scratch,
    bf: &Bufs,
    n: usize,
    pos: usize,
    rows: usize,
) {
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let w = model.qwen4.as_deref().expect("Qwen4 weights");
    let (d, eps) = (c.n_embd, c.rms_eps);
    let wide = q.hc * d;
    let (x, xb, out) = (At(&bf.x, 0), At(&s.xb, 0), At(&bf.out, 0));
    let mut b = m.gpu.batch();
    b.half = m.kv_half;
    for (l, (layer, g)) in w.layers.iter().zip(&q4.layers).enumerate() {
        if l == 1 && n == 1 {
            b.start(); // a token's first layer runs while the others are queued
        }
        if let (Some(p), Some(gp), Some(pc)) = (&layer.ple, &g.ple, &q.ple) {
            let (emb, key, val) = (At(&bf.emb, 0), At(&bf.a, 0), At(&bf.val, 0));
            let (xn, gated, normed) = (At(&bf.xn, 0), At(&bf.c, 0), At(&bf.b, 0));
            mm(&mut b, &p.key, emb, key, n);
            b.free = true;
            mm(&mut b, &p.value, emb, val, n);
            b.rmsnorm_periodic(x, xn, &gp.norm_query, n * q.hc, d, q.hc, eps);
            b.free = false;
            b.rmsnorm_periodic(key, key, &gp.norm_key, n * q.hc, d, q.hc, eps);
            b.ple_gate(key, xn, val, gated, n * q.hc, d, q.hc);
            b.rmsnorm_periodic(gated, normed, &gp.norm_conv, n * q.hc, d, q.hc, eps);
            let tail = st.ple_tail.as_ref().expect("n-gram conv tail");
            b.conv_silu(
                normed, wide, key, tail, &gp.conv, n, wide, pc.conv, pc.ngram,
            );
            b.add(x, gated, n * wide);
            b.add(x, key, n * wide);
        }
        hc_mix(&mut b, bf, &layer.hc_attn, &g.hc_attn, x, xb, n, q, d, eps);
        match (&layer.mixer, &g.mixer) {
            (
                Mixer::Delta(dl),
                Mixer4::Delta {
                    conv,
                    dt_bias,
                    a,
                    norm,
                    ..
                },
            ) => {
                let (dk, n_k, n_v) = (q.dk, q.n_k, q.n_v);
                let vd = dk * n_v;
                let ch = 2 * dk * n_k + vd;
                let (qkvz, qkv, o, ba) = (At(&bf.a, 0), At(&bf.b, 0), At(&bf.c, 0), At(&bf.ba, 0));
                let (sm, tail) = st.delta[l].as_ref().expect("DeltaNet state");
                mm(&mut b, &dl.qkvz, xb, qkvz, n);
                b.free = true;
                mm(&mut b, &dl.ba, xb, ba, n);
                b.free = false;
                b.conv_silu(qkvz, ch + vd, qkv, tail, conv, n, ch, q.conv, 1);
                let shape = DeltaShape { dk, n_k, n_v, eps };
                let z = At(&bf.a, ch);
                b.delta_net(qkv, z, ch + vd, ba, dt_bias, a, norm, sm, o, n, shape);
                mm(&mut b, &dl.out, o, out, n);
            }
            (
                Mixer::Attn(a),
                Mixer4::Attn {
                    q_norm,
                    k_norm,
                    index,
                },
            ) => {
                let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
                let (q_dim, kv_dim) = (nh * hd, nkv * hd);
                let (di, ih) = (q.idx_dim, q.idx_heads);
                let ratio = q.ratio[l];
                let indexer = (a.indexer.as_ref().zip(index.as_ref())).zip(st.index[l].as_ref());
                let blk = Blocks {
                    n,
                    pos,
                    ratio,
                    keep: q.top_k / ratio,
                };
                // Past `top_k` positions, each query attends to the blocks the indexer picks.
                let sparse = indexer.is_some() && blk.stride() > blk.keep;
                let qi = At(&bf.qi, 0);
                let (qg, qs, k, v) = (At(&bf.a, 0), At(&s.q, 0), At(&s.k, 0), At(&s.v, 0));
                mm(&mut b, &a.wq, xb, qg, n);
                b.free = true;
                mm(&mut b, &a.wk, xb, k, n);
                mm(&mut b, &a.wv, xb, v, n);
                if let Some(((ix, _), (raw, _))) = indexer {
                    mm(&mut b, &ix.k, xb, At(raw, pos * di), n);
                    if sparse {
                        mm(&mut b, &ix.q, xb, qi, n);
                    }
                }
                b.free = false;
                // Each head's query out of its [query | gate] row.
                let gated = Heads {
                    row: 2 * q_dim,
                    head: 2 * hd,
                    off: 0,
                };
                let plain = Heads {
                    row: q_dim,
                    head: hd,
                    off: 0,
                };
                b.copy_heads(qg, gated, qs, plain, n, nh, hd);
                b.free = true;
                b.rmsnorm(k, k, k_norm, n * nkv, hd, eps);
                b.free = false;
                b.rmsnorm(qs, qs, q_norm, n * nh, hd, eps);
                let rope = |heads| RopeArgs {
                    n_tokens: n,
                    n_heads: heads,
                    head_dim: hd,
                    rope_dim: c.rope_dim,
                    pos,
                    theta: c.rope_theta,
                    neox: true,
                    freq_factors: None,
                };
                b.rope(qs, &rope(nh));
                b.free = true;
                b.rope(k, &rope(nkv));
                b.store_kv(v, &st.kv.v[l], pos * kv_dim, n * kv_dim);
                b.free = false;
                b.store_kv(k, &st.kv.k[l], pos * kv_dim, n * kv_dim);
                if let Some(((_, (iq_norm, ik_norm)), (raw, blocks))) = indexer {
                    // The blocks this pass completes; they are kept while every one is attended to.
                    let first = pos / ratio;
                    if blk.stride() > first {
                        let count = blk.stride() - first;
                        let rope = (c.rope_dim, c.rope_theta);
                        b.index_pool(raw, ik_norm, blocks, first, count, ratio, di, rope, eps);
                    }
                    if sparse {
                        b.rmsnorm(qi, qi, iq_norm, n * ih, di, eps);
                        let r = RopeArgs {
                            n_tokens: n,
                            n_heads: ih,
                            head_dim: di,
                            rope_dim: c.rope_dim,
                            pos,
                            theta: c.rope_theta,
                            neox: true,
                            freq_factors: None,
                        };
                        b.rope(qi, &r);
                        let scores = st.scores.as_ref().expect("reserved for the pass");
                        b.index_scores(qi, blocks, scores, blk, ih, di);
                        b.index_topk(scores, &bf.sel, blk);
                    }
                }
                let scale = 1.0 / (hd as f32).sqrt();
                let att = At(&s.att, 0);
                let (kc, vc) = (&st.kv.k[l], &st.kv.v[l]);
                if sparse {
                    let p = AttnParams {
                        n_head: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        n_pos: 0,
                        kv_dim: kv_dim as u32,
                        scale,
                    };
                    b.attention_sparse(qs, kc, vc, att, &st.kv.part, &bf.sel, &p, blk);
                } else if n == 1 {
                    let p = AttnParams {
                        n_head: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        n_pos: (pos + 1) as u32,
                        kv_dim: kv_dim as u32,
                        scale,
                    };
                    b.attention(qs, kc, vc, att, &st.kv.part, &p);
                } else {
                    let p = BatchAttnParams {
                        n_head: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        pos: pos as u32,
                        kv_dim: kv_dim as u32,
                        scale,
                    };
                    b.attention_batch(qs, kc, vc, att, n, &p);
                }
                let gate = Heads { off: hd, ..gated };
                b.mul_sigmoid_heads(att, qg, gate, n, nh, hd);
                mm(&mut b, &a.wo, att, out, n);
            }
            _ => unreachable!("GPU layers built from these"),
        }
        let (inj, rank) = (At(&bf.lo, 0), layer.hc_attn.up.cols);
        b.hc_combine(x, out, inj, n, d, q.hc, rank, layer.hc_attn.down.rows);
        hc_mix(&mut b, bf, &layer.hc_ffn, &g.hc_ffn, x, xb, n, q, d, eps);
        match &layer.ffn {
            Ffn::Moe {
                router,
                experts,
                shared,
                ungated,
                bias,
            } => match g.expert_strides {
                Some(strides) if n == 1 && gpu_routes(c, bias.as_deref()) => m.moe_decode(
                    model,
                    &mut b,
                    s,
                    out,
                    router,
                    experts,
                    shared.as_ref(),
                    ungated.as_deref(),
                    strides,
                ),
                _ => {
                    let e = (experts.as_slice(), shared.as_ref(), ungated.as_deref());
                    b = m.moe(model, b, s, out, router, e, bias.as_deref(), n);
                }
            },
            Ffn::Dense(e) => ffn(&mut b, s, e, xb, out, n),
        }
        let rank = layer.hc_ffn.up.cols;
        b.hc_combine(x, out, inj, n, d, q.hc, rank, layer.hc_ffn.down.rows);
    }
    if rows > 0 {
        let norm = q4.out_hc.as_ref().expect("all layers offloaded");
        let last = At(&bf.x, (n - rows) * wide);
        hc_mix(&mut b, bf, &w.out_hc, norm, last, xb, rows, q, d, eps);
        mm(&mut b, &model.output, xb, At(&s.logits, 0), rows);
    }
    b.finish();
}

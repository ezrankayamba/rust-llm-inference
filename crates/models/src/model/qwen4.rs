//! Qwen4 (`qwen4exp`) on the CPU, after llama.cpp's `src/models/qwen4exp.cpp` and
//! `scripts/ref_forward_qwen4.py`, which checks it.
//!
//! The residual is `hc` streams of `n_embd`. Before a layer's token mixer and again before its
//! MoE, the streams are normed and mixed into one input by per-stream sigmoid weights from a
//! low-rank map (a hyper-connection), and the block's output is added back into every stream
//! with a weight of its own. Three layers in four are gated DeltaNet, whose state is a matrix
//! per head rather than a cache; the rest attend over the key blocks an indexer picks, which is
//! all of them below `top_k` positions. Layer `ple.layers` first adds an n-gram hash embedding.
//!
//! A recurrent state can't drop its last positions as a KV cache can, so [`State`] keeps
//! checkpoints of it, and a session truncated below what its state has taken in goes back to
//! the last checkpoint at or before the new length and runs the tokens after it again on the
//! next forward pass ([`Session::truncate`]).

use super::{Ffn, KvCache, Model, Session, Weight, check_shape, moe_ffn, vector, weight};
use crate::config::{Ple as PleConfig, Qwen4 as Config4};
use rayon::prelude::*;
use rli_core::ops::{self, Rope};
use rli_core::simd;
use rli_gguf::{Error, Gguf, Result};
use std::ops::Range;

/// Forward passes of one token between checkpoints of the recurrent state.
const CHECKPOINT_EVERY: usize = 512;
/// Prompt tokens per pass (and per [`Model::prompt_slice`]) without an accelerator. Each of the
/// 256 experts then gets 16 tokens on average where 128-token chunks gave it 4, under the x86
/// block kernel's 8 (`qdot::BLOCK_MIN_TOKENS`): CPU-only pp512 on a Core Ultra 9 285 103 -> 128
/// tok/s, on an M4 114 -> 125, for 150 MB more scratch. With some layers on Metal (the model
/// larger than the M4's memory) chunks stay at 128: at 512, pp512 swung between 63 and 109
/// tok/s where it had run 139-141.
pub(super) const CPU_CHUNK: usize = 512;
/// Checkpoints a session keeps, the latest ones (each a copy of every DeltaNet layer's state:
/// 63 MB for Qwen4-35B-A3B).
pub(crate) const CHECKPOINTS: usize = 4;

/// A hyper-connection: the streams' norm, the low-rank map down (its last `hc` rows, where it
/// has them, are each stream's output weight) and back up to a weight per stream and value.
pub(crate) struct HcMix {
    pub(crate) norm: Vec<f32>,
    pub(crate) down: Weight,
    pub(crate) up: Weight,
    pub(crate) inject: bool,
}

pub(crate) struct Delta {
    /// Rows: queries, keys and values (the conv's channels), then the output gate `z`.
    pub(crate) qkvz: Weight,
    /// Rows: each value head's beta, then its alpha.
    pub(crate) ba: Weight,
    /// Per channel, the conv's taps, oldest first.
    pub(crate) conv: Vec<f32>,
    pub(crate) dt_bias: Vec<f32>,
    /// `-exp(A_log)` per value head.
    pub(crate) a: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) out: Weight,
}

pub(crate) struct Indexer {
    pub(crate) q: Weight,
    pub(crate) k: Weight,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
}

pub(crate) struct Attn {
    /// Per head: its query, then a gate per value of its output.
    pub(crate) wq: Weight,
    pub(crate) wk: Weight,
    pub(crate) wv: Weight,
    pub(crate) wo: Weight,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) indexer: Option<Indexer>,
}

pub(crate) enum Mixer {
    Delta(Delta),
    Attn(Attn),
}

pub(crate) struct Ple {
    pub(crate) key: Weight,
    pub(crate) value: Weight,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    /// Per channel, the conv's taps, oldest first.
    pub(crate) conv: Vec<f32>,
}

pub(crate) struct Layer {
    pub(crate) hc_attn: HcMix,
    pub(crate) hc_ffn: HcMix,
    pub(crate) mixer: Mixer,
    pub(crate) ffn: Ffn,
    pub(crate) ple: Option<Ple>,
}

pub(crate) struct Weights {
    pub(crate) layers: Vec<Layer>,
    pub(crate) out_hc: HcMix,
    /// The n-gram embedding table.
    pub(crate) table: Option<Weight>,
}

#[derive(Clone, Default)]
struct DeltaState {
    /// Per value head, `S[i][j]` for key dim `i` and value dim `j`.
    s: Vec<f32>,
    /// The conv's input at the last `conv - 1` positions, oldest first.
    tail: Vec<f32>,
}

/// An attention layer's indexer keys: each position's own, and each complete block's, pooled,
/// normed and rotated. Both are indexed by position, so they truncate like the KV cache.
#[derive(Default)]
struct IndexState {
    raw: Vec<f32>,
    blocks: Vec<f32>,
}

#[derive(Clone)]
struct Checkpoint {
    pos: usize,
    delta: Vec<DeltaState>,
    ple_tail: Vec<f32>,
}

/// A session's state beyond its KV cache.
pub(crate) struct State {
    /// Positions the state has taken in; the session's tokens past it run again first.
    done: usize,
    delta: Vec<DeltaState>,
    index: Vec<IndexState>,
    /// The n-gram conv's input at its last `(conv - 1) * ngram` positions, oldest first.
    ple_tail: Vec<f32>,
    checkpoints: Vec<Checkpoint>,
    /// The indexer's key size, and each layer's key block size.
    idx_dim: usize,
    ratios: Vec<usize>,
}

impl State {
    fn zero(&self) -> Checkpoint {
        Checkpoint {
            pos: 0,
            delta: self
                .delta
                .iter()
                .map(|d| DeltaState {
                    s: vec![0.0; d.s.len()],
                    tail: vec![0.0; d.tail.len()],
                })
                .collect(),
            ple_tail: vec![0.0; self.ple_tail.len()],
        }
    }

    /// Goes back to the latest checkpoint at or before `n` if the state has taken in more, and
    /// returns how many positions it has taken in.
    pub(crate) fn rewind(&mut self, n: usize) -> usize {
        if n >= self.done {
            return self.done;
        }
        self.checkpoints.retain(|c| c.pos <= n);
        let cp = match self.checkpoints.last() {
            Some(c) => c.clone(),
            None => self.zero(),
        };
        self.done = cp.pos;
        self.delta = cp.delta;
        self.ple_tail = cp.ple_tail;
        for (ix, &r) in self.index.iter_mut().zip(&self.ratios) {
            ix.raw.truncate(cp.pos * self.idx_dim);
            ix.blocks
                .truncate(cp.pos.checked_div(r).unwrap_or(0) * self.idx_dim);
        }
        self.done
    }

    fn checkpoint(&mut self) {
        if self.checkpoints.last().is_some_and(|c| c.pos == self.done) {
            return;
        }
        if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push(Checkpoint {
            pos: self.done,
            delta: self.delta.clone(),
            ple_tail: self.ple_tail.clone(),
        });
    }

    pub(crate) fn bytes(&self) -> usize {
        let delta = |d: &[DeltaState]| d.iter().map(|d| d.s.len() + d.tail.len()).sum::<usize>();
        let index: usize = self
            .index
            .iter()
            .map(|i| i.raw.len() + i.blocks.len())
            .sum();
        let cps: usize = self
            .checkpoints
            .iter()
            .map(|c| delta(&c.delta) + c.ple_tail.len())
            .sum();
        4 * (delta(&self.delta) + index + self.ple_tail.len() + cps)
    }
}

fn mix(g: &Gguf, prefix: &str, inject: bool, q: &Config4, n_embd: usize) -> Result<HcMix> {
    let n = |s: &str| format!("{prefix}{s}");
    let wide = q.hc * n_embd;
    let down = weight(
        g,
        &n(if inject {
            "down_inject.weight"
        } else {
            "down.weight"
        }),
    )?;
    let up = weight(g, &n("up.weight"))?;
    check_shape(
        &n("down"),
        &down,
        q.hc_rank + if inject { q.hc } else { 0 },
        wide,
    )?;
    check_shape(&n("up"), &up, wide, q.hc_rank)?;
    Ok(HcMix {
        norm: vector(g, &n("norm.weight"), wide)?,
        down,
        up,
        inject,
    })
}

pub(super) fn load(g: &Gguf, cfg: &crate::config::Config) -> Result<Weights> {
    let q = cfg.qwen4.as_ref().expect("Qwen4 config");
    let d = cfg.n_embd;
    let wide = q.hc * d;
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        let p = |s: &str| format!("blk.{i}.{s}");
        let w = |s: &str, rows: usize, cols: usize| {
            let w = weight(g, &p(s))?;
            check_shape(&p(s), &w, rows, cols)?;
            Ok::<_, Error>(w)
        };
        let v = |s: &str, len: usize| vector(g, &p(s), len);
        let mixer = if q.recurrent[i] {
            let (kd, vd) = (q.dk * q.n_k, q.dk * q.n_v);
            let ch = 2 * kd + vd;
            Mixer::Delta(Delta {
                qkvz: w("attn_qkv_gate.weight", ch + vd, d)?,
                ba: w("ssm_beta_alpha.weight", 2 * q.n_v, d)?,
                conv: v("ssm_conv1d.weight", ch * q.conv)?,
                dt_bias: v("ssm_dt.bias", q.n_v)?,
                a: v("ssm_a", q.n_v)?,
                norm: v("ssm_norm.weight", q.dk)?,
                out: w("ssm_out.weight", d, vd)?,
            })
        } else {
            let (hd, nh, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv);
            let indexer = match g.tensor(&p("indexer.k_proj.weight")) {
                Some(_) => Some(Indexer {
                    q: w("indexer.q_proj.weight", q.idx_heads * q.idx_dim, d)?,
                    k: w("indexer.k_proj.weight", q.idx_dim, d)?,
                    q_norm: v("indexer.q_norm.weight", q.idx_dim)?,
                    k_norm: v("indexer.k_norm.weight", q.idx_dim)?,
                }),
                None => None,
            };
            Mixer::Attn(Attn {
                wq: w("attn_q.weight", 2 * nh * hd, d)?,
                wk: w("attn_k.weight", nkv * hd, d)?,
                wv: w("attn_v.weight", nkv * hd, d)?,
                wo: w("attn_output.weight", d, nh * hd)?,
                q_norm: v("attn_q_norm.weight", hd)?,
                k_norm: v("attn_k_norm.weight", hd)?,
                indexer,
            })
        };
        let ple = match &q.ple {
            Some(pc) if pc.layers.contains(&i) => {
                let n_in = pc.heads() * pc.dim;
                Some(Ple {
                    key: w("ple_key.weight", wide, n_in)?,
                    value: w("ple_value.weight", d, n_in)?,
                    norm_key: v("ple_norm_key.weight", wide)?,
                    norm_query: v("ple_norm_query.weight", wide)?,
                    norm_conv: v("ple_norm_conv.weight", wide)?,
                    conv: v("ple_conv1d.weight", wide * pc.conv)?,
                })
            }
            _ => None,
        };
        layers.push(Layer {
            hc_attn: mix(g, &p("hc_attn_"), true, q, d)?,
            hc_ffn: mix(g, &p("hc_ffn_"), true, q, d)?,
            mixer,
            ffn: moe_ffn(g, &p, cfg)?,
            ple,
        });
    }
    let table = match &q.ple {
        Some(pc) => {
            let t = weight(g, "per_layer_token_embd.weight")?;
            check_shape("per_layer_token_embd", &t, t.rows, pc.dim)?;
            let fits = pc
                .offsets
                .iter()
                .zip(&pc.sizes)
                .all(|(&o, &s)| o.checked_add(s).is_some_and(|e| e <= t.rows as u64));
            if !fits {
                return Err(Error::Format(format!(
                    "n-gram hash rows past the {} of per_layer_token_embd",
                    t.rows
                )));
            }
            Some(t)
        }
        None => None,
    };
    Ok(Weights {
        layers,
        out_hc: mix(g, "output_hc_", false, q, d)?,
        table,
    })
}

/// The CPU's state for layers `first..`: an accelerator keeps its own for the layers before,
/// and copying state that is never read was 35 ms a checkpoint with every layer on a GPU.
pub(super) fn new_state(cfg: &crate::config::Config, first: usize) -> State {
    let q = cfg.qwen4.as_ref().expect("Qwen4 config");
    let ch = 2 * q.dk * q.n_k + q.dk * q.n_v;
    let delta = q
        .recurrent
        .iter()
        .enumerate()
        .map(|(l, &r)| match r && l >= first {
            true => DeltaState {
                s: vec![0.0; q.n_v * q.dk * q.dk],
                tail: vec![0.0; (q.conv - 1) * ch],
            },
            false => DeltaState::default(),
        })
        .collect();
    let ple_tail = q.ple.as_ref().map_or(0, |p| (p.conv - 1) * p.ngram) * q.hc * cfg.n_embd;
    State {
        done: 0,
        delta,
        index: q.recurrent.iter().map(|_| IndexState::default()).collect(),
        ple_tail: vec![0.0; ple_tail],
        checkpoints: Vec::new(),
        idx_dim: q.idx_dim,
        ratios: q.ratio.clone(),
    }
}

/// Items per parallel task for items of `len` values: about 16K values a task, so a decoded
/// token's few rows (its 4 streams, a layer's heads) stay on the calling thread, where waking
/// the pool for them cost more than the work.
fn per_task(len: usize) -> usize {
    (1usize << 14).div_ceil(len)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out[t][c] = Σ_k w[c][k] · inp[t + k·dil][c]` over rows of `ch` channels, where `inp` is the
/// conv's last `(K - 1)·dil` inputs then this pass's.
fn causal_conv(inp: &[f32], w: &[f32], dil: usize, ch: usize, out: &mut [f32]) {
    let taps = w.len() / ch;
    out.par_chunks_exact_mut(ch).enumerate().for_each(|(t, o)| {
        for (c, o) in o.iter_mut().enumerate() {
            let w = &w[c * taps..][..taps];
            *o = (0..taps).map(|k| w[k] * inp[(t + k * dil) * ch + c]).sum();
        }
    });
}

/// Appends `new` to `tail`'s rows and returns the joined rows; `tail` keeps the last of them.
fn with_tail(tail: &mut [f32], new: &[f32]) -> Vec<f32> {
    let mut inp = Vec::with_capacity(tail.len() + new.len());
    inp.extend_from_slice(tail);
    inp.extend_from_slice(new);
    let keep = tail.len();
    tail.copy_from_slice(&inp[inp.len() - keep..]);
    inp
}

/// `out = Σ_t w[t] · rows` over the cache positions in `ranges`, which `scores` follow.
fn weighted_ranges(
    cache: &KvCache,
    ranges: &[Range<usize>],
    at: usize,
    stride: usize,
    scores: &[f32],
    out: &mut [f32],
    tmp: &mut Vec<f32>,
) {
    let mut s = 0;
    for (i, r) in ranges.iter().enumerate() {
        let w = &scores[s..s + r.len()];
        if i == 0 {
            cache.weighted_sum(at + r.start * stride, stride, w, out);
        } else {
            tmp.resize(out.len(), 0.0);
            cache.weighted_sum(at + r.start * stride, stride, w, tmp);
            ops::add_assign(out, tmp);
        }
        s += r.len();
    }
}

impl Model {
    fn q4(&self) -> (&Weights, &Config4) {
        (
            self.qwen4.as_deref().expect("Qwen4 weights"),
            self.cfg.qwen4.as_ref().expect("Qwen4 config"),
        )
    }

    /// [`Model::forward_rows`] for Qwen4: the tokens the state has yet to take in, then these.
    pub(super) fn qwen4_forward(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        rows: usize,
    ) -> Option<Vec<f32>> {
        if tokens.is_empty() {
            return None;
        }
        let (w, q) = self.q4();
        let d = self.cfg.n_embd;
        let wide = q.hc * d;
        let st = sess.rec.as_deref_mut().expect("a Qwen4 session");
        let start = st.done;
        let mut ids = sess.tokens[start..].to_vec();
        ids.extend_from_slice(tokens);
        // The tokens before `start` that an n-gram at `start` reads.
        let back = q.ple.as_ref().map_or(0, |p| p.ngram - 1).min(start);
        let mut hist = sess.tokens[start - back..start].to_vec();
        hist.extend_from_slice(&ids);

        let n = ids.len();
        let mut last = Vec::new();
        let mut logits = Vec::new();
        // The CPU's chunks, or an accelerator's that runs every layer (on CUDA past 128 tokens
        // its matrices take the f16 GEMM).
        let size = match &self.accel {
            Some(a) if a.layers() == self.cfg.n_layer => a.prompt_slice(),
            Some(_) => super::CPU_CHUNK,
            None => CPU_CHUNK,
        };
        for (c, chunk) in ids.chunks(size).enumerate() {
            let at = c * size;
            let (pos, m) = (start + at, chunk.len());
            let hist = &hist[..back + at + m];
            let mut x = self.q4_embed(chunk);
            let emb = q.ple.as_ref().map(|pc| self.ple_emb(pc, w, hist, pos, m));
            let tail = super::rows_in(at, at + m, n, rows);
            let mut first = 0;
            if let Some(a) = &self.accel {
                let state = sess.accel.get_or_insert_with(|| a.new_state(sess.max_ctx));
                let mut l = vec![0.0; tail * self.output.rows];
                let want = (tail > 0).then_some(&mut l[..]);
                if a.forward_streams(self, state.as_mut(), &mut x, emb.as_deref(), pos, want) {
                    if logits.is_empty() {
                        logits = l;
                    } else {
                        logits.extend_from_slice(&l);
                    }
                    continue;
                }
                first = a.layers();
            } else {
                x = spread(&x, d, q.hc);
            }
            let (kc, vc) = (&mut sess.k, &mut sess.v);
            self.q4_layers(w, q, st, kc, vc, emb.as_deref(), &mut x, pos, m, first);
            last.extend_from_slice(&x[(m - tail) * wide..]);
        }
        st.done = start + n;
        if tokens.len() > 1
            || st.checkpoints.last().map_or(0, |c| c.pos) + CHECKPOINT_EVERY <= st.done
        {
            st.checkpoint();
            if let (Some(a), Some(state)) = (&self.accel, sess.accel.as_mut()) {
                a.checkpoint(state.as_mut());
            }
        }
        sess.tokens.extend_from_slice(tokens);
        if rows == 0 {
            return None;
        }
        if !logits.is_empty() {
            return Some(logits);
        }
        let (h, _) = self.hc_mix(&w.out_hc, &last, rows);
        let mut logits = vec![0.0; rows * self.output.rows];
        self.matmul(&self.output, &h, &mut logits, rows);
        Some(logits)
    }

    /// The residual streams of `ids`: each stream starts as the token's embedding.
    /// `y = W x` over `n` rows for each job: one token's in one parallel pass.
    fn matmuls(&self, jobs: &mut [(&Weight, &[f32], &mut [f32])], n: usize) {
        if n == 1 {
            return self.matvecs(jobs);
        }
        for (w, x, y) in jobs {
            self.matmul(w, x, y, n);
        }
    }

    /// The tokens' embeddings, `n_embd` a token: every residual stream's start ([`spread`]).
    fn q4_embed(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let embd = self.mat(&self.embd);
        let mut x = vec![0.0; ids.len() * d];
        x.par_chunks_exact_mut(d).zip(ids).for_each(|(x, &t)| {
            embd.dequantize_row_into(t as usize, x);
            super::apply_scale(&self.embd, x);
        });
        x
    }

    /// Runs layers `first..` over the residual streams `x` of `n` tokens at positions `pos..`;
    /// `emb` is their n-gram embedding rows ([`Model::ple_emb`]).
    #[allow(clippy::too_many_arguments)]
    fn q4_layers(
        &self,
        w: &Weights,
        q: &Config4,
        st: &mut State,
        kc: &mut [KvCache],
        vc: &mut [KvCache],
        emb: Option<&[f32]>,
        x: &mut [f32],
        pos: usize,
        n: usize,
        first: usize,
    ) {
        let d = self.cfg.n_embd;
        let mut out = vec![0.0; n * d];
        for (l, layer) in w.layers.iter().enumerate().skip(first) {
            if let (Some(ple), Some(pc), Some(emb)) = (&layer.ple, &q.ple, emb) {
                self.q4_ple(ple, pc, q, &mut st.ple_tail, x, emb, n);
            }
            let (h, inj) = self.hc_mix(&layer.hc_attn, x, n);
            match &layer.mixer {
                Mixer::Delta(dl) => self.delta_net(dl, q, &mut st.delta[l], &h, &mut out, n),
                Mixer::Attn(a) => {
                    let ix = &mut st.index[l];
                    self.qsa(
                        a, q, q.ratio[l], &mut kc[l], &mut vc[l], ix, &h, &mut out, pos, n,
                    )
                }
            }
            hc_combine(x, &out, &inj, q.hc, d);
            let (h, inj) = self.hc_mix(&layer.hc_ffn, x, n);
            self.moe(&layer.ffn, &h, &mut out, n);
            hc_combine(x, &out, &inj, q.hc, d);
        }
    }

    /// Mixes each row's streams into one input; returns those and, with `inject`, each
    /// stream's output weight before its sigmoid.
    fn hc_mix(&self, m: &HcMix, x: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let d = self.cfg.n_embd;
        let wide = m.norm.len();
        let hc = wide / d;
        let eps = self.cfg.rms_eps;
        let mut xn = vec![0.0; n * wide];
        xn.par_chunks_exact_mut(d)
            .zip(x.par_chunks_exact(d))
            .enumerate()
            .with_min_len(per_task(d))
            .for_each(|(i, (o, r))| {
                let s = i % hc;
                ops::rmsnorm(o, r, &m.norm[s * d..(s + 1) * d], eps)
            });
        let rank = m.up.cols;
        let mut lo = vec![0.0; n * m.down.rows];
        self.matmul(&m.down, &xn, &mut lo, n);
        let inv = 1.0 / hc as f32;
        let mut act = vec![0.0; n * rank];
        let mut inj = Vec::new();
        for (a, r) in act.chunks_exact_mut(rank).zip(lo.chunks_exact(m.down.rows)) {
            a.iter_mut()
                .zip(r)
                .for_each(|(a, &v)| *a = ops::silu(v * inv));
            if m.inject {
                inj.extend(r[rank..].iter().map(|&v| v * inv));
            }
        }
        let mut gate = vec![0.0; n * wide];
        self.matmul(&m.up, &act, &mut gate, n);
        let mut h = vec![0.0; n * d];
        h.par_chunks_exact_mut(d).enumerate().for_each(|(t, h)| {
            let (xn, g) = (&xn[t * wide..][..wide], &gate[t * wide..][..wide]);
            for (j, h) in h.iter_mut().enumerate() {
                let sum: f32 = (0..hc).map(|s| xn[s * d + j] * sigmoid(g[s * d + j])).sum();
                *h = sum * inv;
            }
        });
        (h, inj)
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_net(
        &self,
        dl: &Delta,
        q: &Config4,
        st: &mut DeltaState,
        h: &[f32],
        out: &mut [f32],
        n: usize,
    ) {
        let (dk, n_k, n_v) = (q.dk, q.n_k, q.n_v);
        let (kd, vd) = (dk * n_k, dk * n_v);
        let ch = 2 * kd + vd;
        let eps = self.cfg.rms_eps;
        let mut qkvz = vec![0.0; n * (ch + vd)];
        let mut ba = vec![0.0; n * 2 * n_v];
        self.matmuls(&mut [(&dl.qkvz, h, &mut qkvz), (&dl.ba, h, &mut ba)], n);

        let mut qkv = Vec::with_capacity(n * ch);
        for r in qkvz.chunks_exact(ch + vd) {
            qkv.extend_from_slice(&r[..ch]);
        }
        let inp = with_tail(&mut st.tail, &qkv);
        causal_conv(&inp, &dl.conv, 1, ch, &mut qkv);
        qkv.par_chunks_exact_mut(dk)
            .enumerate()
            .with_min_len(per_task(dk))
            .for_each(|(i, v)| {
                v.iter_mut().for_each(|v| *v = ops::silu(*v));
                // Queries and keys are scaled to unit length.
                if i % (ch / dk) < 2 * n_k {
                    let norm = 1.0 / (simd::dot(v, v) + eps).sqrt();
                    v.iter_mut().for_each(|v| *v *= norm);
                }
            });
        // Per token and value head: beta, and the state's decay.
        let (mut beta, mut decay) = (vec![0.0; n * n_v], vec![0.0; n * n_v]);
        for t in 0..n {
            for hh in 0..n_v {
                let r = &ba[t * 2 * n_v..];
                beta[t * n_v + hh] = sigmoid(r[hh]);
                let a = r[n_v + hh] + dl.dt_bias[hh];
                let softplus = if a > 20.0 { a } else { a.exp().ln_1p() };
                decay[t * n_v + hh] = (softplus * dl.a[hh]).exp();
            }
        }

        // The recurrence, a value head at a time: S = decay S; delta = (v - kᵀS) beta;
        // S += k deltaᵀ; o = qᵀS / sqrt(dk). One read of S gives kᵀS and qᵀS before the update,
        // and qᵀ(k deltaᵀ) is (q · k) delta.
        let mut o = vec![0.0; n * vd];
        let scale = 1.0 / (dk as f32).sqrt();
        let heads: Vec<(usize, &mut [f32])> = st.s.chunks_exact_mut(dk * dk).enumerate().collect();
        let outs: Vec<Vec<f32>> = heads
            .into_par_iter()
            .map(|(hh, s)| {
                let kh = hh % n_k;
                let mut res = vec![0.0; n * dk];
                let (mut ks, mut qs) = (vec![0.0; dk], vec![0.0; dk]);
                for t in 0..n {
                    let row = &qkv[t * ch..][..ch];
                    let qv = &row[kh * dk..][..dk];
                    let kv = &row[kd + kh * dk..][..dk];
                    let vv = &row[2 * kd + hh * dk..][..dk];
                    let (dc, b) = (decay[t * n_v + hh], beta[t * n_v + hh]);
                    ks.fill(0.0);
                    qs.fill(0.0);
                    for (i, srow) in s.chunks_exact(dk).enumerate() {
                        let (ki, qi) = (kv[i], qv[i]);
                        for j in 0..dk {
                            ks[j] += ki * srow[j];
                            qs[j] += qi * srow[j];
                        }
                    }
                    let qk = simd::dot(qv, kv);
                    // delta, then the output, in ks and qs.
                    for j in 0..dk {
                        ks[j] = (vv[j] - dc * ks[j]) * b;
                        qs[j] = (dc * qs[j] + qk * ks[j]) * scale;
                    }
                    for (i, srow) in s.chunks_exact_mut(dk).enumerate() {
                        let ki = kv[i];
                        for j in 0..dk {
                            srow[j] = dc * srow[j] + ki * ks[j];
                        }
                    }
                    res[t * dk..][..dk].copy_from_slice(&qs);
                }
                res
            })
            .collect();
        for (hh, r) in outs.iter().enumerate() {
            for t in 0..n {
                o[t * vd + hh * dk..][..dk].copy_from_slice(&r[t * dk..][..dk]);
            }
        }
        // Normed per head, gated by z.
        o.par_chunks_exact_mut(dk)
            .enumerate()
            .with_min_len(per_task(dk))
            .for_each(|(i, oh)| {
                let (t, hh) = (i / n_v, i % n_v);
                let z = &qkvz[t * (ch + vd) + ch + hh * dk..][..dk];
                let src = oh.to_vec();
                ops::rmsnorm(oh, &src, &dl.norm, eps);
                oh.iter_mut().zip(z).for_each(|(o, &z)| *o *= sigmoid(z));
            });
        self.matmul(&dl.out, &o, out, n);
    }

    /// Gated attention over the key blocks the indexer picks for each query (QSA).
    #[allow(clippy::too_many_arguments)]
    fn qsa(
        &self,
        a: &Attn,
        q: &Config4,
        ratio: usize,
        kc: &mut KvCache,
        vc: &mut KvCache,
        ix: &mut IndexState,
        h: &[f32],
        out: &mut [f32],
        pos: usize,
        n: usize,
    ) {
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let eps = c.rms_eps;
        let rope = Rope {
            head_dim: hd,
            rope_dim: c.rope_dim,
            theta: c.rope_theta,
            neox: true,
            freq_factors: None,
        };
        let mut qg = vec![0.0; n * 2 * q_dim];
        let (mut k, mut v) = (vec![0.0; n * kv_dim], vec![0.0; n * kv_dim]);
        self.matmuls(
            &mut [(&a.wq, h, &mut qg), (&a.wk, h, &mut k), (&a.wv, h, &mut v)],
            n,
        );
        let mut qs = vec![0.0; n * q_dim];
        qs.par_chunks_exact_mut(q_dim)
            .enumerate()
            .for_each(|(t, qr)| {
                for (hh, qh) in qr.chunks_exact_mut(hd).enumerate() {
                    ops::rmsnorm(qh, &qg[t * 2 * q_dim + hh * 2 * hd..][..hd], &a.q_norm, eps);
                }
                rope.apply(qr, nh, pos + t);
            });
        k.par_chunks_exact_mut(kv_dim)
            .enumerate()
            .for_each(|(t, kr)| {
                for kh in kr.chunks_exact_mut(hd) {
                    let src = kh.to_vec();
                    ops::rmsnorm(kh, &src, &a.k_norm, eps);
                }
                rope.apply(kr, nkv, pos + t);
            });
        kc.push(&k);
        vc.push(&v);

        // Each query's positions: every one up to its own, or the blocks the indexer picks.
        let keep_blocks = q.top_k / ratio;
        // A list of one range, every position: a list of ranges, not a range's positions.
        #[allow(clippy::single_range_in_vec_init)]
        let all = |t: usize| vec![0..pos + t + 1];
        let ranges: Vec<Vec<Range<usize>>> = match &a.indexer {
            Some(ind) if (pos + n) / ratio > keep_blocks => {
                let qi = self.index_queries(ind, q, ratio, ix, h, pos, n);
                let (di, ih) = (q.idx_dim, q.idx_heads);
                let blocks = &ix.blocks;
                let scale = 1.0 / (di as f32).sqrt();
                (0..n)
                    .into_par_iter()
                    .map(|t| {
                        let p = pos + t + 1;
                        let nv = p / ratio;
                        if nv <= keep_blocks {
                            return all(t);
                        }
                        let qt = &qi[t * ih * di..][..ih * di];
                        let score: Vec<f32> = blocks[..nv * di]
                            .chunks_exact(di)
                            .map(|b| {
                                qt.chunks_exact(di)
                                    .map(|qh| simd::dot(qh, b).max(0.0))
                                    .sum::<f32>()
                                    * scale
                            })
                            .collect();
                        let mut order: Vec<usize> = (0..nv).collect();
                        order.sort_by(|&x, &y| score[y].total_cmp(&score[x]).then(x.cmp(&y)));
                        let mut kept = order[..keep_blocks].to_vec();
                        kept.sort_unstable();
                        let mut r: Vec<Range<usize>> = Vec::new();
                        for b in kept {
                            match r.last_mut() {
                                Some(l) if l.end == b * ratio => l.end += ratio,
                                _ => r.push(b * ratio..(b + 1) * ratio),
                            }
                        }
                        let tail = p - p % ratio..p;
                        match r.last_mut() {
                            Some(l) if l.end == tail.start => l.end = tail.end,
                            _ if tail.is_empty() => {}
                            _ => r.push(tail),
                        }
                        r
                    })
                    .collect()
            }
            Some(ind) => {
                // The blocks are kept up to date even while every one is attended to.
                self.index_queries(ind, q, ratio, ix, h, pos, 0);
                (0..n).map(all).collect()
            }
            None => (0..n).map(all).collect(),
        };

        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc) = (&*kc, &*vc);
        let mut att = vec![0.0; n * q_dim];
        att.par_chunks_mut(hd)
            .zip(qs.par_chunks(hd))
            .enumerate()
            .for_each_init(
                || (Vec::new(), Vec::new()),
                |(scores, tmp), (j, (o, qh))| {
                    let (t, hh) = (j / nh, j % nh);
                    let at = (hh / group) * hd;
                    let r = &ranges[t];
                    scores.resize(r.iter().map(|r| r.len()).sum(), 0.0);
                    let mut s = 0;
                    for r in r {
                        kc.dots(
                            at + r.start * kv_dim,
                            kv_dim,
                            qh,
                            &mut scores[s..s + r.len()],
                        );
                        s += r.len();
                    }
                    scores.iter_mut().for_each(|s| *s *= scale);
                    ops::softmax(scores);
                    weighted_ranges(vc, r, at, kv_dim, scores, o, tmp);
                    let gate = &qg[t * 2 * q_dim + hh * 2 * hd + hd..][..hd];
                    o.iter_mut().zip(gate).for_each(|(o, &g)| *o *= sigmoid(g));
                },
            );
        self.matmul(&a.wo, &att, out, n);
    }

    /// Adds this pass's keys to the indexer's (pooling the blocks they complete), and returns
    /// the indexer's queries for the first `nq` rows, normed and rotated.
    #[allow(clippy::too_many_arguments)]
    fn index_queries(
        &self,
        ind: &Indexer,
        q: &Config4,
        ratio: usize,
        ix: &mut IndexState,
        h: &[f32],
        pos: usize,
        nq: usize,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let (di, ih) = (q.idx_dim, q.idx_heads);
        let n = h.len() / c.n_embd;
        let rope = Rope {
            head_dim: di,
            rope_dim: c.rope_dim,
            theta: c.rope_theta,
            neox: true,
            freq_factors: None,
        };
        let mut k = vec![0.0; n * di];
        self.matmul(&ind.k, h, &mut k, n);
        ix.raw.extend_from_slice(&k);
        // A block's key: the mean of its positions' keys, normed, rotated to its first position.
        let mut mean = vec![0.0; di];
        while (ix.blocks.len() / di + 1) * ratio <= ix.raw.len() / di {
            let b = ix.blocks.len() / di;
            mean.fill(0.0);
            for r in ix.raw[b * ratio * di..][..ratio * di].chunks_exact(di) {
                ops::add_assign(&mut mean, r);
            }
            mean.iter_mut().for_each(|m| *m /= ratio as f32);
            let mut pk = vec![0.0; di];
            ops::rmsnorm(&mut pk, &mean, &ind.k_norm, c.rms_eps);
            rope.apply(&mut pk, 1, b * ratio);
            ix.blocks.extend_from_slice(&pk);
        }
        let mut qi = vec![0.0; nq * ih * di];
        if nq > 0 {
            self.matmul(&ind.q, &h[..nq * c.n_embd], &mut qi, nq);
            qi.par_chunks_exact_mut(ih * di)
                .enumerate()
                .for_each(|(t, r)| {
                    for qh in r.chunks_exact_mut(di) {
                        let src = qh.to_vec();
                        ops::rmsnorm(qh, &src, &ind.q_norm, c.rms_eps);
                    }
                    rope.apply(r, ih, pos + t);
                });
        }
        qi
    }

    /// The n-gram embedding's table rows for the last `n` tokens of `hist`, at positions
    /// `pos..`: `pc.heads()` rows of `pc.dim` per token.
    pub(crate) fn ple_emb(
        &self,
        pc: &PleConfig,
        w: &Weights,
        hist: &[u32],
        pos: usize,
        n: usize,
    ) -> Vec<f32> {
        let table = self.mat(w.table.as_ref().expect("n-gram table"));
        let n_in = pc.heads() * pc.dim;
        let first = hist.len() - n;
        let mut emb = vec![0.0; n * n_in];
        emb.par_chunks_exact_mut(n_in)
            .enumerate()
            .for_each(|(t, e)| {
                for (r, row) in ngram_rows(pc, hist, first + t, pos + t)
                    .into_iter()
                    .zip(e.chunks_exact_mut(pc.dim))
                {
                    table.dequantize_row_into(r as usize, row);
                }
            });
        emb
    }

    #[allow(clippy::too_many_arguments)]
    fn q4_ple(
        &self,
        ple: &Ple,
        pc: &PleConfig,
        q: &Config4,
        tail: &mut [f32],
        x: &mut [f32],
        emb: &[f32],
        n: usize,
    ) {
        let d = self.cfg.n_embd;
        let wide = q.hc * d;
        let eps = self.cfg.rms_eps;
        let mut key = vec![0.0; n * wide];
        let mut value = vec![0.0; n * d];
        self.matmuls(
            &mut [(&ple.key, emb, &mut key), (&ple.value, emb, &mut value)],
            n,
        );
        let rd = 1.0 / (d as f32).sqrt();
        let mut gated = vec![0.0; n * wide];
        gated
            .par_chunks_exact_mut(d)
            .enumerate()
            .with_min_len(per_task(d))
            .for_each(|(i, g)| {
                let (t, s) = (i / q.hc, i % q.hc);
                let w = s * d..(s + 1) * d;
                let (mut kn, mut qn) = (vec![0.0; d], vec![0.0; d]);
                ops::rmsnorm(&mut kn, &key[i * d..][..d], &ple.norm_key[w.clone()], eps);
                ops::rmsnorm(&mut qn, &x[i * d..][..d], &ple.norm_query[w], eps);
                let sc = simd::dot(&kn, &qn) * rd;
                let sign = if sc > 0.0 {
                    1.0
                } else if sc < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = sigmoid(sign * sc.abs().max(1e-6).sqrt());
                g.iter_mut()
                    .zip(&value[t * d..][..d])
                    .for_each(|(g, &v)| *g = v * gate);
            });
        let mut normed = vec![0.0; n * wide];
        normed
            .par_chunks_exact_mut(d)
            .zip(gated.par_chunks_exact(d))
            .enumerate()
            .with_min_len(per_task(d))
            .for_each(|(i, (o, g))| {
                let s = i % q.hc;
                ops::rmsnorm(o, g, &ple.norm_conv[s * d..(s + 1) * d], eps)
            });
        let inp = with_tail(tail, &normed);
        causal_conv(&inp, &ple.conv, pc.ngram, wide, &mut normed);
        x.par_iter_mut()
            .zip(&gated)
            .zip(&normed)
            .with_min_len(per_task(1))
            .for_each(|((x, &g), &c)| *x += g + ops::silu(c));
    }
}

/// `x[t][s] += 2 sigmoid(inj[t][s]) · out[t]` for each row `t` and stream `s` of `d` values.
fn hc_combine(x: &mut [f32], out: &[f32], inj: &[f32], hc: usize, d: usize) {
    x.par_chunks_exact_mut(d)
        .enumerate()
        .with_min_len(per_task(d))
        .for_each(|(i, xs)| {
            let w = 2.0 * sigmoid(inj[i]);
            let t = i / hc;
            xs.iter_mut()
                .zip(&out[t * d..][..d])
                .for_each(|(x, &o)| *x += w * o);
        });
}

/// The table rows of the n-gram embedding at `hist[i]`, position `pos`: each n-gram of 2 to
/// `ngram` tokens ending there hashes to `per` rows. An EOS, or the start of the sequence,
/// cuts the n-gram: it and every token before it read as EOS.
fn ngram_rows(pc: &PleConfig, hist: &[u32], i: usize, pos: usize) -> Vec<u64> {
    let mut ctx = vec![hist[i]];
    let mut cut = false;
    for s in 1..pc.ngram {
        let tok = if s <= pos && !cut {
            hist[i - s]
        } else {
            pc.eos
        };
        cut = cut || s > pos || tok == pc.eos;
        ctx.push(if cut { pc.eos } else { tok });
    }
    let mut rows = Vec::with_capacity(pc.heads());
    for len in 2..=pc.ngram {
        let mixed = ctx[..len]
            .iter()
            .zip(&pc.mult)
            .fold(0u64, |m, (&t, &k)| m ^ (t as u64).wrapping_mul(k));
        for g in 0..pc.per {
            let h = (len - 2) * pc.per + g;
            rows.push(mixed % pc.sizes[h] + pc.offsets[h]);
        }
    }
    rows
}

/// The residual streams of tokens whose embeddings are `e` (`d` values a token): `hc` copies
/// of each.
fn spread(e: &[f32], d: usize, hc: usize) -> Vec<f32> {
    let mut x = vec![0.0; e.len() * hc];
    for (streams, e) in x.chunks_exact_mut(hc * d).zip(e.chunks_exact(d)) {
        streams
            .chunks_exact_mut(d)
            .for_each(|s| s.copy_from_slice(e));
    }
    x
}

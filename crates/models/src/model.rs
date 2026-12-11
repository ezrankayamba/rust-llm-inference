//! Decoder-only transformer (Llama family, Qwen2/3, DeepSeek V2/V3, and their MoE variants)
//! over a mapped GGUF.

use crate::config::{Arch, Config, Gating};
use rayon::prelude::*;
use rli_core::half::f32_to_f16;
use rli_core::ops::{self, Rope};
use rli_core::{GgmlType, QMatrix, qdot, simd};
use rli_gguf::{Error, Gguf, Result};
use std::any::Any;
use std::collections::HashMap;

pub(crate) mod qwen4;

/// Prompt tokens per CPU pass. The x86 block kernels decode each group of weight rows once per
/// pass, which cost about as much as multiplying them by 64 tokens: 128 made prompts 21-24% faster
/// than 64 there (no change on NEON), and 256 gained 2-6% on one model and lost as much on another.
const CPU_CHUNK: usize = 128;
/// Values of a SwiGLU activation per parallel task.
const SWIGLU_CHUNK: usize = 1024;
/// Tokens per [`Model::forward_batch`] call when a caller wants to stop between calls
/// ([`Model::prompt_slice`]), unless an accelerator that runs every layer takes more. A multiple
/// of the CPU's chunk size and a divisor of the GPU backends', so slicing a prompt moves no
/// chunk boundaries.
pub const PROMPT_SLICE: usize = 256;
const _: () = assert!(PROMPT_SLICE.is_multiple_of(CPU_CHUNK));

/// A weight matrix identified by its location in the mapped file, so CPU kernels and
/// accelerator backends address the same bytes without copies.
#[derive(Clone, Copy, Debug)]
pub struct Weight {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    /// Absolute byte offset in the GGUF file.
    pub offset: usize,
    /// Multiplies `W x`: an NVFP4 tensor's second-level scale (its `.scale` tensor, one per
    /// expert for stacked experts), 1 for every other weight.
    pub scale: f32,
}

impl Weight {
    pub fn n_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols) * self.rows
    }

    pub(crate) fn rows_slice(&self, start: usize, n: usize) -> Weight {
        Weight {
            rows: n,
            offset: self.offset + start * self.ty.row_bytes(self.cols),
            ..*self
        }
    }
}

/// A backend that runs the first [`Accelerator::layers`] decoder layers of a token's forward
/// pass (and the output head when it covers every layer); the CPU runs the rest.
pub trait Accelerator: Send + Sync {
    fn name(&self) -> &str;
    fn layers(&self) -> usize;
    /// Most prompt tokens one [`Accelerator::forward_batch`] pass takes, when that is more
    /// than [`PROMPT_SLICE`] (a multiple of it).
    fn prompt_slice(&self) -> usize {
        PROMPT_SLICE
    }
    /// Per-session state, e.g. the KV cache of the accelerated layers.
    fn new_state(&self, max_ctx: usize) -> Box<dyn Any + Send>;
    /// Most tokens of one [`Accelerator::forward_batch`] pass it fills logits for (when it
    /// covers every layer).
    fn logit_rows(&self) -> usize {
        1
    }
    /// Runs the accelerated layers on the embedding `x` (in place) at position `pos`. When it
    /// covers all layers and `logits` is given, it also fills the logits and returns `true`.
    fn forward(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        x: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool;
    /// Like [`Accelerator::forward`] for `xs.len() / n_embd` consecutive tokens (row-major
    /// embeddings, in place) at positions `pos..`; `logits` are for the last
    /// `logits.len() / n_vocab` tokens (at most [`Accelerator::logit_rows`]). The default runs
    /// them one at a time.
    fn forward_batch(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        xs: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        forward_each(self, model, state, xs, pos, logits)
    }
    /// Qwen4: [`Accelerator::forward_batch`] over tokens whose residual streams start as
    /// their embeddings, `xs` (`n_embd` a token), and whose n-gram embedding layer reads
    /// `ple`, each token's table rows ([`Model::ple_emb`]). When it returns false (layers are
    /// left to the CPU), `xs` holds the streams (`hc * n_embd` a token). Only backends that
    /// attach to Qwen4 implement it.
    fn forward_streams(
        &self,
        _model: &Model,
        _state: &mut (dyn Any + Send),
        _xs: &mut Vec<f32>,
        _ple: Option<&[f32]>,
        _pos: usize,
        _logits: Option<&mut [f32]>,
    ) -> bool {
        unreachable!("{} does not run Qwen4", self.name())
    }
    /// Qwen4: keeps a copy of the recurrent state it has taken in, as the CPU's state does
    /// (`qwen4::State`). A later [`Accelerator::forward_streams`] that starts before what the
    /// state has taken in starts at such a checkpoint: the one the CPU's state went back to.
    fn checkpoint(&self, _state: &mut (dyn Any + Send)) {}
}

/// The byte strides between consecutive experts' gate, up and down matrices, if every expert
/// sits at the same stride (slices of stacked tensors) with the same shape and type.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
pub(crate) fn expert_strides(experts: &[Expert]) -> Option<[usize; 3]> {
    fn pick(e: &Expert, i: usize) -> &Weight {
        [&e.gate, &e.up, &e.down][i]
    }
    let mut strides = [0; 3];
    for (i, stride) in strides.iter_mut().enumerate() {
        let first = pick(&experts[0], i);
        *stride = match experts.get(1) {
            Some(e) => pick(e, i).offset.checked_sub(first.offset)?,
            None => 0,
        };
        let even = experts.iter().enumerate().all(|(j, e)| {
            let m = pick(e, i);
            m.offset == first.offset + j * *stride
                && (m.ty, m.rows, m.cols) == (first.ty, first.rows, first.cols)
        });
        if !even {
            return None;
        }
    }
    Some(strides)
}

/// [`Accelerator::forward_batch`] as one [`Accelerator::forward`] call per token.
pub(crate) fn forward_each<A: Accelerator + ?Sized>(
    accel: &A,
    model: &Model,
    state: &mut (dyn Any + Send),
    xs: &mut [f32],
    pos: usize,
    logits: Option<&mut [f32]>,
) -> bool {
    let n = xs.len() / model.cfg.n_embd;
    let vocab = model.output.rows;
    let mut rows = logits.map(|l| l.chunks_exact_mut(vocab));
    let first = n - rows.as_ref().map_or(0, |r| r.len());
    let mut done = false;
    for (i, x) in xs.chunks_exact_mut(model.cfg.n_embd).enumerate() {
        let l = rows
            .as_mut()
            .filter(|_| i >= first)
            .and_then(Iterator::next);
        done = accel.forward(model, state, x, pos + i, l);
    }
    done
}

/// How many of the rows `start..end` of an `n`-row batch are among its last `rows`.
pub(crate) fn rows_in(start: usize, end: usize, n: usize, rows: usize) -> usize {
    end.saturating_sub(start.max(n - rows))
}

pub(crate) struct Expert {
    pub(crate) gate: Weight,
    pub(crate) up: Weight,
    pub(crate) down: Weight,
}

pub(crate) enum Ffn {
    Dense(Expert),
    Moe {
        router: Weight,
        experts: Vec<Expert>,
        shared: Option<(Weight, Expert)>,
        /// DeepSeek's shared experts (one matrix for all of them): no gate, added to every row.
        ungated: Option<Box<Expert>>,
        /// Added to the router's scores to choose experts, not to weight them (DeepSeek V3).
        bias: Option<Vec<f32>>,
    },
}

/// A layer's latent attention weights ([`crate::config::Mla`]). The layer's `wq` makes the
/// queries (from `q_a`'s output where there is one), `wk` is `kv_a`: the latent then the
/// rotated key dims. Its `wv` is `wk` again; the values come through `v_b`.
pub(crate) struct MlaLayer {
    /// Low-rank queries: `x -> q_a`, normed, then `wq`.
    pub(crate) q_a: Option<(Weight, Vec<f32>)>,
    pub(crate) kv_norm: Vec<f32>,
    /// Per head: the latent's rows by the query's unrotated dims, so `k_b · q` is the query
    /// that scores the latent itself.
    pub(crate) k_b: Vec<Weight>,
    /// Per head: the value dims by the latent.
    pub(crate) v_b: Vec<Weight>,
}

pub(crate) struct Layer {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) wq: Weight,
    pub(crate) wk: Weight,
    pub(crate) wv: Weight,
    pub(crate) wo: Weight,
    pub(crate) bq: Option<Vec<f32>>,
    pub(crate) bk: Option<Vec<f32>>,
    pub(crate) bv: Option<Vec<f32>>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    /// One row per head: each head's attention output times the sigmoid of its row · x (Spark).
    pub(crate) gate: Option<Weight>,
    /// (λ0, λ1) of value residual (MiniGPT): this layer's values become λ0·v + λ1·v0.
    pub(crate) v_mix: Option<[f32; 2]>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) ffn: Ffn,
    pub(crate) mla: Option<MlaLayer>,
}

pub struct Model {
    /// Declared before `gguf`: fields drop in order, and a backend may hold zero-copy views of
    /// the mapping that must be released before it is unmapped.
    accel: Option<Box<dyn Accelerator>>,
    gguf: Gguf,
    pub cfg: Config,
    embd: Weight,
    pub(crate) output: Weight,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) rope_freqs: Option<Vec<f32>>,
    pub(crate) layers: Vec<Layer>,
    /// Keep activations in f32 for CPU matvecs (slow; used to validate against references).
    pub precise: bool,
    /// Quantize the CPU layers' prompt activations with one scale per 256 values, as llama.cpp
    /// does, instead of one per 32 (`--coarse-acts`): faster for K-quants on ARM (13% per
    /// matmul on an M4), less accurate. Decode is not affected, nor is `precise`.
    pub coarse_acts: bool,
    /// NVFP4 prompts on FP4 tensor cores, their activations quantized to NVFP4 too
    /// (`--fp4-acts`; CUDA, compute capability 12.0): llama.cpp's way, faster than int8
    /// activations over long prompts at about 75 times their KL divergence from f32.
    pub fp4_acts: bool,
    /// Interleaved copies of weights ([`Model::repack`]), by file offset and row count.
    packed: HashMap<(usize, usize), Vec<u8>>,
    /// Weights made at load, addressed by [`Weight::offset`] past the end of the file: f32
    /// transposes of older DeepSeek files' `attn_kv_b` key halves (`MlaLayer::k_b`).
    pub(crate) owned: Vec<u8>,
    /// Qwen4's layers, which `layers` leaves empty.
    pub(crate) qwen4: Option<Box<qwen4::Weights>>,
}

/// One layer's cached keys or values for the CPU layers: f16 (half the memory), or f32 when the
/// session was created in precise mode (the f16 rounding moves logits by ~0.01).
#[derive(Clone)]
enum KvCache {
    F32(Vec<f32>),
    /// Little-endian IEEE halves.
    F16(Vec<u8>),
}

impl KvCache {
    fn new(half: bool) -> Self {
        if half {
            KvCache::F16(Vec::new())
        } else {
            KvCache::F32(Vec::new())
        }
    }

    fn push(&mut self, x: &[f32]) {
        match self {
            KvCache::F32(c) => c.extend_from_slice(x),
            KvCache::F16(c) => c.extend(x.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes())),
        }
    }

    /// Keeps the first `n` values.
    fn truncate(&mut self, n: usize) {
        match self {
            KvCache::F32(c) => c.truncate(n),
            KvCache::F16(c) => c.truncate(2 * n),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            KvCache::F32(c) => 4 * c.len(),
            KvCache::F16(c) => c.len(),
        }
    }

    /// `out[t] = q · cache[at + t * stride..][..q.len()]`.
    fn dots(&self, at: usize, stride: usize, q: &[f32], out: &mut [f32]) {
        match self {
            KvCache::F32(c) => {
                for (t, o) in out.iter_mut().enumerate() {
                    *o = simd::dot(q, &c[at + t * stride..][..q.len()]);
                }
            }
            KvCache::F16(c) => simd::dot_f16_rows(q, &c[2 * at..], 2 * stride, out),
        }
    }

    /// `out = Σ_t w[t] · cache[at + t * stride..][..out.len()]`.
    fn weighted_sum(&self, at: usize, stride: usize, w: &[f32], out: &mut [f32]) {
        match self {
            KvCache::F32(c) => {
                out.fill(0.0);
                for (t, &p) in w.iter().enumerate() {
                    let row = &c[at + t * stride..][..out.len()];
                    out.iter_mut().zip(row).for_each(|(o, &v)| *o += p * v);
                }
            }
            KvCache::F16(c) => simd::weighted_rows_f16(out, w, &c[2 * at..], 2 * stride),
        }
    }
}

/// Per-conversation state: KV cache (grown on demand, so memory tracks tokens actually used)
/// and the token history it corresponds to.
pub struct Session {
    k: Vec<KvCache>,
    v: Vec<KvCache>,
    pub tokens: Vec<u32>,
    pub max_ctx: usize,
    /// The accelerator's per-session state (its layers' KV cache), created on first use.
    accel: Option<Box<dyn Any + Send>>,
    /// The draft model's session, when generation speculates with one (`Engine::new_session`).
    pub draft: Option<Box<Session>>,
    /// Qwen4's recurrent state, and its indexer keys.
    rec: Option<Box<qwen4::State>>,
}

impl Session {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Drops cached positions `>= n`. (Accelerator caches are indexed by position, so stale
    /// entries are simply overwritten.) A recurrent state (Qwen4) that has taken in more goes
    /// back to its last checkpoint at or before `n`, and the tokens after that run again on the
    /// next forward pass.
    pub fn truncate(&mut self, n: usize, kv_dim: usize) {
        self.tokens.truncate(n);
        let kept = match &mut self.rec {
            Some(r) => r.rewind(n),
            None => n,
        };
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.truncate(kept * kv_dim);
        }
    }

    /// Bytes held by the CPU layers' KV cache (and a recurrent state and its checkpoints).
    pub fn kv_bytes(&self) -> usize {
        let rec = self.rec.as_ref().map_or(0, |r| r.bytes());
        self.k
            .iter()
            .chain(&self.v)
            .map(KvCache::bytes)
            .sum::<usize>()
            + rec
    }
}

fn weight(g: &Gguf, name: &str) -> Result<Weight> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
    let cols = t.dims[0] as usize;
    let mut w = Weight {
        ty: t.ty()?,
        rows: t.n_elements() / cols,
        cols,
        offset: t.offset,
        scale: 1.0,
    };
    if let Some(s) = tensor_scales(g, name, &w, 1)? {
        w.scale = s[0];
    }
    Ok(w)
}

/// The `n` values of the `.scale` tensor that goes with weight `name` (llama.cpp's name for an
/// NVFP4 tensor's per-tensor scale), if there is one. The GPU kernels apply it to NVFP4 weights
/// only, so on another type it is an error unless it is 1.
fn tensor_scales(g: &Gguf, name: &str, w: &Weight, n: usize) -> Result<Option<Vec<f32>>> {
    let Some(base) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let s = opt_vector(g, &format!("{base}.scale"), n)?;
    if let Some(s) = &s {
        if let Some(v) = s.iter().find(|v| !v.is_finite()) {
            return Err(Error::Format(format!("{base}.scale: {v} is not finite")));
        }
        if w.ty != GgmlType::NVFP4 && s.iter().any(|&v| v != 1.0) {
            return Err(Error::Format(format!(
                "{base}.scale: a tensor scale on a {:?} weight",
                w.ty
            )));
        }
    }
    Ok(s)
}

/// An f32 copy of a vector tensor that must have `len` elements. Checked first, so a bad file
/// can't make this decode a huge tensor.
fn vector(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
    if t.n_elements() != len {
        return Err(Error::Format(format!(
            "tensor {name}: {} elements, expected {len}",
            t.n_elements()
        )));
    }
    g.f32_vec(name)
}

fn opt_vector(g: &Gguf, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
    g.tensor(name).map(|_| vector(g, name, len)).transpose()
}

/// The kernels size their inputs and outputs from the config and the weights from these shapes,
/// and GPU kernels have no bounds checks, so the two must agree.
fn check_shape(name: &str, w: &Weight, rows: usize, cols: usize) -> Result<()> {
    if (w.rows, w.cols) != (rows, cols) {
        return Err(Error::Format(format!(
            "tensor {name}: {} x {}, expected {rows} x {cols}",
            w.rows, w.cols
        )));
    }
    Ok(())
}

fn check_expert(name: &str, e: &Expert, n_ff: usize, n_embd: usize) -> Result<()> {
    check_shape(&format!("{name} gate"), &e.gate, n_ff, n_embd)?;
    check_shape(&format!("{name} up"), &e.up, n_ff, n_embd)?;
    check_shape(&format!("{name} down"), &e.down, n_embd, n_ff)
}

/// A stacked expert tensor, with its per-expert `.scale` values if it has them. Nothing is
/// allocated from `n_expert` without them: it is checked against the shapes only later.
fn stacked(g: &Gguf, name: &str, n_expert: usize) -> Result<(Weight, Option<Vec<f32>>)> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
    let cols = t.dims[0] as usize;
    let w = Weight {
        ty: t.ty()?,
        rows: t.n_elements() / cols,
        cols,
        offset: t.offset,
        scale: 1.0,
    };
    Ok((w, tensor_scales(g, name, &w, n_expert)?))
}

/// Splits stacked 3-D expert tensors (`[n_expert][rows][cols]`) into per-expert views.
fn split_experts(
    (gate, gs): (Weight, Option<Vec<f32>>),
    (up, us): (Weight, Option<Vec<f32>>),
    (down, ds): (Weight, Option<Vec<f32>>),
    n_expert: usize,
) -> Result<Vec<Expert>> {
    let (n_ff, n_embd) = (gate.rows / n_expert, down.rows / n_expert);
    if n_ff == 0
        || n_embd == 0
        || up.rows != gate.rows
        || gate.rows != n_ff * n_expert
        || down.rows != n_embd * n_expert
    {
        return Err(Error::Format(format!(
            "expert tensors of {} and {} rows don't split into {n_expert} experts",
            gate.rows, down.rows
        )));
    }
    let at = |s: &Option<Vec<f32>>, e: usize| s.as_ref().map_or(1.0, |s| s[e]);
    Ok((0..n_expert)
        .map(|e| Expert {
            gate: Weight {
                scale: at(&gs, e),
                ..gate.rows_slice(e * n_ff, n_ff)
            },
            up: Weight {
                scale: at(&us, e),
                ..up.rows_slice(e * n_ff, n_ff)
            },
            down: Weight {
                scale: at(&ds, e),
                ..down.rows_slice(e * n_embd, n_embd)
            },
        })
        .collect())
}

/// A layer's MoE FFN: its router, its experts (stacked or one tensor each), and the shared
/// experts it has, gated (Qwen) or not (DeepSeek), each checked against the config.
fn moe_ffn(g: &Gguf, p: &dyn Fn(&str) -> String, cfg: &Config) -> Result<Ffn> {
    let n_embd = cfg.n_embd;
    let w = |s: &str| weight(g, &p(s));
    let experts = if g.tensor(&p("ffn_gate_exps.weight")).is_some() {
        let s = |n: &str| stacked(g, &p(n), cfg.n_expert);
        split_experts(
            s("ffn_gate_exps.weight")?,
            s("ffn_up_exps.weight")?,
            s("ffn_down_exps.weight")?,
            cfg.n_expert,
        )?
    } else {
        // Older Mixtral conversions store one tensor per expert.
        (0..cfg.n_expert)
            .map(|e| {
                Ok(Expert {
                    gate: w(&format!("ffn_gate.{e}.weight"))?,
                    up: w(&format!("ffn_up.{e}.weight"))?,
                    down: w(&format!("ffn_down.{e}.weight"))?,
                })
            })
            .collect::<Result<_>>()?
    };
    let experts: Vec<Expert> = experts;
    for e in &experts {
        check_expert(&p("expert"), e, cfg.n_ff, n_embd)?;
    }
    let shared = match g.tensor(&p("ffn_gate_inp_shexp.weight")) {
        Some(_) => Some((
            w("ffn_gate_inp_shexp.weight")?,
            Expert {
                gate: w("ffn_gate_shexp.weight")?,
                up: w("ffn_up_shexp.weight")?,
                down: w("ffn_down_shexp.weight")?,
            },
        )),
        None => None,
    };
    if let Some((gate_inp, e)) = &shared {
        check_shape(&p("shared gate input"), gate_inp, 1, n_embd)?;
        check_expert(&p("shared expert"), e, e.gate.rows, n_embd)?;
    }
    let ungated = match (&shared, g.tensor(&p("ffn_gate_shexp.weight"))) {
        (None, Some(_)) => Some(Box::new(Expert {
            gate: w("ffn_gate_shexp.weight")?,
            up: w("ffn_up_shexp.weight")?,
            down: w("ffn_down_shexp.weight")?,
        })),
        _ => None,
    };
    if let Some(e) = &ungated {
        check_expert(&p("shared experts"), e, e.gate.rows, n_embd)?;
    }
    let router = w("ffn_gate_inp.weight")?;
    check_shape(&p("router"), &router, cfg.n_expert, n_embd)?;
    Ok(Ffn::Moe {
        router,
        experts,
        shared,
        ungated,
        bias: opt_vector(g, &p("exp_probs_b.bias"), cfg.n_expert)?,
    })
}

impl Model {
    pub fn load(gguf: Gguf) -> Result<Self> {
        let cfg = Config::from_gguf(&gguf)?;
        let g = &gguf;
        let (n_embd, q_dim, kv_dim) = (cfg.n_embd, cfg.q_dim(), cfg.kv_dim());
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut owned = Vec::new();
        // Qwen4's layers are its own (`qwen4::Weights`).
        let qwen4 = match cfg.arch {
            Arch::Qwen4 => Some(Box::new(qwen4::load(g, &cfg)?)),
            _ => None,
        };
        let n_layer = if qwen4.is_some() { 0 } else { cfg.n_layer };
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let w = |s: &str| weight(g, &p(s));
            let ffn = if cfg.n_expert > 0 && i >= cfg.n_dense_lead {
                moe_ffn(g, &p, &cfg)?
            } else {
                let e = Expert {
                    gate: w("ffn_gate.weight")?,
                    up: w("ffn_up.weight")?,
                    down: w("ffn_down.weight")?,
                };
                check_expert(&p("ffn"), &e, cfg.n_ff_dense, n_embd)?;
                Ffn::Dense(e)
            };
            let wo = w("attn_output.weight")?;
            check_shape(&p("attn_output"), &wo, n_embd, cfg.att_dim())?;
            let (wq, wk, wv, mla) = match cfg.mla {
                Some(m) => {
                    let (wq, q_a) = if m.q_lora > 0 {
                        let (qa, qb) = (w("attn_q_a.weight")?, w("attn_q_b.weight")?);
                        check_shape(&p("attn_q_a"), &qa, m.q_lora, n_embd)?;
                        check_shape(&p("attn_q_b"), &qb, q_dim, m.q_lora)?;
                        let norm = vector(g, &p("attn_q_a_norm.weight"), m.q_lora)?;
                        (qb, Some((qa, norm)))
                    } else {
                        let wq = w("attn_q.weight")?;
                        check_shape(&p("attn_q"), &wq, q_dim, n_embd)?;
                        (wq, None)
                    };
                    let kv_a = w("attn_kv_a_mqa.weight")?;
                    check_shape(&p("attn_kv_a_mqa"), &kv_a, kv_dim, n_embd)?;
                    let (k_b, v_b) = mla_heads(g, &p, &cfg, &mut owned)?;
                    let layer = MlaLayer {
                        q_a,
                        kv_norm: vector(g, &p("attn_kv_a_norm.weight"), m.kv_lora)?,
                        k_b,
                        v_b,
                    };
                    (wq, kv_a, kv_a, Some(layer))
                }
                None => {
                    let (wq, wk, wv) = match g.tensor(&p("attn_qkv.weight")) {
                        // Fused (Spark): the query rows, then the keys', then the values'.
                        Some(_) => {
                            let qkv = w("attn_qkv.weight")?;
                            check_shape(&p("attn_qkv"), &qkv, q_dim + 2 * kv_dim, n_embd)?;
                            (
                                qkv.rows_slice(0, q_dim),
                                qkv.rows_slice(q_dim, kv_dim),
                                qkv.rows_slice(q_dim + kv_dim, kv_dim),
                            )
                        }
                        None => (
                            w("attn_q.weight")?,
                            w("attn_k.weight")?,
                            w("attn_v.weight")?,
                        ),
                    };
                    check_shape(&p("attn_q"), &wq, q_dim, n_embd)?;
                    check_shape(&p("attn_k"), &wk, kv_dim, n_embd)?;
                    check_shape(&p("attn_v"), &wv, kv_dim, n_embd)?;
                    (wq, wk, wv, None)
                }
            };
            let gate = match g.tensor(&p("attn_gate.weight")) {
                Some(_) => {
                    let gw = w("attn_gate.weight")?;
                    check_shape(&p("attn_gate"), &gw, cfg.n_head, n_embd)?;
                    Some(gw)
                }
                None => None,
            };
            layers.push(Layer {
                attn_norm: vector(g, &p("attn_norm.weight"), n_embd)?,
                wq,
                wk,
                wv,
                wo,
                bq: opt_vector(g, &p("attn_q.bias"), q_dim)?,
                bk: opt_vector(g, &p("attn_k.bias"), kv_dim)?,
                bv: opt_vector(g, &p("attn_v.bias"), kv_dim)?,
                q_norm: opt_vector(g, &p("attn_q_norm.weight"), cfg.head_dim)?,
                k_norm: opt_vector(g, &p("attn_k_norm.weight"), cfg.head_dim)?,
                gate,
                v_mix: match opt_vector(g, &p("attn_v_mix"), 2)? {
                    // The first layer's values are v0 itself.
                    Some(_) if i == 0 => {
                        return Err(Error::Format("blk.0.attn_v_mix: layer 0 has no mix".into()));
                    }
                    Some(m) => Some([m[0], m[1]]),
                    None => None,
                },
                ffn_norm: vector(g, &p("ffn_norm.weight"), n_embd)?,
                ffn,
                mla,
            });
        }
        let embd = weight(g, "token_embd.weight")?;
        let output = if g.tensor("output.weight").is_some() {
            weight(g, "output.weight")?
        } else {
            embd
        };
        check_shape("token_embd", &embd, embd.rows, n_embd)?;
        check_shape("output", &output, embd.rows, n_embd)?;
        // Qwen4 has none: its output head mixes the streams instead.
        let output_norm = match qwen4 {
            Some(_) => Vec::new(),
            None => vector(g, "output_norm.weight", n_embd)?,
        };
        let mut rope_freqs = opt_vector(g, "rope_freqs.weight", cfg.rope_dim / 2)?;
        if let Some(y) = &cfg.yarn {
            // A frequency factor divides the frequency.
            let scales = y.freq_scales(cfg.rope_dim, cfg.rope_theta);
            let ff = rope_freqs.get_or_insert_with(|| vec![1.0; scales.len()]);
            ff.iter_mut().zip(scales).for_each(|(f, s)| *f /= s);
        }
        if cfg.n_expert > 0 && cfg.n_expert_used == 0 {
            return Err(Error::Missing(format!(
                "{}.expert_used_count",
                cfg.arch_name
            )));
        }
        Ok(Self {
            gguf,
            cfg,
            embd,
            output,
            output_norm,
            rope_freqs,
            layers,
            accel: None,
            precise: false,
            coarse_acts: false,
            fp4_acts: false,
            packed: HashMap::new(),
            owned,
            qwen4,
        })
    }

    pub fn gguf(&self) -> &Gguf {
        &self.gguf
    }

    /// Runs the first `accel.layers()` layers on `accel`. Sessions created earlier must not be
    /// reused afterwards (their KV cache for those layers lives on the CPU).
    pub fn set_accelerator(&mut self, accel: Box<dyn Accelerator>) {
        self.accel = Some(accel);
    }

    pub fn accelerator(&self) -> Option<(&str, usize)> {
        self.accel.as_ref().map(|a| (a.name(), a.layers()))
    }

    pub fn vocab_size(&self) -> usize {
        self.output.rows
    }

    /// The CPU layers' KV cache is f16, or f32 if `precise` is set now (it is fixed for the
    /// session's lifetime).
    pub fn new_session(&self, max_ctx: usize) -> Session {
        let n = self.cfg.n_layer;
        let half = !self.precise;
        Session {
            k: vec![KvCache::new(half); n],
            v: vec![KvCache::new(half); n],
            tokens: Vec::new(),
            max_ctx,
            accel: None,
            draft: None,
            rec: self.qwen4.as_ref().map(|_| {
                Box::new(qwen4::new_state(
                    &self.cfg,
                    self.accel.as_ref().map_or(0, |a| a.layers()),
                ))
            }),
        }
    }

    /// Rows of the embedding matrix, which must match the tokenizer's vocabulary.
    pub fn n_vocab(&self) -> usize {
        self.embd.rows
    }

    pub(crate) fn mat(&self, w: &Weight) -> QMatrix<'_> {
        let bytes = match w.offset.checked_sub(self.gguf.data_len()) {
            Some(at) => &self.owned[at..at + w.n_bytes()],
            None => self.gguf.bytes(w.offset, w.n_bytes()),
        };
        QMatrix::new(w.ty, w.rows, w.cols, bytes)
    }

    /// Copies the weights of the layers that run on the CPU into the layout the CPU's decode
    /// kernel reads fastest, where it has one (Q4_K on x86 with AVX2), and returns the bytes
    /// taken: slightly more than those weights' own size, in memory that can't be paged back
    /// to the file. One token at a time then reads the copies; prompts and `precise` still read
    /// the mapping. Call it after attaching an accelerator.
    pub fn repack(&mut self) -> usize {
        let mut ws = vec![self.output];
        for layer in &self.layers[self.accelerator().map_or(0, |(_, n)| n)..] {
            ws.extend([layer.wq, layer.wk, layer.wv, layer.wo]);
            if let Some(m) = &layer.mla {
                ws.extend(m.q_a.iter().map(|(w, _)| *w));
            }
            let expert = |e: &Expert| [e.gate, e.up, e.down];
            match &layer.ffn {
                Ffn::Dense(e) => ws.extend(expert(e)),
                Ffn::Moe {
                    router,
                    experts,
                    shared,
                    ungated,
                    ..
                } => {
                    ws.push(*router);
                    ws.extend(ungated.iter().flat_map(|e| expert(e)));
                    ws.extend(experts.iter().flat_map(expert));
                    if let Some((gate, e)) = shared {
                        ws.push(*gate);
                        ws.extend(expert(e));
                    }
                }
            }
        }
        for w in ws {
            if qdot::packs(w.ty) && w.rows >= qdot::PACK_ROWS {
                let m = self.mat(&w);
                let packed = crate::pool().install(|| qdot::pack_rows(m.data, m.row_bytes()));
                self.packed.insert((w.offset, w.rows), packed);
            }
        }
        self.packed.values().map(Vec::len).sum()
    }

    fn matvec(&self, w: &Weight, x: &[f32], y: &mut [f32]) {
        match self.packed.get(&(w.offset, w.rows)) {
            Some(p) if !self.precise => self.mat(w).matvec_packed(p, x, y),
            _ => self.mat(w).matvec_with(x, y, self.precise),
        }
        apply_scale(w, y);
    }

    /// One token's `y = W x` for each job, in one parallel pass: small matvecs each in their
    /// own pass (a head's `k_b`, a chosen expert) spent their time waking the pool.
    fn matvecs(&self, jobs: &mut [(&Weight, &[f32], &mut [f32])]) {
        let mut q: Vec<_> = jobs
            .iter_mut()
            .map(|(w, x, y)| (self.mat(w), &**x, &mut **y))
            .collect();
        rli_core::matrix::matvec_jobs(&mut q, self.precise);
        for (w, _, y) in jobs {
            apply_scale(w, y);
        }
    }

    fn matmul(&self, w: &Weight, xs: &[f32], ys: &mut [f32], n: usize) {
        if n == 1 {
            return self.matvec(w, xs, ys);
        }
        if self.coarse_acts && !self.precise {
            self.mat(w).matmul_coarse(xs, ys, n);
        } else {
            self.mat(w).matmul_with(xs, ys, n, self.precise);
        }
        apply_scale(w, ys);
    }

    /// SwiGLU FFN (GeGLU for Spark) of `n` rows of `x` into `out`.
    fn ffn(&self, e: &Expert, x: &[f32], out: &mut [f32], n: usize) {
        let mut gate = vec![0.0; n * e.gate.rows];
        let mut up = vec![0.0; n * e.up.rows];
        self.matmul(&e.gate, x, &mut gate, n);
        self.matmul(&e.up, x, &mut up, n);
        // An `exp` per value: left on one thread it was 4% of a prompt's single-threaded time,
        // which is 15% of it on four.
        let act = match self.cfg.arch {
            Arch::Spark2_5 => ops::geglu,
            _ => ops::swiglu,
        };
        gate.par_chunks_mut(SWIGLU_CHUNK)
            .zip(up.par_chunks(SWIGLU_CHUNK))
            .for_each(|(g, u)| act(g, u));
        self.matmul(&e.down, &gate, out, n);
    }

    /// Runs one token at position `sess.len()` and appends it to the session. Returns logits when
    /// `want_logits` (prompt tokens other than the last don't need the output head).
    pub fn forward(&self, sess: &mut Session, token: u32, want_logits: bool) -> Option<Vec<f32>> {
        self.forward_batch(sess, &[token], want_logits)
    }

    /// Tokens per [`Model::forward_batch`] call for a caller that wants to stop between calls:
    /// the largest pass of an accelerator that runs every layer, else [`PROMPT_SLICE`].
    pub fn prompt_slice(&self) -> usize {
        match &self.accel {
            Some(a) if a.layers() == self.cfg.n_layer => a.prompt_slice(),
            None if self.qwen4.is_some() => qwen4::CPU_CHUNK,
            _ => PROMPT_SLICE,
        }
    }

    /// Runs `tokens` at positions `sess.len()..` and appends them to the session; the logits
    /// (when wanted) are for the last token. An accelerator may process them as one batch.
    pub fn forward_batch(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        want_logits: bool,
    ) -> Option<Vec<f32>> {
        self.forward_rows(sess, tokens, usize::from(want_logits))
    }

    /// Most rows [`Model::forward_rows`] gives logits for in one pass.
    pub fn logit_rows(&self) -> usize {
        match &self.accel {
            Some(a) if a.layers() == self.layers.len() => a.logit_rows(),
            _ => usize::MAX,
        }
    }

    /// Like [`Model::forward_batch`], with the logits of the last `rows` tokens (row-major,
    /// `rows * n_vocab`; none when `rows` is 0), `rows` at most [`Model::logit_rows`].
    pub fn forward_rows(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        rows: usize,
    ) -> Option<Vec<f32>> {
        assert!(rows <= tokens.len() && rows <= self.logit_rows());
        // A pass that runs wholly on the accelerator has nothing for the pool to do, and
        // handing it over costs a thread wake-up per token (Qwen4's layers aren't in
        // `self.layers`, hence `n_layer`).
        if self
            .accel
            .as_ref()
            .is_some_and(|a| a.layers() == self.cfg.n_layer)
        {
            return self.forward_batch_in_pool(sess, tokens, rows);
        }
        crate::pool().install(|| self.forward_batch_in_pool(sess, tokens, rows))
    }

    fn forward_batch_in_pool(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        rows: usize,
    ) -> Option<Vec<f32>> {
        if self.qwen4.is_some() {
            return self.qwen4_forward(sess, tokens, rows);
        }
        let want_logits = rows > 0;
        let n_embd = self.cfg.n_embd;
        let pos = sess.len();
        if tokens.is_empty() {
            return None;
        }
        let embd = self.mat(&self.embd);
        let mut xs = vec![0.0; tokens.len() * n_embd];
        for (x, &t) in xs.chunks_exact_mut(n_embd).zip(tokens) {
            embd.dequantize_row_into(t as usize, x);
            apply_scale(&self.embd, x);
        }
        let mut logits = vec![0.0; rows * self.output.rows];
        let mut first_cpu_layer = 0;
        if let Some(a) = &self.accel {
            let state = sess.accel.get_or_insert_with(|| a.new_state(sess.max_ctx));
            let done = a.forward_batch(
                self,
                state.as_mut(),
                &mut xs,
                pos,
                want_logits.then_some(&mut logits[..]),
            );
            first_cpu_layer = a.layers();
            if done {
                sess.tokens.extend_from_slice(tokens);
                return Some(logits);
            }
        }
        let n = tokens.len();
        for (i, chunk) in xs.chunks_mut(CPU_CHUNK * n_embd).enumerate() {
            let start = i * CPU_CHUNK;
            let tail = rows_in(start, start + chunk.len() / n_embd, n, rows);
            self.cpu_layers(sess, chunk, pos + start, first_cpu_layer, tail);
        }
        sess.tokens.extend_from_slice(tokens);
        if !want_logits {
            return None;
        }
        let x = &xs[(n - rows) * n_embd..];
        let mut xb = vec![0.0; rows * n_embd];
        for (o, r) in xb.chunks_exact_mut(n_embd).zip(x.chunks_exact(n_embd)) {
            ops::rmsnorm(o, r, &self.output_norm, self.cfg.rms_eps);
        }
        self.matmul(&self.output, &xb, &mut logits, rows);
        Some(logits)
    }

    /// Runs layers `first..` on the CPU for the token rows in `xs` (positions `pos..`, in
    /// place), appending to their KV cache. Rows are processed together, so each weight matrix
    /// is read once per call; one row is the decode case. Only the last `tail` rows are needed
    /// after the last layer, which then computes just its keys and values for the
    /// others: a prompt saves most of a layer.
    fn cpu_layers(
        &self,
        sess: &mut Session,
        xs: &mut [f32],
        pos: usize,
        first: usize,
        tail: usize,
    ) {
        let c = &self.cfg;
        let (hd, kv_dim, q_dim, n_embd) = (c.head_dim, c.kv_dim(), c.q_dim(), c.n_embd);
        let n = xs.len() / n_embd;
        let group = c.n_head / c.n_head_kv;
        let full_rope = Rope {
            head_dim: hd,
            rope_dim: c.rope_dim,
            theta: c.rope_theta,
            neox: c.arch.neox_rope(),
            freq_factors: self.rope_freqs.as_deref(),
        };
        let mut gates = Vec::new();
        // Value residual: the first layer's values of these rows, which later layers mix in.
        let value_residual = self.layers.iter().any(|l| l.v_mix.is_some());
        assert!(
            !value_residual || first == 0,
            "value residual needs every layer on the CPU"
        );
        let mut v0 = Vec::new();
        let mut xb = vec![0.0; n * n_embd];
        let mut q = vec![0.0; n * q_dim];
        let mut k = vec![0.0; n * kv_dim];
        let mut v = vec![0.0; n * kv_dim];
        let att_dim = c.att_dim();
        let mut att = vec![0.0; n * q_dim.max(att_dim)];
        let mut tmp = vec![0.0; n * n_embd];
        let scale = 1.0 / (hd as f32).sqrt();
        // The per-token steps between matmuls run on the pool too: left on one thread they
        // were 7% of a four-thread prompt, with the other three waiting.
        let norm_rows = |out: &mut [f32], x: &[f32], w: &[f32]| {
            out.par_chunks_exact_mut(n_embd)
                .zip(x.par_chunks_exact(n_embd))
                .for_each(|(o, r)| ops::rmsnorm(o, r, w, c.rms_eps));
        };

        for (l, layer) in self.layers.iter().enumerate().skip(first) {
            // The rows whose queries, attention and FFN this layer computes: `lo..`.
            let m = if l + 1 == self.layers.len() { tail } else { n };
            let lo = n - m;
            let tmp = &mut tmp[..m * n_embd];
            norm_rows(&mut xb, xs, &layer.attn_norm);
            if let Some(mla) = &layer.mla {
                let att = &mut att[..m * att_dim];
                self.mla_attention(layer, mla, &mut sess.k[l], &xb, pos, lo, att);
                if m == 0 {
                    break;
                }
                let xs = &mut xs[lo * n_embd..];
                self.matmul(&layer.wo, att, tmp, m);
                ops::add_assign(xs, tmp);
                let xb = &mut xb[..m * n_embd];
                norm_rows(xb, xs, &layer.ffn_norm);
                self.ffn_any(&layer.ffn, xb, tmp, m);
                ops::add_assign(xs, tmp);
                continue;
            }
            let (q, att) = (&mut q[..m * q_dim], &mut att[..m * q_dim]);
            // A sliding layer's own rotation, and how many positions (itself included) a query sees.
            let (rope, window) = match &c.swa {
                Some(w) if w.layers[l] => (
                    Rope {
                        rope_dim: w.rope_dim,
                        theta: w.theta,
                        ..full_rope
                    },
                    w.window,
                ),
                _ => (full_rope, usize::MAX),
            };
            if m > 0 {
                self.matmul(&layer.wq, &xb[lo * n_embd..], q, m);
                if let Some(gw) = &layer.gate {
                    gates.resize(m * c.n_head, 0.0);
                    self.matmul(gw, &xb[lo * n_embd..], &mut gates, m);
                }
            }
            self.matmul(&layer.wk, &xb, &mut k, n);
            self.matmul(&layer.wv, &xb, &mut v, n);
            for (t, b, dim) in [
                (&mut *q, &layer.bq, q_dim),
                (&mut k[..], &layer.bk, kv_dim),
                (&mut v[..], &layer.bv, kv_dim),
            ] {
                if let Some(b) = b {
                    t.chunks_exact_mut(dim).for_each(|r| ops::add_assign(r, b));
                }
            }
            if value_residual && l == 0 {
                v0.clone_from(&v);
            }
            if let Some([a, b]) = layer.v_mix {
                v.iter_mut().zip(&v0).for_each(|(x, y)| *x = a * *x + b * y);
            }
            for (t, norm) in [(&mut *q, &layer.q_norm), (&mut k[..], &layer.k_norm)] {
                if let Some(w) = norm {
                    for h in t.chunks_exact_mut(hd) {
                        let src = h.to_vec();
                        ops::rmsnorm(h, &src, w, c.rms_eps);
                    }
                }
            }
            q.par_chunks_exact_mut(q_dim)
                .enumerate()
                .for_each(|(i, q)| rope.apply(q, c.n_head, pos + lo + i));
            k.par_chunks_exact_mut(kv_dim)
                .enumerate()
                .for_each(|(i, k)| rope.apply(k, c.n_head_kv, pos + i));
            sess.k[l].push(&k);
            sess.v[l].push(&v);
            if m == 0 {
                break;
            }

            // Causal attention, parallel over (token, head): token i sees positions 0..=pos + i,
            // or the last `window` of them.
            let (kc, vc) = (&sess.k[l], &sess.v[l]);
            let gates = layer.gate.map(|_| &gates[..]);
            att.par_chunks_mut(hd)
                .zip(q.par_chunks(hd))
                .enumerate()
                .for_each_init(Vec::new, |scores, (j, (out, qh))| {
                    let (i, h) = (lo + j / c.n_head, j % c.n_head);
                    let n_pos = pos + i + 1;
                    let first = n_pos.saturating_sub(window);
                    let off = first * kv_dim + (h / group) * hd;
                    scores.resize(n_pos - first, 0.0);
                    kc.dots(off, kv_dim, qh, scores);
                    scores.iter_mut().for_each(|s| *s *= scale);
                    ops::softmax(scores);
                    vc.weighted_sum(off, kv_dim, scores, out);
                    if let Some(g) = gates {
                        let g = 1.0 / (1.0 + (-g[j]).exp());
                        out.iter_mut().for_each(|o| *o *= g);
                    }
                });
            let xs = &mut xs[lo * n_embd..];
            self.matmul(&layer.wo, att, tmp, m);
            ops::add_assign(xs, tmp);

            let xb = &mut xb[..m * n_embd];
            norm_rows(xb, xs, &layer.ffn_norm);
            self.ffn_any(&layer.ffn, xb, tmp, m);
            ops::add_assign(xs, tmp);
        }
    }

    fn ffn_any(&self, ffn: &Ffn, xb: &[f32], out: &mut [f32], m: usize) {
        match ffn {
            Ffn::Dense(e) => self.ffn(e, xb, out, m),
            Ffn::Moe { .. } => self.moe(ffn, xb, out, m),
        }
    }

    /// Latent attention ([`crate::config::Mla`]) of the `n` rows of `xb` (normed, at positions
    /// `pos..`): appends their cache rows to `kv`, then writes the outputs of rows `lo..` to
    /// `att`, one `n_head * v_head` row each. A cache row is the rotated key dims, then the
    /// normed latent, which is also the values: each head's query is turned into one against
    /// that row (`k_b`), and its output, a weighted sum of latents, into values (`v_b`).
    #[allow(clippy::too_many_arguments)]
    fn mla_attention(
        &self,
        layer: &Layer,
        a: &MlaLayer,
        kv: &mut KvCache,
        xb: &[f32],
        pos: usize,
        lo: usize,
        att: &mut [f32],
    ) {
        let c = &self.cfg;
        let mla = c.mla.expect("an MLA layer has an MLA config");
        let (n_embd, nh) = (c.n_embd, c.n_head);
        let (lat, rd, nope, vh) = (mla.kv_lora, mla.rope, mla.nope, mla.v_head);
        let (row, hd) = (lat + rd, nope + rd);
        let n = xb.len() / n_embd;
        let m = n - lo;
        let rope = Rope {
            head_dim: row,
            rope_dim: rd,
            theta: c.rope_theta,
            neox: false,
            freq_factors: self.rope_freqs.as_deref(),
        };
        let mut kv_a = vec![0.0; n * row];
        self.matmul(&layer.wk, xb, &mut kv_a, n);
        let mut rows = vec![0.0; n * row];
        rows.par_chunks_exact_mut(row)
            .zip(kv_a.par_chunks_exact(row))
            .enumerate()
            .for_each(|(i, (r, a_))| {
                let (k_pe, latent) = r.split_at_mut(rd);
                k_pe.copy_from_slice(&a_[lat..]);
                ops::rmsnorm(latent, &a_[..lat], &a.kv_norm, c.rms_eps);
                rope.apply(r, 1, pos + i);
            });
        kv.push(&rows);
        if m == 0 {
            return;
        }

        let xq = &xb[lo * n_embd..];
        let mut q = vec![0.0; m * nh * hd];
        match &a.q_a {
            Some((qa, norm)) => {
                let mut t = vec![0.0; m * qa.rows];
                self.matmul(qa, xq, &mut t, m);
                for r in t.chunks_exact_mut(qa.rows) {
                    let src = r.to_vec();
                    ops::rmsnorm(r, &src, norm, c.rms_eps);
                }
                self.matmul(&layer.wq, &t, &mut q, m);
            }
            None => self.matmul(&layer.wq, xq, &mut q, m),
        }
        // Per (token, head): the rotated query dims, then k_b times the others.
        let mut qr = vec![0.0; m * nh * row];
        if m == 1 {
            let mut jobs: Vec<_> = a
                .k_b
                .iter()
                .zip(q.chunks_exact(hd).zip(qr.chunks_exact_mut(row)))
                .map(|(k_b, (qh, dst))| {
                    dst[..rd].copy_from_slice(&qh[nope..]);
                    (k_b, &qh[..nope], &mut dst[rd..])
                })
                .collect();
            self.matvecs(&mut jobs);
        }
        // A head's matmul is a small parallel pass of its own, so the heads run side by side.
        let head_matmul = |heads: &[Weight], x: &[f32], (x_hd, x_off, w): (usize, usize, usize)| {
            heads
                .par_iter()
                .enumerate()
                .map(|(h, wt)| {
                    let mut part = vec![0.0; m * w];
                    for (i, p) in part.chunks_exact_mut(w).enumerate() {
                        p.copy_from_slice(&x[(i * nh + h) * x_hd + x_off..][..w]);
                    }
                    let mut out = vec![0.0; m * wt.rows];
                    self.matmul(wt, &part, &mut out, m);
                    out
                })
                .collect::<Vec<_>>()
        };
        if m > 1 {
            for (h, out) in head_matmul(&a.k_b, &q, (hd, 0, nope)).iter().enumerate() {
                for (i, o) in out.chunks_exact(lat).enumerate() {
                    let (dst, src) = (&mut qr[(i * nh + h) * row..][..row], (i * nh + h) * hd);
                    dst[..rd].copy_from_slice(&q[src + nope..][..rd]);
                    dst[rd..].copy_from_slice(o);
                }
            }
        }
        qr.par_chunks_exact_mut(nh * row)
            .enumerate()
            .for_each(|(i, r)| rope.apply(r, nh, pos + lo + i));

        let kv = &*kv;
        let scale = c.kq_scale();
        let mut o = vec![0.0; m * nh * lat];
        o.par_chunks_mut(lat)
            .zip(qr.par_chunks(row))
            .enumerate()
            .for_each_init(Vec::new, |scores, (j, (out, qh))| {
                scores.resize(pos + lo + j / nh + 1, 0.0);
                kv.dots(0, row, qh, scores);
                scores.iter_mut().for_each(|s| *s *= scale);
                ops::softmax(scores);
                kv.weighted_sum(rd, row, scores, out);
            });
        if m == 1 {
            let mut jobs: Vec<_> = a
                .v_b
                .iter()
                .zip(o.chunks_exact(lat).zip(att.chunks_exact_mut(vh)))
                .map(|(v_b, (x, y))| (v_b, x, y))
                .collect();
            return self.matvecs(&mut jobs);
        }
        for (h, out) in head_matmul(&a.v_b, &o, (lat, 0, lat)).iter().enumerate() {
            for (i, v) in out.chunks_exact(vh).enumerate() {
                att[(i * nh + h) * vh..][..vh].copy_from_slice(v);
            }
        }
    }

    /// MoE FFN of `n` rows: routes each row, then runs every used expert once, over the rows
    /// that picked it, so its weights are read once per call as in the dense case.
    fn moe(&self, ffn: &Ffn, xs: &[f32], out: &mut [f32], n: usize) {
        let Ffn::Moe {
            router,
            experts,
            shared,
            ungated,
            bias,
        } = ffn
        else {
            unreachable!("moe takes an MoE layer")
        };
        let c = &self.cfg;
        let mut probs = vec![0.0; n * experts.len()];
        self.matmul(router, xs, &mut probs, n);
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts.len()];
        let mut chosen = Vec::new();
        for (t, p) in probs.chunks_exact_mut(experts.len()).enumerate() {
            route(c, p, bias.as_deref(), &mut chosen);
            for &(e, w) in &chosen {
                rows[e].push((t, w));
            }
        }

        if n == 1 {
            return self.moe_token(ffn, &chosen, xs, out);
        }
        // The used experts side by side: each one's matmuls over its few rows were a parallel
        // pass too small to keep the threads busy (V2-Lite's 64 experts a layer).
        let used: Vec<_> = experts
            .iter()
            .zip(&rows)
            .filter(|(_, r)| !r.is_empty())
            .collect();
        let (ys, shared_y) = rayon::join(
            || {
                used.par_iter()
                    .map(|(e, rows)| {
                        let mut gathered = Vec::with_capacity(rows.len() * c.n_embd);
                        for &(t, _) in rows.iter() {
                            gathered.extend_from_slice(&xs[t * c.n_embd..(t + 1) * c.n_embd]);
                        }
                        let mut y = vec![0.0; gathered.len()];
                        self.ffn(e, &gathered, &mut y, rows.len());
                        y
                    })
                    .collect::<Vec<_>>()
            },
            || {
                ungated.as_ref().map(|e| {
                    let mut y = vec![0.0; xs.len()];
                    self.ffn(e, xs, &mut y, n);
                    y
                })
            },
        );
        out.fill(0.0);
        for ((_, rows), y) in used.iter().zip(&ys) {
            for (&(t, w), r) in rows.iter().zip(y.chunks_exact(c.n_embd)) {
                axpy(&mut out[t * c.n_embd..(t + 1) * c.n_embd], w, r);
            }
        }
        let mut y = shared_y.unwrap_or_default();
        if !y.is_empty() {
            ops::add_assign(out, &y);
        }
        if let Some((gate_inp, e)) = shared {
            let mut g = vec![0.0; n];
            self.matmul(gate_inp, xs, &mut g, n);
            y.resize(out.len(), 0.0);
            self.ffn(e, xs, &mut y, n);
            for ((o, r), &g) in out
                .chunks_exact_mut(c.n_embd)
                .zip(y.chunks_exact(c.n_embd))
                .zip(&g)
            {
                axpy(o, 1.0 / (1.0 + (-g).exp()), r);
            }
        }
    }
}

impl Model {
    /// [`Model::moe`] for one token: every chosen expert's gate and up, with the shared ones',
    /// in one parallel pass, then every down in another.
    fn moe_token(&self, ffn: &Ffn, chosen: &[(usize, f32)], x: &[f32], out: &mut [f32]) {
        let Ffn::Moe {
            experts,
            shared,
            ungated,
            ..
        } = ffn
        else {
            unreachable!("moe takes an MoE layer")
        };
        let mut list: Vec<(&Expert, f32)> = chosen.iter().map(|&(e, w)| (&experts[e], w)).collect();
        list.extend(ungated.as_deref().map(|e| (e, 1.0)));
        let mut g = [0.0f32];
        if let Some((gate_inp, e)) = shared {
            self.matvec(gate_inp, x, &mut g);
            list.push((e, 1.0 / (1.0 + (-g[0]).exp())));
        }
        let mut gate: Vec<Vec<f32>> = list.iter().map(|(e, _)| vec![0.0; e.gate.rows]).collect();
        let mut up: Vec<Vec<f32>> = list.iter().map(|(e, _)| vec![0.0; e.up.rows]).collect();
        let mut jobs: Vec<(&Weight, &[f32], &mut [f32])> = Vec::with_capacity(2 * list.len());
        for ((e, _), (g, u)) in list.iter().zip(gate.iter_mut().zip(up.iter_mut())) {
            jobs.push((&e.gate, x, g));
            jobs.push((&e.up, x, u));
        }
        self.matvecs(&mut jobs);
        drop(jobs);
        for (g, u) in gate.iter_mut().zip(&up) {
            ops::swiglu(g, u);
        }
        let mut ys = vec![vec![0.0; out.len()]; list.len()];
        let mut jobs: Vec<_> = list
            .iter()
            .zip(gate.iter().zip(ys.iter_mut()))
            .map(|((e, _), (g, y))| (&e.down, &g[..], &mut y[..]))
            .collect();
        self.matvecs(&mut jobs);
        out.fill(0.0);
        for ((_, w), y) in list.iter().zip(&ys) {
            axpy(out, *w, y);
        }
    }
}

/// Turns one token's router logits `p` (overwritten) into its chosen experts and their weights.
/// Experts are ranked by score plus `bias`, within the best groups when there are several (a
/// group's score is its best expert's for a softmax, as DeepSeek V2 has it, and its best two's
/// sum for a sigmoid, as V3 has it), and weighted by score alone.
pub(crate) fn route(
    c: &Config,
    p: &mut [f32],
    bias: Option<&[f32]>,
    chosen: &mut Vec<(usize, f32)>,
) {
    match c.gating {
        Gating::Softmax => ops::softmax(p),
        Gating::Sigmoid => p.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp())),
    }
    let mut rank: Vec<f32> = match bias {
        Some(b) => p.iter().zip(b).map(|(v, b)| v + b).collect(),
        None => p.to_vec(),
    };
    if c.n_group > 1 {
        let size = p.len() / c.n_group;
        let score = |g: &[f32]| {
            let mut best = [f32::NEG_INFINITY; 2];
            for &v in g {
                if v > best[0] {
                    best = [v, best[0]];
                } else if v > best[1] {
                    best[1] = v;
                }
            }
            match c.gating {
                Gating::Softmax => best[0],
                Gating::Sigmoid => best[0] + best[1],
            }
        };
        let scores: Vec<f32> = rank.chunks_exact(size).map(score).collect();
        let mut groups: Vec<usize> = (0..c.n_group).collect();
        groups.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        for &g in &groups[c.n_group_used..] {
            rank[g * size..(g + 1) * size].fill(f32::NEG_INFINITY);
        }
    }
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_unstable_by(|&a, &b| rank[b].total_cmp(&rank[a]));
    let top = &order[..c.n_expert_used];
    let norm = if c.norm_topk {
        top.iter().map(|&e| p[e]).sum::<f32>()
    } else {
        1.0
    };
    chosen.clear();
    chosen.extend(top.iter().map(|&e| (e, p[e] / norm * c.expert_scale)));
}

/// Per-head `k_b` and `v_b` of an MLA layer: from `attn_k_b` and `attn_v_b`, or, in files
/// converted before llama.cpp split them, from `attn_kv_b` (per head, the unrotated key dims'
/// rows then the value dims', by the latent). Its key halves are the transpose of `k_b`, so they
/// are transposed into `owned`, in f32, once.
#[allow(clippy::type_complexity)]
fn mla_heads(
    g: &Gguf,
    p: &dyn Fn(&str) -> String,
    cfg: &Config,
    owned: &mut Vec<u8>,
) -> Result<(Vec<Weight>, Vec<Weight>)> {
    let m = cfg.mla.expect("MLA config");
    let nh = cfg.n_head;
    let heads = |w: &Weight, rows: usize| (0..nh).map(|h| w.rows_slice(h * rows, rows)).collect();
    if g.tensor(&p("attn_k_b.weight")).is_some() {
        let (k_b, v_b) = (
            weight(g, &p("attn_k_b.weight"))?,
            weight(g, &p("attn_v_b.weight"))?,
        );
        check_shape(&p("attn_k_b"), &k_b, nh * m.kv_lora, m.nope)?;
        check_shape(&p("attn_v_b"), &v_b, nh * m.v_head, m.kv_lora)?;
        return Ok((heads(&k_b, m.kv_lora), heads(&v_b, m.v_head)));
    }
    let kv_b = weight(g, &p("attn_kv_b.weight"))?;
    let per = m.nope + m.v_head;
    check_shape(&p("attn_kv_b"), &kv_b, nh * per, m.kv_lora)?;
    let t = g.tensor(&p("attn_kv_b.weight")).expect("checked above");
    let mat = QMatrix::new(kv_b.ty, kv_b.rows, kv_b.cols, g.tensor_data(t)?);
    let base = g.data_len();
    let (mut k_b, mut row) = (Vec::with_capacity(nh), vec![0.0; m.kv_lora]);
    for h in 0..nh {
        let mut tr = vec![0.0f32; m.kv_lora * m.nope];
        for j in 0..m.nope {
            mat.dequantize_row_into(h * per + j, &mut row);
            for (c, &v) in row.iter().enumerate() {
                tr[c * m.nope + j] = v;
            }
        }
        k_b.push(Weight {
            ty: GgmlType::F32,
            rows: m.kv_lora,
            cols: m.nope,
            offset: base + owned.len(),
            scale: kv_b.scale,
        });
        owned.extend(tr.iter().flat_map(|v| v.to_le_bytes()));
    }
    let v_b = (0..nh)
        .map(|h| kv_b.rows_slice(h * per + m.nope, m.v_head))
        .collect();
    Ok((k_b, v_b))
}

/// Multiplies a product of `w` by its tensor scale.
fn apply_scale(w: &Weight, y: &mut [f32]) {
    if w.scale != 1.0 {
        y.iter_mut().for_each(|v| *v *= w.scale);
    }
}

fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o += w * v;
    }
}

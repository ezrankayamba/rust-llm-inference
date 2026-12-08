//! Qwen4 (`qwen4exp`) on CUDA: the leading layers over the residual streams, as the CPU runs
//! them (`model/qwen4.rs`) and as `metal/qwen4.rs` queues them, one batch a pass. The MoE FFN
//! is the one other models run, routed on the GPU. A DeltaNet layer's state (a matrix per value
//! head) and conv inputs stay on the GPU between passes; the n-gram embedding's table rows are
//! gathered on the CPU and uploaded.
//!
//! An attention layer with an indexer keeps its keys (each position's, and each complete
//! block's, pooled) on the GPU too; past `top_k` positions each query attends to the blocks
//! they pick, as on the CPU. The recurrent state is copied in VRAM whenever the CPU's state
//! takes a checkpoint, and a pass that starts before what the state has taken in starts from
//! the copy at its position (what is indexed by position, the KV cache and the indexer's keys,
//! is simply written again).

use super::{
    Cuda, Fed, GraphSlot, Kv, SCORE_BUDGET, Scratch, experts_of, gpu_routes, mm_each, moe, wants_q,
    wants_q_stacked,
};
use crate::backend::BackendError;
use crate::config::Qwen4 as Config4;
use crate::model::qwen4::{CHECKPOINTS, HcMix, Mixer, Weights};
use crate::model::{Ffn, Model, Weight, expert_strides};
use rli_core::GgmlType;
use rli_core::cuda::{
    At, AttnParams, Batch, Blocks, DeltaShape, Gpu, GpuBuf, GpuIds, Graph, Heads, MOE_MAX_EXPERTS,
    RopeArgs,
};
use std::any::Any;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// What a session's indexer keys take: a key's length, and each layer's positions per block.
struct IndexShape {
    dim: usize,
    ratio: Vec<usize>,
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
    expert_strides: [usize; 3],
}

pub(super) struct Q4Gpu {
    layers: Vec<Layer4>,
    /// The output's hyper-connection norm, when every layer is offloaded.
    out_hc: Option<GpuBuf>,
    index: IndexShape,
    /// Allocated for the longest pass seen.
    scratch: Mutex<Option<(Scratch, Bufs)>>,
    /// A one-token pass's launches as a CUDA graph, without logits and with them.
    graphs: Mutex<[Option<Graph>; 2]>,
    /// A longer pass's, by tokens and logit rows, at most [`CHUNK_GRAPHS`] of them.
    chunk_graphs: Mutex<Vec<((usize, usize), GraphSlot)>>,
}

/// Most graphs kept for passes of several tokens: the lengths that come up first keep theirs.
const CHUNK_GRAPHS: usize = 64;

impl Q4Gpu {
    pub(super) fn len(&self) -> usize {
        self.layers.len()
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
    /// The block's output, before it goes into the streams; first the tokens' embeddings.
    out: GpuBuf,
    /// Three general buffers: DeltaNet's projection, conv output and recurrence output; the
    /// attention's queries and gates; the n-gram embedding's keys, normed gate and conv output.
    a: GpuBuf,
    b: GpuBuf,
    c: GpuBuf,
    ba: GpuBuf,
    emb: GpuBuf,
    val: GpuBuf,
    /// The indexer's queries, and the key blocks each keeps.
    qi: GpuBuf,
    sel: GpuIds,
    /// DeltaNet's chunked form's scratch ([`DeltaShape::scratch`]).
    dn: GpuBuf,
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
            qi: gpu.alloc((cap * q.idx_heads * q.idx_dim).max(1)),
            sel: gpu.alloc_ids((cap * keep_blocks(q).unwrap_or(0)).max(1)),
            dn: gpu.alloc(delta_shape(q, 0.0).scratch(cap).max(1)),
        }
    }
}

fn delta_shape(q: &Config4, eps: f32) -> DeltaShape {
    let (dk, n_k, n_v) = (q.dk, q.n_k, q.n_v);
    DeltaShape { dk, n_k, n_v, eps }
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
    /// Each indexed layer's keys, a row per position and per complete block.
    index: Vec<Option<(GpuBuf, GpuBuf)>>,
    /// Every query's score of every block, in a pass that picks blocks.
    scores: Option<GpuBuf>,
    ple_tail: Option<GpuBuf>,
    /// Positions taken in.
    done: usize,
    /// This session among those sharing the graphs: a prepared graph is launched only for
    /// the session and position it was prepared for.
    id: u64,
    /// Copies of the recurrent buffers at earlier positions, oldest first, each one buffer in
    /// VRAM holding them in `recurrent`'s order. Copied to the host, a checkpoint (61 reads of
    /// 63 MB on Qwen4-35B-A3B) left the GPU idle for 35 ms, a third of a 512-token prompt.
    checkpoints: Vec<(usize, GpuBuf)>,
}

impl State4 {
    /// The buffers a checkpoint copies: each DeltaNet layer's state and conv tail, and the
    /// n-gram conv's tail.
    fn recurrent(&mut self) -> impl Iterator<Item = &mut GpuBuf> {
        let delta = self.delta.iter_mut().flatten().flat_map(|(s, t)| [s, t]);
        delta.chain(&mut self.ple_tail)
    }

    /// Copies the recurrent state at `done`, keeping the latest [`CHECKPOINTS`], as
    /// `qwen4::State::checkpoint` does. The copies are queued on the device, after the pass.
    pub(super) fn checkpoint(&mut self, gpu: &Gpu) {
        if self.checkpoints.last().is_some_and(|c| c.0 == self.done) {
            return;
        }
        // The oldest checkpoint's buffer takes the new one.
        let mut slab = if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0).1
        } else {
            let len = self.recurrent().map(|b| b.len()).sum();
            gpu.alloc(len)
        };
        let mut at = 0;
        for b in self.recurrent() {
            gpu.copy(b, 0, &mut slab, at, b.len());
            at += b.len();
        }
        self.checkpoints.push((self.done, slab));
    }

    /// Goes back to the checkpoint at `pos` (or to the start), the one the CPU's state went
    /// back to, dropping those after it.
    fn rewind(&mut self, gpu: &Gpu, pos: usize) {
        assert!(
            pos < self.done,
            "a pass at {pos} past the {} taken in",
            self.done
        );
        self.checkpoints.retain(|c| c.0 <= pos);
        let saved = match self.checkpoints.pop() {
            Some((at, saved)) if at == pos => Some((at, saved)),
            None if pos == 0 => None,
            _ => panic!("no checkpoint of Qwen4's state on CUDA at {pos}"),
        };
        let mut at = 0;
        for b in self.recurrent() {
            let n = b.len();
            match &saved {
                Some((_, slab)) => gpu.copy(slab, at, b, 0, n),
                None => gpu.write(b, &vec![0.0; n]),
            }
            at += n;
        }
        self.checkpoints.extend(saved);
        self.done = pos;
    }
}

pub(super) fn new_state(cu: &Cuda, max_ctx: usize) -> State4 {
    let q4 = cu.q4.as_ref().expect("Qwen4 offload");
    let attn = |l: &Layer4| matches!(l.mixer, Mixer4::Attn { .. });
    let cache = |l: &Layer4| match attn(l) {
        true => cu.gpu.alloc(max_ctx * cu.kv_dim),
        false => cu.gpu.alloc(1),
    };
    let delta = q4
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer4::Delta { state, tail, .. } => Some((cu.gpu.alloc(state), cu.gpu.alloc(tail))),
            Mixer4::Attn { .. } => None,
        })
        .collect();
    let ix = &q4.index;
    let index = q4
        .layers
        .iter()
        .enumerate()
        .map(|(l, layer)| match layer.mixer {
            Mixer4::Attn { index: Some(_), .. } => Some((
                cu.gpu.alloc(max_ctx * ix.dim),
                cu.gpu.alloc((max_ctx / ix.ratio[l]).max(1) * ix.dim),
            )),
            _ => None,
        })
        .collect();
    let ple_tail = q4.layers.iter().find_map(|l| l.ple.as_ref());
    State4 {
        kv: Kv {
            k: q4.layers.iter().map(cache).collect(),
            v: q4.layers.iter().map(cache).collect(),
            scores: cu
                .gpu
                .alloc(Batch::attention_scratch(cu.n_head, cu.head_dim, max_ctx)),
            max_ctx,
        },
        delta,
        index,
        scores: None,
        ple_tail: ple_tail.map(|p| cu.gpu.alloc(p.tail)),
        done: 0,
        id: {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            NEXT.fetch_add(1, Ordering::Relaxed)
        },
        checkpoints: Vec::new(),
    }
}

/// The matrices of an FFN.
fn ffn_weights(ffn: &Ffn) -> Vec<&Weight> {
    let mut weights = Vec::new();
    if let Ffn::Moe { router, shared, .. } = ffn {
        weights.push(router);
        weights.extend(shared.as_ref().map(|(g, _)| g));
    }
    for e in experts_of(ffn) {
        weights.extend([&e.gate, &e.up, &e.down]);
    }
    weights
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
            v.extend(ffn_weights(&l.ffn));
            v
        })
        .collect()
}

/// The matrices before the output head.
pub(super) fn head_weights(w: &Weights) -> [&Weight; 2] {
    [&w.out_hc.down, &w.out_hc.up]
}

/// The first `n` layers' feed-forward networks.
pub(super) fn ffns(w: &Weights, n: usize) -> impl Iterator<Item = &Ffn> {
    w.layers.iter().take(n).map(|l| &l.ffn)
}

pub(super) fn attach(gpu: &Gpu, model: &Model, n: usize) -> Result<Q4Gpu, BackendError> {
    let w = model.qwen4.as_deref().expect("Qwen4 weights");
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    // DeltaNet's state in a warp's registers, four columns a warp; attention heads of a size
    // `norm_rope` takes.
    if q.dk > 256 || !q.dk.is_multiple_of(4) || !Batch::has_norm_rope(c.head_dim) {
        return Err(BackendError(format!(
            "Qwen4 with key heads of {} and attention heads of {}: no CUDA kernel",
            q.dk, c.head_dim
        )));
    }
    let ch = 2 * q.dk * q.n_k + q.dk * q.n_v;
    let mut layers = Vec::with_capacity(n);
    for (i, l) in w.layers[..n].iter().enumerate() {
        // Experts are routed on the GPU, which needs them stacked at a stride.
        let strides = match &l.ffn {
            Ffn::Moe { experts, bias, .. }
                if experts.len() <= MOE_MAX_EXPERTS && gpu_routes(c, bias.as_deref()) =>
            {
                expert_strides(experts)
            }
            _ => None,
        };
        let Some(expert_strides) = strides else {
            return Err(BackendError(format!(
                "Qwen4 layer {i}'s experts can't be routed on the GPU"
            )));
        };
        layers.push(Layer4 {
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
            expert_strides,
        });
    }
    Ok(Q4Gpu {
        layers,
        out_hc: (n == c.n_layer).then(|| gpu.upload(&w.out_hc.norm)),
        index: IndexShape {
            dim: q.idx_dim,
            ratio: q.ratio.clone(),
        },
        scratch: Mutex::new(None),
        graphs: Mutex::new([None, None]),
        chunk_graphs: Mutex::new(Vec::new()),
    })
}

/// The indexer's scores a pass of `n` tokens at `pos` needs: a row per token and block for
/// the layers whose queries pick blocks.
fn score_len(st: &State4, q: &Config4, pos: usize, n: usize) -> usize {
    let need = pos + n;
    (st.index.iter().enumerate())
        .filter(|(l, ix)| ix.is_some() && need / q.ratio[*l] > q.top_k / q.ratio[*l])
        .map(|(l, _)| n * (need / q.ratio[l]))
        .max()
        .unwrap_or(0)
}

/// [`crate::model::Accelerator::forward_streams`].
pub(super) fn forward(
    cu: &Cuda,
    model: &Model,
    state: &mut (dyn Any + Send),
    xs: &mut Vec<f32>,
    ple: Option<&[f32]>,
    pos: usize,
    logits: Option<&mut [f32]>,
) -> bool {
    let q4 = cu.q4.as_ref().expect("Qwen4 offload");
    let st: &mut State4 = state
        .downcast_mut()
        .expect("state created by this accelerator");
    if pos != st.done {
        st.rewind(&cu.gpu, pos);
    }
    let c = &model.cfg;
    let q = c.qwen4.as_ref().expect("Qwen4 config");
    let n = xs.len() / c.n_embd;
    assert!(
        pos + n <= st.kv.max_ctx,
        "position {} beyond the GPU KV cache ({})",
        pos + n - 1,
        st.kv.max_ctx
    );
    // Whether a buffer the pass reads is new, so that a graph prepared for it is not.
    let mut fresh = false;
    let scores = score_len(st, q, pos, n);
    let have = st.scores.as_ref().map_or(0, |s| s.len());
    if have < scores {
        st.scores = Some(cu.gpu.alloc(scores.max(2 * have)));
        fresh = true;
    }
    // A chunk's attention scores, as `Cuda::forward_batch` sizes them.
    let per_token = c.n_head * st.kv.max_ctx;
    let score_rows = (SCORE_BUDGET / per_token).clamp(1, n);
    if st.kv.scores.len() < score_rows * per_token {
        st.kv.scores = cu.gpu.alloc(score_rows * per_token);
        fresh = true;
    }
    let vocab = model.output.rows;
    let logits = logits.filter(|_| cu.covers_all);
    let rows = logits.as_ref().map_or(0, |l| l.len() / vocab);
    let mut guard = q4.scratch.lock().unwrap_or_else(|p| p.into_inner());
    if guard.as_ref().is_none_or(|(_, bf)| bf.cap < n) {
        let cap = guard.as_ref().map_or(n, |(_, bf)| n.max(bf.cap));
        let s = Scratch::new(&cu.gpu, c, cu.sizes, 0, cap);
        *guard = Some((s, Bufs::new(&cu.gpu, model, q, cap)));
        fresh = true;
    }
    let (s, bf) = guard.as_mut().expect("allocated above");
    if s.logits.len() < rows * vocab {
        s.logits = cu.gpu.alloc(rows * vocab);
        fresh = true;
    }
    // The streams start as copies of the embedding, so a quarter of them crosses the bus
    // (`hc_spread` makes the rest): 16 MB from pageable memory took 1.4 ms of a 512-token
    // pass, the CPU's copies and freeing them 1.7 more.
    cu.gpu.write(&mut bf.out, xs);
    if let Some(e) = ple {
        cu.gpu.write(&mut bf.emb, e);
    }
    let (s, bf) = (&*s, &*bf);
    let queue = |b: &mut Batch<'_>| run(b, q4, model, st, s, bf, n, pos, rows);
    // A token's ~1500 launches are replayed as a graph (positions and buffers that changed are
    // updated in it), and so are a longer pass's ~2500 from the second time its length and rows
    // come up (a capture costs about what a replay saves).
    let mut chunk_graphs = q4.chunk_graphs.lock().unwrap_or_else(|p| p.into_inner());
    let at = chunk_graphs.iter().position(|(k, _)| *k == (n, rows));
    let at = at.or_else(|| {
        (n > 1 && chunk_graphs.len() < CHUNK_GRAPHS).then(|| {
            chunk_graphs.push(((n, rows), (None, false)));
            chunk_graphs.len() - 1
        })
    });
    let profiling = rli_core::cuda::profiling();
    if n == 1 && rows <= 1 && !profiling {
        let mut graphs = q4.graphs.lock().unwrap_or_else(|p| p.into_inner());
        let g = &mut graphs[rows];
        if fresh || !cu.gpu.launch_prepared(g, (st.id, pos as u64)) {
            cu.gpu.run_graph(g, queue);
        }
        // The next token's walk (202 us on Qwen4-35B-A3B), while this one runs: it would
        // leave the GPU idle before that token's launch. Not when that token is the last
        // the cache holds or will need a larger score buffer.
        let next = pos + 1;
        let room = st.scores.as_ref().map_or(0, |s| s.len());
        if next < st.kv.max_ctx && score_len(st, q, next, 1) <= room {
            let ahead = |b: &mut Batch<'_>| run(b, q4, model, st, s, bf, 1, next, rows);
            cu.gpu.prepare_graph(g, (st.id, next as u64), ahead);
        }
    } else if let Some((g, seen)) = at.map(|i| &mut chunk_graphs[i].1)
        && std::mem::replace(seen, true)
        && !profiling
    {
        cu.gpu.run_graph(g, queue);
    } else {
        let mut b = cu.gpu.batch();
        queue(&mut b);
        b.finish();
    }
    st.done = pos + n;
    match logits {
        Some(out) => {
            cu.gpu.read(&s.logits, &mut out[..rows * vocab]);
            true
        }
        None => {
            xs.resize(n * q.hc * c.n_embd, 0.0);
            cu.gpu.read(&bf.x, xs);
            false
        }
    }
}

/// [`mm_each`], with BF16 matrices on the f16 GEMM in long prompt chunks like the quantized
/// ones. Qwen4's stream mixing and DeltaNet's beta and alpha take it: on the f32 matmul its BF16
/// matrices were 21% of a 4096-token prompt on an RTX 5090. The indexer's projections don't
/// (`mm_each`): they pick the blocks sparse attention keeps, which a 512-token check of the
/// rest can't reach. Models whose weights are all BF16 are a reference and keep f32
/// activations. `fed` as in `mm_each`.
#[allow(clippy::too_many_arguments)]
fn mm4(
    b: &mut Batch<'_>,
    s: &Scratch,
    ws: &[&Weight],
    x: At<'_>,
    ys: &[At<'_>],
    n: usize,
    int8: bool,
    mut fed: Fed,
) {
    let gemm = |w: &Weight| int8 && w.ty == GgmlType::BF16 && b.has_gemm(w.ty, w.cols, n);
    let (half, rest): (Vec<_>, Vec<_>) = ws.iter().zip(ys).partition(|(w, _)| gemm(w));
    if !half.is_empty() {
        b.to_f16(x, n * ws[0].cols, &s.xh);
        fed = Fed::Half;
        for &(w, &y) in &half {
            b.dequant(w.ty, w.rows, w.cols, w.offset, &s.wh);
            b.gemm(w.rows, w.cols, &s.wh, &s.xh, y, n);
        }
    }
    if !rest.is_empty() {
        let (ws, ys): (Vec<&Weight>, Vec<At<'_>>) = rest.into_iter().map(|(&w, &y)| (w, y)).unzip();
        mm_each(b, s, &ws, x, &ys, n, int8, fed);
    }
}

/// Mixes the streams of `n` tokens at `x` into one input each, at `s.xb` (and quantized into
/// `s.xq` too where `fed` says so), and zeroes `bf.out`; `bf.lo` keeps each stream's output
/// weight. Each kernel quantizes its result for an int8 matrix after it, which then has no
/// launch of its own for that.
#[allow(clippy::too_many_arguments)]
fn hc_mix(
    b: &mut Batch<'_>,
    s: &Scratch,
    bf: &Bufs,
    mix: &HcMix,
    norm: &GpuBuf,
    x: At<'_>,
    n: usize,
    (q, d, eps, int8): (&Config4, usize, f32, bool),
    fed: Fed,
) {
    let (xn, lo, act, g) = (At(&bf.xn, 0), At(&bf.lo, 0), At(&bf.act, 0), At(&bf.g, 0));
    let down = fed_q(b, &mix.down, n, int8);
    b.rmsnorm_periodic(x, xn, norm, n * q.hc, d, q.hc, eps, down.q(s));
    mm4(b, s, &[&mix.down], xn, &[lo], n, int8, down);
    let up = fed_q(b, &mix.up, n, int8);
    let inv = 1.0 / q.hc as f32;
    b.hc_silu(lo, act, n, mix.up.cols, mix.down.rows, inv, up.q(s));
    mm4(b, s, &[&mix.up], act, &[g], n, int8, up);
    b.hc_merge(xn, g, At(&s.xb, 0), At(&bf.out, 0), n, d, q.hc, fed.q(s));
}

/// `Fed::Q` where the matrices `ws` multiply their input in int8, else `Fed::No`: what the
/// kernel that makes that input should write besides the f32.
fn fed_for(b: &Batch<'_>, ws: &[&Weight], n: usize, int8: bool) -> Fed {
    if wants_q(b, ws, n, int8) {
        Fed::Q
    } else {
        Fed::No
    }
}

fn fed_q(b: &Batch<'_>, w: &Weight, n: usize, int8: bool) -> Fed {
    fed_for(b, &[w], n, int8)
}

#[allow(clippy::too_many_arguments)]
fn run(
    b: &mut Batch<'_>,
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
    // Matrices with an int8 kernel multiply in int8, as the CPU does; `precise` keeps every
    // product in f32.
    let int8 = !model.precise;
    let shape = (q, d, eps, int8);
    let (x, xb, out) = (At(&bf.x, 0), At(&s.xb, 0), At(&bf.out, 0));
    b.hc_spread(x, out, n, q.hc, d);
    for (l, (layer, g)) in w.layers.iter().zip(&q4.layers).enumerate() {
        if let (Some(p), Some(gp), Some(pc)) = (&layer.ple, &g.ple, &q.ple) {
            let (emb, key, val) = (At(&bf.emb, 0), At(&bf.a, 0), At(&bf.val, 0));
            let (xn, gated, normed) = (At(&bf.xn, 0), At(&bf.c, 0), At(&bf.b, 0));
            mm_each(
                b,
                s,
                &[&p.key, &p.value],
                emb,
                &[key, val],
                n,
                int8,
                Fed::No,
            );
            b.rmsnorm_periodic(x, xn, &gp.norm_query, n * q.hc, d, q.hc, eps, None);
            b.rmsnorm_periodic(key, key, &gp.norm_key, n * q.hc, d, q.hc, eps, None);
            b.ple_gate(key, xn, val, gated, n * q.hc, d, q.hc);
            b.rmsnorm_periodic(gated, normed, &gp.norm_conv, n * q.hc, d, q.hc, eps, None);
            let tail = st.ple_tail.as_ref().expect("n-gram conv tail");
            b.conv_silu(
                normed, wide, key, tail, &gp.conv, n, wide, pc.conv, pc.ngram,
            );
            b.add(x, gated, n * wide);
            b.add(x, key, n * wide);
        }
        // The mixer's input matrices: those of its first launch, or several over one input.
        let first: Vec<&Weight> = match &layer.mixer {
            Mixer::Delta(dl) => vec![&dl.qkvz, &dl.ba],
            Mixer::Attn(a) => vec![&a.wq, &a.wk, &a.wv],
        };
        let fed = fed_for(b, &first, n, int8);
        hc_mix(b, s, bf, &layer.hc_attn, &g.hc_attn, x, n, shape, fed);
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
                mm4(b, s, &[&dl.qkvz, &dl.ba], xb, &[qkvz, ba], n, int8, fed);
                b.conv_silu(qkvz, ch + vd, qkv, tail, conv, n, ch, q.conv, 1);
                let shape = delta_shape(q, eps);
                let z = At(&bf.a, ch);
                let fed = fed_q(b, &dl.out, n, int8);
                b.delta_net(
                    qkv,
                    z,
                    ch + vd,
                    ba,
                    dt_bias,
                    a,
                    norm,
                    sm,
                    o,
                    n,
                    shape,
                    &bf.dn,
                    fed.q(s),
                );
                mm_each(b, s, &[&dl.out], o, &[out], n, int8, fed);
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
                let (di, ih, ratio) = (q.idx_dim, q.idx_heads, q.ratio[l]);
                let (kc, vc) = (&st.kv.k[l], &st.kv.v[l]);
                let indexer = (a.indexer.as_ref().zip(index.as_ref())).zip(st.index[l].as_ref());
                let blk = Blocks {
                    n,
                    pos,
                    ratio,
                    keep: q.top_k / ratio,
                };
                // Past `top_k` positions, each query attends to the blocks the indexer picks.
                let sparse = indexer.is_some() && blk.stride() > blk.keep;
                let (qg, qs, qi) = (At(&bf.a, 0), At(&s.q, 0), At(&bf.qi, 0));
                let (k, v) = (At(kc, pos * kv_dim), At(vc, pos * kv_dim));
                let (mut mats, mut outs) = (vec![&a.wq, &a.wk, &a.wv], vec![qg, k, v]);
                if let Some(((ix, _), (raw, _))) = indexer {
                    mats.push(&ix.k);
                    outs.push(At(raw, pos * di));
                    if sparse {
                        mats.push(&ix.q);
                        outs.push(qi);
                    }
                }
                mm_each(b, s, &mats, xb, &outs, n, int8, fed);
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
                let rope = RopeArgs {
                    n_tok: n,
                    n_heads: nh,
                    n_heads2: nkv,
                    head_dim: hd,
                    rope_dim: c.rope_dim,
                    pos,
                    theta: c.rope_theta,
                    neox: true,
                    freq_factors: None,
                    pos_dev: None,
                    store: None,
                };
                b.norm_rope(qs, k, q_norm, k_norm, eps, &rope);
                if let Some(((_, (iq_norm, ik_norm)), (raw, blocks))) = indexer {
                    // The blocks this pass completes; they are kept while every one is attended to.
                    // A pass that completes none pools the last complete block again (from the
                    // same keys, so to the same values), which keeps a token's launches alike
                    // for its graph.
                    let first = (pos / ratio).min(blk.stride().saturating_sub(1));
                    if blk.stride() > first {
                        let count = blk.stride() - first;
                        let rope = (c.rope_dim, c.rope_theta);
                        b.index_pool(raw, ik_norm, blocks, first, count, ratio, di, rope, eps);
                    }
                    if sparse {
                        b.rmsnorm(qi, qi, iq_norm, n * ih, di, eps, None, None);
                        let r = RopeArgs {
                            n_heads: ih,
                            n_heads2: 0,
                            head_dim: di,
                            ..rope
                        };
                        b.rope(qi, qi, &r);
                        let scores = st.scores.as_ref().expect("reserved for the pass");
                        b.index_scores(qi, blocks, scores, blk, ih, di);
                        b.index_topk(scores, &bf.sel, blk);
                    }
                }
                let p = AttnParams {
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    head_dim: hd as u32,
                    n_tok: n as u32,
                    n_pos: (pos + 1) as u32,
                    kv_dim: kv_dim as u32,
                    max_ctx: st.kv.max_ctx as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    half: int8,
                    pos_dev: None,
                };
                let att = At(&s.att, 0);
                if sparse {
                    b.attention_sparse(qs, kc, vc, att, &st.kv.scores, &bf.sel, &p, blk);
                } else {
                    b.attention(&s.q, kc, vc, &s.att, &st.kv.scores, &p, None, None);
                }
                let gate = Heads { off: hd, ..gated };
                let fed = fed_q(b, &a.wo, n, int8);
                b.mul_sigmoid_heads(att, qg, gate, n, nh, hd, fed.q(s));
                mm_each(b, s, &[&a.wo], att, &[out], n, int8, fed);
            }
            _ => unreachable!("GPU layers built from these"),
        }
        let (inj, rank) = (At(&bf.lo, 0), layer.hc_attn.up.cols);
        b.hc_combine(x, out, inj, n, d, q.hc, rank, layer.hc_attn.down.rows);
        let Ffn::Moe {
            router,
            experts,
            shared,
            ungated,
            ..
        } = &layer.ffn
        else {
            unreachable!("attach takes MoE layers only")
        };
        // The routed experts' gate and up stacks take the merged input in int8.
        let e0 = &experts[0];
        let fed = match wants_q_stacked(b, &[&e0.gate, &e0.up], n, int8) {
            true => Fed::Q,
            false => Fed::No,
        };
        hc_mix(b, s, bf, &layer.hc_ffn, &g.hc_ffn, x, n, shape, fed);
        let e = (experts.as_slice(), shared.as_ref(), ungated.as_deref());
        moe(c, b, s, out, router, e, g.expert_strides, n, int8, fed);
        let rank = layer.hc_ffn.up.cols;
        b.hc_combine(x, out, inj, n, d, q.hc, rank, layer.hc_ffn.down.rows);
    }
    if rows > 0 {
        let norm = q4.out_hc.as_ref().expect("all layers offloaded");
        let last = At(&bf.x, (n - rows) * wide);
        let fed = fed_q(b, &model.output, rows, int8);
        hc_mix(b, s, bf, &w.out_hc, norm, last, rows, shape, fed);
        mm_each(
            b,
            s,
            &[&model.output],
            xb,
            &[At(&s.logits, 0)],
            rows,
            int8,
            fed,
        );
    }
}

//! CUDA accelerator: the same layer program as `metal.rs`, but for a discrete GPU. Only the
//! offloaded layers' weights are copied to VRAM (partial offload for low-VRAM cards); the rest
//! run on the CPU from the file mapping. One stream sync per token: MoE layers pick their
//! experts on the GPU (experts stored as separate tensors are routed on the CPU instead, with a
//! sync per layer). Prompts run in chunks of up to [`BATCH_CHUNK`] tokens per pass (matmul
//! instead of matvec, one sync per chunk), unless an offloaded layer is routed on the CPU.

use crate::backend::BackendError;
use crate::config::{Config, Gating};
use crate::model::{
    Accelerator, Expert, Ffn, Layer, MlaLayer, Model, Weight, expert_strides, forward_each, route,
    rows_in,
};
use rli_core::GgmlType;
use rli_core::cuda::{
    ATTN_THREADS, At, AttnParams, Batch, GEMM_MIN_TOKENS, Gpu, GpuBuf, GpuHalf, GpuIds, GpuQ,
    Graph, Heads, MMQ_MIN_TOKENS, MOE_MAX_EXPERTS, RopeArgs,
};
use std::any::Any;
use std::sync::Mutex;

mod qwen4;

/// Prompt tokens per batched pass. A matrix is decoded once per pass, whatever the tokens:
/// 512 against 256 took prompts from 12.4k to 14.1k tok/s on Llama-3.2-1B, 2720 to 3540 on
/// Mistral-7B and 3115 to 3940 on Qwen3-30B-A3B (A100).
const BATCH_CHUNK: usize = 512;
const _: () = assert!(BATCH_CHUNK.is_multiple_of(crate::model::PROMPT_SLICE));
/// Most f32s of attention scores scratch a session allocates for batched prompts (128 MB). A
/// chunk whose scores need more runs its attention a few tokens at a time.
const SCORE_BUDGET: usize = 1 << 25;

struct GpuLayer {
    attn_norm: GpuBuf,
    ffn_norm: GpuBuf,
    bq: Option<GpuBuf>,
    bk: Option<GpuBuf>,
    bv: Option<GpuBuf>,
    q_norm: Option<GpuBuf>,
    k_norm: Option<GpuBuf>,
    /// DeepSeek's latent attention: the latent's norm, and the low-rank queries' norm.
    kv_norm: Option<GpuBuf>,
    q_a_norm: Option<GpuBuf>,
    /// Byte distance between consecutive heads' `k_b` and `v_b` (see `uniform_stride`).
    head_strides: Option<[usize; 2]>,
    /// Set when the layer's experts can be picked by id on the GPU.
    expert_strides: Option<[usize; 3]>,
}

/// Activation buffers for a pass over up to `n` tokens, reused across passes.
struct Scratch {
    x: GpuBuf,
    xb: GpuBuf,
    q: GpuBuf,
    att: GpuBuf,
    tmp: GpuBuf,
    gate: GpuBuf,
    up: GpuBuf,
    router: GpuBuf,
    shared_gate: GpuBuf,
    /// The chosen experts of an MoE layer, and their weights (then the shared expert's gate).
    route_ids: GpuIds,
    /// A chunk's (token, expert) pairs grouped by expert, and where each expert's begin.
    perm: GpuIds,
    starts: GpuIds,
    route_w: GpuBuf,
    /// A matmul's input, quantized to int8.
    xq: GpuQ,
    /// The same as NVFP4, for the FP4 tensor-core matmul (`Batch::quantize_fp4`).
    xf: GpuQ,
    /// For the f16 GEMM of long prompts: a matmul's input, and its matrix written out.
    xh: GpuHalf,
    wh: GpuHalf,
    logits: GpuBuf,
    /// A decoded token's position, and its keys and values before they are stored: see
    /// `Cuda::pass`.
    pos: GpuIds,
    k_new: GpuBuf,
    v_new: GpuBuf,
    /// Latent attention: `kv_a`'s rows, the low-rank queries, each token's queries against
    /// the cache row and the attention output (a cache row per head).
    kva: GpuBuf,
    qa: GpuBuf,
    qr: GpuBuf,
    ao: GpuBuf,
    /// A chunk's heads laid out one after another, into and out of their `k_b` / `v_b`.
    hx: GpuBuf,
    hy: GpuBuf,
    /// The (token, head) pairs of a chunk grouped by head, for the heads' grouped matmul.
    hperm: GpuIds,
    hstart: GpuIds,
}

impl Scratch {
    /// `max_ff`: the widest feed-forward activation; `max_w`: the most weights in a matrix;
    /// `max_in`: the most columns of a matrix past the usual ones (Qwen4's stream mixes).
    fn new(
        gpu: &Gpu,
        c: &crate::config::Config,
        (max_ff, max_w, max_in): (usize, usize, usize),
        logits: usize,
        n: usize,
    ) -> Self {
        // An MoE token holds its k chosen experts' activations side by side; their outputs are
        // followed by the shared expert's, one row per token.
        let k = c.n_expert_used;
        let (gemm, half) = (n >= GEMM_MIN_TOKENS, n >= MMQ_MIN_TOKENS);
        let wide = c.n_embd.max(c.q_dim()).max(k.max(1) * max_ff).max(max_in);
        let heads = match c.mla {
            Some(m) if n >= MLA_HEAD_MATMUL => n * c.n_head * m.kv_lora.max(m.nope).max(m.v_head),
            _ => 1,
        };
        Self {
            x: gpu.alloc(n * c.n_embd),
            xb: gpu.alloc(n * c.n_embd),
            q: gpu.alloc(n * c.q_dim()),
            att: gpu.alloc(n * c.q_dim()),
            tmp: gpu.alloc(n * (k + 1) * c.n_embd),
            // A dense FFN keeps its up activations after its gate ones.
            gate: gpu.alloc(n * k.max(2) * max_ff),
            up: gpu.alloc(n * k.max(1) * max_ff),
            router: gpu.alloc(n * c.n_expert.max(1)),
            shared_gate: gpu.alloc(n),
            route_ids: gpu.alloc_ids(n * k),
            perm: gpu.alloc_ids(n * k),
            starts: gpu.alloc_ids(c.n_expert + 1),
            route_w: gpu.alloc(n * (k + 1)),
            xq: gpu.alloc_q((n * wide).max(heads)),
            xf: gpu.alloc_q(if half { n * wide } else { 0 }),
            xh: gpu.alloc_half(if half { n * wide } else { 0 }),
            wh: gpu.alloc_half(if gemm { max_w } else { 0 }),
            logits: gpu.alloc(logits),
            pos: gpu.alloc_ids(1),
            k_new: gpu.alloc(c.kv_dim()),
            v_new: gpu.alloc(c.kv_dim()),
            kva: gpu.alloc(c.mla.map_or(1, |_| n * c.kv_dim())),
            qa: gpu.alloc(c.mla.map_or(1, |m| n * m.q_lora.max(1))),
            qr: gpu.alloc(c.mla.map_or(1, |_| n * c.n_head * c.kv_dim())),
            ao: gpu.alloc(c.mla.map_or(1, |_| n * c.n_head * c.kv_dim())),
            hx: gpu.alloc(heads),
            hy: gpu.alloc(heads),
            hperm: gpu.alloc_ids(if heads > 1 { n * c.n_head } else { 1 }),
            hstart: gpu.alloc_ids(c.n_head + 1),
        }
    }
}

/// Per-session KV cache of the offloaded layers, preallocated in VRAM for `max_ctx` positions.
struct Kv {
    k: Vec<GpuBuf>,
    v: Vec<GpuBuf>,
    scores: GpuBuf,
    max_ctx: usize,
}

/// A chunk length's graph, and whether a chunk of that length has run before.
type GraphSlot = (Option<Graph>, bool);

struct Cuda {
    /// The launches of one decoded token. Declared before `gpu`, so that it is dropped while
    /// the device context is still there.
    /// The launches of a chunk of `i + 1` tokens as a graph, and whether a chunk of that
    /// length has run before: `[0]` for chunks that return no logits, `[1]` for those that do
    /// (the last of a prompt, whose last layer and output head launch other kernels).
    graph: Mutex<[[GraphSlot; GRAPH_TOKENS]; 2]>,
    /// The same for chunks that return the logits of more than their last token (speculative
    /// decoding's checks), keyed by length and rows, at most [`GRAPH_ROWS_MAX`] of them.
    graph_rows: Mutex<Vec<((usize, usize), GraphSlot)>>,
    gpu: Gpu,
    layers: Vec<GpuLayer>,
    output_norm: GpuBuf,
    rope_freqs: Option<GpuBuf>,
    covers_all: bool,
    /// No offloaded layer is routed on the CPU, so prompts can run as batches.
    batchable: bool,
    /// The widest feed-forward activation, the largest matrix and the widest unusual matrix
    /// input, for [`Scratch::new`].
    sizes: (usize, usize, usize),
    kv_dim: usize,
    n_head: usize,
    /// What attention runs over: the cache row for latent attention.
    head_dim: usize,
    mla: bool,
    /// Latent attention's head of each (token, head) pair of a chunk: `i % n_head`.
    head_ids: GpuIds,
    scratch: Mutex<Scratch>,
    /// Scratch for [`BATCH_CHUNK`] tokens, allocated by the first batched prompt.
    batch: Mutex<Option<Scratch>>,
    /// Qwen4's layers, which are its own (`model::qwen4`): `layers` is empty then.
    q4: Option<qwen4::Q4Gpu>,
}

fn experts_of(f: &Ffn) -> Vec<&Expert> {
    match f {
        Ffn::Dense(e) => vec![e],
        Ffn::Moe {
            experts,
            shared,
            ungated,
            ..
        } => experts
            .iter()
            .chain(shared.as_ref().map(|(_, e)| e))
            .chain(ungated.as_deref())
            .collect(),
    }
}

fn mv(b: &mut Batch<'_>, w: &Weight, x: At<'_>, y: At<'_>) {
    mm(b, w, x, y, 1);
}

/// `w` applied to each of `n` tokens.
fn mm(b: &mut Batch<'_>, w: &Weight, x: At<'_>, y: At<'_>, n: usize) {
    b.matmul(w.ty, w.rows, w.cols, w.offset, x, y, n);
}

/// Fewest tokens of a chunk whose latent attention heads run their `k_b` and `v_b` as a matmul
/// per head, copied out and back, and not as one id matvec over the (token, head) pairs, which
/// reads a head's matrix again for each token: V2-Lite pp512 on an RTX 5090 spent 66% of its
/// time in those.
const MLA_HEAD_MATMUL: usize = MMQ_MIN_TOKENS;

/// Fewest tokens of a chunk whose expert matrices run grouped by expert. Qwen3-30B-A3B (8 of
/// 128 experts a token) on an A100: 16 tokens 621 tok/s a pair at a time and 594 grouped,
/// 20 tokens 650 and 686, 32 tokens 740 and 997.
const MOE_GROUP_TOKENS: usize = 20;
/// The same for the down projection on f16 tensor cores. It has the most rows and the
/// fewest columns, so a matvec per pair is mostly its per-row work: Qwen3-30B-A3B at 16
/// tokens 661 tok/s -> 727 grouped, at 12 tokens 608 -> 625, at 8 tokens 502 -> 475.
const MOE_GROUP_DOWN_TOKENS: usize = 12;

/// Most tokens of a chunk whose f32 router runs as a matvec per token (a block of 8 warps
/// per row and token) and not as the matmul, whose warp walks a row's columns alone:
/// Qwen3-30B-A3B prompts 9% faster at 8 tokens, 6-7% at 16 and 32, level at 128, 4.5% slower
/// at 512.
const ROUTER_MATVEC_TOKENS: usize = 64;
/// Fewest tokens of a chunk whose F32 router runs as the tiled f32 matmul
/// (`Batch::matmul_f32_add`). Qwen3-30B-A3B on an RTX 5090, against the matvec and matmul
/// above: 16 tokens +1.2%, 32 +3.2%, 64 +5.3%, 128 +27-29%, 256 +18%, 512 +9-10%, 1024 +7%.
const ROUTER_TILED_TOKENS: usize = 16;

/// Whether `w` runs on FP4 tensor cores over `n` tokens, its input quantized to NVFP4.
fn fp4(b: &Batch<'_>, w: &Weight, n: usize, int8: bool) -> bool {
    int8 && b.has_fp4(w.ty, w.cols, w.offset, n)
}

/// Whether any of `ws` runs in int8, so that their input is wanted quantized.
fn wants_q(b: &Batch<'_>, ws: &[&Weight], n: usize, int8: bool) -> bool {
    int8 && ws.iter().any(|w| b.has_int8(w.ty, w.cols, w.offset, n))
}

/// [`wants_q`] for stacks of matrices (experts, latent attention's heads), which run on the
/// int8 id kernels: Q8_0 has only the lean matmul of one matrix ([`Batch::has_int8`]).
fn wants_q_stacked(b: &Batch<'_>, ws: &[&Weight], n: usize, int8: bool) -> bool {
    int8 && ws
        .iter()
        .any(|w| w.ty != GgmlType::Q8_0 && b.has_int8(w.ty, w.cols, w.offset, n))
}

/// What the kernel that produced a matmul's input wrote besides the f32: nothing, the int8
/// activations in `Scratch::xq`, or f16 in `Scratch::xh`. Whatever is missing, the matmul
/// makes with a launch of its own.
#[derive(Clone, Copy, PartialEq)]
enum Fed {
    No,
    Q,
    Half,
}

impl Fed {
    fn q(self, s: &Scratch) -> Option<&GpuQ> {
        (self == Fed::Q).then_some(&s.xq)
    }

    fn half(self, s: &Scratch) -> Option<&GpuHalf> {
        (self == Fed::Half).then_some(&s.xh)
    }
}

/// What [`mm_each`] will read the input of `ws` as, for `n` tokens.
fn fed(b: &Batch<'_>, ws: &[&Weight], n: usize, int8: bool) -> Fed {
    // The FP4 matmul quantizes its input itself.
    let ws: Vec<&Weight> = ws.iter().copied().filter(|w| !fp4(b, w, n, int8)).collect();
    if ws.is_empty() {
        return Fed::No;
    }
    let ws = &ws[..];
    let float = |w: &&&Weight| matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
    let dense = |w: &&&Weight| b.has_gemm_dense(w.ty, w.cols, w.offset, n);
    let rest: Vec<_> = ws.iter().filter(|w| !dense(w)).collect();
    let gemm = |w: &&&Weight| b.has_gemm(w.ty, w.cols, n);
    if int8 && (rest.is_empty() || (!rest.iter().any(float) && rest.iter().all(gemm))) {
        Fed::Half
    } else if wants_q(b, ws, n, int8) {
        Fed::Q
    } else {
        Fed::No
    }
}

/// [`fed`] for [`mm_add`].
fn fed_add(b: &Batch<'_>, w: &Weight, n: usize, int8: bool) -> Fed {
    if fp4(b, w, n, int8) {
        return Fed::No;
    }
    let dense = int8 && b.has_gemm_dense(w.ty, w.cols, w.offset, n);
    let gemm = int8
        && !matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
        && b.has_gemm(w.ty, w.cols, n);
    let q = n < MMQ_MIN_TOKENS || (b.has_matmul_q_add() && !gemm);
    if !dense && q && wants_q(b, &[w], n, int8) {
        Fed::Q
    } else {
        fed(b, &[w], n, int8)
    }
}

/// Each of `ws` applied to the `n` tokens at `x`, into the matching `ys`. With `int8`, the
/// matrices that have an int8 kernel run over `s.xq`: `x` quantized, by the kernel that
/// produced it (`fed`) or else here.
#[allow(clippy::too_many_arguments)]
fn mm_each(
    b: &mut Batch<'_>,
    s: &Scratch,
    ws: &[&Weight],
    x: At<'_>,
    ys: &[At<'_>],
    n: usize,
    int8: bool,
    fed: Fed,
) {
    // NVFP4 matrices of 8+ tokens run on FP4 tensor cores, over x quantized once for them.
    let (f4, rest): (Vec<_>, Vec<_>) = ws.iter().zip(ys).partition(|(w, _)| fp4(b, w, n, int8));
    if !f4.is_empty() {
        b.quantize_fp4(x, n, ws[0].cols, &s.xf);
        for &(w, &y) in &f4 {
            b.matmul_fp4(w.rows, w.cols, w.offset, &s.xf, y, n, false);
        }
        if rest.is_empty() {
            return;
        }
    }
    let (ws, ys): (Vec<&Weight>, Vec<At<'_>>) = rest.into_iter().map(|(&w, &y)| (w, y)).unzip();
    let (ws, ys) = (&ws[..], &ys[..]);
    // A long prompt's matmuls run on f16 tensor cores, whatever quantized type the weights
    // are. F32 and F16 weights are the reference path and keep f32 activations.
    let float = |w: &&Weight| matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
    // Shorter ones too, for the matrices with a kernel that decodes the weights on the way
    // into the tensor cores. Its blocks add into y, which the launch that converts x zeroes.
    let dense = |w: &Weight| int8 && b.has_gemm_dense(w.ty, w.cols, w.offset, n);
    let (half, rest): (Vec<_>, Vec<_>) = ws.iter().zip(ys).partition(|(w, _)| dense(w));
    if !half.is_empty() {
        let zs: Vec<_> = half.iter().map(|&(w, &y)| (y, n * w.rows)).collect();
        let convert = if fed == Fed::Half { 0 } else { n * ws[0].cols };
        b.to_f16_zero(x, convert, &s.xh, &zs);
        for &(w, &y) in &half {
            b.gemm_dense(w.ty, w.rows, w.cols, w.offset, &s.xh, y, n, true);
        }
    }
    if rest.is_empty() {
        return;
    }
    let (ws, ys): (Vec<&Weight>, Vec<At<'_>>) = rest.into_iter().map(|(&w, &y)| (w, y)).unzip();
    let (ws, ys) = (&ws[..], &ys[..]);
    // The rest of a long prompt's quantized matrices are written out as f16 for the GEMM; a
    // float matrix among them keeps f32 activations alone. So does one larger than `s.wh`:
    // the output head, which a pass of 129+ logit rows reaches (`eval_quant --batch`).
    let gemm = |w: &Weight| {
        int8 && !float(&w) && b.has_gemm(w.ty, w.cols, n) && w.rows * w.cols <= s.wh.len()
    };
    let (half, rest): (Vec<_>, Vec<_>) = ws.iter().zip(ys).partition(|(w, _)| gemm(w));
    if !half.is_empty() {
        if fed != Fed::Half {
            b.to_f16(x, n * ws[0].cols, &s.xh);
        }
        for &(w, &y) in &half {
            b.dequant(w.ty, w.rows, w.cols, w.offset, &s.wh);
            b.gemm(w.rows, w.cols, &s.wh, &s.xh, y, n);
        }
    }
    if rest.is_empty() {
        return;
    }
    let (ws, ys): (Vec<&Weight>, Vec<At<'_>>) = rest.into_iter().map(|(&w, &y)| (w, y)).unzip();
    let (ws, ys) = (&ws[..], &ys[..]);
    if fed != Fed::Q && wants_q(b, ws, n, int8) {
        b.quantize(x, n * ws[0].cols, &s.xq);
    }
    // Where the int8 matmul adds its parts into y, one launch zeroes every result first
    // (the launch per matrix it would make was 2-3% of a 16-token prompt).
    let adds = n >= MMQ_MIN_TOKENS && b.has_matmul_q_add();
    if adds {
        let q = |(w, _): &(&&Weight, &At<'_>)| wants_q(b, &[**w], n, int8);
        let zs: Vec<_> = ws
            .iter()
            .zip(ys)
            .filter(q)
            .map(|(w, &y)| (y, n * w.rows))
            .collect();
        if !zs.is_empty() {
            b.to_f16_zero(x, 0, &s.xh, &zs);
        }
    }
    for (w, &y) in ws.iter().zip(ys) {
        if wants_q(b, &[w], n, int8) {
            b.matmul_q(w.ty, w.rows, w.cols, w.offset, &s.xq, y, n, adds);
        } else {
            mm(b, w, x, y, n);
        }
    }
}

/// `x += w * src` for the `n` tokens at `src`, in one launch where the int8 matvec runs;
/// otherwise through `s.tmp`. `int8` and `quantized` as in [`mm_each`].
#[allow(clippy::too_many_arguments)]
fn mm_add(
    b: &mut Batch<'_>,
    s: &Scratch,
    w: &Weight,
    src: At<'_>,
    x: At<'_>,
    n: usize,
    int8: bool,
    fed: Fed,
) {
    if fp4(b, w, n, int8) {
        b.quantize_fp4(src, n, w.cols, &s.xf);
        b.matmul_fp4(w.rows, w.cols, w.offset, &s.xf, x, n, true);
        return;
    }
    if int8 && b.has_gemm_dense(w.ty, w.cols, w.offset, n) {
        if fed != Fed::Half {
            b.to_f16(src, n * w.cols, &s.xh);
        }
        b.gemm_dense(w.ty, w.rows, w.cols, w.offset, &s.xh, x, n, true);
        return;
    }
    let gemm = int8
        && !matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
        && b.has_gemm(w.ty, w.cols, n);
    if (n < MMQ_MIN_TOKENS || (b.has_matmul_q_add() && !gemm)) && wants_q(b, &[w], n, int8) {
        if fed != Fed::Q {
            b.quantize(src, n * w.cols, &s.xq);
        }
        b.matmul_q(w.ty, w.rows, w.cols, w.offset, &s.xq, x, n, true);
    } else if int8
        && !matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
        && b.has_gemm_add(w.ty, w.rows, w.cols, n)
    {
        // As in `mm_each`, by the kernel that adds.
        if fed != Fed::Half {
            b.to_f16(src, n * w.cols, &s.xh);
        }
        b.dequant(w.ty, w.rows, w.cols, w.offset, &s.wh);
        b.gemm_add(w.rows, w.cols, &s.wh, &s.xh, x, n);
    } else {
        let tmp = At(&s.tmp, 0);
        mm_each(b, s, &[w], src, &[tmp], n, int8, fed);
        b.add(x, tmp, n * w.rows);
    }
}

/// Queues the FFN `e` over the `n` tokens in `s.xb` (`quantized`: in `s.xq` too), into `out`,
/// or added to `out` with `add`.
#[allow(clippy::too_many_arguments)]
fn ffn(
    b: &mut Batch<'_>,
    s: &Scratch,
    e: &Expert,
    out: At<'_>,
    n: usize,
    int8: bool,
    fed: Fed,
    add: bool,
) {
    let (g, u, ff) = (&e.gate, &e.up, e.gate.rows);
    let (xb, gate, up) = (At(&s.xb, 0), At(&s.gate, 0), At(&s.gate, n * ff));
    // One token's gate and up are one launch when they are alike.
    if n == 1 && wants_q(b, &[g], n, int8) && wants_q(b, &[u], n, int8) && g.ty == u.ty {
        if fed != Fed::Q {
            b.quantize(xb, g.cols, &s.xq);
        }
        b.matvec_q_pair(g.ty, ff, g.cols, [g.offset, u.offset], &s.xq, gate);
    } else {
        mm_each(b, s, &[g, u], xb, &[gate, up], n, int8, fed);
    }
    let q = match add {
        true => fed_add(b, &e.down, n, int8),
        false => self::fed(b, &[&e.down], n, int8),
    };
    b.swiglu(gate, up, n * ff, q.q(s), q.half(s));
    if add {
        mm_add(b, s, &e.down, gate, out, n, int8, q);
    } else {
        mm_each(b, s, &[&e.down], gate, &[out], n, int8, q);
    }
}

/// Queues the MoE FFN of `n` tokens over `s.xb`, adding into the rows at `x`. The experts are picked on
/// the GPU, so nothing waits, and every token's k chosen ones run as one id-indexed matvec per
/// matrix: in int8 where the matrix has that kernel and `int8` is set, over `s.xq`, which holds
/// `s.xb` quantized, or `s.xh` as f16, as `fed` says.
#[allow(clippy::too_many_arguments)]
fn moe(
    c: &crate::config::Config,
    b: &mut Batch<'_>,
    s: &Scratch,
    x: At<'_>,
    router: &Weight,
    (experts, shared, ungated): (&[Expert], Option<&(Weight, Expert)>, Option<&Expert>),
    [gate_stride, up_stride, down_stride]: [usize; 3],
    n: usize,
    int8: bool,
    fed: Fed,
) {
    let (ne, k, n_embd) = (experts.len(), c.n_expert_used, c.n_embd);
    let (xb, ids) = (At(&s.xb, 0), &s.route_ids);
    // F32 routers, and shared experts' one-row gates, as the tiled f32 matmul, its outputs
    // zeroed in one launch: Qwen4's gate on the warp-per-row matmul was 16 blocks, 109 us of
    // a 512-token chunk's layer.
    let tiled = |w: &Weight| n >= ROUTER_TILED_TOKENS && w.ty == GgmlType::F32;
    let gate_tiled = shared.is_some_and(|(gi, _)| tiled(gi));
    // From GEMM_MIN_TOKENS an F32 router written out as f16 goes through the f16 GEMM, as
    // llama.cpp's goes through tensor cores: Qwen4's took 54 us a 512-token chunk's layer on
    // the tiled f32 matmul. `precise` keeps f32.
    let router_gemm = int8
        && router.ty == GgmlType::F32
        && b.has_gemm(router.ty, router.cols, n)
        && router.rows * router.cols <= s.wh.len();
    let router_tiled = tiled(router) && !router_gemm;
    let (ro, so) = (At(&s.router, 0), At(&s.shared_gate, 0));
    let zs: Vec<_> = [(router_tiled, (ro, n * router.rows)), (gate_tiled, (so, n))]
        .into_iter()
        .filter_map(|(t, z)| t.then_some(z))
        .collect();
    if router_gemm || !zs.is_empty() {
        // The router's input as f16 where the GEMM takes it, in the launch that zeroes.
        let half = if router_gemm { n * router.cols } else { 0 };
        b.to_f16_zero(xb, half, &s.xh, &zs);
    }
    if router_gemm {
        let r = router;
        b.dequant(r.ty, r.rows, r.cols, r.offset, &s.wh);
        b.gemm(r.rows, r.cols, &s.wh, &s.xh, ro, n);
    } else if router_tiled {
        b.matmul_f32_add(router.rows, router.cols, router.offset, xb, ro, n);
    } else if n <= ROUTER_MATVEC_TOKENS
        && matches!(router.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
    {
        // One matrix, so the ids (whatever the last layer left) are multiplied by no stride.
        let (r, o) = (router, At(&s.router, 0));
        b.matvec_id(
            r.ty, r.rows, r.cols, r.offset, 0, 1, ids, xb, r.cols, 1, o, r.rows, n,
        );
    } else {
        mm(b, router, xb, At(&s.router, 0), n);
    }
    if let Some((gi, _)) = shared {
        if gate_tiled {
            b.matmul_f32_add(gi.rows, gi.cols, gi.offset, xb, so, n);
        } else {
            mm(b, gi, xb, so, n);
        }
    }
    b.moe_topk(
        &s.router,
        &s.shared_gate,
        ids,
        &s.route_w,
        ne,
        k,
        c.norm_topk,
        shared.is_some(),
        n,
    );
    let e = &experts[0];
    let ff = e.gate.rows;
    let (gate, up, tmp) = (At(&s.gate, 0), At(&s.up, 0), At(&s.tmp, 0));
    // In decode, stacks of one type and stride run as one launch. Over a prompt chunk that was
    // 1.5% slower than two.
    // A long chunk's (token, expert) pairs are grouped by expert, whose weights are then
    // decoded once for all of its tokens.
    // Q4_K stacks then go through f16 tensor cores, where the GPU has them.
    let grouped = n >= MOE_GROUP_TOKENS;
    // The down projection is grouped from fewer tokens: see MOE_GROUP_DOWN_TOKENS.
    let d = &e.down;
    // The lean int8 kernels, where the GPU has them, are ahead of the f16 ones.
    let lean = |b: &Batch<'_>, m: &Weight, stride| b.has_lean_id(m.ty, m.cols, m.offset, stride);
    let down_half = n >= MOE_GROUP_DOWN_TOKENS
        && int8
        && b.has_gemm_id(d.ty, d.cols, d.offset, down_stride)
        && !(grouped && lean(b, d, down_stride));
    if (grouped || down_half) && wants_q_stacked(b, &[&e.gate, &e.up, &e.down], n, int8) {
        b.moe_group(ids, &s.perm, &s.starts, n * k, ne);
    }
    let groups = (&s.perm, &s.starts);
    let half = |b: &Batch<'_>, m: &Weight, stride| {
        grouped && int8 && b.has_gemm_id(m.ty, m.cols, m.offset, stride) && !lean(b, m, stride)
    };
    let halves = [half(b, &e.gate, gate_stride), half(b, &e.up, up_stride)];
    if halves != [true; 2] && fed != Fed::Q && wants_q_stacked(b, &[&e.gate, &e.up], n, int8) {
        b.quantize(xb, n * n_embd, &s.xq);
    }
    if halves != [false; 2] && fed != Fed::Half {
        b.to_f16(xb, n * n_embd, &s.xh);
    }
    let paired = n < MMQ_MIN_TOKENS
        && e.gate.ty == e.up.ty
        && gate_stride == up_stride
        && wants_q_stacked(b, &[&e.gate, &e.up], n, int8);
    // Gate, up and SwiGLU in one launch where the down projection then takes int8 rows too.
    let glu = grouped
        && halves == [false; 2]
        && !down_half
        && e.gate.ty == e.up.ty
        && gate_stride == up_stride
        && wants_q_stacked(b, &[&e.gate, &e.up, d], n, int8)
        && b.has_glu_id(e.gate.ty, n_embd, (e.gate.offset, e.up.offset), gate_stride);
    if glu {
        let pair = (e.gate.offset, e.up.offset);
        b.matmul_q_glu_id(
            e.gate.ty,
            ff,
            n_embd,
            pair,
            gate_stride,
            ne,
            groups,
            &s.xq,
            k,
            gate,
            n * k,
        );
    }
    let stacks = [(&e.gate, gate_stride, gate), (&e.up, up_stride, up)];
    let n_stacks = if glu { 0 } else { 2 - paired as usize };
    for (m, stride, out) in &stacks[..n_stacks] {
        let (m, stride, out) = (*m, *stride, *out);
        let (ty, at) = (m.ty, m.offset);
        if half(b, m, stride) {
            b.gemm_id(ty, ff, n_embd, at, stride, ne, groups, &s.xh, k, out, n * k);
        } else if grouped && wants_q_stacked(b, &[m], n, int8) {
            b.matmul_q_id(ty, ff, n_embd, at, stride, ne, groups, &s.xq, k, out, n * k);
        } else if wants_q_stacked(b, &[m], n, int8) {
            let xq = &s.xq;
            let second = paired.then_some((e.up.offset, up));
            b.matvec_q_id(
                ty,
                ff,
                n_embd,
                at,
                stride,
                ne,
                ids,
                xq,
                n_embd,
                k,
                out,
                ff,
                n * k,
                false,
                second,
            );
        } else {
            b.matvec_id(
                ty,
                ff,
                n_embd,
                at,
                stride,
                ne,
                ids,
                xb,
                n_embd,
                k,
                out,
                ff,
                n * k,
            );
        }
    }
    let (ty, at) = (d.ty, d.offset);
    if down_half {
        b.swiglu(gate, up, n * k * ff, None, Some(&s.xh));
        b.gemm_id(
            ty,
            n_embd,
            ff,
            at,
            down_stride,
            ne,
            groups,
            &s.xh,
            1,
            tmp,
            n * k,
        );
    } else if wants_q_stacked(b, &[d], n, int8) {
        if glu {
            b.quantize(gate, n * k * ff, &s.xq);
        } else {
            b.swiglu(gate, up, n * k * ff, Some(&s.xq), None);
        }
        let xq = &s.xq;
        if grouped {
            b.matmul_q_id(
                ty,
                n_embd,
                ff,
                at,
                down_stride,
                ne,
                groups,
                xq,
                1,
                tmp,
                n * k,
            );
        } else {
            b.matvec_q_id(
                ty,
                n_embd,
                ff,
                at,
                down_stride,
                ne,
                ids,
                xq,
                ff,
                1,
                tmp,
                n_embd,
                n * k,
                false,
                None,
            );
        }
    } else {
        b.swiglu(gate, up, n * k * ff, None, None);
        b.matvec_id(
            ty,
            n_embd,
            ff,
            at,
            down_stride,
            ne,
            ids,
            gate,
            ff,
            1,
            tmp,
            n_embd,
            n * k,
        );
    }
    let w_stride = k + usize::from(shared.is_some());
    b.moe_combine(x, tmp, At(&s.route_w, 0), w_stride, k, n_embd, n);
    if let Some((_, e)) = shared {
        let out = At(&s.tmp, n * k * n_embd);
        ffn(b, s, e, out, n, int8, Fed::No, false);
        b.moe_combine(x, out, At(&s.route_w, k), w_stride, 1, n_embd, n);
    }
    if let Some(e) = ungated {
        ffn(b, s, e, x, n, int8, Fed::No, true);
    }
}

/// Whether `moe_topk` routes like `route` for this model: a softmax's top k, no bias, groups
/// or scale (DeepSeek V3's sigmoid and groups are routed on the CPU).
fn gpu_routes(c: &Config, bias: Option<&[f32]>) -> bool {
    c.gating == Gating::Softmax && bias.is_none() && c.n_group <= 1 && c.expert_scale == 1.0
}

/// The byte distance between consecutive matrices of `heads`, when it is the same throughout
/// and their shapes and type match.
fn uniform_stride(heads: &[Weight]) -> Option<usize> {
    let first = heads.first()?;
    let stride = heads
        .get(1)
        .map_or(0, |w| w.offset.wrapping_sub(first.offset));
    heads
        .iter()
        .enumerate()
        .all(|(h, w)| {
            (w.ty, w.rows, w.cols) == (first.ty, first.rows, first.cols)
                && w.offset == first.offset + h * stride
        })
        .then_some(stride)
}

impl Cuda {
    /// Queues DeepSeek's latent attention for one layer, from the attention norm to `s.att`:
    /// the cache rows of all `n` tokens (the rotated key dims, then the normed latent) straight
    /// into the cache, then, for the rows from `lo`, the queries absorbed into ones against those
    /// rows, attention whose values are the rows' latent part, and each head's output through
    /// its `v_b`. Each head's `k_b` and `v_b` are one id-indexed matvec over every (token, head)
    /// pair, reading and writing the heads in place. As `Model::mla_attention` on the CPU.
    #[allow(clippy::too_many_arguments)]
    fn mla(
        &self,
        model: &Model,
        b: &mut Batch<'_>,
        s: &Scratch,
        kv: &Kv,
        l: usize,
        g: &GpuLayer,
        layer: &Layer,
        a: &MlaLayer,
        n: usize,
        lo: usize,
        pos: usize,
        int8: bool,
    ) {
        let c = &model.cfg;
        let mla = c.mla.expect("an MLA layer has an MLA config");
        let (nh, lat, rd, nope, vh) = (c.n_head, mla.kv_lora, mla.rope, mla.nope, mla.v_head);
        let (row, hd, m, eps) = (lat + rd, nope + rd, n - lo, c.rms_eps);
        let xb = At(&s.xb, 0);
        let (cache, at) = (&kv.k[l], pos * row);
        let norm = g.kv_norm.as_ref().expect("an MLA layer has a latent norm");
        let rope = (self.rope_freqs.as_ref(), c.rope_theta);
        // `kv_a` gives the latent, then the key dims that are rotated. Where every row takes
        // queries, the first query matrix reads the same input, which the norm quantizes once.
        let first_q = match &a.q_a {
            Some((q_a, _)) => (q_a, At(&s.qa, 0)),
            None => (&layer.wq, At(&s.q, 0)),
        };
        let joint = lo == 0;
        let ws = [&layer.wk, first_q.0];
        let ws = &ws[..1 + usize::from(joint)];
        let f = fed(b, ws, n, int8);
        b.rmsnorm(
            At(&s.x, 0),
            xb,
            &g.attn_norm,
            n,
            c.n_embd,
            eps,
            f.q(s),
            f.half(s),
        );
        mm_each(
            b,
            s,
            ws,
            xb,
            &[At(&s.kva, 0), first_q.1][..ws.len()],
            n,
            int8,
            f,
        );
        let kv_rows = Some((At(&s.kva, 0), At(cache, at), norm, n));
        let q_rows = Some((At(&s.q, 0), At(&s.qr, 0), m, nh, hd));
        // The cache rows, and the queries' rotated dims where they are made by now: one launch.
        if joint && a.q_a.is_none() {
            b.mla_rows((lat, rd), kv_rows, q_rows, (pos, pos + lo), rope, eps);
        } else {
            b.mla_rows((lat, rd), kv_rows, None, (pos, 0), rope, eps);
            if m == 0 {
                return;
            }
            let xq = At(&s.xb, lo * c.n_embd);
            if !joint {
                mm_each(b, s, &[first_q.0], xq, &[first_q.1], m, int8, Fed::No);
            }
            if let (Some(_), Some(w)) = (&a.q_a, &g.q_a_norm) {
                let (qa, rows) = (At(&s.qa, 0), first_q.0.rows);
                b.rmsnorm(qa, qa, w, m, rows, eps, None, None);
                mm_each(b, s, &[&layer.wq], qa, &[At(&s.q, 0)], m, int8, Fed::No);
            }
            b.mla_rows((lat, rd), None, q_rows, (0, pos + lo), rope, eps);
        }
        // Each head's query: its rotated dims, then `k_b` times the others.
        let (q_at, qr_at) = (
            Heads {
                row: nh * hd,
                head: hd,
                off: nope,
            },
            Heads {
                row: nh * row,
                head: row,
                off: 0,
            },
        );
        let [k_stride, v_stride] = g.head_strides.expect("checked at attach");
        let (w, ids) = (&a.k_b[0], &self.head_ids);
        let (x, y) = (At(&s.q, 0), At(&s.qr, rd));
        let pairs = m * nh;
        if m >= MLA_HEAD_MATMUL {
            let from = Heads { off: 0, ..q_at };
            let to = Heads { off: rd, ..qr_at };
            self.head_matmuls(
                b,
                s,
                (&a.k_b, k_stride),
                (At(&s.q, 0), from),
                (At(&s.qr, 0), to),
                m,
                int8,
            );
        } else {
            b.matvec_id(
                w.ty, w.rows, w.cols, w.offset, k_stride, nh, ids, x, hd, 1, y, row, pairs,
            );
        }
        let p = AttnParams {
            n_head: nh as u32,
            n_kv: 1,
            head_dim: row as u32,
            n_tok: m as u32,
            n_pos: (pos + lo + 1) as u32,
            kv_dim: row as u32,
            max_ctx: kv.max_ctx as u32,
            scale: c.kq_scale(),
            half: int8,
            pos_dev: None,
        };
        // 16 heads of a token a block, each key read once for them; one token's context in
        // parts side by side.
        if Batch::has_attention_mla(rd, lat, nh) {
            let (scale, scores) = (c.kq_scale(), &kv.scores);
            b.attention_mla(&s.qr, cache, &s.ao, scores, nh, m, pos + lo + 1, scale);
        } else {
            b.attention(&s.qr, cache, cache, &s.ao, &kv.scores, &p, None, None);
        }
        // Each head's weighted latent (past the key dims) through its `v_b`, into `s.att`.
        let (w, x, y) = (&a.v_b[0], At(&s.ao, rd), At(&s.att, 0));
        if m >= MLA_HEAD_MATMUL {
            let from = Heads { off: rd, ..qr_at };
            let to = Heads {
                row: nh * vh,
                head: vh,
                off: 0,
            };
            let heads = (a.v_b.as_slice(), v_stride);
            self.head_matmuls(b, s, heads, (At(&s.ao, 0), from), (y, to), m, int8);
        } else {
            b.matvec_id(
                w.ty, w.rows, w.cols, w.offset, v_stride, nh, ids, x, row, 1, y, vh, pairs,
            );
        }
    }

    /// Each head's matrix of `heads` (`stride` bytes apart) over its part of `m` tokens: the
    /// heads' inputs copied from `src` (laid out as its `Heads`) into `s.hx`, the products
    /// into `s.hy`, and the results copied into `dst`. A launch per head was most of a prompt's
    /// launches (V2-Lite: 1700 a pass), so F32 heads (old files' transposed `k_b`) are one
    /// tiled f32 matmul over every head, and heads with int8 kernels one matmul grouped by
    /// head, as MoE experts are (`moe_group` over the pairs' head ids).
    #[allow(clippy::too_many_arguments)]
    fn head_matmuls(
        &self,
        b: &mut Batch<'_>,
        s: &Scratch,
        (heads, stride): (&[Weight], usize),
        (src, from): (At<'_>, Heads),
        (dst, to): (At<'_>, Heads),
        m: usize,
        int8: bool,
    ) {
        let (nh, w) = (heads.len(), &heads[0]);
        let (cols, rows) = (w.cols, w.rows);
        // Head by head, or (grouped) token by token as the head ids are.
        let by_head = |w| Heads {
            row: w,
            head: m * w,
            off: 0,
        };
        let by_token = |w| Heads {
            row: nh * w,
            head: w,
            off: 0,
        };
        let (hx, hy) = (At(&s.hx, 0), At(&s.hy, 0));
        if w.ty == GgmlType::F32 && m >= ROUTER_TILED_TOKENS {
            b.copy_heads(src, from, hx, by_head(cols), m, nh, cols);
            b.to_f16_zero(hx, 0, &s.xh, &[(hy, nh * m * rows)]);
            let n = (nh, stride);
            b.matmul_f32_add_heads(rows, cols, w.offset, n, (hx, m * cols), (hy, m * rows), m);
            b.copy_heads(hy, by_head(rows), dst, to, m, nh, rows);
        } else if wants_q_stacked(b, &[w], m, int8) && w.ty != GgmlType::NVFP4 {
            b.copy_heads(src, from, hx, by_token(cols), m, nh, cols);
            b.quantize(hx, m * nh * cols, &s.xq);
            let (pairs, groups) = (m * nh, (&s.hperm, &s.hstart));
            b.moe_group(&self.head_ids, &s.hperm, &s.hstart, pairs, nh);
            let (ty, at) = (w.ty, w.offset);
            b.matmul_q_id(ty, rows, cols, at, stride, nh, groups, &s.xq, 1, hy, pairs);
            b.copy_heads(hy, by_token(rows), dst, to, m, nh, rows);
        } else {
            b.copy_heads(src, from, hx, by_head(cols), m, nh, cols);
            for (h, w) in heads.iter().enumerate() {
                let (x, y) = (At(&s.hx, h * m * cols), At(&s.hy, h * m * rows));
                mm_each(b, s, &[w], x, &[y], m, int8, Fed::No);
            }
            b.copy_heads(hy, by_head(rows), dst, to, m, nh, rows);
        }
    }

    /// Runs the offloaded layers over the tokens of `xs` (row-major embeddings, in place) at
    /// positions `pos..`; `s` must hold that many tokens. More than one token needs
    /// `self.batchable`. Returns whether it filled `logits` (those of the last
    /// `logits.len() / n_vocab` tokens).
    fn pass(
        &self,
        model: &Model,
        kv: &Kv,
        s: &mut Scratch,
        xs: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let c = &model.cfg;
        let (hd, kv_dim, n_embd) = (c.head_dim, c.kv_dim(), c.n_embd);
        let n = xs.len() / n_embd;
        assert!(
            pos + n <= kv.max_ctx,
            "position {} beyond the GPU KV cache ({})",
            pos + n - 1,
            kv.max_ctx
        );
        let want_logits = self.covers_all && logits.is_some();
        let vocab = model.output.rows;
        let rows = match &logits {
            Some(l) if want_logits => l.len() / vocab,
            _ => 0,
        };
        assert!(rows <= n, "{rows} logit rows of a {n}-token chunk");
        if s.logits.len() < rows * vocab {
            s.logits = self.gpu.alloc(rows * vocab);
        }
        self.gpu.write(&mut s.x, xs);
        // A decoded token's launches read its position from the device, and its keys and
        // values go to scratch, from which the rotation stores them into the cache: the
        // replayed graph then needs no update from one token to the next. Updating its 4
        // nodes a layer cost Mistral-7B decode 2.7% and Qwen3-30B-A3B 5.7% on an RTX 5090
        // under Windows, more than the updates' own time (they also slow the launch).
        let dev = n == 1 && c.rope_dim == hd;
        if dev {
            self.gpu.write_ids(&mut s.pos, &[pos as u32]);
        }
        let s = &*s;
        // Matrices with an int8 kernel multiply in int8, as the CPU does; `precise` keeps every
        // product in f32.
        let int8 = !model.precise;

        let rope = RopeArgs {
            n_tok: n,
            n_heads: c.n_head,
            n_heads2: c.n_head_kv,
            head_dim: hd,
            rope_dim: c.rope_dim,
            pos,
            theta: c.rope_theta,
            neox: c.arch.neox_rope(),
            freq_factors: self.rope_freqs.as_ref(),
            pos_dev: dev.then_some((&s.pos, pos)),
            store: None,
        };
        let queue = |b: &mut Batch<'_>| {
            b.set_fp4_acts(model.fp4_acts && int8);
            for (l, (layer, g)) in model.layers.iter().zip(&self.layers).enumerate() {
                let (k_at, v_at) = match dev {
                    true => (At(&s.k_new, 0), At(&s.v_new, 0)),
                    false => (At(&kv.k[l], pos * kv_dim), At(&kv.v[l], pos * kv_dim)),
                };
                let rope = RopeArgs {
                    store: dev.then_some((&kv.k[l], &s.v_new, &kv.v[l])),
                    ..rope
                };
                let (xb, eps) = (At(&s.xb, 0), c.rms_eps);
                // After the last layer of the model only the rows the logits come from are
                // read: there the rows before `lo` get their keys and values (and, since the
                // kernels take queries and keys together, their attention), but no output
                // projection and no FFN, which are nine tenths of a layer.
                let m = if self.covers_all && l + 1 == self.layers.len() {
                    rows
                } else {
                    n
                };
                let lo = n - m;
                let x_at = At(&s.x, lo * n_embd);
                if let Some(a) = &layer.mla {
                    self.mla(model, b, s, kv, l, g, layer, a, n, lo, pos, int8);
                    if m == 0 {
                        break;
                    }
                    mm_add(b, s, &layer.wo, At(&s.att, 0), x_at, m, int8, Fed::No);
                } else {
                    // With no row to finish, the queries are left as they were: nothing reads
                    // what the rotation and the attention below make of them.
                    let qkv = [&layer.wq, &layer.wk, &layer.wv];
                    let outs = [At(&s.q, 0), k_at, v_at];
                    let skip = usize::from(m == 0);
                    let (qkv, outs) = (&qkv[skip..], &outs[skip..]);
                    // A kernel whose result feeds int8 matrices quantizes it on the way out.
                    let f = fed(b, qkv, n, int8);
                    b.rmsnorm(
                        At(&s.x, 0),
                        xb,
                        &g.attn_norm,
                        n,
                        n_embd,
                        eps,
                        f.q(s),
                        f.half(s),
                    );
                    mm_each(b, s, qkv, xb, outs, n, int8, f);
                    for (t, bias, len) in [
                        (At(&s.q, 0), &g.bq, c.q_dim()),
                        (k_at, &g.bk, kv_dim),
                        (v_at, &g.bv, kv_dim),
                    ] {
                        if let Some(bias) = bias {
                            b.add_bias(t, bias, n * len);
                        }
                    }
                    match (&g.q_norm, &g.k_norm) {
                        (Some(wq), Some(wk)) if Batch::has_norm_rope(hd) => {
                            b.norm_rope(At(&s.q, 0), k_at, wq, wk, eps, &rope);
                        }
                        (wq, wk) => {
                            if let Some(w) = wq {
                                b.rmsnorm(
                                    At(&s.q, 0),
                                    At(&s.q, 0),
                                    w,
                                    n * c.n_head,
                                    hd,
                                    eps,
                                    None,
                                    None,
                                );
                            }
                            if let Some(w) = wk {
                                b.rmsnorm(k_at, k_at, w, n * c.n_head_kv, hd, eps, None, None);
                            }
                            b.rope(At(&s.q, 0), k_at, &rope);
                        }
                    }
                    let p = AttnParams {
                        n_head: c.n_head as u32,
                        n_kv: c.n_head_kv as u32,
                        head_dim: hd as u32,
                        n_tok: n as u32,
                        n_pos: (pos + 1) as u32,
                        kv_dim: kv_dim as u32,
                        max_ctx: kv.max_ctx as u32,
                        scale: 1.0 / (hd as f32).sqrt(),
                        half: int8,
                        pos_dev: dev.then_some((&s.pos, pos as u32)),
                    };
                    if m == 0 {
                        break;
                    }
                    // The attention's quantized copy starts at row 0, so it serves only when the
                    // output projection takes every row.
                    let f = match lo == 0 && hd.is_multiple_of(32) {
                        true => fed_add(b, &layer.wo, m, int8),
                        false => Fed::No,
                    };
                    let (k, v) = (&kv.k[l], &kv.v[l]);
                    b.attention(&s.q, k, v, &s.att, &kv.scores, &p, f.q(s), f.half(s));
                    // From here on the layer's rows are the `m` from `lo`.
                    let n = m;
                    let att = At(&s.att, lo * c.q_dim());
                    mm_add(b, s, &layer.wo, att, x_at, n, int8, f);
                }
                let n = m;
                let f = match &layer.ffn {
                    Ffn::Dense(e) => fed(b, &[&e.gate, &e.up], n, int8),
                    Ffn::Moe { experts, .. } => {
                        // As `moe` will read it: grouped stacks take f16.
                        let e = &experts[0];
                        let half = |m: &Weight, stride| {
                            n >= MOE_GROUP_TOKENS
                                && int8
                                && b.has_gemm_id(m.ty, m.cols, m.offset, stride)
                                && !b.has_lean_id(m.ty, m.cols, m.offset, stride)
                        };
                        match g.expert_strides {
                            Some([gs, us, _]) if half(&e.gate, gs) && half(&e.up, us) => Fed::Half,
                            Some(_) if wants_q_stacked(b, &[&e.gate, &e.up], n, int8) => Fed::Q,
                            _ => Fed::No,
                        }
                    }
                };
                b.rmsnorm(x_at, xb, &g.ffn_norm, n, n_embd, eps, f.q(s), f.half(s));
                match &layer.ffn {
                    Ffn::Dense(e) => ffn(b, s, e, x_at, n, int8, f, true),
                    Ffn::Moe {
                        router,
                        experts,
                        shared,
                        ungated,
                        bias,
                    } => {
                        if let Some(strides) = g.expert_strides {
                            let e = (experts.as_slice(), shared.as_ref(), ungated.as_deref());
                            moe(c, b, s, x_at, router, e, strides, n, int8, f);
                            continue;
                        }
                        assert_eq!(n, 1, "CPU-routed MoE layers run one token at a time");
                        // Routing needs the router output on the CPU: one sync per MoE layer.
                        mv(b, router, At(&s.xb, 0), At(&s.router, 0));
                        let mut shared_gate = [0.0f32];
                        if let Some((gi, _)) = shared {
                            mv(b, gi, At(&s.xb, 0), At(&s.shared_gate, 0));
                            self.gpu.read(&s.shared_gate, &mut shared_gate);
                        }
                        let mut probs = vec![0.0; experts.len()];
                        self.gpu.read(&s.router, &mut probs);
                        let mut chosen = Vec::new();
                        route(c, &mut probs, bias.as_deref(), &mut chosen);
                        for (e, w) in chosen {
                            ffn(b, s, &experts[e], At(&s.tmp, 0), 1, false, Fed::No, false);
                            b.axpy(x_at, At(&s.tmp, 0), w, n_embd);
                        }
                        if let Some(e) = ungated {
                            ffn(b, s, e, x_at, 1, false, Fed::No, true);
                        }
                        if let Some((_, e)) = shared {
                            ffn(b, s, e, At(&s.tmp, 0), 1, false, Fed::No, false);
                            let gate = 1.0 / (1.0 + (-shared_gate[0]).exp());
                            b.axpy(x_at, At(&s.tmp, 0), gate, n_embd);
                        }
                    }
                }
            }
            if want_logits {
                let last = At(&s.x, (n - rows) * n_embd);
                let (xb, out) = (At(&s.xb, 0), [&model.output]);
                let f = fed(b, &out, rows, int8);
                b.rmsnorm(
                    last,
                    xb,
                    &self.output_norm,
                    rows,
                    n_embd,
                    c.rms_eps,
                    f.q(s),
                    f.half(s),
                );
                mm_each(b, s, &out, xb, &[At(&s.logits, 0)], rows, int8, f);
            }
        };
        // A short chunk's launches are replayed as a graph, which costs less per launch and
        // leaves the CPU out of it. Capturing one costs a chunk about what replaying it saves,
        // so a length other than one token gets its graph the second time it comes up. A
        // layer routed on the CPU reads back mid-pass, so it can't be.
        let mut graphs = self.graph.lock().unwrap_or_else(|p| p.into_inner());
        let mut by_rows = self.graph_rows.lock().unwrap_or_else(|p| p.into_inner());
        let long = graphs
            .iter()
            .flat_map(|g| &g[GRAPH_SHORT..])
            .filter(|g| g.0.is_some())
            .count();
        // A prompt of several chunks alternates between the two kinds; with one graph a
        // length, each chunk recaptured it (3.2 ms of CPU with the GPU idle, a chunk of
        // Qwen3-30B-A3B on an RTX 5090).
        let graph = &mut graphs[usize::from(want_logits)];
        let room = |g: &GraphSlot| n <= GRAPH_SHORT || g.0.is_some() || long < GRAPH_LONG_MAX;
        // A pass's launches depend on its logit rows too: one replayed against a graph of
        // other rows would be captured anew every time.
        let slot = if rows > 1 {
            let at = match by_rows.iter().position(|(k, _)| *k == (n, rows)) {
                None if by_rows.len() < GRAPH_ROWS_MAX => {
                    by_rows.push(((n, rows), (None, false)));
                    Some(by_rows.len() - 1)
                }
                i => i,
            };
            at.map(|i| &mut by_rows[i].1)
        } else {
            graph.get_mut(n.wrapping_sub(1)).filter(|g| room(g))
        }
        .filter(|_| self.batchable);
        if let Some((g, seen)) = slot
            && (n == 1 || std::mem::replace(seen, true))
            && !rli_core::cuda::profiling()
        {
            self.gpu.run_graph(g, queue);
        } else {
            let mut b = self.gpu.batch();
            queue(&mut b);
            b.finish();
        }
        // The caller has no use for x once it has the logits, or when no layer is left for
        // the CPU.
        if want_logits && let Some(out) = logits {
            self.gpu.read(&s.logits, &mut out[..rows * vocab]);
        } else if !self.covers_all {
            self.gpu.read(&s.x, xs);
        }
        want_logits
    }
}

/// The longest chunk replayed as a CUDA graph: any. Replayed against launched one by one,
/// 200 runs each on an A100: Mistral-7B 2 tokens 264 -> 280 tok/s, 8 tokens 693 -> 728, 32
/// tokens 2267 -> 2367; Qwen3-30B-A3B 2 tokens 281 -> 319, 16 tokens 787 -> 812. It was 32
/// until an RTX 5090 under Windows, where a launch costs 8-10 us: Mistral-7B 48 tokens
/// 6239 -> 7413 tok/s, 128 tokens 9965 -> 10701, 512 tokens 12668 -> 12782; Llama-3.2-1B
/// 48 tokens 16623 -> 25736, 256 tokens 48821 -> 55822, 512 tokens 55971 -> 59712; 1024
/// and 1536 tokens (chunks at different positions) level. Not measured past 32 on Linux.
const GRAPH_TOKENS: usize = BATCH_CHUNK;
/// Most graphs kept for chunks of more than [`GRAPH_SHORT`] tokens: a graph holds a node per
/// launch, and a server sees many lengths. The lengths that come up first keep theirs.
const GRAPH_LONG_MAX: usize = 64;
const GRAPH_SHORT: usize = 32;
/// Most graphs kept for chunks with several logit rows: speculative decoding's checks come in
/// a few lengths (the draft's tokens and one), each with as many rows.
const GRAPH_ROWS_MAX: usize = 16;

impl Accelerator for Cuda {
    fn name(&self) -> &str {
        self.gpu.name()
    }

    fn layers(&self) -> usize {
        self.q4
            .as_ref()
            .map_or(self.layers.len(), qwen4::Q4Gpu::len)
    }

    fn prompt_slice(&self) -> usize {
        BATCH_CHUNK
    }

    fn logit_rows(&self) -> usize {
        usize::MAX
    }

    fn new_state(&self, max_ctx: usize) -> Box<dyn Any + Send> {
        if self.q4.is_some() {
            return Box::new(qwen4::new_state(self, max_ctx));
        }
        let n = self.layers.len();
        Box::new(Kv {
            k: (0..n)
                .map(|_| self.gpu.alloc(max_ctx * self.kv_dim))
                .collect(),
            // Latent attention reads its values from the key rows.
            v: (0..n)
                .map(|_| {
                    self.gpu
                        .alloc(if self.mla { 1 } else { max_ctx * self.kv_dim })
                })
                .collect(),
            scores: self.gpu.alloc(Batch::attention_scratch(
                self.n_head,
                self.head_dim,
                max_ctx,
            )),
            max_ctx,
        })
    }

    fn forward_streams(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        xs: &mut [f32],
        ple: Option<&[f32]>,
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        qwen4::forward(self, model, state, xs, ple, pos, logits)
    }

    fn checkpoint(&self, state: &mut (dyn Any + Send)) {
        let st: &mut qwen4::State4 = state
            .downcast_mut()
            .expect("state created by this accelerator");
        st.checkpoint(&self.gpu);
    }

    fn forward(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        x: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let kv: &mut Kv = state
            .downcast_mut()
            .expect("state created by this accelerator");
        let mut s = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
        self.pass(model, kv, &mut s, x, pos, logits)
    }

    fn forward_batch(
        &self,
        model: &Model,
        state: &mut (dyn Any + Send),
        xs: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        let n_embd = model.cfg.n_embd;
        if !self.batchable || xs.len() == n_embd {
            return forward_each(self, model, state, xs, pos, logits);
        }
        let kv: &mut Kv = state
            .downcast_mut()
            .expect("state created by this accelerator");
        let per_token = self.n_head * kv.max_ctx;
        let score_rows = (SCORE_BUDGET / per_token).clamp(1, BATCH_CHUNK);
        if kv.scores.len() < score_rows * per_token {
            kv.scores = self.gpu.alloc(score_rows * per_token);
        }
        let mut guard = self.batch.lock().unwrap_or_else(|p| p.into_inner());
        let s = guard.get_or_insert_with(|| {
            let logits = if self.covers_all {
                model.output.rows
            } else {
                0
            };
            Scratch::new(&self.gpu, &model.cfg, self.sizes, logits, BATCH_CHUNK)
        });
        let (n, vocab) = (xs.len() / n_embd, model.output.rows);
        let mut logits = logits.filter(|_| self.covers_all);
        let rows = logits.as_ref().map_or(0, |l| l.len() / vocab);
        let mut done = false;
        for (i, chunk) in xs.chunks_mut(BATCH_CHUNK * n_embd).enumerate() {
            let start = i * BATCH_CHUNK;
            // The chunks that hold some of the last `rows` tokens fill their share.
            let r = rows_in(start, start + chunk.len() / n_embd, n, rows);
            let l = match logits.take() {
                Some(l) if r > 0 => {
                    let (this, rest) = l.split_at_mut(r * vocab);
                    logits = Some(rest);
                    Some(this)
                }
                l => {
                    logits = l;
                    None
                }
            };
            done = self.pass(model, kv, s, chunk, pos + start, l);
        }
        done
    }
}

pub fn attach(model: &mut Model, layers: usize) -> Result<(), BackendError> {
    let c = model.cfg.clone();
    let n = layers.min(c.n_layer);
    let covers_all = n == c.n_layer;
    let mut weights: Vec<&Weight> = Vec::new();
    if let Some(w) = model.qwen4.as_deref() {
        weights.extend(qwen4::layer_weights(w).into_iter().take(n).flatten());
        if covers_all {
            weights.extend(qwen4::head_weights(w));
        }
    }
    for layer in model.layers.iter().take(n) {
        weights.extend([&layer.wq, &layer.wk, &layer.wv, &layer.wo]);
        if let Some(a) = &layer.mla {
            weights.extend(a.q_a.as_ref().map(|(w, _)| w));
            weights.extend(a.k_b.iter().chain(&a.v_b));
        }
        if let Ffn::Moe { router, shared, .. } = &layer.ffn {
            weights.push(router);
            weights.extend(shared.as_ref().map(|(g, _)| g));
        }
        for e in experts_of(&layer.ffn) {
            weights.extend([&e.gate, &e.up, &e.down]);
        }
    }
    if covers_all {
        weights.push(&model.output);
    }
    if let Some(w) = weights
        .iter()
        .find(|w| !Gpu::supports(w.ty) || w.cols % 32 != 0)
    {
        return Err(BackendError(format!(
            "{:?} weights ({} cols) have no CUDA kernel; run more layers on the CPU (lower --gpu-layers)",
            w.ty, w.cols
        )));
    }
    if c.head_dim > ATTN_THREADS as usize {
        return Err(BackendError(format!(
            "head_dim {} is beyond the CUDA attention kernel's {ATTN_THREADS}",
            c.head_dim
        )));
    }
    let mut ranges: Vec<(usize, usize)> = weights.iter().map(|w| (w.offset, w.n_bytes())).collect();
    // Latent attention's heads run as one id matvec, which reads them at their stride: `v_b`'s
    // are views into `attn_kv_b` with `k`'s rows between them, uploaded with those.
    for a in model.layers.iter().take(n).filter_map(|l| l.mla.as_ref()) {
        for heads in [&a.k_b, &a.v_b] {
            if let (Some(first), Some(last)) = (heads.first(), heads.last()) {
                ranges.push((first.offset, last.offset + last.n_bytes() - first.offset));
            }
        }
    }
    let g = model.gguf();
    let mut files = g.files();
    files.push((g.data_len(), &model.owned));
    let mut gpu = Gpu::with_files(&files, &ranges).map_err(BackendError)?;
    for w in weights.iter().filter(|w| w.ty == GgmlType::NVFP4) {
        gpu.set_scale(w.offset, w.scale);
    }
    // The widest feed-forward activation among the offloaded layers' experts.
    let ffns: Vec<&Ffn> = match model.qwen4.as_deref() {
        Some(w) => qwen4::ffns(w, n).collect(),
        None => model.layers[..n].iter().map(|l| &l.ffn).collect(),
    };
    let max_ff = ffns
        .iter()
        .flat_map(|f| experts_of(f))
        .map(|e| e.gate.rows)
        .max()
        .unwrap_or(0);
    let opt = |v: &Option<Vec<f32>>| v.as_ref().map(|v| gpu.upload(v));
    let gpu_layers: Vec<GpuLayer> = model
        .layers
        .iter()
        .take(n)
        .map(|l| GpuLayer {
            attn_norm: gpu.upload(&l.attn_norm),
            ffn_norm: gpu.upload(&l.ffn_norm),
            bq: opt(&l.bq),
            bk: opt(&l.bk),
            bv: opt(&l.bv),
            q_norm: opt(&l.q_norm),
            k_norm: opt(&l.k_norm),
            kv_norm: l.mla.as_ref().map(|a| gpu.upload(&a.kv_norm)),
            q_a_norm: l
                .mla
                .as_ref()
                .and_then(|a| a.q_a.as_ref())
                .map(|(_, w)| gpu.upload(w)),
            head_strides: l.mla.as_ref().and_then(|a| {
                // NVFP4 heads would each need their own scale.
                let ok = |w: &[Weight]| uniform_stride(w).filter(|_| w[0].ty != GgmlType::NVFP4);
                Some([ok(&a.k_b)?, ok(&a.v_b)?])
            }),
            // NVFP4 experts have no id kernels (each expert has its own tensor scale), so they
            // are routed on the CPU and run one at a time.
            expert_strides: match &l.ffn {
                Ffn::Moe { experts, bias, .. }
                    if experts.len() <= MOE_MAX_EXPERTS
                        && gpu_routes(&c, bias.as_deref())
                        && [experts[0].gate, experts[0].up, experts[0].down]
                            .iter()
                            .all(|w| w.ty != GgmlType::NVFP4) =>
                {
                    expert_strides(experts)
                }
                _ => None,
            },
        })
        .collect();
    let logits = if covers_all { model.output.rows } else { 0 };
    // The largest matrix a prompt's GEMM writes out as f16 (Qwen4's: any but the output).
    let q4_max = |f: fn(&Weight) -> usize| match model.qwen4 {
        Some(_) => weights
            .iter()
            .filter(|w| !std::ptr::eq(**w, &model.output))
            .map(|w| f(w))
            .max()
            .unwrap_or(0),
        None => 0,
    };
    let max_in = q4_max(|w| w.cols);
    let max_w = model
        .layers
        .iter()
        .take(n)
        .flat_map(|l| {
            let e = experts_of(&l.ffn).into_iter();
            [&l.wq, &l.wk, &l.wv, &l.wo]
                .into_iter()
                .chain(e.flat_map(|e| [&e.gate, &e.up, &e.down]))
        })
        .map(|w| w.rows * w.cols)
        .max()
        .unwrap_or(0)
        .max(q4_max(|w| w.rows * w.cols));
    if let Some(l) = model
        .layers
        .iter()
        .take(n)
        .zip(&gpu_layers)
        .position(|(l, g)| l.mla.is_some() && g.head_strides.is_none())
    {
        return Err(BackendError(format!(
            "layer {l}'s latent attention heads are not evenly spaced matrices with CUDA id kernels"
        )));
    }
    let scratch = Scratch::new(&gpu, &c, (max_ff, max_w, max_in), logits, 1);
    let q4 = match model.qwen4 {
        Some(_) => Some(qwen4::attach(&gpu, model, n)?),
        None => None,
    };
    let batchable = model
        .layers
        .iter()
        .take(n)
        .zip(&gpu_layers)
        .all(|(l, g)| matches!(l.ffn, Ffn::Dense(_)) || g.expert_strides.is_some());
    let accel = Cuda {
        q4,
        // Qwen4 has none: its output head mixes the streams.
        output_norm: match model.output_norm.is_empty() {
            true => gpu.alloc(1),
            false => gpu.upload(&model.output_norm),
        },
        rope_freqs: opt(&model.rope_freqs),
        layers: gpu_layers,
        covers_all,
        batchable,
        sizes: (max_ff, max_w, max_in),
        kv_dim: c.kv_dim(),
        n_head: c.n_head,
        head_dim: c.mla.map_or(c.head_dim, |m| m.kv_lora + m.rope),
        mla: c.mla.is_some(),
        head_ids: {
            let ids: Vec<u32> = (0..BATCH_CHUNK * c.n_head)
                .map(|i| (i % c.n_head) as u32)
                .collect();
            let mut buf = gpu.alloc_ids(ids.len());
            gpu.write_ids(&mut buf, &ids);
            buf
        },
        scratch: Mutex::new(scratch),
        graph: Mutex::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| (None, false))
        })),
        graph_rows: Mutex::new(Vec::new()),
        batch: Mutex::new(None),
        gpu,
    };
    model.set_accelerator(Box::new(accel));
    Ok(())
}

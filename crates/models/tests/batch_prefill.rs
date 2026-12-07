//! Batched prompt processing (CPU, and Metal when built in) must give the same logits, and
//! leave the same KV cache, as running the prompt one token at a time. Uses small random dense models with a prompt
//! longer than one batch chunk, at head_dim 32, 64 and 128 (the batched attention kernel splits
//! keys across lanes differently for each), and MoE models (Mixtral-style, and Qwen2-MoE with a
//! shared expert) whose experts run as gathered per-expert matmuls. The prompt also outgrows the
//! GPU KV cache's initial 256 positions, and one test checks the f16 cache against the f32 one.

use rli_core::GgmlType;
use rli_core::quant::{quantize_q4_0, quantize_q8_0};
use rli_gguf::Gguf;
use rli_gguf::Value;
use rli_gguf::writer::Writer;
use rli_models::{Engine, Finish, GenParams, Model, SamplerConfig};
use std::cell::Cell;

const D: usize = 128;
/// An odd multiple of 32: Metal's matmul takes 64 columns a step, so `down` ends on a half step.
const FF: usize = 160;
const LAYERS: usize = 2;
const VOCAB: usize = 96;
const EXPERTS: usize = 4;
const EXPERTS_USED: usize = 2;
const SHARED_FF: usize = 64;
/// Longer than a GPU backend's batch chunk (512 tokens), so the second chunk reads the first
/// one's cache.
const PROMPT: usize = 600;

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() % 2001) as f32 / 1000.0 - 1.0) * scale)
            .collect()
    }
}

/// Writes a random `arch` model; qwen2/qwen2moe get q/k/v biases (exercising the broadcast
/// add). `moe` makes llama a Mixtral-style MoE; qwen2moe is always MoE with a shared expert.
fn write_model(arch: &str, heads: usize, kv_heads: usize, moe: bool, path: &std::path::Path) {
    let moe = moe || arch == "qwen2moe";
    let mut r = Rng(0x9e37_79b9);
    let hd = D / heads;
    let kv = kv_heads * hd;
    let mut w = Writer::new();
    let key = |k: &str| format!("{arch}.{k}");
    let tokens = (0..VOCAB)
        .map(|i| Value::String(format!("t{i} ")))
        .collect();
    w.kv("tokenizer.ggml.model", Value::String("llama".into()))
        .kv("tokenizer.ggml.tokens", Value::Array(tokens));
    w.kv("general.architecture", Value::String(arch.into()))
        .kv(&key("block_count"), Value::U32(LAYERS as u32))
        .kv(&key("context_length"), Value::U32(1024))
        .kv(&key("embedding_length"), Value::U32(D as u32))
        .kv(&key("feed_forward_length"), Value::U32(FF as u32))
        .kv(&key("attention.head_count"), Value::U32(heads as u32))
        .kv(&key("attention.head_count_kv"), Value::U32(kv_heads as u32))
        .kv(&key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5))
        .kv(&key("rope.freq_base"), Value::F32(10000.0));
    if moe {
        w.kv(&key("expert_count"), Value::U32(EXPERTS as u32))
            .kv(&key("expert_used_count"), Value::U32(EXPERTS_USED as u32))
            .kv(&key("expert_feed_forward_length"), Value::U32(FF as u32));
    }
    // Alternate quant types across matrices so several matmul kernels are exercised.
    let mut quantized = 0;
    // `dims` are GGUF order: columns first; a third dim stacks experts.
    let mut tensor = |w: &mut Writer, r: &mut Rng, name: &str, dims: &[u64]| {
        let data = r.vec(dims.iter().product::<u64>() as usize, 0.3);
        let dims = dims.to_vec();
        quantized += 1;
        match quantized % 3 {
            0 => w.tensor_f32(name, &dims, &data),
            1 => w.tensor(name, &dims, GgmlType::Q8_0, quantize_q8_0(&data)),
            _ => w.tensor(name, &dims, GgmlType::Q4_0, quantize_q4_0(&data)),
        };
    };
    let mut mat = |w: &mut Writer, r: &mut Rng, name: &str, rows: usize, cols: usize| {
        tensor(w, r, name, &[cols as u64, rows as u64])
    };
    mat(&mut w, &mut r, "token_embd.weight", VOCAB, D);
    mat(&mut w, &mut r, "output.weight", VOCAB, D);
    w.tensor_f32("output_norm.weight", &[D as u64], &r.vec(D, 1.0));
    for l in 0..LAYERS {
        let n = |s: &str| format!("blk.{l}.{s}");
        w.tensor_f32(&n("attn_norm.weight"), &[D as u64], &r.vec(D, 1.0));
        w.tensor_f32(&n("ffn_norm.weight"), &[D as u64], &r.vec(D, 1.0));
        mat(&mut w, &mut r, &n("attn_q.weight"), D, D);
        mat(&mut w, &mut r, &n("attn_k.weight"), kv, D);
        mat(&mut w, &mut r, &n("attn_v.weight"), kv, D);
        mat(&mut w, &mut r, &n("attn_output.weight"), D, D);
        if moe {
            let e = EXPERTS as u64;
            let (d, ff) = (D as u64, FF as u64);
            w.tensor_f32(&n("ffn_gate_inp.weight"), &[d, e], &r.vec(D * EXPERTS, 1.0));
            for (t, dims) in [
                ("gate", [d, ff, e]),
                ("up", [d, ff, e]),
                ("down", [ff, d, e]),
            ] {
                let data = r.vec(dims.iter().product::<u64>() as usize, 0.3);
                w.tensor(
                    &n(&format!("ffn_{t}_exps.weight")),
                    &dims,
                    GgmlType::Q8_0,
                    quantize_q8_0(&data),
                );
            }
            if arch == "qwen2moe" {
                w.tensor_f32(&n("ffn_gate_inp_shexp.weight"), &[d], &r.vec(D, 0.5));
                mat(&mut w, &mut r, &n("ffn_gate_shexp.weight"), SHARED_FF, D);
                mat(&mut w, &mut r, &n("ffn_up_shexp.weight"), SHARED_FF, D);
                mat(&mut w, &mut r, &n("ffn_down_shexp.weight"), D, SHARED_FF);
            }
        } else {
            mat(&mut w, &mut r, &n("ffn_gate.weight"), FF, D);
            mat(&mut w, &mut r, &n("ffn_up.weight"), FF, D);
            mat(&mut w, &mut r, &n("ffn_down.weight"), D, FF);
        }
        if arch.starts_with("qwen2") {
            for (b, len) in [("attn_q.bias", D), ("attn_k.bias", kv), ("attn_v.bias", kv)] {
                w.tensor_f32(&n(b), &[len as u64], &r.vec(len, 0.5));
            }
        }
    }
    w.write(path).expect("write model");
}

fn load(path: &std::path::Path, gpu_layers: usize) -> Model {
    load_with(path, gpu_layers, true)
}

/// `precise` also picks the GPU KV cache type: f32 when set, f16 otherwise.
fn load_with(path: &std::path::Path, gpu_layers: usize, precise: bool) -> Model {
    let mut m = Model::load(Gguf::open(path).expect("open")).expect("load");
    m.precise = precise;
    rli_models::backend::attach(&mut m, gpu_layers).expect("attach Metal");
    m
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Returns (logits after the prompt, logits of one more decoded token).
fn run(m: &Model, prompt: &[u32], batched: bool) -> (Vec<f32>, Vec<f32>) {
    let mut s = m.new_session(1024);
    let after_prompt = if batched {
        m.forward_batch(&mut s, prompt, true)
    } else {
        let mut l = None;
        for (i, &t) in prompt.iter().enumerate() {
            l = m.forward(&mut s, t, i + 1 == prompt.len());
        }
        l
    }
    .expect("logits");
    let next = m.forward(&mut s, 7, true).expect("logits");
    (after_prompt, next)
}

fn model_path(arch: &str, heads: usize, kv_heads: usize, moe: bool) -> std::path::PathBuf {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("batch_{arch}_{heads}_{kv_heads}_{moe}.gguf"));
    // Tests share these files and run in parallel: rewriting one in place would pull pages from
    // under another test's mapping (SIGBUS), so write a private copy and rename it over.
    let tmp = path.with_extension(format!("{:?}.tmp", std::thread::current().id()));
    write_model(arch, heads, kv_heads, moe, &tmp);
    std::fs::rename(&tmp, &path).expect("rename");
    path
}

fn prompt() -> Vec<u32> {
    let mut r = Rng(42);
    (0..PROMPT).map(|_| r.next() % VOCAB as u32).collect()
}

fn check(arch: &str, heads: usize, kv_heads: usize) {
    check_with(arch, heads, kv_heads, false);
}

fn check_with(arch: &str, heads: usize, kv_heads: usize, moe: bool) {
    let path = model_path(arch, heads, kv_heads, moe);
    let prompt = prompt();

    let cpu_model = load(&path, 0);
    let cpu = run(&cpu_model, &prompt, false);
    let cpu_batched = run(&cpu_model, &prompt, true);
    for (what, a, b) in [
        (
            "CPU batched vs per-token prompt logits",
            &cpu_batched.0,
            &cpu.0,
        ),
        (
            "CPU batched vs per-token next-token logits",
            &cpu_batched.1,
            &cpu.1,
        ),
    ] {
        let d = max_diff(a, b);
        assert!(d < 1e-5, "{arch}: {what}: max diff {d}");
    }
    if !rli_models::backend::HAS_GPU {
        return;
    }
    for gpu_layers in [LAYERS, 1] {
        let m = load(&path, gpu_layers);
        let (seq, bat) = (run(&m, &prompt, false), run(&m, &prompt, true));
        for (what, a, b, tol) in [
            ("batched vs per-token prompt logits", &bat.0, &seq.0, 1e-4),
            (
                "batched vs per-token next-token logits",
                &bat.1,
                &seq.1,
                1e-4,
            ),
            ("batched vs CPU prompt logits", &bat.0, &cpu.0, 1e-3),
            ("batched vs CPU next-token logits", &bat.1, &cpu.1, 1e-3),
        ] {
            let d = max_diff(a, b);
            assert!(
                d < tol,
                "{arch}, {gpu_layers} GPU layers: {what}: max diff {d}"
            );
        }
    }
}

#[test]
fn batched_prefill_matches_per_token_llama_head_dim_32() {
    check("llama", 4, 2);
}

#[test]
fn batched_prefill_matches_per_token_llama_head_dim_64() {
    check("llama", 2, 1);
}

#[test]
fn batched_prefill_matches_per_token_llama_head_dim_128() {
    check("llama", 1, 1);
}

#[test]
fn batched_prefill_matches_per_token_qwen2_with_biases() {
    check("qwen2", 4, 2);
}

#[test]
fn batched_prefill_matches_per_token_mixtral_style_moe() {
    check_with("llama", 4, 2, true);
}

#[test]
fn batched_prefill_matches_per_token_qwen2moe_with_shared_expert() {
    check("qwen2moe", 4, 2);
}

/// With every layer offloaded, `precise` changes the KV cache type (decode and batched
/// attention both read it) and turns off the half-precision prompt matmuls: CUDA's f16 GEMM
/// for long prompts and Metal's half tiles, which round activations and weights to f16.
/// Batched and per-token logits differed by 0.0017 on CUDA and 0.0046 on Metal here. On CUDA
/// the Q8_0 matrices of a batch now take int8 activations (the lean matmul, where the GPU has
/// it), which moved the prompt logits 0.029-0.046 from f32, so the bound there is wider.
#[test]
fn f16_kv_cache_stays_close_to_f32() {
    f16_kv_close_to_f32(4, 2);
}

/// Metal's batched attention over an f16 cache is a kernel per head size, taking the query
/// heads that share a KV head four at a time: head sizes 16 (8 heads on one KV head, so two
/// groups of four), 64 and 128 here, 32 above.
#[test]
fn f16_kv_cache_stays_close_to_f32_at_other_head_shapes() {
    for (heads, kv_heads) in [(8, 1), (2, 1), (1, 1)] {
        f16_kv_close_to_f32(heads, kv_heads);
    }
}

fn f16_kv_close_to_f32(heads: usize, kv_heads: usize) {
    if !rli_models::backend::HAS_GPU {
        return;
    }
    let path = model_path("llama", heads, kv_heads, false);
    let prompt = prompt();
    let f32_kv = run(&load_with(&path, LAYERS, true), &prompt, true);
    let f16_model = load_with(&path, LAYERS, false);
    let (f16_seq, f16_bat) = (
        run(&f16_model, &prompt, false),
        run(&f16_model, &prompt, true),
    );
    let tol = if cfg!(feature = "cuda") { 0.1 } else { 1e-2 };
    for (what, a, b) in [
        ("f16 vs f32 prompt logits", &f16_bat.0, &f32_kv.0),
        ("f16 vs f32 next-token logits", &f16_bat.1, &f32_kv.1),
        (
            "f16 batched vs per-token prompt logits",
            &f16_bat.0,
            &f16_seq.0,
        ),
        (
            "f16 batched vs per-token next-token logits",
            &f16_bat.1,
            &f16_seq.1,
        ),
    ] {
        let d = max_diff(a, b);
        eprintln!("{heads} heads on {kv_heads}: {what}: max diff {d}");
        assert!(d < tol, "{heads} heads on {kv_heads}: {what}: max diff {d}");
    }
}

/// CPU layers: the KV cache type is fixed when a session is created, so a session made before
/// `precise` is switched on keeps f16 KV while computing in f32, isolating the cache's rounding.
#[test]
fn cpu_f16_kv_cache_stays_close_to_f32_at_half_the_memory() {
    let path = model_path("llama", 4, 2, false);
    let prompt = prompt();
    let mut m = load_with(&path, 0, false);
    let mut s16 = m.new_session(1024);
    m.precise = true;
    let mut s32 = m.new_session(1024);
    let p16 = m.forward_batch(&mut s16, &prompt, true).expect("logits");
    let p32 = m.forward_batch(&mut s32, &prompt, true).expect("logits");
    let n16 = m.forward(&mut s16, 7, true).expect("logits");
    let n32 = m.forward(&mut s32, 7, true).expect("logits");
    for (what, a, b) in [
        ("f16 vs f32 KV prompt logits", &p16, &p32),
        ("f16 vs f32 KV next-token logits", &n16, &n32),
    ] {
        let d = max_diff(a, b);
        eprintln!("{what}: max diff {d}");
        assert!(d > 0.0 && d < 1e-2, "{what}: max diff {d}");
    }
    assert_eq!(2 * s16.kv_bytes(), s32.kv_bytes());
}

/// Weights split across several Metal buffers (the smallest cap that holds each layer whole)
/// must give exactly the logits of one buffer: the kernels are the same, only the binding
/// differs. Dense, and Qwen2-MoE whose stacked experts run through id-indexed matvecs.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn weights_split_across_metal_buffers_give_identical_logits() {
    for (arch, moe) in [("llama", false), ("qwen2moe", true)] {
        let path = model_path(arch, 4, 2, moe);
        let prompt = &prompt()[..40];
        let single = load(&path, LAYERS);
        let mut cap = 16 * 1024;
        let split = loop {
            let mut m = Model::load(Gguf::open(&path).expect("open")).expect("load");
            m.precise = true;
            if rli_models::backend::attach_capped(&mut m, LAYERS, cap).is_ok() {
                break m;
            }
            cap += 16 * 1024;
        };
        // Below the file size, so the offloaded weights need at least two buffers.
        let file = std::fs::metadata(&path).expect("model file").len() as usize;
        assert!(
            cap < file,
            "{arch}: a {cap}-byte cap can't split a {file}-byte model"
        );
        for batched in [true, false] {
            let want = run(&single, prompt, batched);
            assert_eq!(
                run(&split, prompt, batched),
                want,
                "{arch}, batched={batched}"
            );
        }
    }
}

fn engine(gpu_layers: usize) -> Engine {
    let mut e = Engine::load(model_path("llama", 4, 4, false)).expect("load");
    e.model.precise = true;
    rli_models::backend::attach(&mut e.model, gpu_layers).expect("attach");
    e
}

/// CPU, plus Metal when built in: whole model and partial offload.
fn gpu_layer_counts() -> Vec<usize> {
    if rli_models::backend::HAS_GPU {
        vec![0, LAYERS, 1]
    } else {
        vec![0]
    }
}

fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        stop: Vec::new(),
        max_tokens,
        sampler: SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 0,
        },
        tools: None,
    }
}

/// An `is_cancelled` that answers false `n` times, then true.
fn cancel_after(n: usize) -> impl Fn() -> bool {
    let polls = Cell::new(0);
    move || {
        polls.set(polls.get() + 1);
        polls.get() > n
    }
}

#[test]
fn generate_slices_prompts_without_changing_logits() {
    let prompt = prompt();
    for gpu_layers in gpu_layer_counts() {
        let e = engine(gpu_layers);
        let mut s = e.new_session(1024);
        e.generate(&mut s, &prompt, &greedy(0), || false, |_| true);
        let sliced = e.model.forward(&mut s, 7, true).expect("logits");
        let (_, whole) = run(&e.model, &prompt, true);
        let d = max_diff(&sliced, &whole);
        assert!(d < 1e-4, "gpu_layers={gpu_layers}: max diff {d}");
    }
}

#[test]
fn generate_cancelled_before_starting_keeps_the_cached_prefix() {
    for gpu_layers in gpu_layer_counts() {
        let e = engine(gpu_layers);
        let mut s = e.new_session(1024);
        e.generate(&mut s, &[1, 2, 3, 4], &greedy(2), || false, |_| true);
        let cached = s.tokens.clone();
        let out = e.generate(&mut s, &[9, 9], &greedy(2), || true, |_| true);
        assert_eq!(out.finish, Finish::Cancelled);
        assert_eq!(s.tokens, cached, "gpu_layers={gpu_layers}");
    }
}

#[test]
fn generate_cancelled_between_prompt_slices_keeps_the_finished_slice() {
    let prompt = prompt();
    for gpu_layers in gpu_layer_counts() {
        let e = engine(gpu_layers);
        let mut s = e.new_session(1024);
        let out = e.generate(&mut s, &prompt, &greedy(4), cancel_after(1), |_| true);
        assert_eq!(out.finish, Finish::Cancelled);
        assert_eq!(out.completion_tokens, 0);
        let slice = e.model.prompt_slice();
        assert_eq!(s.tokens, prompt[..slice], "gpu_layers={gpu_layers}");
    }
}

#[test]
fn generate_retried_after_cancelling_matches_an_uninterrupted_run() {
    let prompt = prompt();
    for gpu_layers in gpu_layer_counts() {
        let e = engine(gpu_layers);
        let mut straight = e.new_session(1024);
        let want = e.generate(&mut straight, &prompt, &greedy(4), || false, |_| true);

        let mut s = e.new_session(1024);
        e.generate(&mut s, &prompt, &greedy(4), cancel_after(1), |_| true);
        let got = e.generate(&mut s, &prompt, &greedy(4), || false, |_| true);

        assert_eq!(got.prompt_evaluated, PROMPT - e.model.prompt_slice());
        assert_eq!(got.text, want.text, "gpu_layers={gpu_layers}");
        assert_eq!(s.tokens, straight.tokens);
        let a = e.model.forward(&mut s, 7, true).expect("logits");
        let b = e.model.forward(&mut straight, 7, true).expect("logits");
        let d = max_diff(&a, &b);
        assert!(d < 1e-4, "gpu_layers={gpu_layers}: max diff {d}");
    }
}

#[test]
fn generate_cancelled_while_decoding_keeps_the_generated_tokens() {
    let prompt = prompt();
    for gpu_layers in gpu_layer_counts() {
        let e = engine(gpu_layers);
        let mut s = e.new_session(1024);
        // Polls: before starting, at each prompt slice after the first, then once per token.
        let slices = PROMPT.div_ceil(e.model.prompt_slice());
        let out = e.generate(
            &mut s,
            &prompt,
            &greedy(50),
            cancel_after(slices + 3),
            |_| true,
        );
        assert_eq!(out.finish, Finish::Cancelled);
        assert_eq!(out.completion_tokens, 3);
        assert_eq!(s.len(), PROMPT + 3, "gpu_layers={gpu_layers}");
    }
}

/// Runs a greedy generation, returning the output and the text chunks it was streamed in.
fn generate_with_stop(
    e: &Engine,
    s: &mut rli_models::Session,
    stop: &[&str],
    max_tokens: usize,
    is_cancelled: impl Fn() -> bool,
) -> (rli_models::GenOutput, String) {
    let params = GenParams {
        stop: stop.iter().map(|s| s.to_string()).collect(),
        ..greedy(max_tokens)
    };
    let mut streamed = String::new();
    let out = e.generate(s, &[1, 2, 3], &params, is_cancelled, |t| {
        streamed.push_str(t);
        true
    });
    (out, streamed)
}

#[test]
fn generate_cuts_the_reply_at_a_stop_spanning_tokens() {
    let e = engine(0);
    let (full, _) = generate_with_stop(&e, &mut e.new_session(64), &[], 12, || false);
    // Tokens decode to "t12 ", so this spans the end of one and the start of the next.
    let cut = full.text.len() / 2;
    let next_token = full.text[cut..].find(' ').expect("token end") + cut;
    let stop = &full.text[next_token - 1..next_token + 2];
    let want = &full.text[..full.text.find(stop).expect("in text")];

    let mut s = e.new_session(64);
    let (out, streamed) = generate_with_stop(&e, &mut s, &[stop], 12, || false);
    assert_eq!(out.text, want);
    assert_eq!(streamed, want);
    assert_eq!(out.finish, Finish::Stop);
    assert!(out.completion_tokens < 12);
    // The token that completed the match was counted but never evaluated.
    assert_eq!(s.len(), 3 + out.completion_tokens - 1);
}

#[test]
fn generate_session_stays_usable_after_a_stop() {
    let e = engine(0);
    let (full, _) = generate_with_stop(&e, &mut e.new_session(64), &[], 12, || false);
    let stop = full.text.split(' ').nth(2).expect("third token");

    let mut s = e.new_session(64);
    generate_with_stop(&e, &mut s, &[stop], 12, || false);
    let (again, _) = generate_with_stop(&e, &mut s, &[], 12, || false);
    assert_eq!(again.text, full.text);
}

#[test]
fn generate_releases_a_partial_match_when_the_token_limit_ends_it() {
    let e = engine(0);
    let (full, _) = generate_with_stop(&e, &mut e.new_session(64), &[], 4, || false);
    // Begins with the reply's last token, then asks for text that never comes.
    let last = full.text.trim_end().rsplit(' ').next().expect("token");
    let stop = format!("{last} never");

    let (out, streamed) = generate_with_stop(&e, &mut e.new_session(64), &[&stop], 4, || false);
    assert_eq!(out.text, full.text);
    assert_eq!(streamed, full.text);
    assert_eq!(out.finish, Finish::Length);
}

#[test]
fn generate_releases_a_partial_match_when_cancelled() {
    let e = engine(0);
    let (full, _) = generate_with_stop(&e, &mut e.new_session(64), &[], 4, || false);
    let last = full.text.trim_end().rsplit(' ').next().expect("token");
    let stop = format!("{last} never");

    // Polls: before starting, then one per token; cancels before a fifth token.
    let (out, streamed) = generate_with_stop(
        &e,
        &mut e.new_session(64),
        &[&stop],
        50,
        cancel_after(1 + 4),
    );
    assert_eq!(out.text, full.text);
    assert_eq!(streamed, full.text);
    assert_eq!(out.finish, Finish::Cancelled);
}

/// A batch that returns no logits computes only keys and values in the last layer; the tokens
/// after it must still see the same cache.
#[test]
fn prefill_in_two_batches_matches_one_batch() {
    let prompt = prompt();
    for moe in [false, true] {
        let path = model_path("llama", 4, 2, moe);
        let layers = if rli_models::backend::HAS_GPU {
            vec![0, LAYERS, 1]
        } else {
            vec![0]
        };
        for gpu_layers in layers {
            let m = load(&path, gpu_layers);
            let whole = run(&m, &prompt, true);
            let mut s = m.new_session(1024);
            let (head, rest) = prompt.split_at(prompt.len() / 2);
            assert!(m.forward_batch(&mut s, head, false).is_none());
            let after_prompt = m.forward_batch(&mut s, rest, true).expect("logits");
            let next = m.forward(&mut s, 7, true).expect("logits");
            for (what, a, b) in [
                ("prompt", &after_prompt, &whole.0),
                ("next", &next, &whole.1),
            ] {
                let d = max_diff(a, b);
                assert!(
                    d < 1e-4,
                    "moe {moe}, {gpu_layers} GPU layers: {what} logits: max diff {d}"
                );
            }
        }
    }
}

/// CUDA replays a short chunk's launches as a graph from the second chunk of a length on.
#[test]
fn short_chunk_repeated_matches_its_first_run() {
    let prompt = prompt();
    for moe in [false, true] {
        let path = model_path("llama", 4, 2, moe);
        let layers = if rli_models::backend::HAS_GPU {
            vec![0, LAYERS, 1]
        } else {
            vec![0]
        };
        for gpu_layers in layers {
            let m = load(&path, gpu_layers);
            let first = run(&m, &prompt[..9], true);
            for rep in 0..2 {
                let again = run(&m, &prompt[..9], true);
                for (what, a, b) in [("prompt", &again.0, &first.0), ("next", &again.1, &first.1)] {
                    let d = max_diff(a, b);
                    assert!(
                        d < 1e-4,
                        "moe {moe}, {gpu_layers} GPU layers, repeat {rep}: {what} logits: max diff {d}"
                    );
                }
            }
            // The same length again, further into a context.
            let whole = run(&m, &prompt[..13], true);
            let mut s = m.new_session(1024);
            assert!(m.forward_batch(&mut s, &prompt[..4], false).is_none());
            let after = m
                .forward_batch(&mut s, &prompt[4..13], true)
                .expect("logits");
            let d = max_diff(&after, &whole.0);
            assert!(
                d < 1e-4,
                "moe {moe}, {gpu_layers} GPU layers: at 4: max diff {d}"
            );
        }
    }
}

/// Logits for the last `rows` tokens of a batch, which speculative decoding verifies drafts
/// with, against the same tokens run one at a time; the session then decodes on as usual.
fn check_rows(moe: bool) {
    let path = model_path("llama", 4, 2, moe);
    let prompt = prompt();
    let mut configs = vec![0];
    if rli_models::backend::HAS_GPU {
        configs.extend([LAYERS, 1]);
    }
    for gpu_layers in configs {
        let m = load(&path, gpu_layers);
        let vocab = m.n_vocab();
        let mut seq = m.new_session(1024);
        let each: Vec<Vec<f32>> = prompt
            .iter()
            .map(|&t| m.forward(&mut seq, t, true).expect("logits"))
            .collect();
        let after = m.forward(&mut seq, 7, true).expect("logits");
        for rows in [1, 2, 5, prompt.len()] {
            let mut s = m.new_session(1024);
            let got = m.forward_rows(&mut s, &prompt, rows).expect("logits");
            assert_eq!(got.len(), rows * vocab);
            for (j, row) in got.chunks_exact(vocab).enumerate() {
                let d = max_diff(row, &each[prompt.len() - rows + j]);
                assert!(
                    d < 1e-3,
                    "{gpu_layers} GPU layers, {rows} rows: row {j}: {d}"
                );
            }
            let d = max_diff(&m.forward(&mut s, 7, true).expect("logits"), &after);
            assert!(
                d < 1e-3,
                "{gpu_layers} GPU layers, {rows} rows: next token: {d}"
            );
        }
    }
}

#[test]
fn logits_for_the_last_rows_match_per_token() {
    check_rows(false);
}

#[test]
fn logits_for_the_last_rows_match_per_token_moe() {
    check_rows(true);
}

/// At temperature 0 a draft changes nothing but speed: a draft that is another model (most
/// guesses rejected) and one that is the same model (all accepted) both give the tokens the
/// model writes alone, and a second request reuses the cached prefix as before.
#[test]
fn speculating_with_a_draft_gives_the_same_tokens() {
    let prompt = &prompt()[..40];
    let follow_up: Vec<u32> = prompt.iter().chain(&[5, 6, 7]).copied().collect();
    for gpu_layers in gpu_layer_counts() {
        let alone = engine(gpu_layers);
        let reply = |e: &Engine| {
            let mut s = e.new_session(1024);
            e.generate(&mut s, prompt, &greedy(60), || false, |_| true);
            let first = s.tokens.clone();
            let out = e.generate(&mut s, &follow_up, &greedy(30), || false, |_| true);
            (first, s.tokens.clone(), out.prompt_evaluated, out.text)
        };
        let want = reply(&alone);
        for (draft_heads, tokens) in [(2, 1), (2, 4), (4, 3)] {
            let mut e = engine(gpu_layers);
            let mut d = Engine::load(model_path("llama", 4, draft_heads, false)).expect("load");
            d.model.precise = true;
            rli_models::backend::attach(&mut d.model, gpu_layers).expect("attach");
            e.set_draft(d, tokens).expect("same vocabulary");
            assert_eq!(
                reply(&e),
                want,
                "gpu_layers={gpu_layers}, draft with {draft_heads} kv heads, {tokens} a pass"
            );
        }
    }
}

/// The first `n` tokens written for each of `seeds`, counted by sequence.
fn sampled_sequences(
    e: &Engine,
    n: usize,
    seeds: std::ops::Range<u64>,
) -> std::collections::HashMap<Vec<u32>, usize> {
    let prompt = &prompt()[..12];
    let mut s = e.new_session(1024);
    let mut counts = std::collections::HashMap::new();
    for seed in seeds {
        let params = GenParams {
            sampler: SamplerConfig {
                temperature: 1.0,
                top_k: 3,
                top_p: 0.95,
                repeat_penalty: 1.3,
                repeat_last_n: 64,
                seed,
            },
            ..greedy(n)
        };
        e.generate(&mut s, prompt, &params, || false, |_| true);
        *counts.entry(s.tokens[prompt.len()..].to_vec()).or_insert(0) += 1;
    }
    counts
}

/// Pearson's two-sample chi-square over sequences (cells seen under 10 times in all pooled
/// into one), and its critical value at p = 1e-4 (Wilson-Hilferty).
fn chi_square(
    a: &std::collections::HashMap<Vec<u32>, usize>,
    b: &std::collections::HashMap<Vec<u32>, usize>,
) -> (f64, f64) {
    let keys: std::collections::BTreeSet<&Vec<u32>> = a.keys().chain(b.keys()).collect();
    let (mut cells, mut pooled) = (Vec::new(), (0.0, 0.0));
    for k in keys {
        let count = |m: &std::collections::HashMap<Vec<u32>, usize>| *m.get(k).unwrap_or(&0) as f64;
        let (x, y) = (count(a), count(b));
        if x + y < 10.0 {
            pooled = (pooled.0 + x, pooled.1 + y);
        } else {
            cells.push((x, y));
        }
    }
    if pooled.0 + pooled.1 > 0.0 {
        cells.push(pooled);
    }
    let stat = cells.iter().map(|(x, y)| (x - y).powi(2) / (x + y)).sum();
    let df = (cells.len() - 1) as f64;
    let z = 3.72;
    let crit = df * (1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt()).powi(3);
    (stat, crit)
}

/// Above temperature 0 a draft samples its guesses and the model keeps or replaces each by
/// speculative sampling, so the text written has the model's own distribution: over many
/// seeds, the first tokens (all but the first of them drafted) come out as often with a draft
/// as without. The draft's own distribution is far enough from the model's for the test to
/// tell them apart.
#[test]
fn speculative_sampling_keeps_the_models_distribution() {
    // 1000 runs: the draft alone is already rejected at 200.
    let (n, runs) = (4, 1000);
    let want = sampled_sequences(&engine(0), n, 0..runs);
    let draft = || {
        let mut d = Engine::load(model_path("llama", 4, 2, false)).expect("load");
        d.model.precise = true;
        rli_models::backend::attach(&mut d.model, 0).expect("attach");
        d
    };
    let mut e = engine(0);
    e.set_draft(draft(), 3).expect("same vocabulary");
    let (stat, crit) = chi_square(&want, &sampled_sequences(&e, n, runs..2 * runs));
    assert!(
        stat < crit,
        "with a draft: chi-square {stat:.1}, critical {crit:.1}"
    );
    let (stat, crit) = chi_square(&want, &sampled_sequences(&draft(), n, runs..2 * runs));
    assert!(
        stat > crit,
        "the draft alone: chi-square {stat:.1}, critical {crit:.1}"
    );
}

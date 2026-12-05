//! Tiny random MoE models (written by scripts/make_tiny_moe.py with the reference `gguf` writer)
//! checked against logits from the independent NumPy forward pass in scripts/ref_forward.py.
//! `tiny_nvfp4` has NVFP4 attention and expert weights, each with its tensor scale (per expert
//! for the stacks). `tiny_deepseek_v2` and `_v3` have DeepSeek's latent attention with YaRN and
//! its MoE: V2 as files converted before llama.cpp split `attn_kv_b`, with softmax routing; V3
//! with low-rank queries, split `attn_k_b` / `attn_v_b`, and sigmoid routing with a bias within
//! expert groups. `tiny_spark` is dense: Spark's fused QKV, head gates, GELU FFN and an
//! 8-position window that the 24-token prompt runs past. `tiny_qwen4` has Qwen4's four residual
//! streams, three DeltaNet layers, an n-gram embedding and an attention layer whose indexer keeps
//! two key blocks of four, fewer than the prompt has.

use rli_models::Engine;

const PROMPT: &str = "hello moe world, routing!";

fn check(name: &str) {
    check_with(name, 0);
}

fn check_with(name: &str, gpu_layers: usize) {
    check_pass(name, gpu_layers, false);
}

/// `batched` runs the prompt as one pass, else one token at a time.
fn check_pass(name: &str, gpu_layers: usize, batched: bool) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut engine = Engine::load(format!("{dir}/{name}.gguf")).expect("load fixture model");
    // Exact f32 activations: this test checks model math, not 8-bit activation rounding.
    engine.model.precise = true;
    rli_models::backend::attach(&mut engine.model, gpu_layers).expect("attach backend");
    let tokens = engine
        .tokenizer
        .encode(PROMPT, engine.tokenizer.add_bos, true);
    let mut sess = engine.new_session(256);
    let mut logits = None;
    if batched {
        logits = engine.model.forward_batch(&mut sess, &tokens, true);
    } else {
        for (i, &t) in tokens.iter().enumerate() {
            logits = engine.model.forward(&mut sess, t, i + 1 == tokens.len());
        }
    }
    assert_matches_reference(name, &logits.expect("non-empty prompt"));
}

fn assert_matches_reference(name: &str, got: &[f32]) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let want: Vec<f32> = std::fs::read(format!("{dir}/{name}.ref.f32"))
        .expect("reference logits")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(got.len(), want.len());
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(err < 1e-3, "{name}: max |logit diff| = {err}");
}

#[test]
fn mixtral_style_moe_matches_reference_logits() {
    check("tiny_mixtral");
}

#[test]
fn qwen2moe_with_shared_expert_matches_reference_logits() {
    check("tiny_qwen2moe");
}

#[test]
fn nvfp4_with_tensor_scales_matches_reference_logits() {
    check("tiny_nvfp4");
}

#[test]
fn deepseek_v2_matches_reference_logits() {
    check("tiny_deepseek_v2");
    check_pass("tiny_deepseek_v2", 0, true);
}

#[test]
fn deepseek_v3_matches_reference_logits() {
    check("tiny_deepseek_v3");
    check_pass("tiny_deepseek_v3", 0, true);
}

#[test]
fn spark_matches_reference_logits() {
    check("tiny_spark");
    check_pass("tiny_spark", 0, true);
}

#[test]
fn qwen4_matches_reference_logits() {
    check("tiny_qwen4");
    check_pass("tiny_qwen4", 0, true);
}

/// A session truncated below what its recurrent state has taken in goes back to a checkpoint
/// (one is taken after each pass of several tokens) or to the start, and runs the tokens after
/// it again on the next pass; then again, from the checkpoints the replay left. On the CPU and,
/// with Metal, with every layer and the DeltaNet layers alone offloaded (the attention layer
/// is sparse by then, so the indexer's blocks are pooled again too).
#[test]
fn qwen4_session_rewinds_its_recurrent_state() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let offloads: &[usize] = if cfg!(all(feature = "metal", target_os = "macos")) {
        &[0, 3, 4]
    } else {
        &[0]
    };
    for &layers in offloads {
        let mut engine = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        engine.model.precise = true;
        rli_models::backend::attach(&mut engine.model, layers).expect("attach");
        let tokens = engine
            .tokenizer
            .encode(PROMPT, engine.tokenizer.add_bos, true);
        let kv_dim = engine.model.cfg.kv_dim();
        // Back to the checkpoint at 16, at 12 (replaying 12..15), and past every checkpoint.
        for cut in [18, 15, 5] {
            let mut sess = engine.new_session(256);
            engine.model.forward_batch(&mut sess, &tokens[..12], false);
            engine
                .model
                .forward_batch(&mut sess, &tokens[12..16], false);
            for &t in &tokens[16..20] {
                engine.model.forward(&mut sess, t, false);
            }
            for cut in [cut, 14] {
                sess.truncate(cut, kv_dim);
                assert_eq!(sess.len(), cut);
                let logits = engine.model.forward_batch(&mut sess, &tokens[cut..], true);
                assert_matches_reference("tiny_qwen4", &logits.expect("logits"));
            }
        }
    }
}

/// Qwen4 on Metal past the 11 tokens its attention takes whole (from there each query attends
/// to the key blocks the indexer picks): token by token, as one pass, and as passes of 10 tokens
/// (the second starts dense and turns sparse within the pass), on every layer and on the
/// DeltaNet layers alone (the CPU running the attention layer), against the reference; and
/// every prompt length token by token and as one pass against the CPU, since only the last
/// row's attention reaches the logits.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn qwen4_on_metal_matches_the_cpu() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let load = |layers: usize| {
        let mut engine = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        engine.model.precise = true;
        rli_models::backend::attach(&mut engine.model, layers).expect("attach");
        engine
    };
    // Passes of `split` tokens; 0 is a token at a time.
    let run = |engine: &Engine, tokens: &[u32], split: usize| {
        let mut sess = engine.new_session(256);
        if split == 0 {
            let mut logits = None;
            for (i, &t) in tokens.iter().enumerate() {
                logits = engine.model.forward(&mut sess, t, i + 1 == tokens.len());
            }
            return logits.expect("logits");
        }
        let mut logits = None;
        for (i, part) in tokens.chunks(split).enumerate() {
            let last = (i + 1) * split >= tokens.len();
            logits = engine.model.forward_batch(&mut sess, part, last);
        }
        logits.expect("logits")
    };
    let cpu = load(0);
    let tokens = cpu.tokenizer.encode(PROMPT, cpu.tokenizer.add_bos, true);
    assert!(tokens.len() > 11, "the prompt must reach sparse attention");
    let (three, four) = (load(3), load(4));
    for split in [0, tokens.len(), 10] {
        assert_matches_reference("tiny_qwen4", &run(&three, &tokens, split));
        assert_matches_reference("tiny_qwen4", &run(&four, &tokens, split));
    }
    for len in 2..=tokens.len() {
        for split in [0, len] {
            let got = run(&four, &tokens[..len], split);
            let want = run(&cpu, &tokens[..len], split);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                err < 1e-4,
                "{len} tokens, split={split}: max |diff| = {err}"
            );
        }
    }
}

/// Qwen4 on CUDA, token by token and batched: its three DeltaNet layers (with the n-gram
/// embedding) over the whole prompt, the CPU running the attention layer, against the
/// reference; and every layer over the 11 tokens its attention takes whole (past them the
/// indexer picks blocks, which CUDA doesn't do yet), against the CPU. Needs an NVIDIA GPU.
#[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
#[test]
fn qwen4_on_cuda_matches_the_cpu() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let load = |layers: usize| {
        let mut engine = Engine::load(format!("{dir}/tiny_qwen4.gguf")).expect("load fixture");
        engine.model.precise = true;
        rli_models::backend::attach_incomplete(&mut engine.model, layers).expect("attach");
        engine
    };
    let run = |engine: &Engine, tokens: &[u32], batched: bool| {
        let mut sess = engine.new_session(256);
        if batched {
            return engine.model.forward_batch(&mut sess, tokens, true);
        }
        let mut logits = None;
        for (i, &t) in tokens.iter().enumerate() {
            logits = engine.model.forward(&mut sess, t, i + 1 == tokens.len());
        }
        logits
    };
    let cpu = load(0);
    let tokens = cpu.tokenizer.encode(PROMPT, cpu.tokenizer.add_bos, true);
    for batched in [false, true] {
        let got = run(&load(3), &tokens, batched).expect("logits");
        assert_matches_reference("tiny_qwen4", &got);
        let want = run(&cpu, &tokens[..11], batched).expect("logits");
        let got = run(&load(4), &tokens[..11], batched).expect("logits");
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            err < 1e-4,
            "every layer, batched={batched}: max |diff| = {err}"
        );
    }
}

/// Full and partial (1 of 2 layers) GPU offload must reproduce the same logits. With the `cuda`
/// feature this needs an NVIDIA GPU, so CI doesn't run it.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
#[test]
fn gpu_offload_matches_reference_logits() {
    for name in ["tiny_mixtral", "tiny_qwen2moe", "tiny_nvfp4"] {
        check_with(name, 2);
        check_with(name, 1);
    }
}

/// DeepSeek's latent attention and MoE on the GPU: every layer and the first only, token by
/// token and batched. V2's softmax experts route on the GPU, V3's sigmoid and groups on the CPU
/// (on CUDA a layer at a time, so its prompts run token by token).
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
#[test]
fn deepseek_on_gpu_matches_reference_logits() {
    for name in ["tiny_deepseek_v2", "tiny_deepseek_v3"] {
        for (layers, batched) in [(3, false), (3, true), (1, false), (1, true)] {
            check_pass(name, layers, batched);
        }
    }
}

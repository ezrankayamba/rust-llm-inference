//! MiniGPT's value residual (GGUF `minigpt`): layers after the first attend with
//! λ0·v + λ1·v0, v0 being the first layer's values of the same token. Small random f32 models:
//! with every mix (1, 0) the model is Llama with QK-norm, so its logits must equal the same
//! weights loaded as `llama`; a real mix must change them; and a prompt run as one batch must
//! give the logits of running it a token at a time (each row's v0 is its own token's).
//! The forward pass itself was checked against the trainer (minimal-llm) on a 356M checkpoint:
//! the same 230 tokens, per-token loss within 0.035 nats, 0.005 on average.

use rli_gguf::writer::Writer;
use rli_gguf::{Gguf, Value};
use rli_models::Model;

const D: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = D / HEADS;
const FF: usize = 96;
const LAYERS: usize = 3;
const VOCAB: usize = 64;

struct Rng(u32);
impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 17;
                self.0 ^= self.0 << 5;
                ((self.0 % 2001) as f32 / 1000.0 - 1.0) * scale
            })
            .collect()
    }
}

/// The same random weights each call; `mix` is every later layer's (λ0, λ1), written only
/// for `minigpt`.
fn write(arch: &str, mix: [f32; 2], name: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("vres_{name}.gguf"));
    let mut r = Rng(0x2545_f491);
    let mut w = Writer::new();
    let key = |k: &str| format!("{arch}.{k}");
    let tokens = (0..VOCAB)
        .map(|i| Value::String(format!("t{i} ")))
        .collect();
    w.kv("tokenizer.ggml.model", Value::String("llama".into()))
        .kv("tokenizer.ggml.tokens", Value::Array(tokens))
        .kv("general.architecture", Value::String(arch.into()))
        .kv(&key("block_count"), Value::U32(LAYERS as u32))
        .kv(&key("context_length"), Value::U32(256))
        .kv(&key("embedding_length"), Value::U32(D as u32))
        .kv(&key("feed_forward_length"), Value::U32(FF as u32))
        .kv(&key("attention.head_count"), Value::U32(HEADS as u32))
        .kv(&key("attention.head_count_kv"), Value::U32(KV_HEADS as u32))
        .kv(&key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6))
        .kv(&key("rope.freq_base"), Value::F32(10000.0));
    let (d, kv, ff) = (D as u64, (KV_HEADS * HD) as u64, FF as u64);
    let mut mat = |w: &mut Writer, name: &str, rows: u64, cols: u64| {
        w.tensor_f32(name, &[cols, rows], &r.vec((rows * cols) as usize, 0.3));
    };
    mat(&mut w, "token_embd.weight", VOCAB as u64, d);
    let mut r2 = Rng(0x9e37_79b9);
    w.tensor_f32("output_norm.weight", &[d], &r2.vec(D, 1.0));
    for l in 0..LAYERS {
        let n = |s: &str| format!("blk.{l}.{s}");
        w.tensor_f32(&n("attn_norm.weight"), &[d], &r2.vec(D, 1.0));
        w.tensor_f32(&n("ffn_norm.weight"), &[d], &r2.vec(D, 1.0));
        w.tensor_f32(&n("attn_q_norm.weight"), &[HD as u64], &r2.vec(HD, 1.0));
        w.tensor_f32(&n("attn_k_norm.weight"), &[HD as u64], &r2.vec(HD, 1.0));
        mat(&mut w, &n("attn_q.weight"), d, d);
        mat(&mut w, &n("attn_k.weight"), kv, d);
        mat(&mut w, &n("attn_v.weight"), kv, d);
        mat(&mut w, &n("attn_output.weight"), d, d);
        mat(&mut w, &n("ffn_gate.weight"), ff, d);
        mat(&mut w, &n("ffn_up.weight"), ff, d);
        mat(&mut w, &n("ffn_down.weight"), d, ff);
        if arch == "minigpt" && l > 0 {
            w.tensor_f32(&n("attn_v_mix"), &[2], &mix);
        }
    }
    w.write(&path).expect("write model");
    path
}

fn load(path: &std::path::Path) -> Model {
    let mut m = Model::load(Gguf::open(path).expect("open")).expect("load");
    m.precise = true;
    m
}

const PROMPT: [u32; 40] = [
    3, 17, 42, 5, 9, 33, 61, 2, 8, 19, 27, 44, 50, 1, 6, 12, 13, 58, 21, 30, 4, 7, 11, 39, 45, 52,
    60, 14, 22, 29, 31, 36, 41, 47, 55, 62, 10, 16, 23, 35,
];

fn batched(m: &Model) -> Vec<f32> {
    let mut s = m.new_session(256);
    m.forward_batch(&mut s, &PROMPT, true).expect("logits")
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn identity_mix_is_llama() {
    let mini = batched(&load(&write("minigpt", [1.0, 0.0], "identity")));
    let llama = batched(&load(&write("llama", [1.0, 0.0], "llama")));
    assert!(
        max_diff(&mini, &llama) < 1e-5,
        "{}",
        max_diff(&mini, &llama)
    );
}

#[test]
fn mix_changes_the_logits() {
    let id = batched(&load(&write("minigpt", [1.0, 0.0], "identity2")));
    let mixed = batched(&load(&write("minigpt", [0.6, 0.5], "mixed")));
    assert!(max_diff(&id, &mixed) > 1e-2, "{}", max_diff(&id, &mixed));
}

#[test]
fn batched_prompt_matches_token_at_a_time() {
    let m = load(&write("minigpt", [0.6, 0.5], "per_token"));
    let mut s = m.new_session(256);
    let mut last = None;
    for (i, &t) in PROMPT.iter().enumerate() {
        last = m.forward(&mut s, t, i + 1 == PROMPT.len());
    }
    let one = last.expect("logits");
    let all = batched(&m);
    assert!(max_diff(&one, &all) < 1e-4, "{}", max_diff(&one, &all));
}

#[test]
fn first_layer_mix_is_rejected() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("vres_layer0.gguf");
    let mut b = std::fs::read(write("minigpt", [0.6, 0.5], "src_layer0")).expect("read");
    // Rename layer 1's mix to layer 0's: same length, so the file stays well formed.
    let name = b"blk.1.attn_v_mix";
    let at = b.windows(name.len()).position(|w| w == name).expect("name");
    b[at + 4] = b'0';
    std::fs::write(&path, b).expect("write");
    let err = Model::load(Gguf::open(&path).expect("open"))
        .err()
        .expect("load error");
    assert!(err.to_string().contains("layer 0 has no mix"), "{err}");
}

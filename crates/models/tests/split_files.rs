//! A model split into several files (llama.cpp's `-0000N-of-0000M.gguf` shards) gives exactly
//! the logits of the same model in one file, on the CPU, on Metal, where its weights are
//! wrapped per file (and, capped, across several buffers within a file), and on CUDA, which
//! uploads them from each file.

use rli_gguf::Gguf;
use rli_gguf::writer::Writer;
use rli_models::Model;
use std::path::PathBuf;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/tiny_mixtral.gguf"
);
const TOKENS: [u32; 20] = [
    3, 17, 99, 4, 250, 31, 7, 7, 120, 64, 5, 200, 18, 42, 9, 11, 140, 77, 2, 256,
];

/// Writes `FIXTURE` as `parts` shards, its metadata in the first and its tensors dealt out in
/// order, and returns their paths.
fn split(stem: &str, parts: usize) -> Vec<PathBuf> {
    let g = Gguf::open(FIXTURE).expect("open fixture");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let total = g.tensors.len();
    let per = total.div_ceil(parts);
    (0..parts)
        .map(|no| {
            let mut w = Writer::new();
            if no == 0 {
                for (k, v) in &g.metadata {
                    w.kv(k, v.clone());
                }
            }
            w.kv("split.no", rli_gguf::Value::U16(no as u16));
            w.kv("split.count", rli_gguf::Value::U16(parts as u16));
            w.kv("split.tensors.count", rli_gguf::Value::I32(total as i32));
            for t in g.tensors.iter().skip(no * per).take(per) {
                let data = g.tensor_data(t).expect("tensor data").to_vec();
                w.tensor(&t.name, &t.dims, t.ty().expect("type"), data);
            }
            let path = dir.join(format!("{stem}-{:05}-of-{parts:05}.gguf", no + 1));
            w.write(&path).expect("write shard");
            path
        })
        .collect()
}

fn load(path: &PathBuf) -> Model {
    let mut m = Model::load(Gguf::open(path).expect("open")).expect("load");
    m.precise = true;
    m
}

/// The last token's logits, the prompt as one pass or a token at a time.
fn run(m: &Model, batched: bool) -> Vec<f32> {
    let mut sess = m.new_session(64);
    if batched {
        return m.forward_batch(&mut sess, &TOKENS, true).expect("logits");
    }
    let mut out = None;
    for (i, &t) in TOKENS.iter().enumerate() {
        out = m.forward(&mut sess, t, i + 1 == TOKENS.len());
    }
    out.expect("logits")
}

#[test]
fn split_model_matches_one_file_on_the_cpu() {
    let paths = split("split-cpu", 3);
    let (one, three) = (load(&PathBuf::from(FIXTURE)), load(&paths[0]));
    assert!(three.gguf().is_split());
    for batched in [true, false] {
        assert_eq!(
            run(&three, batched),
            run(&one, batched),
            "batched={batched}"
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn split_model_matches_one_file_on_metal() {
    let paths = split("split-metal", 3);
    let layers = load(&PathBuf::from(FIXTURE)).cfg.n_layer;
    for n in [layers, 1] {
        let mut one = load(&PathBuf::from(FIXTURE));
        rli_models::backend::attach(&mut one, n).expect("attach one file");
        let mut three = load(&paths[0]);
        rli_models::backend::attach(&mut three, n).expect("attach three files");
        // The smallest cap that holds each layer whole: several buffers within a file too.
        let mut cap = 16 * 1024;
        let capped = loop {
            let mut m = load(&paths[0]);
            if rli_models::backend::attach_capped(&mut m, n, cap).is_ok() {
                break m;
            }
            cap += 16 * 1024;
        };
        for batched in [true, false] {
            let want = run(&one, batched);
            assert_eq!(run(&three, batched), want, "{n} layers, batched={batched}");
            assert_eq!(
                run(&capped, batched),
                want,
                "{n} layers capped, batched={batched}"
            );
        }
    }
}

#[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
#[test]
fn split_model_matches_one_file_on_cuda() {
    let paths = split("split-cuda", 3);
    let layers = load(&PathBuf::from(FIXTURE)).cfg.n_layer;
    for n in [layers, 1] {
        let mut one = load(&PathBuf::from(FIXTURE));
        rli_models::backend::attach(&mut one, n).expect("attach one file");
        let mut three = load(&paths[0]);
        rli_models::backend::attach(&mut three, n).expect("attach three files");
        for batched in [true, false] {
            assert_eq!(
                run(&three, batched),
                run(&one, batched),
                "{n} layers, batched={batched}"
            );
        }
    }
}

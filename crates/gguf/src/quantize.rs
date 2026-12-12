//! Re-encodes a model's weight matrices (`rli-quantize`): Q8_0 for now.

use crate::writer::Writer;
use crate::{Error, Gguf, Result, Value};
use rli_core::GgmlType;
use rli_core::quant::{dequantize_row, quantize_q8_0};
use std::path::Path;

/// llama.cpp's `general.file_type` for a model that is mostly Q8_0.
const FILE_TYPE_Q8_0: u32 = 7;

/// What [`quantize_file`] did, for the caller to report.
#[derive(Debug, Default, PartialEq)]
pub struct Summary {
    pub quantized: usize,
    pub kept: usize,
    pub bytes_in: usize,
    pub bytes_out: usize,
}

/// Whether a tensor is re-encoded. Only float matrices whose rows fill whole blocks: norms,
/// biases and other 1-D tensors stay as they are, as in llama.cpp.
fn quantizable(dims: &[u64], ty: GgmlType) -> bool {
    dims.len() == 2
        && matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
        && dims[0].is_multiple_of(GgmlType::Q8_0.block_size() as u64)
}

/// Writes `src` to `dst` with every quantizable matrix in Q8_0. Metadata and the tokenizer are
/// copied as they are, except the file type and the alignment this writer uses.
pub fn quantize_file(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> Result<Summary> {
    let g = Gguf::open(src)?;
    let mut w = Writer::new();
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for k in keys {
        if k != "general.file_type" && k != "general.alignment" {
            w.kv(k, g.metadata[k].clone());
        }
    }
    w.kv("general.file_type", Value::U32(FILE_TYPE_Q8_0));
    w.kv("general.alignment", Value::U32(32));

    let mut s = Summary::default();
    let mut row = Vec::new();
    for t in &g.tensors {
        let ty = t.ty()?;
        let data = g.tensor_data(t)?;
        s.bytes_in += data.len();
        let out = if quantizable(&t.dims, ty) {
            let cols = t.dims[0] as usize;
            let row_bytes = ty.row_bytes(cols);
            row.resize(cols, 0.0);
            let mut q = Vec::with_capacity(GgmlType::Q8_0.row_bytes(cols) * t.n_elements() / cols);
            for src_row in data.chunks_exact(row_bytes) {
                dequantize_row(ty, src_row, &mut row);
                q.extend(quantize_q8_0(&row));
            }
            s.quantized += 1;
            (GgmlType::Q8_0, q)
        } else {
            s.kept += 1;
            (ty, data.to_vec())
        };
        s.bytes_out += out.1.len();
        w.tensor(&t.name, &t.dims, out.0, out.1);
    }
    w.write(dst).map_err(Error::Io)?;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("rli-quantize-{}-{name}", std::process::id()))
    }

    #[test]
    fn quantizes_matrices_and_keeps_the_rest() {
        let (src, dst) = (tmp("in.gguf"), tmp("out.gguf"));
        let m: Vec<f32> = (0..2 * 64)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect();
        let norm = [1.0f32, 0.5, 0.25];
        Writer::new()
            .kv("general.architecture", Value::String("tiny".into()))
            .kv("general.file_type", Value::U32(0))
            .kv(
                "tokenizer.ggml.tokens",
                Value::Array(vec![Value::String("a".into()), Value::String("b".into())]),
            )
            .tensor_f32("blk.0.ffn_up.weight", &[64, 2], &m)
            .tensor_f32("blk.0.attn_norm.weight", &[3], &norm)
            .tensor_f32("odd.weight", &[3, 2], &[0.0; 6])
            .write(&src)
            .unwrap();

        let s = quantize_file(&src, &dst).unwrap();
        assert_eq!((s.quantized, s.kept), (1, 2));
        let g = Gguf::open(&dst).unwrap();
        assert_eq!(g.str("general.architecture").unwrap(), "tiny");
        assert_eq!(g.usize("general.file_type").unwrap(), 7);
        assert_eq!(
            g.get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .map(<[_]>::len),
            Some(2)
        );

        let up = g.tensor("blk.0.ffn_up.weight").unwrap();
        assert_eq!(up.ty().unwrap(), GgmlType::Q8_0);
        let mut back = vec![0.0; 64];
        for (r, row) in g
            .tensor_data(up)
            .unwrap()
            .chunks_exact(GgmlType::Q8_0.row_bytes(64))
            .enumerate()
        {
            dequantize_row(GgmlType::Q8_0, row, &mut back);
            for (blk, orig) in back.chunks(32).zip(m[r * 64..(r + 1) * 64].chunks(32)) {
                let amax = orig.iter().fold(0f32, |a, v| a.max(v.abs()));
                // Half a step of the int8 grid, plus the f16 scale's rounding.
                let bound = amax / 127.0 * 0.5 + amax * 1e-3;
                for (a, b) in blk.iter().zip(orig) {
                    assert!((a - b).abs() <= bound, "{a} vs {b}, bound {bound}");
                }
            }
        }
        assert_eq!(g.f32_vec("blk.0.attn_norm.weight").unwrap(), norm);
        // Rows of 3 don't fill a 32-value block, so it stays F32.
        assert_eq!(g.tensor("odd.weight").unwrap().ty().unwrap(), GgmlType::F32);
        let _ = (std::fs::remove_file(src), std::fs::remove_file(dst));
    }
}

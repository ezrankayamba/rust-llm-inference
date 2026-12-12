//! `rli-quantize`: re-encodes a GGUF model's weight matrices, for a smaller, faster model.

use std::process::ExitCode;

const USAGE: &str = "\
usage: rli-quantize <in.gguf> <out.gguf> q8_0

Writes every float weight matrix as Q8_0 (32 values a block, one f16 scale), about half of F16's
size and close to it in quality. Norms and other 1-D tensors, metadata and the tokenizer are
copied unchanged.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [src, dst, ty] = args.as_slice() else {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    if ty != "q8_0" {
        eprintln!("rli-quantize: unsupported type {ty:?}; only q8_0 for now\n\n{USAGE}");
        return ExitCode::from(2);
    }
    match rli_gguf::quantize::quantize_file(src, dst) {
        Ok(s) => {
            eprintln!(
                "{dst}: {} matrices in Q8_0, {} tensors kept; {} MiB -> {} MiB",
                s.quantized,
                s.kept,
                s.bytes_in >> 20,
                s.bytes_out >> 20
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rli-quantize: {e}");
            ExitCode::FAILURE
        }
    }
}

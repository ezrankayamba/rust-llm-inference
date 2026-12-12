//! SentencePiece `split_digits` (GGUF `minigpt.split_digits`, minimal-llm's v13): no merge
//! makes a piece holding a digit, so every digit is its own token while other text merges as
//! before. Checked against minimal-llm's own encoder on its v13 vocabulary: the same ids for
//! seven lines of dates, sums, versions and phone numbers.

use rli_gguf::writer::Writer;
use rli_gguf::{Gguf, Value};
use rli_models::tokenizer::Tokenizer;

/// A tiny SPM vocabulary in which `▁759` and `▁ab` are whole pieces; the arch is `minigpt`.
fn load(split_digits: Option<bool>, name: &str) -> Tokenizer {
    let pieces = [
        "<unk>", "▁", "7", "5", "9", "a", "b", "▁7", "▁75", "▁759", "▁a", "▁ab", "a7",
    ];
    let mut w = Writer::new();
    w.kv("general.architecture", Value::String("minigpt".into()))
        .kv("tokenizer.ggml.model", Value::String("llama".into()))
        .kv(
            "tokenizer.ggml.tokens",
            Value::Array(pieces.iter().map(|p| Value::String((*p).into())).collect()),
        )
        // Longer pieces score higher, so without the rule each word becomes one piece.
        .kv(
            "tokenizer.ggml.scores",
            Value::Array(pieces.iter().map(|p| Value::F32(p.len() as f32)).collect()),
        );
    if let Some(on) = split_digits {
        w.kv("minigpt.split_digits", Value::Bool(on));
    }
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("split_{name}.gguf"));
    w.write(&path).unwrap();
    Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
}

fn pieces(t: &Tokenizer, text: &str) -> Vec<String> {
    let ids = t.encode(text, false, false);
    ids.iter().map(|&i| t.token_str(i).to_owned()).collect()
}

#[test]
fn split_digits_makes_every_digit_its_own_token() {
    let t = load(Some(true), "on");
    assert_eq!(pieces(&t, "759"), ["▁", "7", "5", "9"]);
    assert_eq!(pieces(&t, "a7"), ["▁a", "7"]);
}

#[test]
fn split_digits_leaves_text_without_digits_unchanged() {
    assert_eq!(pieces(&load(Some(true), "text"), "ab"), ["▁ab"]);
}

#[test]
fn digits_merge_without_the_flag_or_with_it_off() {
    assert_eq!(pieces(&load(None, "absent"), "759"), ["▁759"]);
    assert_eq!(pieces(&load(Some(false), "off"), "759"), ["▁759"]);
}

#[test]
fn split_digits_decodes_to_the_same_text() {
    let t = load(Some(true), "round");
    assert_eq!(t.decode(&t.encode("759 a7", false, false)), " 759 a7");
}

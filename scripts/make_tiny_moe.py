"""Write tiny random MoE GGUFs (Mixtral-style llama, Qwen2-MoE with a shared expert, the
Mixtral-style one with NVFP4 weights and their tensor scales, and DeepSeek V2- and V3-style
ones), a dense Spark one and a Qwen4 one, using the reference `gguf` writer, for
crates/models/tests/moe_reference.rs.

usage: python scripts/make_tiny_moe.py <out_dir>    (needs `pip install gguf numpy`)
"""
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q, GGUFWriter
from gguf.quants import quantize

out = Path(sys.argv[1])
D, FF, SH_FF, N_EXP, TOP_K, LAYERS, HEADS, KV_HEADS = 64, 96, 64, 4, 2, 2, 4, 2
HD = D // HEADS
byte_chars = [chr(c) for c in range(33, 127)] + [chr(c) for c in range(161, 173)] + [chr(c) for c in range(174, 256)]
extra = [chr(256 + i) for i in range(256 - len(byte_chars))]
VOCAB = byte_chars + extra + ["he"]  # the 256 GPT-2 byte symbols plus one merge


def build(arch: str, path: Path, seed: int, nvfp4: bool = False):
    # NVFP4 blocks are 64 weights, so its expert rows are too.
    ff = 128 if nvfp4 else FF
    rng = np.random.default_rng(seed)
    r = lambda *shape: (rng.standard_normal(shape) * 0.2).astype(np.float32)
    w = GGUFWriter(str(path), arch)
    w.add_block_count(LAYERS)
    w.add_context_length(256)
    w.add_embedding_length(D)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_expert_count(N_EXP)
    w.add_expert_used_count(TOP_K)
    if arch == "llama":
        w.add_feed_forward_length(ff)
    else:
        w.add_expert_feed_forward_length(ff)
        w.add_expert_shared_feed_forward_length(SH_FF)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(VOCAB)
    w.add_token_merges(["h e"])

    def q8(name, a):  # a has numpy shape (..., cols): GGUF dims are the reverse
        if nvfp4:
            return fp4(name, a.shape)
        w.add_tensor(name, quantize(a, Q.Q8_0), raw_dtype=Q.Q8_0)

    def fp4(name, shape):
        # Random codes; scale bytes 0x18-0x1f (0.016-0.029 once halved) give weights of about
        # the others' size. The tensor scale, one per expert for a stack, multiplies W x.
        *outer, cols = shape
        blocks = rng.integers(0, 256, (*outer, cols // 64, 36), dtype=np.uint8)
        blocks[..., :4] = rng.integers(0x18, 0x20, (*outer, cols // 64, 4), dtype=np.uint8)
        w.add_tensor(name, blocks.reshape(*outer, -1), raw_dtype=Q.NVFP4)
        n = outer[0] if len(outer) == 2 else 1
        w.add_tensor(name.replace(".weight", ".scale"), rng.uniform(0.6, 1.4, n).astype(np.float32))

    w.add_tensor("token_embd.weight", r(len(VOCAB), D))
    w.add_tensor("output_norm.weight", 1 + r(D))
    q8("output.weight", r(len(VOCAB), D))
    for i in range(LAYERS):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", 1 + r(D))
        w.add_tensor(p + "ffn_norm.weight", 1 + r(D))
        q8(p + "attn_q.weight", r(D, D))
        q8(p + "attn_k.weight", r(KV_HEADS * HD, D))
        q8(p + "attn_v.weight", r(KV_HEADS * HD, D))
        q8(p + "attn_output.weight", r(D, D))
        if arch == "qwen2moe":
            for n, rows in (("q", D), ("k", KV_HEADS * HD), ("v", KV_HEADS * HD)):
                w.add_tensor(p + f"attn_{n}.bias", r(rows))
        w.add_tensor(p + "ffn_gate_inp.weight", r(N_EXP, D) * 5)  # sharper routing
        q8(p + "ffn_gate_exps.weight", r(N_EXP, ff, D))
        q8(p + "ffn_up_exps.weight", r(N_EXP, ff, D))
        q8(p + "ffn_down_exps.weight", r(N_EXP, D, ff))
        if arch == "qwen2moe":
            w.add_tensor(p + "ffn_gate_inp_shexp.weight", r(D))
            q8(p + "ffn_gate_shexp.weight", r(SH_FF, D))
            q8(p + "ffn_up_shexp.weight", r(SH_FF, D))
            q8(p + "ffn_down_shexp.weight", r(D, SH_FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_deepseek(path: Path, seed: int, v3: bool):
    """DeepSeek's latent attention with YaRN, a dense first layer, then MoE with shared experts.
    V2-style: full queries, `attn_kv_b` (files converted before llama.cpp split it), softmax
    routing. V3-style: low-rank queries, `attn_k_b` / `attn_v_b`, sigmoid routing with a bias,
    in 2 of 4 expert groups, normalized and scaled."""
    arch, n_exp, top_k, kvl, nope, rd, vd, ql = "deepseek2", 8, 3, 32, 32, 16, 32, 32
    rng = np.random.default_rng(seed)
    r = lambda *shape: (rng.standard_normal(shape) * 0.2).astype(np.float32)
    w = GGUFWriter(str(path), arch)
    w.add_block_count(3)
    w.add_context_length(256)
    w.add_embedding_length(D)
    w.add_head_count(HEADS)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(rd)
    w.add_expert_count(n_exp)
    w.add_expert_used_count(top_k)
    w.add_feed_forward_length(FF)
    w.add_expert_feed_forward_length(32)
    w.add_uint32(f"{arch}.leading_dense_block_count", 1)
    w.add_uint32(f"{arch}.expert_shared_count", 2)
    w.add_uint32(f"{arch}.attention.kv_lora_rank", kvl)
    w.add_string(f"{arch}.rope.scaling.type", "yarn")
    w.add_float32(f"{arch}.rope.scaling.factor", 4.0)
    w.add_uint32(f"{arch}.rope.scaling.original_context_length", 64)
    w.add_float32(f"{arch}.rope.scaling.yarn_log_multiplier", 0.1)
    if v3:
        # As llama.cpp writes them for split k_b / v_b: one KV head of latent plus rotated dims.
        w.add_head_count_kv(1)
        w.add_key_length(kvl + rd)
        w.add_value_length(kvl)
        w.add_uint32(f"{arch}.attention.key_length_mla", nope + rd)
        w.add_uint32(f"{arch}.attention.value_length_mla", vd)
        w.add_uint32(f"{arch}.attention.q_lora_rank", ql)
        w.add_uint32(f"{arch}.expert_gating_func", 2)
        w.add_uint32(f"{arch}.expert_group_count", 4)
        w.add_uint32(f"{arch}.expert_group_used_count", 2)
        w.add_bool(f"{arch}.expert_weights_norm", True)
        w.add_float32(f"{arch}.expert_weights_scale", 2.5)
    else:
        w.add_head_count_kv(HEADS)
        w.add_key_length(nope + rd)
        w.add_value_length(vd)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(VOCAB)
    w.add_token_merges(["h e"])
    q8 = lambda name, a: w.add_tensor(name, quantize(a, Q.Q8_0), raw_dtype=Q.Q8_0)
    w.add_tensor("token_embd.weight", r(len(VOCAB), D))
    w.add_tensor("output_norm.weight", 1 + r(D))
    q8("output.weight", r(len(VOCAB), D))
    for i in range(3):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", 1 + r(D))
        w.add_tensor(p + "ffn_norm.weight", 1 + r(D))
        if v3:
            q8(p + "attn_q_a.weight", r(ql, D))
            w.add_tensor(p + "attn_q_a_norm.weight", 1 + r(ql))
            q8(p + "attn_q_b.weight", r(HEADS * (nope + rd), ql))
            q8(p + "attn_k_b.weight", r(HEADS, kvl, nope))
            q8(p + "attn_v_b.weight", r(HEADS, vd, kvl))
        else:
            q8(p + "attn_q.weight", r(HEADS * (nope + rd), D))
            q8(p + "attn_kv_b.weight", r(HEADS * (nope + vd), kvl))
        q8(p + "attn_kv_a_mqa.weight", r(kvl + rd, D))
        w.add_tensor(p + "attn_kv_a_norm.weight", 1 + r(kvl))
        q8(p + "attn_output.weight", r(D, HEADS * vd))
        if i == 0:
            q8(p + "ffn_gate.weight", r(FF, D))
            q8(p + "ffn_up.weight", r(FF, D))
            q8(p + "ffn_down.weight", r(D, FF))
            continue
        w.add_tensor(p + "ffn_gate_inp.weight", r(n_exp, D) * 5)
        if v3:
            w.add_tensor(p + "exp_probs_b.bias", r(n_exp) * 0.5)
        q8(p + "ffn_gate_exps.weight", r(n_exp, 32, D))
        q8(p + "ffn_up_exps.weight", r(n_exp, 32, D))
        q8(p + "ffn_down_exps.weight", r(n_exp, D, 32))
        q8(p + "ffn_gate_shexp.weight", r(64, D))
        q8(p + "ffn_up_shexp.weight", r(64, D))
        q8(p + "ffn_down_shexp.weight", r(D, 64))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_spark(path: Path, seed: int):
    """Spark X2.5/X2.6: fused QKV, a BF16 gate per head, GELU FFN, and an 8-position window on
    three of four layers, which rotate all head dims by one theta where the full layer rotates
    a quarter of them by another."""
    arch, layers, hd = "spark2_5", 4, 32
    rng = np.random.default_rng(seed)
    r = lambda *shape: (rng.standard_normal(shape) * 0.2).astype(np.float32)
    w = GGUFWriter(str(path), arch)
    w.add_block_count(layers)
    w.add_context_length(256)
    w.add_embedding_length(D)
    w.add_feed_forward_length(FF)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(500000.0)
    w.add_rope_dimension_count(hd // 4)
    w.add_float32(f"{arch}.rope.freq_base_swa", 10000.0)
    w.add_uint32(f"{arch}.rope.dimension_count_swa", hd)
    w.add_uint32(f"{arch}.attention.sliding_window", 8)
    w.add_array(f"{arch}.attention.sliding_window_pattern", [True, True, False, True])
    w.add_tokenizer_model("gpt2")
    w.add_token_list(VOCAB)
    w.add_token_merges(["h e"])
    q8 = lambda name, a: w.add_tensor(name, quantize(a, Q.Q8_0), raw_dtype=Q.Q8_0)
    w.add_tensor("token_embd.weight", r(len(VOCAB), D))
    w.add_tensor("output_norm.weight", 1 + r(D))
    q8("output.weight", r(len(VOCAB), D))
    for i in range(layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", 1 + r(D))
        w.add_tensor(p + "ffn_norm.weight", 1 + r(D))
        q8(p + "attn_qkv.weight", r((HEADS + 2 * KV_HEADS) * hd, D))
        w.add_tensor(p + "attn_gate.weight", quantize(r(HEADS, D) * 5, Q.BF16), raw_dtype=Q.BF16)
        q8(p + "attn_output.weight", r(D, HEADS * hd))
        q8(p + "ffn_gate.weight", r(FF, D))
        q8(p + "ffn_up.weight", r(FF, D))
        q8(p + "ffn_down.weight", r(D, FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_qwen4(path: Path, seed: int):
    """Qwen4 (qwen4exp): four residual streams mixed by hyper-connections, three gated DeltaNet
    layers then a QSA one whose indexer keeps 2 blocks of 4 keys (the 24-token prompt has up to
    6), an n-gram hash embedding on layer 1 whose EOS is ',' (so the prompt cuts its window), and
    MoE with a gated shared expert. Names, types and multipliers as in the real file."""
    from gguf import GGUFValueType as V
    arch, layers, hc, lr, hd, n_exp, ff = "qwen4exp", 4, 4, 32, 32, 4, 32
    dk, n_k, n_v = 16, 2, 4  # DeltaNet: state size, K heads, V heads
    ih, idim = 2, 16  # indexer heads, head size
    ple_vocab = [97, 101, 103, 107]
    rng = np.random.default_rng(seed)
    r = lambda *shape: (rng.standard_normal(shape) * 0.2).astype(np.float32)
    A = arch + "."
    w = GGUFWriter(str(path), arch)
    w.add_block_count(layers)
    w.add_context_length(256)
    w.add_embedding_length(D)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000000.0)
    w.add_rope_dimension_count(8)
    w.add_expert_count(n_exp)
    w.add_expert_used_count(2)
    w.add_expert_feed_forward_length(ff)
    w.add_expert_shared_feed_forward_length(ff)
    u32s = lambda k, a: w.add_key_value(A + k, a, V.ARRAY, sub_type=V.UINT32)
    u64s = lambda k, a: w.add_key_value(A + k, a, V.ARRAY, sub_type=V.UINT64)
    u32s("rope.dimension_sections", [2, 1, 1, 0])
    for k, v in (("ssm.conv_kernel", 4), ("ssm.state_size", dk), ("ssm.group_count", n_k),
                 ("ssm.time_step_rank", n_v), ("ssm.inner_size", dk * n_v), ("full_attention_interval", 4),
                 ("hyper_connection.count", hc), ("hyper_connection.low_rank", lr),
                 ("attention.indexer.head_count", ih), ("attention.indexer.key_length", idim),
                 ("attention.indexer.top_k", 8), ("ple.ngram_size", 3), ("ple.heads_per_ngram", 2),
                 ("ple.conv_kernel", 4), ("ple.eos_token_id", VOCAB.index(",")),
                 ("embedding_length_per_layer_input", D // 4)):
        w.add_uint32(A + k, v)
    w.add_array(A + "attention.recurrent_layers", [True, True, True, False])
    u32s("attention.compress_ratios", [0, 0, 0, 4])
    w.add_key_value(A + "ple.layers", [1], V.ARRAY, sub_type=V.INT32)
    u64s("ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071])
    u64s("ple.head_offsets", [int(o) for o in np.cumsum([0] + ple_vocab[:-1])])
    u64s("ple.head_vocab_sizes", ple_vocab)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(VOCAB)
    w.add_token_merges(["h e"])
    q8 = lambda name, a: w.add_tensor(name, quantize(a, Q.Q8_0), raw_dtype=Q.Q8_0)
    bf16 = lambda name, a: w.add_tensor(name, quantize(a, Q.BF16), raw_dtype=Q.BF16)
    norm = lambda name, n: w.add_tensor(name, 1 + r(n))

    def hc_mixer(p, inject=True):
        norm(p + "norm.weight", hc * D)
        if inject:
            q8(p + "down_inject.weight", r(lr + hc, hc * D))
        else:
            bf16(p + "down.weight", r(lr, hc * D))
        bf16(p + "up.weight", r(hc * D, lr))

    w.add_tensor("token_embd.weight", r(len(VOCAB), D))
    q8("output.weight", r(len(VOCAB), D))
    hc_mixer("output_hc_", inject=False)
    w.add_tensor("per_layer_token_embd.weight", r(sum(ple_vocab), D // 4).astype(np.float16))
    for i in range(layers):
        p = f"blk.{i}."
        hc_mixer(p + "hc_attn_")
        hc_mixer(p + "hc_ffn_")
        if i < 3:
            q8(p + "attn_qkv_gate.weight", r(2 * dk * n_k + 2 * dk * n_v, D))
            bf16(p + "ssm_beta_alpha.weight", r(2 * n_v, D))
            w.add_tensor(p + "ssm_conv1d.weight", r(2 * dk * n_k + dk * n_v, 4) * 3)
            w.add_tensor(p + "ssm_dt.bias", r(n_v))
            w.add_tensor(p + "ssm_a", -np.exp(r(n_v)))
            norm(p + "ssm_norm.weight", dk)
            q8(p + "ssm_out.weight", r(D, dk * n_v))
        else:
            q8(p + "attn_q.weight", r(HEADS * hd * 2, D))
            q8(p + "attn_k.weight", r(KV_HEADS * hd, D))
            q8(p + "attn_v.weight", r(KV_HEADS * hd, D))
            q8(p + "attn_output.weight", r(D, HEADS * hd))
            norm(p + "attn_q_norm.weight", hd)
            norm(p + "attn_k_norm.weight", hd)
            bf16(p + "indexer.q_proj.weight", r(ih * idim, D) * 3)
            bf16(p + "indexer.k_proj.weight", r(idim, D) * 3)
            norm(p + "indexer.q_norm.weight", idim)
            norm(p + "indexer.k_norm.weight", idim)
        if i == 1:
            q8(p + "ple_key.weight", r(hc * D, D))
            q8(p + "ple_value.weight", r(D, D))
            for n in ("key", "query", "conv"):
                norm(p + f"ple_norm_{n}.weight", hc * D)
            bf16(p + "ple_conv1d.weight", r(hc * D, 4))
        w.add_tensor(p + "ffn_gate_inp.weight", r(n_exp, D) * 5)
        q8(p + "ffn_gate_exps.weight", r(n_exp, ff, D))
        q8(p + "ffn_up_exps.weight", r(n_exp, ff, D))
        q8(p + "ffn_down_exps.weight", r(n_exp, D, ff))
        w.add_tensor(p + "ffn_gate_inp_shexp.weight", r(D))
        q8(p + "ffn_gate_shexp.weight", r(ff, D))
        q8(p + "ffn_up_shexp.weight", r(ff, D))
        q8(p + "ffn_down_shexp.weight", r(D, ff))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


build("llama", out / "tiny_mixtral.gguf", 1)
build("qwen2moe", out / "tiny_qwen2moe.gguf", 2)
build("llama", out / "tiny_nvfp4.gguf", 3, nvfp4=True)
build_deepseek(out / "tiny_deepseek_v2.gguf", 4, v3=False)
build_deepseek(out / "tiny_deepseek_v3.gguf", 5, v3=True)
build_spark(out / "tiny_spark.gguf", 6)
build_qwen4(out / "tiny_qwen4.gguf", 7)

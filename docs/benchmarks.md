# Benchmark results

Measured numbers, newest first. Each section says how to reproduce it. GitHub runners vary in CPU
from run to run, so compare numbers only within one table.

## 2026-12-08: CUDA decode with programmatic dependent launch (RTX 5090)

Nsight (2026-12-07 traces): a Qwen4 token's kernels took 4.37 ms of a 4.81 ms token, with a
gap of ~4.7 us after every 16th kernel; llama.cpp 74e7f44's kernels overlap (PDL on by
default: `cudaLaunchAttributeProgrammaticStreamSerialization`, `cudaGridDependencySynchronize`
at a kernel's start). A probe graph of dependent kernels on 170 blocks (`pdl_probe`, not
kept): 1.03 -> 0.60 us a kernel for empty ones, 1.30 -> 0.99 at ~1 us of work, 2.19 -> 1.94
at ~2 us; also issuing `griddepcontrol.launch_dependents` at the start a further 0.1 us. The
host's `cuGraphLaunch` of 354 nodes returned in 25 us against 110-262, with or without a node
updated before each launch.

Every kernel now begins with `PDL_WAIT` (`griddepcontrol.wait`), the four compiles are for
compute_90 at least where the GPU has it, and launches go through `cuLaunchKernelEx` with the
attribute (`RLI_CUDA_PDL=0`: as before). Decode logits per token are identical bit for bit
in every mode (Qwen3-0.6B-Q8_0, Qwen4; sha256 of `dump_logits --per-token`); batched ones
differ from run to run in any mode, as before. CUDA tests pass. `bench`, alternated with
15 s rests, nvidia-smi medians while busy:

| | PDL off | compile for 9.0 only | PDL | PDL and trigger at start |
|---|---:|---:|---:|---:|
| Qwen4 tg128 | 207.8, 207.2 | 208.2, 207.9 | 210.8, 210.9 [2917 MHz, 95%, 383 W] | 202.9, 202.6 |
| Qwen4 tg512 | 208.7, 208.8 | 209.3, 209.4 | 212.8, 212.8 [2910 MHz, 95%, 390 W] | 208.1, 207.9 |
| Qwen4 pp512 | 9975, 10101 | 10115, 10109 | 10083, 10125 | 9556, 9534 |
| Qwen3-0.6B-Q8_0 tg128 | 650.3, 634.4 | 642.1, 634.9 | 666.4, 666.5 [2925 MHz, 89%, 293 W] | 453.3, 451.4 |

| | PDL off | PDL |
|---|---:|---:|
| Qwen3-30B-A3B tg128 | 346.7, 347.2 | 352.3, 352.7 [2925 MHz, 92%] |
| Llama-3.2-1B tg128 | 991.2, 993.0 | 1010.0, 986.4 |
| Llama-3.2-1B tg128 (a later run) | 955.2, 954.1 | 1007.7, 992.2 |
| Mistral-7B tg128 | 270.0, 269.3 | 268.3, 268.3 [2917 MHz, 95%, 449 W] |
| Mistral-7B tg128 (a later run) | 270.4, 270.1 | 269.3, 268.4 |
| Mistral-7B pp512 | 13860, 14007 | 14143, 14005 |
| Llama-3.2-1B pp512 | 63690, 65623 | 64809, 66825 (± 2000-2600) |

Qwen4 decode +1.6-1.9%, the other MoE +1.6%, Qwen3-0.6B +2.5-5%, prompts level; Mistral-7B
decode 0.4-0.6% slower in all four rounds. Nsight on Mistral: a token's kernels span 3.651 ->
3.555 ms, but the first kernel starts ~335 us after the token's uploads where it started
~70 us after (nsys inflates both); launching the graph's first kernel without the attribute
changed nothing (268.1, 269.0). Not found; kept, as the gain elsewhere is larger. The trigger
is left out.

Against llama.cpp (`q4bench6.py`, Qwen4, 3 rounds each warmed up, 30 s rests): tg128 rli
210.2, 210.7, 210.5 [2910 MHz, 94-95%, 383-386 W, 45-47 C] against 187.6 ± 7.4, 189.8 ± 13.9,
191.2 ± 11.3 [2925 MHz, 92-95%, 313-320 W]: 1.10-1.12; tg512 212.6, 213.0, 213.0 against
195.1, 193.0, 194.7: 1.09-1.10 (were 1.06-1.08; llama.cpp also ran ~2% lower than on
2026-12-07). VRAM above idle: rli 19.9 GB, llama.cpp 20.1-20.5.

## 2026-12-07: Qwen4-35B-A3B decode on CUDA: Q8_0 matvec steps read ahead, which did not gain (RTX 5090)

Nsight on main (0398a34, `--cuda-graph-trace=node`, kernel times only): a decoded token's kernels
take 4.37 ms, 2.19 of them `matvec_q8_0` (303 launches, 2.24 GB at ~1.02 TB/s). Its median by
shape against llama.cpp's int8 `mul_mat_vec_q`: 12288 x 2048 (QKV and gate) 20.4 us against
17.8, the 248320-row output head 360 against 321; the small matrices (512 to 8192 rows) 2.6-5.7
us, where llama.cpp is no faster. The rest of the token is level with llama.cpp or ahead.

Branch `q8dec`: a kernel of its own for Q8_0 whose lanes read their quants (a byte at a time:
Q8_0 tensors need not be aligned in VRAM; 2-byte reads crashed on real models) and scales of 4
steps before multiplying any, x f32 as before. Against main, alternating, two rounds:

| | main | read ahead |
|---|---:|---:|
| Qwen4 tg128 | 207.8, 207.7 | 206.8, 206.8 |
| Qwen4 tg512 | 209.0, 209.0 | 207.9, 207.9 |
| Qwen3-0.6B-Q8_0 tg128 | 633.9, 633.8 | 655.1, 653.7 |

Per shape (Nsight medians) nothing moved: 20.42 -> 20.54 us, 360 -> 366, 5.73 -> 5.63. The
steps' latency was not the cost: the other warps on a multiprocessor hide it. Dropped. What
differs from llama.cpp's is x: f32, 4 bytes read from L1/L2 per weight of 1.06, read again by
every row's warp, where its int8 activations are 1 byte.

The kernel's NVRTC compile needed 1-1.5 MB of stack (main's 512-768 KB), more than a Windows
main thread has, and every binary overflowed at startup (tests run on 2 MB threads and passed).
The compiles now run on a thread with a 64 MB stack (b1adac1).

## 2026-12-07: Qwen4-35B-A3B against llama.cpp on CUDA after the day's changes (RTX 5090)

main at 75ab4cb (`q4bench5.py`, `q4bench6.py`: alternated, each engine warmed up on the test
before its timed run, 30 s rests; nvidia-smi medians while busy; then `llsamp.py`,
llama-bench's per-repetition rates):

| | rli | llama.cpp (mean of its reps) | ratio |
|---|---:|---:|---:|
| pp512 r0 | 10203.4 [2902 MHz, 91%, 477 W, 52 C] | 7140.8 ± 2747 (slow phase) [2895 MHz, 84%, 470 W] | 1.429 |
| pp512 r1 | 10212.9 [2887 MHz, 91%, 478 W, 54 C] | 10036.5 ± 273 [2887 MHz, 84%, 481 W] | 1.018 |
| pp512 r2 | 10234.5 [2887 MHz, 91%, 478 W, 54 C] | 10030.4 ± 249 [2887 MHz, 83%, 476 W] | 1.020 |
| pp4096 r0 | 9262.9 [2887 MHz, 87%, 447 W, 54 C] | 7012.8 ± 2211 (slow phase) [2872 MHz, 81%, 428 W] | 1.321 |
| pp4096 r1 | 9267.1 [2887 MHz, 90%, 449 W, 56 C] | 8994.7 ± 1252 [2872 MHz, 85%, 457 W] | 1.030 |
| pp4096 r2 | 9249.2 [2887 MHz, 92%, 451 W, 56 C] | 9212.3 ± 91 [2872 MHz, 87%, 461 W] | 1.004 |
| tg128 r0-r2 | 207.7, 207.4, 207.7 [2910-2917 MHz, 96%, 387-391 W] | 194.3, 195.1, 191.7 [2917 MHz, 95%, 321-324 W] | 1.063-1.084 |
| tg512 r0-r2 | 208.8, 208.9, 208.9 [2910-2917 MHz, 96%, 387-391 W] | 197.2, 195.0, 195.1 [2917 MHz, 95%, 326-328 W] | 1.059-1.071 |

llama-bench per repetition: pp512 (100) median 10264, p25 10209, p75 10321; pp4096 (20)
median 9267, p25 9228, p75 9336 (one at 3560). Against those medians: pp512 0.995, pp4096
0.999 (both level; were 0.96 and 0.93 this morning), decode 1.06-1.08 ahead (was level).
VRAM above idle: rli 19.9-20.6 GB, llama.cpp 20.1-20.6.

## 2026-12-07: Qwen4-35B-A3B prompts on CUDA: flash attention at head size 256 with the sparse mask (RTX 5090)

At pp4096 (nsys, kernel time per 512-token chunk over the 8 chunks), attention took 5626 us
against llama.cpp's 1150: head size 256 had no flash kernel, so each layer wrote every score
over the context, masked the blocks the indexer dropped in `attn_softmax`, and read them
back. `attn_flash_256` does it in one kernel (`attn_flash`'s steps, 128 of the 256 values a
block, the kept-block bits of its 8 tokens in shared memory). Against main (b13ea45 / 0d65c66),
two rounds each:

| | main | this |
|---|---:|---:|
| Qwen4 pp512 | 10111.3, 10250.0 | 10247.6, 10253.4 |
| Qwen4 pp4096 | 8691.2, 8788.5 | 9190.4, 9214.3 |
| Mistral-7B pp512 | 13927.6, 14083.8 | 13996.7, 14105.9 |
| Mistral-7B pp2048 | 13282.8, 13325.7 | 13342.3, 13388.1 |
| Llama-3.2-1B pp512 | 64426.2, 66902.1 | 64907.5, 66891.7 |
| Llama-3.2-1B pp2048 | 68263.9, 70223.5 | 68774.8, 70379.5 |

Qwen4 pp4096 +5.2% (a first run: 8860.7, 8872.4 -> 9365.5, 9284.4), the rest level. With
`attn_flash` made a template for both, Llama-3.2-1B pp2048 was 3.5% and 5.1% slower
(68308 -> 65947, 71450 -> 67806): the head-256 kernel is kept apart.

## 2026-12-07: Qwen4-35B-A3B prompts on CUDA: one embedding row per token to the GPU (RTX 5090)

A pp512 pass timed by phase with `Instant` (a temporary build, 40 passes a line): 51.5 ms,
44.6 of them waiting on the GPU. The CPU's share, with the GPU idle: the residual streams
(4 copies of each token's embedding, 16 MB) built in 1031 us, copied from pageable memory in
1389, freed in ~700; the session's GPU state created in 1264 and the first checkpoint's buffer
allocated in 524 (once a session; the benchmark makes one a run); the n-gram embedding 572
and its copy 307; the replay walk 300 and the launch 504; the logits read 152.

The CPU now sends one embedding row per token and `hc_spread` makes the streams, the first
launch of the pass (Metal spreads them as it copies them into its buffer). Against main
(1b9ad1f), two rounds:

| | main | this |
|---|---:|---:|
| pp512 | 9766.6, 9769.3 | 10208.9, 10160.5 |
| pp4096 | 8603.7, 8605.9 | 8900.6, 8876.9 |
| tg128 | 207.6, 207.8 | 207.4, 207.6 |
| tg512 | 208.9, 208.9 | 208.9, 208.8 |

pp512 +4.3%, pp4096 +3.3%, decode level.

Against llama.cpp (`q4bench5.py`, b13ea45: alternated, each engine warmed up on the test
before its timed run, 30 s rests; nvidia-smi medians while busy):

| | rli | llama.cpp (mean of its reps) |
|---|---:|---:|
| pp512 r0 | 10175.5 ± 176 [2902 MHz, 91%, 473 W, 53 C] | 7937.0 ± 2457 [2887 MHz, 87%, 422 W, 52 C] |
| pp512 r1 | 10202.9 ± 185 [2887 MHz, 91%, 475 W, 52 C] | 10095.0 ± 1268 [2887 MHz, 87%, 491 W, 54 C] |
| pp512 r2 | 10158.6 ± 155 [2887 MHz, 91%, 477 W, 54 C] | 10066.4 ± 1322 [2887 MHz, 86%, 492 W, 54 C] |
| pp4096 r0 | 8857.2 ± 64 [2887 MHz, 91%, 450 W, 54 C] | 7400.0 ± 1918 [2872 MHz, 89%, 458 W, 55 C] |
| pp4096 r1 | 8867.9 ± 55 [2880 MHz, 88%, 453 W, 57 C] | 7070.0 ± 2176 [2872 MHz, 87%, 455 W, 57 C] |
| pp4096 r2 | 8868.9 ± 38 [2880 MHz, 90%, 454 W, 57 C] | 7293.9 ± 1900 [2872 MHz, 86%, 456 W, 57 C] |

Memory clock 13801 MHz for both; VRAM above idle 20.3-20.6 GB for both. llama-bench is
bimodal here (its spread), so against its fast phase (~10200 pp512, ~9250 pp4096, from its
per-repetition rates in the entries below): pp512 level (1.00), pp4096 0.96 (were 0.96 and
0.93).

## 2026-12-07: Qwen4-35B-A3B decode on CUDA: the next token's walk while this one runs (RTX 5090)

The replay walk (the queueing code compared with the graph, updating the nodes that changed)
took 202 us a token, with the GPU idle. A decoded token's next position is known, so after
launching a token, the next one's walk runs while the GPU works (`Gpu::prepare_graph`; updates
don't touch launches already queued), and the next call launches it as is
(`Gpu::launch_prepared`, keyed by session and position; another walk, a new buffer, a full
cache or a score buffer that must grow walk as before). Against main (4975a54), alternating,
two rounds:

| | main | this |
|---|---:|---:|
| tg128 | 199.5, 174.6 (±37.5, disturbed) | 207.7, 207.2 |
| tg512 | 200.1, 199.9 | 208.9, 208.9 |

+4.2%. Against llama.cpp (`q4bench6.py`: alternated, each engine warmed up on the test before
its timed run, 30 s rests; nvidia-smi medians while busy):

| | rli | llama.cpp | ratio |
|---|---:|---:|---:|
| tg128 r0 | 207.5 [2910 MHz, 96%, 384 W, 49 C] | 188.8 ± 4.8 [2917 MHz, 91%, 313 W, 47 C] | 1.099 |
| tg128 r1 | 207.3 [2910 MHz, 96%, 384 W, 48 C] | 190.6 ± 12.4 [2917 MHz, 95%, 321 W, 48 C] | 1.087 |
| tg128 r2 | 207.5 [2910 MHz, 96%, 382 W, 49 C] | 188.5 ± 16.4 [2917 MHz, 95%, 317 W, 47 C] | 1.101 |
| tg512 r0 | 208.8 [2910 MHz, 95%, 386 W, 50 C] | 191.5 ± 2.0 [2917 MHz, 95%, 322 W, 48 C] | 1.090 |
| tg512 r1 | 208.9 [2917 MHz, 95%, 387 W, 51 C] | 195.0 ± 5.4 [2917 MHz, 95%, 325 W, 49 C] | 1.071 |
| tg512 r2 | 208.9 [2910 MHz, 96%, 390 W, 52 C] | 193.5 ± 7.7 [2917 MHz, 95%, 326 W, 49 C] | 1.080 |

Memory clock 13801 MHz for both; VRAM above idle 19.9-20.0 GB (rli), 20.1-20.5 (llama.cpp).
Decode is 7-10% ahead of llama.cpp (was level, 193 against 193).

## 2026-12-07: Qwen4-35B-A3B decode on CUDA: no thread pool hand-off (RTX 5090)

A decoded token timed by phase with `Instant` (a temporary build, 64 tokens a line), not
under nsys: of 5.15 ms, 4.31 waiting on the GPU, `run_graph` 0.50, and the rest CPU work
with the GPU idle. 80 us of that was `pool().install`: the check that skips it for a pass
wholly on the accelerator compared `a.layers()` with `Model.layers`, which is empty for
Qwen4 (its layers are in `qwen4::Weights`), so every token went to a pool thread and back.
It now compares with `cfg.n_layer`; the logits buffer is also returned rather than copied
into a second one (24 us). Against main (c8fbbf0), alternating, two rounds:

| | main | this |
|---|---:|---:|
| tg128 | 193.4, 193.5 | 198.9, 199.2 |
| tg512 | 194.7, 194.6 | 200.2, 200.2 |

+2.9%. What is left per token (5.02 ms): 202 us in the replay walk (the queueing code run
against the graph, 1295 launches, 52 node updates), 238 in `cuGraphLaunch` (the GPU starts
during it), 38 copying the logits out of page-locked memory, ~85 other CPU work.

## 2026-12-07: Qwen4-35B-A3B decode on CUDA: a token's graph in pieces, which did not gain (RTX 5090)

Under `nsys --cuda-graph-trace=node`, a decoded token (one graph of 1295 launches) took 6.39 ms
with the GPU busy 4.38 (68%), and `cuGraphLaunch` 1.2 ms of CPU; llama.cpp's took 5.79 with
the GPU busy 4.65 (80%), as about 11 smaller graphs. So the token's graph was cut into pieces
of N launches, launched in turn, for the GPU to start on one while the driver took the next
(branch `dec-a1`, `RLI_CUDA_GRAPH_PIECE`). Against main (aef6082), tg128, two rounds:

| | main | N = 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| r1 | 194.0 | 193.8 | 192.2 | 193.4 |
| r2 | 191.6 | 193.5 | 193.5 | 193.5 |

Level. The idle time and launch cost were the profiler's own (node tracing times every node):
without it a token is 5.15 ms, and the launch is not on its critical path. Measure decode gaps
without `--cuda-graph-trace=node`. (The tg64 runs at depth 4096 printed nothing and were not
repeated.)

## 2026-12-07: Qwen4-35B-A3B prompts on CUDA: small GEMMs in parts; three tries that did not gain (RTX 5090)

Nsight on main (7c923fb), a 512-token pass: 46.3 ms against llama.cpp's 43.5, both 98% busy.
Gate and up of the experts 11.4 ms (2 launches a layer, 143 us each) against llama.cpp's 8.6
(one launch, 215 us, its SwiGLU in it); down 4.5 against 5.6; the small BF16 and F32 matmuls
4.9 against 2.6; DeltaNet 3.9 against 3.0; the Q8_0 matmuls level at 9.7.

Kept: a product whose smallest GEMM tiles are fewer than the multiprocessors takes its columns
in parts (one per 64-column step, up to `GEMM_PARTS_WIDE`). The router (256 rows by 2048, 512
tokens) had run as 32 blocks and DeltaNet's beta and alpha (64 rows) as 8, 27 us each.
`bench --gpu-layers 999 --tg 0`, tok/s, alternating over 2 rounds (50 x pp512, 10 x pp4096;
the GEMM and Qwen4 GPU tests pass):

| | pp512 before | after | pp4096 before | after |
|---|---:|---:|---:|---:|
| small GEMMs in parts | 9552, 9563 | 9734, 9832 | 8461, 8486 | 8625, 8625 |

Tried and dropped, each against the build before it:

- The experts' gate, up and SwiGLU as one kernel (`mmk_q4_k_glu16`: 128 rows of each matrix
  and 16 pairs a block, the pairs staged once for both; ncu had our expert kernel at 6 cycles
  an instruction, 20-29% compute, 32-43% DRAM, one block a multiprocessor). With an expert's
  tiles in one block, pp512 9554, 9579 -> 8773, 8734; dealt to two blocks, 9575, 9520 ->
  9173, 9225. Nsight: 345 us a layer against the two launches' 286: at 16 pairs a tile a
  typical expert's weights are read by two blocks. 32 a tile needs more than the 48 KB of
  shared memory a static declaration may take. Branch `pp-b1`.
- DeltaNet's next chunk read into registers while this one computes: pp512 9736, 9832 ->
  9738, 9852 (level).
- DeltaNet's q, k and state split into bf16 pairs once a chunk instead of per product: ncu
  44.3 M -> 37.1 M instructions (llama.cpp's `gdn_single` 31.2 M) and 394 k -> 393 k cycles;
  pp512 9751, 9782 -> 9787, 9743 (level). The kernel waits on its chain of dependent steps:
  0.22 eligible warps a scheduler, 10.7 cycles an instruction, 128 blocks on 170
  multiprocessors. Branch `pp-c3`.

Two more, each against main (7bc1fcb):

- The fused gate, up and SwiGLU kernel with 32 pairs a tile, its 50.7 KB of shared memory
  dynamic (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`), so a typical expert is one
  block: pp512 9414, 9761 -> 9666, 9631 (level in the noise), pp4096 8589, 8619 -> 8379, 8396
  (-2.5%). Branch `pp-d1`.
- DeltaNet with 16 state columns a block (256 blocks, two a multiprocessor, its four products
  of a chunk side by side): pp512 9835, 9744 -> 9822, 9667, pp4096 8629, 8636 -> 8538, 8540
  (-1.1%). Branch `pp-e1`.

Against llama.cpp's fast phase in the entry below (~10200 tok/s pp512, ~9250 pp4096): pp512
~0.96, pp4096 ~0.93, from these numbers (not an alternated run).

## 2026-12-07: Qwen4-35B-A3B prompts on CUDA: shared gate, DeltaNet and router on tensor cores (RTX 5090)

Nsight put a 512-token pass at 58.1 ms against llama.cpp's 43.5, both GPUs 98-99% busy, so the
gap was kernels: `delta_chunks` 302 us a layer (llama.cpp's `gdn_single` 99), the shared
expert's F32 gate on the warp-per-row matmul 109 us a layer, the F32 router on the tiled f32
matmul 54 (llama.cpp's on tensor cores about 8.5). Three changes, each on top of the last:

1. The shared expert's F32 gate takes the tiled f32 matmul, as the router did, its sums zeroed
   in the launch that writes the router's input as f16.
2. `delta_mma`: DeltaNet's prompt chunks on bf16 tensor cores, llama.cpp's schedule. A block of
   8 warps per value head and 32 state columns holds its part of the state in the warps'
   accumulators and takes 16 tokens a step; products split each operand into a bf16 and the
   bf16 of the rest (three `mma` each, close to f32), the triangular solve in f32. Head size 128,
   with the lean kernels; `RLI_CUDA_DELTA_MMA=0` keeps `delta_prep` + `delta_chunks`.
3. From `GEMM_MIN_TOKENS` an F32 router is written out as f16 and runs on the f16 GEMM.

`bench --gpu-layers 999 --tg 0`, tok/s, each step against the one before, alternating over
2 rounds (50 x pp512, 10 x pp4096; `chunked_delta_net_matches_token_by_token` and the CUDA
tests pass at each step):

| | pp512 before | after | pp4096 before | after |
|---|---:|---:|---:|---:|
| 1 | 7846, 7824 | 8349, 8347 | 7117, 7087 | 7502, 7506 |
| 2 | 8470, 8374 | 9388, 9337 | 7496, 7502 | 8324, 8368 |
| 3 | 9398, 9367 | 9571, 9572 | 8365, 8369 | 8488, 8500 |

Step 3's accuracy: last-token logits of three 600-900 token prompts against `--precise`, KL
0.020 / 0.00003 / 0.038 before and 0.037 / 0.00001 / 0.027 after, top-1 unchanged in all.
Tried and dropped: 32 pairs a block for the experts' lean matmul (`mmk_q4_k_id32` where the
64-pair block runs): pp512 8325, 8360 -> 8049, 8103; pp4096 7468, 7485 -> 7159, 7181.

Against llama.cpp 74e7f44 (`q4bench5.py`: each engine warms up on the same test right before
its timed run, alternated, 30 s rests, nvidia-smi every 100 ms):

| | rli tok/s | GPU (SM, util, power, temp) | llama.cpp tok/s | GPU | ratio |
|---|---:|---|---:|---|---:|
| pp512 r0 | 9571 ± 331 | 2895 MHz, 88%, 436 W, 45 C | 7653 ± 2490 | 2895 MHz, 86%, 245 W, 47 C | 1.251 |
| pp512 r1 | 9592 ± 158 | 2895 MHz, 88%, 444 W, 49 C | 7817 ± 2418 | 2895 MHz, 87%, 249 W, 48 C | 1.227 |
| pp512 r2 | 9581 ± 139 | 2895 MHz, 88%, 445 W, 50 C | 7753 ± 2412 | 2895 MHz, 86%, 354 W, 52 C | 1.236 |
| pp4096 r0 | 8495 ± 42 | 2895 MHz, 91%, 427 W, 52 C | 6704 ± 1616 | 2887 MHz, 73%, 241 W, 51 C | 1.267 |
| pp4096 r1 | 8472 ± 51 | 2887 MHz, 89%, 428 W, 55 C | 6036 ± 1272 | 2887 MHz, 71%, 334 W, 53 C | 1.404 |
| pp4096 r2 | 8392 ± 44 | 2880 MHz, 84%, 429 W, 56 C | 7549 ± 1667 | 2872 MHz, 85%, 451 W, 56 C | 1.112 |

llama.cpp's spread is not noise. Its repetitions (`samples_ts`, after a warm-up) run at
10035-10324 tok/s for the first 50 of 100 at pp512, then drop to ~6500 and sink to ~5850 (and
1272-4449 now and then); at pp4096 9110-9403 for 10 of 20, then 5242-6060. Ours stay within
the spread above. Against its fast phase, pp512 is 0.94 and pp4096 0.91 (were ~0.78 and ~1.0
against the averages of colder runs). Peak VRAM: rli 20.34-20.63 GB, llama.cpp 20.53-20.61.
tg128 (same build, `q4bench3.py`) 192.8-193.5 against 189.5-193.4: level, as before.

## 2026-12-07: Qwen4-35B-A3B decode on CUDA: wide matvecs, DeltaNet and top-k kernels (RTX 5090)

Nsight (`--cuda-graph-trace=node`, 128 tokens each) put a decoded token at 6.91 ms against
llama.cpp's 5.49: 5.62 ms of kernels against 4.64, the rest idle. The 260 x 8192 stream-mixing
matvecs (a Q8_0 and a BF16 a layer) took 13.6-14.6 us each where llama.cpp's took 5.1-7.1: 65
blocks of 4 rows on 170 multiprocessors. `delta_net` took 8.6 us a layer (llama.cpp 3.4) and
`moe_topk` 7 (3.2). Three changes, each on top of the last:

1. A matvec of any type takes a block of 8 warps per row (`MATVEC_SB` now has `MATVEC`'s wide
   mode) where 4-row blocks would leave multiprocessors idle.
2. `delta_net`'s lanes take a column and every eighth row, llama.cpp's layout: one 3-step sum
   covers a warp's 4 columns, where each column took two sums over all 32 lanes.
3. `moe_topk` keeps up to 256 experts in registers, one (logit, expert) reduction a pick.

`bench --gpu-layers 999 --pp 0`, tok/s, each step against the one before, alternating over
2 rounds (5 x tg128):

| | before | after |
|---|---:|---:|
| 1 | 155.3, 155.4 | 183.5, 183.0 |
| 2 + 3 | 183.5, 182.9 | 194.0, 192.1 |

Tried and dropped: positions from a device word for a decoded token (about 55 of its 1295 graph
nodes were updated every token). tg128 193.5 against 193.6, so the updates were not the cost;
`cuGraphLaunch` takes ~275 us of CPU a token and queueing the token's launches ~220, with the GPU
idle, which is most of what remains between tokens.

Against llama.cpp 74e7f44 (`q4bench4.py`: alternated, 30 s rests, nvidia-smi every 100 ms):

| | rli tok/s | GPU (SM, util, power, temp) | llama.cpp tok/s | GPU | ratio |
|---|---:|---|---:|---|---:|
| tg128 r0 | 193.4 ± 0.1 | 2910 MHz, 89%, 358 W, 46 C | 190.9 ± 3.4 | 2925 MHz, 93%, 307 W, 44 C | 1.013 |
| tg128 r1 | 193.4 ± 0.1 | 2910 MHz, 89%, 358 W, 46 C | 196.5 ± 0.8 | 2917 MHz, 95%, 315 W, 44 C | 0.984 |
| tg128 r2 | 193.7 ± 0.2 | 2910 MHz, 89%, 360 W, 45 C | 192.2 ± 8.9 | 2917 MHz, 95%, 318 W, 44 C | 1.008 |
| tg64 @ d4096 r0 | 181.2 ± 0.1 | 2895 MHz, 88%, 384 W, 47 C | 171.0 ± 3.3 | 2925 MHz, 92%, 283 W, 44 C | 1.060 |
| tg64 @ d4096 r1 | 181.3 ± 0.1 | 2895 MHz, 90%, 384 W, 47 C | 178.5 ± 6.5 | 2602 MHz, 89%, 158 W, 44 C | 1.016 |
| tg64 @ d4096 r2 | 179.7 ± 2.4 | 2895 MHz, 89%, 380 W, 47 C | 181.6 ± 8.4 | 2542 MHz, 89%, 149 W, 42 C | 0.990 |

Peak VRAM: rli 19.90-20.63 GB, llama.cpp 20.08-20.62. Decode was 0.79-0.83 of llama.cpp and
0.70-0.72 at depth 4096; it is now level at both.

## 2026-12-07: Qwen4-35B-A3B prompts on CUDA: checkpoints, graphs, CPU state (RTX 5090)

At pp512 the GPU was 58-62% busy. Timing a pass's phases on the host found 60 ms of forward
pass and 35 ms of checkpoint after it, with the GPU idle. Three changes, each on top of the last:

1. The CUDA state's checkpoints stay in VRAM: one slab per checkpoint, copied device to device
   (`Gpu::copy`), where each was about 61 synchronous reads to the host. The copies take 0.4 ms.
2. Qwen4's prompt chunks are replayed as graphs keyed by (tokens, rows), from the second time a
   key comes up.
3. The CPU's recurrent state covers only the layers the CPU runs. Every checkpoint had cloned all
   30 DeltaNet layers' state (63 MB) into fresh memory, 35 ms, for layers on the GPU that never
   read it.

`bench --gpu-layers 999`, tok/s, the two builds alternating over 2 rounds (50 x pp512,
10 x pp4096, 3 x tg128):

| | main (83af968) | 1 | 1 | 2 | 2 | 3 |
|---|---:|---:|---:|---:|---:|---:|
| pp512 | 4923, 4959 | 5479, 5503 | 5513, 5488 | 5729, 5710 | 5882, 5800 | 7828, 7789 |
| pp4096 | 6384, 6381 | 6520, 6506 | 6487, 6479 | 6724, 6703 | 6805, 6790 | 7075, 7058 |
| tg128 | 155.3, 155.2 | 154.9 | 154.7, 154.4 | 154.7, 154.8 | 155.3, 153.8 | 155.1, 154.6 |

Each pair of columns is one A/B run, so compare within a run. Step 3 alone is +34% at pp512.
Altogether pp512 4940 -> 7810 (+58%) and pp4096 6380 -> 7070 (+11%).

Against llama.cpp 74e7f44 (`q4bench3.py`: alternated, 30 s rests, nvidia-smi every 100 ms;
100 x pp512, 20 x pp4096, 5 x tg128):

| | rli tok/s | GPU (SM, util, power, temp) | llama.cpp tok/s | GPU | ratio |
|---|---:|---|---:|---|---:|
| pp512 r0 | 7897.9 ± 89.4 | 2895 MHz, 90%, 418 W, 49 C | 5310.1 ± 839.3 | 2400 MHz, 69%, 64 W, 39 C | 1.487 |
| pp512 r1 | 7827.2 ± 112.7 | 2895 MHz, 90%, 419 W, 49 C | 6370.0 ± 524.2 | 2902 MHz, 64%, 338 W, 48 C | 1.229 |
| pp512 r2 | 7842.2 ± 103.6 | 2895 MHz, 88%, 420 W, 50 C | 7109.5 ± 1480.3 | 2910 MHz, 73%, 226 W, 44 C | 1.103 |
| pp4096 r0 | 7063.1 ± 34.1 | 2895 MHz, 94%, 404 W, 50 C | 5898.1 ± 861.1 | 2895 MHz, 62%, 328 W, 49 C | 1.198 |
| pp4096 r1 | 6956.3 ± 35.4 | 2895 MHz, 93%, 401 W, 51 C | 5618.9 ± 599.3 | 2895 MHz, 63%, 235 W, 50 C | 1.238 |
| pp4096 r2 | 6961.4 ± 36.0 | 2895 MHz, 88%, 404 W, 52 C | 5578.8 ± 617.6 | 2902 MHz, 63%, 205 W, 50 C | 1.248 |
| tg128 r0 | 153.6 ± 0.1 | 2917 MHz, 90%, 314 W, 50 C | 184.6 ± 13.0 | 2917 MHz, 93%, 314 W, 49 C | 0.832 |
| tg128 r1 | 155.0 ± 0.1 | 2917 MHz, 91%, 317 W, 48 C | 196.3 ± 0.7 | 2917 MHz, 95%, 320 W, 47 C | 0.789 |
| tg128 r2 | 154.8 ± 0.1 | 2917 MHz, 91%, 316 W, 47 C | 196.3 ± 0.7 | 2917 MHz, 95%, 319 W, 46 C | 0.789 |

Peak VRAM: rli 20.34-20.63 GB, llama.cpp 20.53-20.61. Ours now keeps the GPU 88-94% busy at
about 410 W. llama.cpp's prompt rounds never warmed up in this run: 63-73% busy at 64-338 W,
with a wide spread. In the run before (above) they reached 85% busy and 483 W, pp512 ~10000 and
pp4096 6350-7370. Against those warm figures pp512 is about 0.78 and pp4096 about 1.0.

## 2026-12-07: Qwen4-35B-A3B prompts on CUDA: conv, GEMM parts, chunked DeltaNet, Q8_0 int8 (RTX 5090)

A 512-token prompt's GPU time before (`RLI_CUDA_PROF=1`): the experts' lean Q4_K matmul 25.5%,
`delta_net` 15.9% (its 512 tokens in order), the Q8_0 matrices written out as f16 every chunk
for the f16 GEMM (`dequant Q8_0` 9.5%, `to_f16` 3.5%, most of the GEMM's 19%), the stream
mixing's 260 x 8192 BF16 matrix on the 64x64 tile in 40 blocks (93 us a launch), `conv_silu`
3.6% (a thread per channel, the tokens in order). Four steps, each on top of the last:

1. `conv_silu_rows`: the tokens past the tail, a thread per (token, channel); 171 -> 44 us a layer.
2. `gemm_parts`: up to 32 column parts (of 4+ steps) where 16 can't fill the GPU; that matrix
   takes the 128x128 tile in 28 parts.
3. DeltaNet's chunked form for passes of 32+ tokens: `delta_prep` (a block per value head and
   chunk of 32: decays, the chunk's key and query products, forward substitution) and
   `delta_chunks` (a block per value head and 16 state columns, the chunks in order); 756 -> 444
   us a layer. `chunked_delta_net_matches_token_by_token` checks it against the old kernel.
4. `mmk_q8_0_t*`: `MATMUL_MMK` with Q8_0 weights (a step a row's 4 blocks, no offsets), for
   chunks of 8+ tokens; decode keeps the f32 matvec, expert stacks their kernels.

`bench --gpu-layers 999`, tok/s, alternating (20 x pp512, 5 x pp4096):

| | main (7316afa) | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| pp512 | 3959, 3991 | 4128, 4100 | 4352, 4339 | 4596, 4652 | 4870, 4973 |
| pp4096 | 4854, 4831 | 5054, 5042 | 5355, 5376 | 5839, 5848 | 6386, 6402 |
| tg128 | 155 | | | 154.6 | |

Step 4 on Qwen3-0.6B-Q8_0 (from the f32 matmul at 128 tokens, the f16 GEMM at 512): pp128 8300
-> 35452, 39710; pp512 55429, 55380 -> 77599, 72938. Accuracy, `eval_quant --batch --tokens 512`
on README.md: Qwen3-0.6B KL mean 0.000003 -> 0.0021, top-1 99.8% -> 97.5% (int8 activations,
the level of other dense models); Qwen4 (`--ref-cpu`) KL 0.0073 -> 0.0101, top-1 96.7% -> 98.0%.
`f16_kv_cache_stays_close_to_f32` takes 0.1 on CUDA now: its fixture's Q8_0 matrices moved the
batched logits 0.029-0.046 from f32.

Against llama.cpp 74e7f44 (`q4bench.py`: alternated, 30 s rests, nvidia-smi every 100 ms; 100 x
pp512, 20 x pp4096, 5 x tg128):

| | rli tok/s | GPU (SM, util, power, temp) | llama.cpp tok/s | GPU | ratio |
|---|---:|---|---:|---|---:|
| pp512 r0 | 4955.6 ± 108.9 | 2910 MHz, 61%, 289 W, 49 C | 5446.2 ± 650.8 | 1485 MHz, 58%, 33 W, 42 C | 0.910 |
| pp512 r1 | 4902.7 ± 129.2 | 2910 MHz, 58%, 279 W, 46 C | 10004.8 ± 1249.1 | 2887 MHz, 85%, 483 W, 51 C | 0.490 |
| pp512 r2 | 4885.5 ± 143.5 | 2910 MHz, 62%, 282 W, 47 C | 9932.3 ± 1343.3 | 2895 MHz, 85%, 484 W, 52 C | 0.492 |
| pp4096 r0 | 6383.0 ± 34.3 | 2895 MHz, 88%, 371 W, 50 C | 7367.0 ± 1848.9 | 2887 MHz, 85%, 449 W, 52 C | 0.866 |
| pp4096 r1 | 6403.9 ± 30.6 | 2895 MHz, 87%, 371 W, 51 C | 6346.1 ± 351.8 | 2902 MHz, 53%, 330 W, 49 C | 1.009 |
| pp4096 r2 | 6362.1 ± 37.4 | 2895 MHz, 90%, 373 W, 52 C | 6639.7 ± 1208.7 | 2887 MHz, 77%, 380 W, 52 C | 0.958 |
| tg128 r0 | 155.0 ± 1.1 | 2917 MHz, 91%, 309 W, 49 C | 187.8 ± 3.2 | 2917 MHz, 92%, 313 W, 48 C | 0.825 |
| tg128 r1 | 154.6 ± 0.2 | 2917 MHz, 91%, 316 W, 48 C | 187.8 ± 16.6 | 2917 MHz, 95%, 319 W, 46 C | 0.823 |
| tg128 r2 | 154.9 ± 0.5 | 2917 MHz, 91%, 315 W, 47 C | 194.1 ± 3.3 | 2917 MHz, 95%, 317 W, 45 C | 0.798 |

Peak VRAM: rli 20.33-20.52 GB, llama.cpp 20.53-20.61. llama.cpp's pp512 runs of 20 on earlier
days (5000-6100) caught its GPU at idle clocks, as round 0 here did: warm, it runs ~10000. Ours
keeps the GPU 58-62% busy over a 512-token prompt, at 280 W to its 483: time between kernels,
not their speed, is most of what is left there.

## 2026-12-07: Qwen4-35B-A3B CPU decode: fewer parallel passes, AVX-VNNI row kernel, BF16 dot

Three changes: a decoded token's small loops take `with_min_len` and the matvecs that share an
input run as one `matvecs` pass; the x86 one-row kernel takes `vpdpbusd` for 32-weight formats
(bit-equal to AVX2); BF16 rows are dotted with the weights widened in registers
(`simd::dot_bf16`) instead of dequantized first. CPU-only `bench --gpu-layers 0 --pp 0 --tg 128
--reps 3`, tok/s, main against the branch alternating with 25 s rests, then `llama-bench -dev none
-ngl 0 -t 24 -n 128 -r 5`:

| | main | branch | llama.cpp |
|---|---|---|---|
| PC (Core Ultra 9 285), 16 threads | 15.1, 13.9, 14.0 | 14.7, 15.0, 15.1 | - |
| PC, 24 threads | 15.0, 15.1, 15.2 | 14.9, 14.9, 14.9 | 15.57 ± 1.43, 15.18 ± 1.31, 15.39 ± 1.34 |
| M4, 10 threads | 17.6, 17.6 | 18.5, 18.3 | - |

At 24 threads on the PC 0.97 of llama.cpp, as main was in this run (llama.cpp measured 16.4-16.6
on 2026-12-06): the AVX-VNNI row kernel gained nothing in decode there, which reads weights as
fast as it multiplies them. The first change alone, the run before: 16 threads 14.4, 14.1 ->
14.6, 14.9; 24 threads 15.2, 15.1 -> 15.1, 15.0; llama.cpp 14.15 ± 2.68, 14.50 ± 1.87. 16 threads
stay within 1-3% of 24. M4 with 29 layers on Metal, against llama.cpp `-ngl 29`: pp512 151.3 /
139.16 (round 1 after the build, both low: 84.4 / 133.54), tg128 22.6 / 18.03, 21.4 / 19.00.

## 2026-12-06: Qwen4-35B-A3B CPU prompts: BF16 tiles, AVX-VNNI, 512-token chunks (Core Ultra 9 285)

CPU-only `bench --gpu-layers 0 --threads 24 --pp 512`, tok/s, each step on top of the last:

| step | PC (Core Ultra 9 285, 24 threads) | M4 (10 threads) |
|---|---|---|
| before (BF16 rows converted once per matmul) | 89.0 | 101.0 |
| BF16 matmuls as 4 rows against 3 tokens (`simd::dot_4x3`) | 91.6, 92.5 | 114.2 |
| AVX-VNNI for OFFSET weights (`RLI_AVX_VNNI=0` / on, same session) | 93.3 / 101.6, 91.6 / 101.8 | - |
| AVX-VNNI for SIGNED (Q8_0) weights too | 93.5 / 111.8, 90.7 / 108.0 | - |
| 512-token chunks without an accelerator | 127.7, 118.0 | 119.1-125.3 |

Same session as the last row, alternating with 30 s rests, against `llama-bench -dev none -ngl 0
-t 24` (74e7f44): llama.cpp pp512 133.25 ± 8.16, 134.11 ± 1.18 (ratio 0.96, 0.88); tg64 rli 12.9,
12.5, llama.cpp 16.57, 16.40 (0.78, 0.76; decode was not part of this).

The 256 experts with 8 per token got 4 tokens each from a 128-token chunk, under the x86 block
kernel's 8 (`BLOCK_MIN_TOKENS`), so nearly every expert matmul took the per-row kernel. Chunk
sweep, pp1024 with the threshold at 4 (an experiment): 256 tokens 121.0, 512 123.2, 1024 134.2,
llama.cpp 134.20. The threshold at 2 or 4 gave 3-6% more (pp512, chunks of 128: 8 103.3, 4 109.3,
2 106.6; of 512: 8 128.2, 2 132.7) but applies to every model's x86 matmuls, so it stays at 8
until measured on dense models. 512-token chunks cost 150 MB more peak footprint on the M4 (358
-> 507 MB). With 29 layers on Metal they made pp512 swing between 63 and 109 tok/s, so partial
offload keeps 128; there, against llama.cpp `-ngl 29`: pp512 85.1 / 116.36 (round 1, both low),
150.3 / 137.69 (1.09); tg128 21.5 / 18.08, 21.7 / 19.16.

## 2026-12-06: Qwen4-35B-A3B on the CPU of the RTX 5090 PC (Core Ultra 9 285, 24 threads)

`bench --gpu-layers 0 --threads 24 --pp 512 --tg 64 --reps 2` against `llama-bench -dev none
-ngl 0 -t 24` (74e7f44), alternating with 30 s rests, at eaababd (both BF16 fixes):

| round | rli pp512 | llama.cpp pp512 | ratio | rli tg64 | llama.cpp tg64 | ratio |
|---|---|---|---|---|---|---|
| 1 | 90.1 | 130.79 | 0.69 | 14.4 | 16.11 | 0.89 |
| 2 | 86.2 | 137.14 | 0.63 | 12.8 | 16.57 | 0.77 |

Before the BF16 fixes rli ran pp512 16.2, 18.0 and tg64 9.5, 7.5 here. Not yet profiled.

## 2026-12-06: Qwen4-35B-A3B with BF16 rows converted once per CPU matmul (M4)

The f32 matmul's fallback called `dot_row` per token, converting each BF16 row again for every
token of a chunk (`dot_row` and `dequantize_row` were 18% of a 29-layer Metal prompt's CPU
samples). Rows are now converted once per chunk and summed in `dot_row`'s 64-value chunks
(same values). CPU-only pp256 75.2 -> 101.8 tok/s.

Metal, 29 layers, alternating with llama.cpp (`-ngl 29`), 45 s rests, `--reps 3`:

| round | rli pp512 | llama.cpp pp512 | ratio | rli tg128 | llama.cpp tg128 | ratio |
|---|---|---|---|---|---|---|
| 1 (right after the test suite) | 88.7 | 127.85 | 0.69 | 21.5 | 17.68 | 1.22 |
| 2 | 139.2 | 126.33 | 1.10 | 21.8 | 18.84 | 1.16 |
| 3 | 141.2 | 124.90 | 1.13 | 21.6 | 18.40 | 1.17 |

Round 1 is low the way a run with part of the 30.6 GB model paged out is (the tests ran just
before it, on a 24 GB Mac); rounds 2 and 3 agree.

## 2026-12-06: Qwen4-35B-A3B with BF16 rows dequantized in one loop (M4, Metal, 29 layers)

`dequantize_row` decoded BF16 a value at a time through `dequantize_block`'s match; Qwen4's
stream-mixing matrices are BF16, and that was 60% of a CPU prompt (`sample` on a CPU-only
pp256). Now one loop the compiler vectorizes: CPU-only pp256 14.1 -> 75.2 tok/s.

Metal with 29 layers offloaded (the rest on the CPU, which this model's 30.6 GB needs on a 24 GB
Mac), alternating with llama.cpp (`-ngl 29`) and 45 s rests, `bench --pp 512 --tg 128 --reps 3`:

| | rli before | rli after | llama.cpp | after / llama.cpp |
|---|---|---|---|---|
| pp512 | 23.2, 41.8 | 128.0, 124.9 | 132.45, 132.88 | 0.97, 0.94 |
| tg128 | 11.5, 16.2 | 20.8, 21.5 | 18.06, 19.25 | 1.15, 1.12 |

CPU only (`--gpu-layers 0 --threads 10`; llama.cpp built with `-DGGML_METAL=OFF -DGGML_BLAS=OFF
-DGGML_ACCELERATE=OFF`, `-t 10`), alternating with 30 s rests, pp256 and tg32 (`--reps 2`):
rli pp256 73.7, 78.5 and tg32 16.4, 18.0; llama.cpp pp256 25.75 ± 4.45, 32.28 ± 10.62 and tg32
7.74 ± 3.25, 5.14 ± 0.49. The model is larger than this Mac's memory, so both page from disk.

llama.cpp runs the CPU layers' prompt matmuls on the GPU too (op offload; `-nopo 1` gave it
pp512 66.2). 40 layers on Metal run out of GPU memory in a prompt here; 33 layers decode at the
same speed (20.6) and run prompts slower (95.0).

## 2026-12-06: Qwen4's BF16 stream-mixing and DeltaNet gate matrices on the f16 GEMM (RTX 5090)

Qwen4's BF16 matrices ran on the f32 matmul in prompts: 21% of a 4096-token prompt's GPU time,
nearly all of it `hc_ffn` down and up (260 x 8192 and 8192 x 256, 40 layers, 175 GFLOP a
512-token chunk). They now take the f16 GEMM like the quantized ones (`dequant_bf16` existed);
the indexer's projections stay on f32, since they pick the blocks sparse attention keeps and
the check below (512 tokens) never reaches sparse attention. A matrix larger than the GEMM's
weight scratch now stays off the GEMM: the output head, which a pass of 129+ logit rows
reached and failed an assertion on.

Accuracy: `eval_quant --batch --ref-cpu --tokens 512` on README.md (the int8 side as one
prompt, all 40 layers on the GPU; the f32 reference on the CPU): before 3 runs KL mean
0.0075-0.0083, top-1 97.1-97.7%; after 0.0078 and 0.0071, top-1 97.3% and 96.9%; per site
alone (`hc`, `ix`, `ba`) 0.0076, 0.0071, 0.0079. Batched prompts aren't reproducible run to
run, so one logit row's KL (0.0034-0.0117 for one setting) can't tell these apart.

`bench --gpu-layers 999`, tok/s, two runs each: pp512 3525-3554 -> 3973, 3958; pp4096
4216-4252 -> 4839, 4834 (llama.cpp 74e7f44: 5069-6117 and 5257-5456 in this session's runs
with the indexer on the GEMM too, where rli ran 3695-4007 and 4804-4845).

## 2026-12-06: Qwen4's sparse attention on the decode and tensor-core kernels (RTX 5090)

At depth 4096 a decoded token spent 147 us a layer on attention (`attention_sparse` 98,
`attention_merge` 11, `index_scores` 23, `index_topk` 15) against 15 at depth 0, which was the
whole drop from 155 to 130 tok/s; over a 4096-token prompt `attention_sparse` was 47% of the GPU
time (25 ms a layer and chunk, ~0.7 TFLOPS). It took a block per query head (16 sharing 2 KV
heads, so every key read 8 times) and a thread per position reading its key one float at a time.

1. One query: `attention_part` (dense decode's kernel: a KV head and 32 positions a block, the
   query heads that share it scored together) with the kept blocks as its positions.
2. Several: the tiled tensor-core products over every position, `attn_softmax` giving the
   positions outside a token's kept blocks no weight. Qwen4's head size is 256, which those
   kernels didn't take (its dense chunks ran the general `attention` too): `attn_scores_h256`
   stages twice the tile, `attn_pv_h` takes 128 values a block. At 4096 positions half the
   scores are computed for nothing; past ~16k a kernel over the kept blocks alone would win.

Token by token (`--precise --per-token`) on ~3000 tokens of CLAUDE.md, past where attention turns
sparse: max |logit - CPU| 1.04 before (summation order, amplified), 0.0019 after; top-5 the CPU's.
Batched without `precise`: 2.21 before (top-1 220, the CPU's second), 0.93 after (top-1 the
CPU's). `sparse_attention_matches_reference` checks both paths against a CPU reference.

`bench --gpu-layers 999`, tok/s:

| | before (e5b9c53) | step 1 | step 2 |
|---|---:|---:|---:|
| tg128 | 153.1-156.1 | 155.1 | 155.2-155.6 |
| tg128 at depth 4096 | 128.6-132.9 | 141.7, 146.0 | 143.6, 145.9 |
| pp512 | 3334 | | 3525-3554 |
| pp4096 | 2008 | | 4216-4252 |

Against llama.cpp 74e7f44 (`q4bench.py`: alternated, 30 s rests, nvidia-smi every 100 ms; the
prompt rows rerun with 100 x pp512 and 20 x pp4096 a run and three rounds, since 20 x pp512 runs
gave llama.cpp 4685 and 9220 tok/s in two rounds):

| | rli tok/s | GPU (SM, util, power, temp) | llama.cpp tok/s | GPU | ratio |
|---|---:|---|---:|---|---:|
| pp512 r0 | 3539.8 ± 69.3 | 2902 MHz, 71%, 321 W, 49 C | 6573.8 ± 1885.6 | 2895 MHz, 69%, 344 W, 50 C | 0.538 |
| pp512 r1 | 3549.1 ± 72.9 | 2906 MHz, 70%, 326 W, 50 C | 5755.2 ± 892.8 | 2902 MHz, 52%, 256 W, 48 C | 0.617 |
| pp512 r2 | 3524.6 ± 74.3 | 2902 MHz, 57%, 324 W, 51 C | 5762.5 ± 841.4 | 2902 MHz, 66%, 256 W, 49 C | 0.612 |
| pp4096 r0 | 4215.6 ± 21.4 | 2884 MHz, 93%, 391 W, 54 C | 5585.1 ± 441.2 | 2895 MHz, 63%, 329 W, 54 C | 0.755 |
| pp4096 r1 | 4234.7 ± 14.4 | 2887 MHz, 93%, 394 W, 56 C | 5454.6 ± 346.7 | 2887 MHz, 56%, 197 W, 51 C | 0.776 |
| pp4096 r2 | 4240.0 ± 13.9 | 2887 MHz, 90%, 394 W, 56 C | 5640.8 ± 280.4 | 2887 MHz, 58%, 321 W, 54 C | 0.752 |
| tg128 r0 | 155.6 ± 0.4 | 2917 MHz, 91%, 312 W, 48 C | 190.6 ± 9.8 | 2917 MHz, 95%, 318 W, 47 C | 0.816 |
| tg128 r1 | 155.2 ± 0.4 | 2917 MHz, 91%, 316 W, 47 C | 193.4 ± 4.6 | 2917 MHz, 96%, 320 W, 46 C | 0.802 |
| d4096 r0 | 145.9 ± 2.4 | 2895 MHz, 92%, 349 W, 49 C | 184.3 ± 2.2 | 2917 MHz, 95%, 293 W, 48 C | 0.792 |
| d4096 r1 | 143.6 ± 5.3 | 2895 MHz, 92%, 355 W, 49 C | 191.1 ± 3.2 | 2917 MHz, 97%, 280 W, 48 C | 0.751 |

Peak VRAM: rli 19.90-20.52 GB, llama.cpp 20.08-20.62. llama.cpp's pp512 still spreads by
±840-1890 within a run, so its ratio there is rough. A 4096-token prompt's GPU time is now
BF16 matrices 21%, the MoE experts 14%, DeltaNet 13%; attention ~3%.

## 2026-12-06: Qwen4's decode as a CUDA graph (RTX 5090, Windows)

A Qwen4 token is ~1500 launches (40 layers of stream mixing, DeltaNet or attention, MoE), and
under WDDM each costs 8-10 us to queue: the GPU was 68% busy in decode. A one-token pass is
now captured as a graph and replayed (`Gpu::run_graph`; a slot each for passes with and
without logits), the attention layers' positions updated in it each token (about 9 nodes a
layer). The indexer pools its last complete block again on tokens that complete none, so a
token's launches stay alike. `bench --pp 0 --tg 128 --gpu-layers 999`, tok/s:

| | before (b82c419) | after |
|---|---:|---:|
| tg128 | 89.3, 90.1 | 156.0, 156.2 |
| tg128 at depth 4096 | 79.5, 80.5 (5d) | 130.2 ± 7.3 |

Token by token, `dump_logits --precise` on ~450 tokens is bit-identical to the pass without the
graph. Against llama.cpp 74e7f44 (`q4bench.py`'s decode rows: alternated, 30 s rests, nvidia-smi
every 100 ms, median of the samples at 50%+ utilisation, peak VRAM over idle):

| | rli tok/s | GPU (SM, util, power, temp) | llama.cpp tok/s | GPU | ratio |
|---|---:|---|---:|---|---:|
| tg128 r0 | 154.4 ± 0.9 | 2917 MHz, 90%, 319 W, 49 C | 186.5 ± 5.1 | 2917 MHz, 90%, 306 W, 48 C | 0.828 |
| tg128 r1 | 153.1 ± 2.4 | 2917 MHz, 90%, 311 W, 47 C | 192.5 ± 5.9 | 2917 MHz, 95%, 320 W, 47 C | 0.795 |
| d4096 r0 | 128.6 ± 5.7 | 2910 MHz, 98%, 386 W, 50 C | 179.5 ± 1.3 | 2921 MHz, 88%, 279 W, 49 C | 0.716 |
| d4096 r1 | 132.9 ± 0.5 | 2895 MHz, 97%, 401 W, 52 C | 188.9 ± 4.7 | 2917 MHz, 95%, 263 W, 50 C | 0.703 |

Peak VRAM: rli 19.90 GB (20.49 at depth 4096), llama.cpp 20.08 (20.62). A first run of the same
script had Ollama running on the PC: llama.cpp read 57-61 W at 2400 MHz and ran 178-184 tok/s,
so it was rerun with Ollama closed (above). At depth 4096 rli draws 386-401 W against
llama.cpp's 263-279: the gap there is GPU work (attention over the context), not launches.

## 2026-12-06: an int8 matvec for Q8_0 (RTX 5090, Qwen4-35B-A3B; dropped)

`mvq_q8_0` (a warp per row, 8 weights a lane in 2-byte reads, 4 super-blocks of 8 blocks a
step, through `MATVEC_Q`) for Qwen4's Q8_0 matrices in chunks under 8 tokens. Correct
(`matmul_q_matches_f32_matmul` with Q8_0 cases, with and without `RLI_CUDA_NO_MMA`; decode
`eval_quant` KL 0.0114, top-1 96.5%), but decode went from 89.3/90.1 to 85.2/85.3 tok/s (pp512
unchanged). Timed alone, a launch was 18.1 us against the f32 matvec's 17.6: these matrices
are small (512 to 12288 rows of 2048), so a launch costs about the same whatever runs in it,
and the activations' quantizing added ~240 `quant_x` launches a token. Qwen4's decode is
launches (~1500 a token, the GPU 68% busy), not any one kernel.

## 2026-12-06: Qwen4's prompt matrices on the f16 GEMM (RTX 5090, CUDA)

Qwen4's forward pass cut every prompt into the CPU's 128-token chunks even with every layer on
the GPU, one short of the f16 GEMM's 129 (`GEMM_MIN_TOKENS`), so its 304 Q8_0 matrices, which
have no int8 kernel, ran as f32 matmuls (52% of a prompt). Now the chunks are the GPU's (512),
`mm_each` sends each quantized matrix of a group to the GEMM where a BF16 one beside it used to
keep the whole group in f32, and the shared expert takes the paths every other matrix does
(it was f32 since the first int8 kernels). `bench --gpu-layers 999`, two runs each, tok/s:

| | before (898bf6e) | after |
|---|---:|---:|
| pp512 | 1314.7, 1308.9 | 3358.2, 3309.4 |
| pp4096 | 1044.6, 1044.3 | 2008.9, 2006.2 |
| tg128 | 90.6, 90.0 | 89.3, 90.1 |

llama.cpp on the same day's runs: pp512 4581-5264, pp4096 4826-5812. `RLI_CUDA_PROF=1` over 512
tokens now: f32 BF16 20% (the FFN stream mix, beta/alpha and the indexer keep f32 activations),
the experts' lean matmuls 14%, `delta_net` 13%, f16 GEMMs 16%, attention 7%. Accuracy: a
~450-token prompt with every layer on the GPU, default mode, against the CPU's `--precise`: KL
0.0042, max 1.24, top 5 the same (the CPU's own int8 path: KL 0.045, its top 5 reordered).

## 2026-12-06: DeltaNet's state in registers on CUDA (RTX 5090, Qwen4-35B-A3B)

`delta_net` ran a block per value head (32 blocks), each thread a state column read from and
written to memory every token. Now a warp takes four columns of a head with their state in
registers (columns update independently, so 1024 warps share nothing), and the norm over the
head is a launch of its own (`delta_norm`). `bench --gpu-layers 999`, two runs each, tok/s:

| | before (adf0463) | after |
|---|---:|---:|
| pp512 | 801.9, 789.4 | 1314.7, 1308.9 |
| pp4096 | 691.4, 689.4 | 1044.6, 1044.3 |
| tg128 | 87.9, 87.3 | 90.6, 90.0 |

`RLI_CUDA_PROF=1` over a 512-token prompt: `delta_net` 2248 us a layer -> 150 (43% of the
prompt -> 4%); the f32 Q8_0 matmuls are now 52%. GPU at 2.9 GHz as before.
`dump_logits --precise` token by token against the CPU: 1.1e-5 at ~35 tokens, 0.0019 at ~450,
1.04 at 3175 (was 1.2e-4: the old kernel summed each column in the CPU's order, and Qwen4
amplifies a change of order: two batched runs of that prompt, whose f32 matmuls add their parts
in no fixed order, land 1.04 apart); top 5 the same throughout.

## 2026-12-05: Qwen4-35B-A3B on CUDA, first support (RTX 5090, Windows)

Qwen4-35B-A3B Q4_K_M at adf0463, every layer on the GPU (20.8 GB of weights; the n-gram table
stays on the CPU); llama.cpp at 74e7f44 (its Qwen4 support), `-ngl 99`. `bench <model> --pp P
--tg T --depth D --reps R --gpu-layers 999` and `llama-bench -m <model> -ngl 99 -p P -n T -d D -r R`,
alternated twice with 30 s rests, tok/s; nvidia-smi sampled every 100 ms during each run (median
of the busy samples: SM clock, utilization, power) and the peak VRAM used above idle:

| | rli | llama.cpp | ratio | rli GPU | llama.cpp GPU |
|---|---:|---:|---:|---|---|
| pp512 | 801.9, 789.4 | 4581, 5264 | 0.15-0.18 | 2917 MHz 97% 290 W | 2415 MHz 52-56% 58-63 W |
| pp4096 | 691.4, 689.4 | 4826, 5812 | 0.12-0.14 | 2902 MHz 97-99% 330 W | 2900 MHz 54% 290-320 W |
| tg128 | 87.9, 87.3 | 191.8, 196.0 | 0.45 | 2917 MHz 68% 226 W | 2917 MHz 93-95% 320 W |
| tg128 at depth 4096 | 79.5, 80.5 | 188.2, 191.7 | 0.42 | 2900 MHz 97% 330 W | 2910 MHz 94-96% 315-330 W |
| peak VRAM above idle | 19.9-20.2 GB | 19.8-20.6 GB | | | |

At about 3B active parameters (6 GFLOP a token), our pp512 is ~4.8 TFLOPS and llama.cpp's ~30;
decode ~0.5 and ~1.2. The depth rows' GPU samples include the 4096-token prefill. Memory clock 13801 MHz throughout. Where ours goes (`RLI_CUDA_PROF=1`,
every launch timed alone):

- **pp512**: `delta_net` 43% (2.25 ms a layer: a block per value head, 32 blocks, stepping
  through the tokens in turn), f32 matmuls of Q8_0 weights 33% and of BF16 7%; the experts' lean
  matmuls 6%, attention 1.6%. CUDA has int8 kernels for Q4_K and Q6_K only, and `mm_each`
  sends a group of matrices to the f16 GEMM only when none of them is F32/BF16, so Qwen4's Q8_0
  projections (304 tensors: attention, DeltaNet, indexer, n-gram) run in f32.
- **Decode**: about 1500 launches a token (40 layers of stream mixing, DeltaNet, MoE), Q8_0 and
  BF16 as f32 matvecs (43% between them); no CUDA graph, so under WDDM the launches themselves
  are much of a token. llama.cpp keeps the GPU 95% busy, we 68%.

**Accuracy.** `dump_logits --precise` on a 3175-token prompt (past the 2048 positions the
indexer keeps, so sparse attention and, token by token, its split-and-merge decode) against
the CPU: token by token 1.2e-4, batched 0.027, top 5 the same (Metal's batched gap at that
length was 0.2-0.6). `eval_quant --tokens 256` on README text with 20 GPU layers (it holds two
copies of the model): decode KL mean 0.0113, max 0.45, top-1 95.3%, perplexity -0.5%; prompts
(`--batch`) KL 0.0069, max 0.10, top-1 95.7%, perplexity -1.1%: the CPU's int8 level (0.0119,
96.5%), since the experts take the int8 kernels.

## 2026-12-05: Qwen4-35B-A3B on Metal, first support (M4, 24 GB)

Qwen4-35B-A3B Q4_K_M (three files, 21 GB of weights plus the
11.5 GB n-gram table, of which a token reads 16 rows) at 9b0a578; llama.cpp at 74e7f44 (its Qwen4
support), Metal on, BLAS and Accelerate off. The model is larger than Metal's working set here
(19.1 GB), so both offload 29 of 40 layers and run the rest on the CPU. `bench <model> --pp 512
--tg 128 --reps 3 --gpu-layers 29` and `llama-bench -m <model> -p 512 -n 128 -ngl 29 -r 3`,
alternated twice with 45 s rests, tok/s; peak memory footprint from `/usr/bin/time -l` (the mapped
weights are not in it):

| | rli | llama.cpp |
|---|---:|---:|
| pp512 | 16.3 ± 1.1, 16.6 ± 0.6 | 24.8 ± 6.2, 35.1 ± 8.9 |
| tg128 | 7.7 ± 0.7, 7.1 ± 1.2 | 5.6 ± 1.1, 6.9 ± 2.0 |
| peak memory footprint | 0.64 GB | 6.4 GB |

Decode is ahead; prompts are 1.5-2.1x behind (our CPU alone: pp512 10.0 ± 3.9). Both swing
with memory pressure on a model that doesn't fit, and this Mac had other apps open.

**How many layers.** Decode by GPU layers, 64 tokens warm, and what the run paged in from disk:
24 layers 9.9 tok/s (1.7 GB), 26 9.8 (1.7 GB), 28 10.6 (1.2 GB), 29 9.3 (1.9 GB), 30 8.1
(3.3 GB), 32 2.9 (12.8 GB), 35 1.7 (23.1 GB); the CPU alone 4.1. The GPU holds its layers'
every expert resident (0.51 GB a layer), the CPU's layers only those tokens pick, from the page
cache; past about 28 layers that cache is too small and the CPU's experts are read from disk
again and again. The fit used to fill the working set (35 layers); it now counts half the
CPU's weights against it when the model exceeds it (29). Qwen3-30B-A3B (within the working
set) keeps 47 of 48: 34.8 tok/s, 46 layers 29.4, and all 48 39.1, which the 1 GB margin keeps
it from by default.

**Accuracy.** `dump_logits --precise` on a 29-token prompt against `ref_forward_qwen4.py`: CPU
2.0e-5, Metal (28 layers) 4.0e-5 batched and 1e-5 token by token, top 5 the same.
`eval_quant --tokens 256` on README text: CPU int8 KL mean 0.0119, max 0.38, top-1 96.5%,
perplexity +0.22%; Metal (28 layers) decode KL 0.0006, top-1 100%; prompts (`--batch`) KL
0.0028, top-1 98.4%, perplexity +1.3%. Without `--precise`, llama.cpp's CPU is 1.78 from the f32
reference on that prompt (its top two swapped), our CPU 1.55, our Metal 1.16. Qwen4 amplifies
rounding: at 1959 and 4585 tokens Metal's batched prompts land 0.63 and 0.28 from the CPU
under `--precise` (top 5 the same), where Qwen3-30B-A3B lands 0.045 at 1933. The 32- and
64-token f32 matmul tiles round about 10x more than matvecs (2e-6 of the largest output
against 3e-7, every weight type); with the Q8_0 matmuls run as matvecs, a 223-token prompt on 4
GPU layers went from 9e-4 to 1.1e-4,
and the gap comes and goes with prompt length, as flipped near-ties do. The tiny fixture with a
longer context stays within 2e-5 of the CPU up to 7904 tokens, batched and token by token.

## 2026-11-28: thread scaling on x86 (Xeon Platinum 8562Y+, VMware VM)

The first x86 thread scaling: CI runners have 2 vCPUs. A UAT VM with 8 vCPUs (one thread a core
as the guest sees it) of a Xeon Platinum 8562Y+ (Emerald Rapids: AVX-512 VNNI and AMX), one
socket, 16 GB, shared with other services; its endpoint agent keeps one core busy. Qwen3-8B
Q4_K_M (Qwen's file), the Docker `bench` target at 42f6e8f,
`rli-bench <model> --pp 256 --tg 64 --reps 3 --threads T`, run in that order, tok/s:

| threads | pp256 | x | tg64 | x | weights read in decode |
|---:|---:|---:|---:|---:|---:|
| 1 | 15.4 ± 0.4 | 1.0 | 2.2 ± 0.0 | 1.0 | 11 GB/s |
| 2 | 28.6 ± 0.5 | 1.9 | 4.3 ± 0.0 | 2.0 | 22 GB/s |
| 4 | 55.4 ± 0.3 | 3.6 | 7.9 ± 0.0 | 3.6 | 40 GB/s |
| 6 | 74.2 ± 0.4 | 4.8 | 10.5 ± 0.2 | 4.8 | 53 GB/s |
| 8 | 77.1 ± 1.7 | 5.0 | 10.1 ± 0.3 | 4.6 | 51 GB/s |

Both scale close to linearly to 4 threads and flatten at 6; 8 adds nothing (the agent's core,
and decode near the VM's memory bandwidth). One thread reads weights at the 10 GB/s the Xeon
8573C runner gave on Llama-3.2-1B. At 6 threads a 32-token prompt ran 49.4 ± 2.2 tok/s (a pass's
fixed costs, such as the output head, spread over fewer tokens); the
server's chat page saw 38 tok/s on a 21-token prompt.

**AMX is slower here.** `--pp 256 --tg 0 --reps 3 --threads 6`, AMX (default) and `RLI_AMX=0`
(the AVX-512 VNNI kernel) alternated five times with 5 s rests: AMX 73.8, 70.2, 72.7, 73.1, 70.7
(mean 72.1); VNNI 82.1, 81.4, 81.0, 79.4, 79.1 (mean 80.6). VNNI won every round, by 11.8% on the
means, where AMX was 5% ahead on the Xeon 6975P-C (Granite Rapids, bare runner). Not yet known
whether it is this CPU generation (Emerald Rapids) or AMX under VMware; decode doesn't use AMX.

## 2026-11-22: CPU MoE experts and MLA heads side by side (Core Ultra 9 285, Windows)

A CPU prompt ran each used expert's matmuls, and each MLA head's `k_b` / `v_b`, as a parallel
pass of its own: too small to keep 24 threads busy (`sample` on the M4: ~40% of a V2-Lite prompt
in the pool's waiting). Now the used experts run side by side (`par_iter`, with the ungated
shared expert beside them through `rayon::join`), as do the heads; results are summed in the
same order, so outputs are unchanged (`--precise` V2-Lite 3.96e-5 from `ref_forward.py`, as
before). `bench --pp 128 --tg 0 --reps 3 --gpu-layers 0` alternating with `llama-bench -ngl 0
-dev none -nopo 1 -p 128 -n 0 -r 3` (v0.9.0), 30 s rests, two rounds, tok/s:

| | before | after | llama.cpp |
|---|---:|---:|---:|
| DeepSeek-V2-Lite Q4_K_M pp128 | 117.1 | 214.0, 210.4 | 198.7 ± 57.4, 235.9 ± 8.0 |
| Qwen3-30B-A3B Q4_K_M pp128 | 95.1, 92.9 | 199.0, 194.2 | |

V2-Lite prompts of 128 tokens went from ~0.6x llama.cpp to 0.9-1.07x. Longer ones did not
close as far: in a later run (same setup, `--pp 512 --tg 64 --reps 2`, two rounds) pp512 was
158.9, 162.1 against llama.cpp's 258.3, 260.4 (0.62x) and tg64 31.6, 31.8 against 37.4, 37.5
(0.85x); `tg32 --depth 1024` 27.7, 27.8 against 32.8, 33.0 (0.84x). `sample` of pp512 on the
M4 puts ~60% of the time in the int8 matmul kernel (`qdot::neon::dot_block`), ~19% waiting,
~12% in attention (`dot_f16_rows`, `weighted_rows_f16`) and 5% in the F32 `k_b` dots: the rest
of the gap is the CPU matmul kernels every model shares, not DeepSeek's code.

**Tried and dropped: MLA attention by position span for all heads at once.** Jobs of all of a
token's heads over 32 positions (scores) or 32 latent dims (values), so each cached row is read
once for the 16 heads, and a decoded token has more than 16 jobs. Slower on every measure (same
runs as above): `tg32 --depth 1024` 27.7, 27.8 -> 25.6, 25.8; pp512 158.9, 162.1 -> 146.1,
143.2; tg64 31.6, 31.8 -> 30.8, 30.9.

## 2026-11-22: DeepSeek cache rows and query rotation in one launch on CUDA (RTX 5090)

`mla_rows` writes the cache rows (rotated key dims, normed latent) and the queries' rotated
dims in one launch where copies, a strided norm and two ropes took five, and the attention
norm quantizes the input `kv_a` and the queries share. V2-Lite Q4_K_M: tg128 347.2 -> 370.0,
369.5 tok/s (0.95x llama.cpp's 390); pp64 4693 -> 4778, pp512 14079 -> 14187. Logits:
`--precise` 1.2e-5 batched, 8.8e-6 per token (13 tokens), 1.4e-5 (40 tokens), top 5
identical; default KL 0.0002 / 0.0001 / 0.0043 (CPU int8 on 40 tokens: 0.0063).

## 2026-11-22: DeepSeek heads in one launch on CUDA (RTX 5090, Windows)

`head_matmuls` ran a launch per head (and for int8 heads a quantize and a zeroing per head):
about 1700 launches a 512-token pass of V2-Lite. Now F32 heads (`k_b`) are one
`matmul_f32_add_heads` and Q4_K heads (`v_b`) one `matmul_q_id` grouped by head. V2-Lite
Q4_K_M, two runs each, tok/s: pp64 3888, 3890 -> 4693, 4699 (+21%); pp512 13287, 13278 ->
14079, 14064 (+6%); tg128 346.7 -> 347.2 (decode doesn't take this path). Logits against
`ref_forward.py` on a 40-token prompt (which reaches the tiled F32 path, from 16 tokens):
`--precise` 1.9e-5, top 5 identical; default KL 0.0020 (CPU int8: 0.0063).

## 2026-11-22: DeepSeek latent attention kernel on CUDA (RTX 5090, Windows)

`attention_mla` in place of the general attention kernel over 576-dim heads, and the
`k_b` heads of old files (F32) through `matmul_f32_tiled`. V2-Lite Q4_K_M, steps one after
another (best of two runs, tok/s; d2048 is `--depth 2048`):

| step | pp64 | pp512 | tg128 | tg64 @ d2048 |
|---|---|---|---|---|
| before (37e6c13) | 3170 | 5270 | 355 | 69 |
| `attention_mla` for prompts (K staged 64 dims at a time) | 3120 | 9640 | 355 | 69 |
| tiled f32 matmul for F32 heads | 3780 | 10890 | | |
| one token split into 32-position parts, merged | | | 290 | 260 |
| keys in registers, a slice a thread, next step read ahead | 3910 | 13280 | 347 | 308 |
| no split under 128 positions (dropped) | | | 316 | |

Final, alternated with llama.cpp (cd959bae9) with 30 s rests, two rounds (2925-2932 MHz SM,
13801-14001 MHz memory, 92-168 W, 42-43 C):

| test | rli | llama.cpp | ratio |
|---|---|---|---|
| pp64 | 3888, 3890 | 5257, 5303 | 0.74 |
| pp512 | 13287, 13278 | 17194, 17248 | 0.77 |
| tg128 | 346.7, 346.5 | 389.5, 390.2 | 0.89 |
| tg64 @ d2048 | 308.3, 308.6 | 219.8, 219.8 | 1.40 |

Logits on the 13-token prompt against `ref_forward.py`: `--precise` 1.1e-5 batched, 1.2e-5
per token, top 5 identical; default KL 0.00001 both ways. `attention_mla_matches_attention`
(rli-core) checks the kernel against the general one, a chunk of 13 tokens and one token
split, to 1e-5. Under `RLI_CUDA_PROF=1` a 512-token prompt's attention went from 120 ms to
32 ms (prompt kernel before the register rewrite); short decode is 0.89x llama.cpp, the rest
of it outside attention.

## 2026-11-22: DeepSeek V2-Lite on CUDA, first support (RTX 5090, Windows)

DeepSeek-V2-Lite-Chat Q4_K_M, every layer offloaded. `dump_logits ... --gpu-layers=99` on the
13-token prompt of the CPU section against `ref_forward.py`: `--precise` max |logit diff|
1.3e-5 batched, 1.5e-5 per token; default 1.10 batched, 0.84 per token (the CPU's int8: 0.75),
KL from the reference 0.0003 batched and 0.00003 per token (CPU int8 0.00047); top 5 identical
under `precise`, top 1 in all. `deepseek_on_gpu_matches_reference_logits` (both tiny
fixtures, 3 and 1 layers, batched and per token) and the whole suite pass with
`--features rli-models/cuda`.

`RLI_CUDA_PROF=1`, one 512-token prompt (graphs off, so slower than the table below):

| step | pp512 tok/s | where the time went |
|---|---|---|
| first version: `k_b` / `v_b` as one id matvec over (token, head) pairs | 1956 | `v_b`/expert f32 id matvecs 59%, attention 23% |
| a matmul per head from 8 tokens (`head_matmuls`) | 1942 | the 59% was the experts' Q8_0/Q5_0 down (5.8 ms a layer) |
| `gemm_q8_0_id` / `gemm_q5_0_id` (f16, grouped by expert) | 4226 | attention 51% (the general kernel over 576-dim heads) |

Against llama.cpp (build cd959bae9, `llama-bench -ngl 99`), alternated with 30 s rests, two
rounds (2925-2932 MHz SM, 13801-14001 MHz memory, 87-138 W, 42-44 C after each run):

| test | rli | llama.cpp | ratio |
|---|---|---|---|
| pp64 | 3174, 3163 | 5297, 5280 | 0.60 |
| pp512 | 5270, 5271 | 17233, 17188 | 0.31 |
| tg128 | 355.4, 352.7 | 390.5, 389.8 | 0.91 |

Before the two changes pp64 was 2125 and pp512 2007 (graphs on). What is left of the prompt
gap is mostly attention: a CUDA kernel for latent attention, as Metal's `attention_mla`, is
next.

Types without the lean kernels now take the f16 GEMM from 129 tokens on this GPU (they ran
the f32 matmul): Qwen3-0.6B-Q8_0 pp512 10175, 10199 -> 53555, 53007 tok/s (alternated against
the previous build), KL from `precise` on a 215-token prompt 0.000004 -> 0.00001.
Qwen3-30B-A3B pp512 level (13317, 13311 -> 13458, 13394).

## 2026-11-22: DeepSeek V2-Lite on Metal, first support

DeepSeek-V2-Lite-Chat Q4_K_M on the M4, every layer offloaded. `dump_logits ... --gpu-layers=27`
on the 13-token prompt of the CPU section against `ref_forward.py`: `--precise` max |logit diff|
1.7e-5 batched, 2.4e-5 per token (13 of 27 layers: 3.8e-5); default (f16 cache, half tiles)
0.0073 batched, 0.0093 per token; top 5 identical in all. `moe_reference`'s
`deepseek_on_metal_matches_reference_logits` runs both tiny fixtures with 3 and 1 layers.

`bench --pp 512 --tg 128 --reps 3 --gpu-layers 999` against `llama-bench -ngl 99 -p 512 -n 128
-r 3` (llama.cpp v0.9.0, cd959ba), alternating with 35 s rests, two rounds:

| | rli | llama.cpp | ratio |
|---|---:|---:|---:|
| pp512 | 227.3, 223.8 | 523.9, 526.3 | 0.43 |
| tg128 | 42.7, 42.7 | 52.1, 52.1 | 0.82 |

Attention runs the decode kernel one query row at a time (its head is the 576-wide cache row),
and each head's `k_b` and `v_b` is a matmul of its own; prompts are where that costs.

**Prompt attention on the matrix units (`attention_mla`).** `RLI_METAL_PROF=1
RLI_METAL_PROF_REPEAT=4` on pp512 put 62% of the prompt in `attention_part_f16` (26626
dispatches of 125 us: a query row each, every one reading the cache rows again), 22% in the Q4_K
tiles. The new kernel takes 8 heads of a token per threadgroup, so a key is read once for 8
query rows, and splits the 512 value dims over four simdgroups. Its f32 path is 7.8e-8 from a
CPU softmax (`metal_attention_mla_matches_cpu`). Half queries alone: pp512 492.9 tok/s but
logits 0.72 from the reference (top 4 and 5 swapped); each query split into two halves: 0.0088,
top 5 identical, 473.5. Against llama.cpp (as above, 35 s rests, two rounds):

| | before | after | llama.cpp | ratio |
|---|---:|---:|---:|---:|
| pp64 | | 289.6, 282.3 | 295.1, 296.0 | 0.97 |
| pp512 | 227.3, 223.8 | 483.6, 467.0 | 528.9, 527.7 | 0.90 |

**Decode: fewer waits and the heads' matvecs as one dispatch each.** In decode, each head's
`k_b` and `v_b` (16 + 16 matvecs a layer) were a dispatch each and a layer's attention waited
14 times (`Metal::mla_token` now: one `matvec_id` per matrix over the heads, reading and
writing each head in place, and 6 waits; the ungated shared experts' fused gate and up beside
the router, their down beside `moe_topk`): tg128 42.7 -> 44.6. Skipping the f32 `k_b` (wrong
output, a timing experiment) gave 50.0, 2.4 ms a token for 113 MB, because the f32 and f16
matvecs gave each lane a 32-value chunk of a row, 4 lanes of 32 busy on 128 columns.
`MATVEC_FLOAT` deals four values at a time to the lanes (`bench --pp 0 --tg 128 --reps 3
--gpu-layers 999`, before and after alternating, 30 s rests):

| | before | after |
|---|---:|---:|
| V2-Lite | 44.6, 44.4 | 47.5, 47.5 |
| Qwen3-30B-A3B (f32 router) | 39.6, 39.2 | 39.7, 38.9 |

Qwen3-30B-A3B against the build before any of this (13264d4): 38.9, 39.5 there, 39.6, 39.2
here. Precise logits 1.5e-5 per token, 3.8e-5 batched. Against llama.cpp (as above):

| | rli | llama.cpp | ratio |
|---|---:|---:|---:|
| pp64 | 284.2, 284.7 | 294.1, 296.4 | 0.96 |
| pp512 | 471.4, 479.1 | 513.9, 517.4 | 0.92 |
| tg128 | 47.3, 47.6 | 52.0, 51.7 | 0.91 |

## 2026-11-22: DeepSeek V2-Lite on the CPU, first support

DeepSeek-V2-Lite-Chat Q4_K_M (mradermacher's conversion of 2025-03, the older `attn_kv_b`
layout), on the RTX 5090 PC's CPU (Core Ultra 9 285, 24 threads, Windows). GPU backends refuse
MLA for now.

**Correctness.** `dump_logits --precise --gpu-layers=0` on "The capital of France is Paris. The
capital of Tanzania is" (13 tokens) against `ref_forward.py` (HF's DeepSeek attention as
written: full keys and values per head, YaRN, softmax routing): max |logit diff| 3.96e-5
batched and per token, top 5 identical; int8 activations 0.75, top 4 identical.
`check_tokenizer.py ... deepseek-ai/DeepSeek-V2-Lite-Chat`: 17/17; `check_chat_template.py`:
4/4. The tiny V2- and V3-style fixtures (`make_tiny_moe.py`) match the reference to 4e-6.
`rli --temp 0 -p "What is the capital of Tanzania? Answer in two sentences."`: "The capital of
Tanzania is Dodoma, which was designated as the official capital in 1974 and serves as a
center for government administration. However, Dar es Salaam remains the largest city and
primary economic hub of Tanzania."

**Int8 accuracy** (`eval_quant ... README.md --tokens 256`, CPU): perplexity f32 15.9527, int8
15.9794 (+0.167%), KL mean 0.006992, max 0.1740, top-1 agreement 96.48% (Qwen3-30B-A3B,
the other MoE, measured KL 0.004-0.015).

**Speed** (`bench --pp 128 --tg 64 --reps 3 --gpu-layers 0` against `llama-bench -ngl 0 -dev none
-nopo 1 -p 128 -n 64 -r 3`, llama.cpp v0.9.0, alternating with 30 s rests, two rounds). `-dev
none` matters: llama.cpp's CUDA build with `-ngl 0` alone still sends prompt batches to the GPU
(pp128 245 tok/s that way), which the first comparison of this section did by mistake.

| | rli | llama.cpp | ratio |
|---|---:|---:|---:|
| pp128 | 115.8, 112.0 | 199.2 ± 16.5, 184.4 ± 54.9 | ~0.6 |
| tg64 | 32.9, 29.5 | 37.6, 37.7 | 0.83 |

**Decode: a token's small matvecs in one parallel pass** (`matrix::matvec_jobs`, `Model::matvecs`).
A V2-Lite decode step had 32 per-head `k_b` / `v_b` matvecs a layer and 18-24 expert ones, each a
parallel pass of its own; `sample` on the M4 put 65k samples in the pool's waiting
(`swtch_pri`, `__psynch_cvwait`) against 26k in `dot_rows_q8`. Now the heads' `k_b` are one pass,
their `v_b` another, the chosen and shared experts' gates and ups one and their downs one
(`Model::moe_token`, every MoE model's one-token step on the CPU). `bench --pp 0 --tg 64 --reps 2
--gpu-layers 0`, before and after alternating with 30 s rests, two rounds:

| | before | after | |
|---|---:|---:|---:|
| V2-Lite, M4 (10 threads) | 24.3, 25.1 | 36.9, 36.6 | +49% |
| Qwen3-30B-A3B, M4 | 21.0, 21.4 | 30.2, 30.2 | +42% |
| V2-Lite, Core Ultra 9 285 (24) | 22.1, 23.4 | 30.7, 31.7 | +37% |

Precise per-token logits still match `ref_forward.py` (4.4e-5).

## 2026-11-22: NVFP4 prompts on CUDA tensor cores: int8 (default) and FP4 (`--fp4-acts`)

Two kernels for NVFP4 chunks of 8+ tokens on the RTX 5090. `mmk_nvfp4_t*` (lean compile) is
`MATMUL_MMK6`'s layout over the int8 activations every other type gets: the E2M1 codes become
int8 as they are staged (`fp4x8`), one `mma` per 16 columns, the UE4M3 sub-block scales applied
to each product as floats, the tensor scale at the end. `mmf_nvfp4` (a fourth compile, for
compute_120a) runs Blackwell's block-scaled FP4 `mma` (`kind::mxf4nvf4`, m16n8k64, a UE4M3 scale
per 16 on both sides) over activations that `quant_fp4` writes in the weights' own block layout
with a scale per token (largest value / (6 * 448)) and, per 16 values, the best of five scale
codes around max / 6 (ggml's search); blocks of 128 rows by 64 tokens, 256 columns a step, the
columns in parts where tiles are few. It is off unless `--fp4-acts` (`Model.fp4_acts`).

**Accuracy** (`eval_quant --gpu-layers 36 --batch`, README.md, 512 tokens as one prompt, against
`precise` one token at a time):

| Qwen3-8B | KL mean | KL max | top-1 agree | perplexity (f32 12.4145) |
|---|---:|---:|---:|---:|
| NVFP4, int8 activations (default) | 0.000524 | 0.0179 | 99.22% | 12.3966 |
| NVFP4, `--fp4-acts` (run 1) | 0.038892 | 1.4170 | 90.43% | 12.3541 |
| NVFP4, `--fp4-acts` (run 2; its parts add in a varying order) | 0.041231 | 0.8956 | 90.04% | 12.5549 |
| NVFP4, decode path (no `--batch`) | 0.000521 | 0.0190 | 99.22% | 12.3951 |
| Q4_K_M, int8 activations (its own f32 11.3094) | 0.000671 | 0.0237 | 97.27% | 11.3173 |

`dump_logits`, a 100-token prompt, max |logit diff| from `--precise`: int8 0.250 batched, 0.218
per token; `--fp4-acts` 2.303. Top-5 identical in all three.

**Speed** (`cmpf.py "16 128 512" Qwen3-8B-NVFP4.gguf 128`, alternating with llama.cpp v0.9.0,
which runs FP4 activations by default; two rounds, GPU as sampled during the rli runs):

| Qwen3-8B-NVFP4 | before | int8 (default) | `--fp4-acts` | llama.cpp | int8 / llama | FP4 / llama | GPU (rli, int8) |
|---|---:|---:|---:|---:|---:|---:|---|
| pp16 | 304 | 2440 | 2375 | 2337 | 1.044 | 1.018 | 2.92 GHz, 13801 MHz, 88%, 457 W, 47-49 C |
| pp128 | 584 | 8104 | 11078 | 10674 | 0.760 | 1.037 | 2.88 GHz, 13801 MHz, 84-85%, 533 W, 54-57 C |
| pp512 | 626 | 10241 | 15520, 18188 | 19500 | 0.525 | 0.79, 0.93 | 2.85 GHz, 13801 MHz, 84%, 575 W, 61-62 C |
| tg128 | 229.5 | 229.0 | | 236.5 | 0.968 | | 2.91 GHz, 13801 MHz, 95%, 464-470 W, 58-60 C |

The first `--fp4-acts` pp512 round ran at 63% utilization; the second, 74%, is the one to read.
llama.cpp with int8 activations too (`GGML_CUDA_MMQ_PREC=q8 llama-bench -p 16,128,512 -r 20`,
not alternated): 2180, 7703, 11210 tok/s, so the default is 1.12x, 1.05x and 0.91x of the same
arithmetic there.

`RLI_CUDA_PROF=1 bench --pp 512 --reps 4`: the NVFP4 int8 matmul is 151 us a launch where
Q4_K_M's Q4_K one is 115 and its Q6_K one 154: it has Q6_K's arithmetic (a multiply per 16
columns, two scales combined per 32). Tried: converting the products to float with an integer
add of 2^23 * 1.5 and a float subtract, exact and with no conversion instruction, ran 160 us.

## 2026-11-22: NVFP4 int8 matvecs on CUDA (decode)

`mvq_nvfp4` and `mvq_nvfp4_pair` (gate and up in one launch, a tensor scale each): int8
activations as for Q4_K, a lane per two sub-blocks, the E2M1 codes turned into int8 by byte
permutes (`fp4x8`, ggml's lookup) and summed with `dp4a`. Chunks of 2 to 7 tokens run them a
token per grid row; 8 and more keep the f32 matmul for now. Qwen3-8B-NVFP4 on the RTX 5090:

| | before | after | llama.cpp v0.9.0 | ratio | GPU (rli, after) |
|---|---:|---:|---:|---:|---|
| tg128 (`cmpc.py "" Qwen3-8B-NVFP4.gguf 128`, 2 rounds) | 135.9 | 229.5 | 236.7 | 0.970 | 2.92 GHz, 13801 MHz, 95-96%, 448-453 W, 46-50 C |

`RLI_CUDA_PROF=1` (`bench --pp 1 --tg 64`), per token: the NVFP4 matvecs 8.29 -> 4.46 ms, 6
launches a layer where the f32 matvecs took 7 and two `axpy` (the int8 ones add into the
residual stream themselves). Logits
(`dump_logits`, "The capital of Tanzania is"): int8 0.213 from `--precise`, batched and per
token alike (a 6-token prompt is matvecs either way); the CPU's int8 path is 0.235 from it.
Top-1 unchanged.

## 2026-11-21: NVFP4 weights, first support (generic kernels)

nvidia/Qwen3-8B-NVFP4 (ModelOpt) converted with llama.cpp v0.9.0's `convert_hf_to_gguf.py`:
252 NVFP4 matrices with a tensor scale each, token embedding and `lm_head` BF16 (6.4 GB; the
Q4_K_M file is 5.0 GB). NVFP4 runs the generic kernels on every backend: the portable CPU dot
over int8 activations, Metal's plain matvec and f32/half/few-token tiles, CUDA's f32 matvec and
matmul. Experts in NVFP4 are routed on the CPU.

**Accuracy.** `dump_logits --precise` against `scripts/ref_forward.py`, max |logit diff|, top-5
identical everywhere:

| Prompt | CPU (M4) | Metal batched | Metal per token | CUDA batched | CUDA per token |
|---|---:|---:|---:|---:|---:|
| 5 tokens | 3.8e-5 | 1.8e-5 | 5.7e-6 | 9.1e-6 | 6.7e-6 |
| 69 tokens | 5.4e-5 | 2.7e-5 | 8.6e-6 | 1.3e-5 | 8.6e-6 |

CUDA with default settings: 5.7e-3 (69 tokens; NVFP4 keeps f32 activations there, so only the
f16 KV cache rounds). `eval_quant` (CPU, README.md, 256 tokens): perplexity f32 16.3267, int8
16.3263, KL mean 0.000513 (max 0.0188), top-1 agreement 99.22%.

**M4 GPU (Metal)**, `bench --pp 512 --tg 128 --reps 3 --gpu-layers 36`, alternating with 40 s
rests, second round (the first NVFP4 run came straight after other jobs: 174.0 / 13.9):

| Qwen3-8B | pp512 | tg128 |
|---|---:|---:|
| NVFP4 | 196.9 | 14.9 |
| Q4_K_M | 201.0 | 18.2 |

Decode is weight streaming: NVFP4's layers and its BF16 `lm_head` (1.2 GB a token, Q6_K in the
Q4_K_M file) are more bytes.

**RTX 5090** (`cmpc.py "16 128 512" "Qwen3-8B-NVFP4.gguf Qwen3-8B-Q4_K_M.gguf" 128`, rli
against llama.cpp v0.9.0, tok/s, two alternating rounds averaged; GPU state as sampled during
the rli runs):

| Qwen3-8B | rli | llama.cpp | ratio | GPU (rli) |
|---|---:|---:|---:|---|
| NVFP4 pp16 | 304 | 2332 | 0.130 | 2.89 GHz, 13801 MHz, 98%, 517 W, 46-49 C |
| NVFP4 pp128 | 584 | 10460 | 0.056 | 2.90 GHz, 13801 MHz, 100%, 487 W, 51-52 C |
| NVFP4 pp512 | 626 | 18901 | 0.033 | 2.90 GHz, 13801 MHz, 100%, 515 W, 59-60 C |
| NVFP4 tg128 | 135.9 | 236.2 | 0.575 | 2.88 GHz, 13801 MHz, 97%, 513 W, 60-64 C |
| Q4_K_M pp16 | 2903 | 2571 | 1.129 | 2.89 GHz, 13801 MHz, 89%, 499 W, 63-64 C |
| Q4_K_M pp128 | 10672 | 9350 | 1.141 | 2.78 GHz, 13801 MHz, 92%, 575 W, 68-69 C |
| Q4_K_M pp512 | 13389 | 14270 | 0.938 | 2.69 GHz, 13801 MHz, 93-95%, 575 W, 70 C |
| Q4_K_M tg128 | 242.2 | 253.0 | 0.957 | 2.89 GHz, 13801 MHz, 96%, 475 W, 65-67 C |

llama.cpp runs NVFP4 prompts on Blackwell's FP4 tensor cores, faster than its own Q4_K_M from
128 tokens (1.12x at 128, 1.32x at 512); NVFP4 here has no int8 or tensor-core kernel yet, which
is the next change.

## 2026-11-21: against llama.cpp on every backend, fresh (v0.3.0, 2c93106)

The runs behind `docs/verdict.md`. llama.cpp v0.9.0 (cd959ba) throughout; ratios are rli / llama.cpp.

**RTX 5090** (Windows, CUDA 12.9, driver 610.60; `cmpc.py`: `bench --pp N --tg 0 --gpu-layers 999`
against `llama-bench -ngl 99 -p N -n 0`, repetitions for about 4 s a run, two alternating rounds
averaged, decode `--tg 128 --reps 10`; GPU at 2.68-2.90 GHz, 13801 MHz memory, 74-99% busy,
355-577 W, 58-74 C). tok/s, rli / llama.cpp, ratio:

| model | pp8 | pp16 | pp32 | pp64 | pp128 | pp256 | pp512 | pp1024 | pp2048 | tg128 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B | 1628 / 1564 1.04 | 3144 / 2842 1.11 | 5860 / 4946 1.18 | 9114 / 7688 1.19 | 11345 / 10197 1.11 | 12817 / 12508 1.02 | 13689 / 14631 0.94 | 13550 / 14712 0.92 | 13042 / 14044 0.93 | 269.8 / 280.4 0.96 |
| Llama-3.2-1B | 5822 / 4878 1.19 | 10654 / 8894 1.20 | 19476 / 15380 1.27 | 33104 / 23950 1.38 | 38746 / 32528 1.19 | 59934 / 46918 1.28 | 63786 / 61164 1.04 | 67744 / 64825 1.05 | 70630 / 60742 1.16 | 987.5 / 996.9 0.99 |
| Qwen3-30B-A3B | 1181 / 1150 1.03 | 1764 / 1840 0.96 | 3310 / 3040 1.09 | 5281 / 4295 1.23 | 7876 / 5094 1.55 | 11279 / 8432 1.34 | 13570 / 12775 1.06 | 13038 / 12872 1.01 | 12254 / 12182 1.01 | 333.6 / 351.1 0.95 |

Mistral-7B from 512 tokens runs at the 575 W limit in both; Qwen3-30B-A3B at 512 draws 499 W
where llama.cpp draws 575. Decode, last compared on the A100 (10-16% ahead), is 1-5% behind here.
Someone was using the PC (an AnyDesk session, Chrome) during the run; the two rounds of a cell
agreed within 1% except Llama-3.2-1B pp128 (1.16, 1.22).

**Apple M4, Metal** (`bench --pp N --tg 0 --reps 5 --gpu-layers 999` against `llama-bench -ngl 99
-p N -n 0 -r 5`, decode `--tg 128 --reps 3`, one round, 35 s rests; a Docker VM alongside, 0.2-1.9
GB free):

| model | pp16 | pp64 | pp512 | tg128 |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 892.7 / 648.2 1.38 | 1294.9 / 1316.1 0.98 | 1483.1 / 1453.5 1.02 | 107.2 / 108.6 0.99 |
| Mistral-7B Q4_K_M | 147.9 / 146.1 1.01 | 207.0 / 204.1 1.01 | 203.3 / 195.1 1.04 | 21.4 / 21.3 1.01 |
| Qwen2.5-0.5B Q4_K_M | | 2534.7 / 2905.1 0.87 | 3389.4 / 3394.1 1.00 | 184.1 / 177.1 1.04 |
| SmolLM2-135M Q8_0 | | 4235.4 / 5373.2 0.79 | 8080.4 / 9545.1 0.85 | 362.2 / 314.7 1.15 |

Qwen3-30B-A3B (18.6 GB) could not be measured: with the VM's memory in use swap reached 3.9 GB and
the model paged from disk (0.51 at 64 tokens, rli run first), so it is left out.

**Apple M4 CPU** (llama.cpp built with `-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF`;
`bench --pp 256 --tg 64 --reps 3 --threads T --gpu-layers 0` against `llama-bench -ngl 0 -t T`):

| model | threads | prompt | decode |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 1 | 106.2 / 113.7 0.93 | 39.5 / 44.8 0.88 |
| Llama-3.2-1B Q4_K_M | 4 | 337.1 / 383.9 0.88 | 84.2 / 83.8 1.00 |
| Qwen2.5-0.5B Q4_K_M | 1 | 271.2 / 115.6 2.35 | 80.5 / 79.2 1.02 |
| Qwen2.5-0.5B Q4_K_M | 4 | 864.8 / 373.3 2.32 | 160.5 / 148.5 1.08 |

**x86** (the `Benchmark` workflow, one thread, prompt 256 and decode 64 tokens, 3 reps; rli
default against llama.cpp's native build; runs 44918152019, 44920013216, 44920005872):

| CPU | model | prompt | decode | peak RSS rli / llama.cpp |
|---|---|---|---|---|
| Xeon 6975P-C (AMX) | Qwen2.5-0.5B | 238.4 / 137.0 1.74 | 32.1 / 20.7 1.55 | 452 / 761 MiB |
| Xeon 6975P-C (AMX) | Llama-3.2-1B | 126.4 / 140.9 0.90 | 16.3 / 11.8 1.38 | 862 / 1661 MiB |
| Xeon 8573C (AMX) | Qwen2.5-0.5B | 190.6 / 103.8 1.84 | 24.8 / 18.8 1.32 | 452 / 580 MiB |
| Xeon 8573C (AMX) | Llama-3.2-1B | 100.8 / 71.3 1.41 | 12.7 / 10.1 1.26 | 862 / 1331 MiB |
| EPYC 7763 (Zen 3) | Qwen2.5-0.5B | 119.4 / 77.9 1.53 | 32.0 / 29.1 1.10 | 452 / 580 MiB |
| EPYC 7763 (Zen 3) | Llama-3.2-1B | 52.0 / 48.3 1.08 | 17.9 / 17.3 1.03 | 862 / 1331 MiB |

The 6975P-C and 8573C runs used rli's AMX kernel with the tile-register fix (`35c0d24`); its
output was not checked there (CI's tests run on AMD runners). No Zen 4 or Zen 5 runner came up.

## 2026-11-21: the tool-call configuration on the RTX 5090, and several users at once

Qwen3-14B Q4_K_M, thinking off, the v3 prompt, amounts as digits (`--digits`), the 60 cases,
`--max-tokens 512`, on the RTX 5090 under Windows (CUDA, all layers; idle before at 742 MHz,
63 W, 27 C; during the runs 2902-2910 MHz SM, 13801 MHz memory, 85-95%, 396-448 W, 44-54 C):

| draft | right | mean | median | max |
|---|---|---|---|---|
| off | 59/60 | 0.23 s | 0.18 s | 3.63 s |
| Qwen3-0.6B-Q8_0, 6 | 59/60 | 0.18 s | 0.14 s | 0.74 s |

The same miss as on the Mac (the form not opened in "Fomu ya mkopo, kiasi laki moja, simu
..."). Every tool call is the same with and without the draft and on the Mac's Metal run; three
text replies differ in wording (two Swahili thank-you and "what can you do" answers), int8
rounding between the kernels.

Several users (`python3 scripts/load_tool_calls.py --users 1,2,4,8 --requests 12 --digits`): each
user sends 12 requests in a row, all users at once. The server answers one request at a time, but
the users share the cached system prompt and tools, so a request evaluates only its own 17-41
prompt tokens.

| users | 5090 median | p90 | max | req/s | M4 median | p90 | max | req/s |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.16 s | 0.36 s | 0.44 s | 5.47 | 1.25 s | 4.13 s | 4.13 s | 0.57 |
| 2 | 0.22 s | 0.47 s | 0.58 s | 6.88 | 3.24 s | 4.35 s | 5.57 s | 0.60 |
| 4 | 0.56 s | 0.74 s | 0.84 s | 7.20 | 6.93 s | 8.19 s | 9.25 s | 0.60 |
| 8 | 1.14 s | 1.39 s | 1.55 s | 6.68 | | | | |

(The M4 with 6 requests per user, the Docker VM alongside.) Throughput stays at what one request
at a time gives, so latency grows with the users waiting: the 5090 keeps 8 simultaneous speakers
near 1 s, about 7 requests a second; the M4 is past 3 s from 2.

## 2026-11-21: spoken amounts as digits before the request, and Qwen3-14B on the 60 cases (M4, Metal)

Most misses left were arithmetic on Swahili amounts (elfu ishirini as 2000 or 12000, laki
mbili as 2000000). `scripts/number_words.py` rewrites spoken amounts holding a scale word
(mia, elfu, laki, milioni; hundred, thousand, million) as digits, as a voice client would
before sending; `eval_tool_calls.py --digits` applies it. It rewrites all 17 amounts in the 60
cases correctly and nothing else (`python3 -m unittest scripts/test_number_words.py`).

v3 prompt, `--draft Qwen3-0.6B-Q8_0 --draft-tokens 6`, thinking off, `--max-tokens 512`, one
run each (a Docker VM alongside, 1.3-1.9 GB of swap in use during the 14B runs):

| model | digits | tune | held out | mean | median |
|---|---|---|---|---|---|
| Qwen3-8B | no | 26/30 | 27/30 | 1.59 s | 1.08 s |
| Qwen3-8B | yes | 28/30 | 28/30 | 1.21 s | 0.93 s |
| Qwen3-14B | no | 28/30 | 28/30 | 1.92 s | 1.47 s |
| Qwen3-14B | yes | 30/30 | 29/30 | 2.51 s | 1.84 s |

With thinking (`--think`, digits, the draft, `--max-tokens 2048`) Qwen3-14B gets 58/60 (29 tune,
29 held out): no better than without, at a median of 21.5 s (quartiles 15.5 and 29.7 s; the Mac
slept twice during the run, so its mean and max are not usable). One of its misses adds a
`submit_form` nobody asked for. So thinking does not pay here.

Every amount is right with digits, on both models. What is left: Qwen3-14B once fills the
fields without opening the form the request names ("Fomu ya mkopo, kiasi laki moja, simu ...");
Qwen3-8B does that too, misses the opening in "Nifungulie fomu ya mkopo, ...", answers
"Naitwa Salma Hassan" (my name is) in text and "Make it 300000" in text.

## 2026-11-21: Qwen3-14B with thinking, with and without the draft (M4, Metal)

The 12 built-in cases with the v3 prompt, `--think`, Qwen3-14B Q4_K_M, one run each (draft off
first, then `--draft Qwen3-0.6B-Q8_0 --draft-tokens 6`), with the agents' builds and a Docker VM
(1-2.7 cores) alongside and 1.5-1.9 GB of swap in use:

| draft | right | mean | median | max | reply tokens |
|---|---|---|---|---|---|
| off | 12/12 | 50.00 s | 40.85 s | 168.97 s | 304 |
| 6 | 12/12 | 39.29 s | 27.94 s | 152.10 s | 304 |

Replies identical (12 of 12). Each request is 0.61-0.88 of its time without the draft, less
gained than on tool calls without thinking, since the reasoning is free text. 12 of 12 (10 of 12
with the v1 prompt) is the best this set has seen, at about ten times the 3 s target.

## 2026-11-21: tool-call system prompt, 60 written cases with a held-out half (M4, Metal)

`scripts/tool_cases.json`: 60 utterances written by hand (not real users': those are still
wanted), English, Swahili and mixed, 30 to tune the system prompt against (the 12 built into
`eval_tool_calls.py` among them) and 30 more of the same kinds of request, never looked at while
changing it. Qwen3-8B Q4_K_M with `--draft Qwen3-0.6B-Q8_0 --draft-tokens 6`, temperature 0,
thinking off, `--max-tokens 512`:

    python3 scripts/eval_tool_calls.py --url ... --cases scripts/tool_cases.json --max-tokens 512 [--system prompt.txt]

| prompt | tune | held out | mean | median |
|---|---|---|---|---|
| v1 (the earlier `SYSTEM`) | 20/30 | 20/30 | 1.27 s | 0.83 s |
| v2: Swahili words for the pages and for submitting, number words | 25/30 | 25/30 | 1.47 s | 1.00 s |
| v3: v2, amounts and phones digits only, fill a given value without being told to open the form | 26/30 | 27/30 | 1.59 s | 1.08 s |

v2 made the model copy number words into values ("laki tano", "milioni 2"), which v3 stops. v3
is now `SYSTEM`. What v3 still gets wrong: arithmetic (elfu ishirini 2000, laki tatu na elfu
hamsini 550000, elfu thelathini 3000), "Naitwa ..." (my name is) answered in text, "Make it
three hundred thousand" answered in text, "Nataka shilingi elfu tano tu" only opening the form,
and the form not opened when the request starts with opening it. Converting number words in the
client, or a server-side hint, would take the arithmetic off the model; not tried.

## 2026-11-21: speculative decoding with Qwen3-0.6B as the draft (M4, Metal)

`rli-server --draft models/Qwen3-0.6B-Q8_0.gguf --draft-tokens 6`: at temperature 0 the draft
guesses up to 6 tokens (skipping, as the main model does, the text a tool call's schema forces),
the main model gives logits for every guess in one `forward_rows` pass, and the guesses it would
have sampled itself stand, plus its own token after them. Drafting pauses (1, 2, 4 ... 16 passes)
while under 60% of the recent guesses stand.

How often the draft would be right (`cargo run --release -p rli-models --features metal --example
spec_accept -- models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf cases.json`, the eval's 12
requests): 86.2% of the 464 tokens Qwen3-8B sampled (301 more were forced), from 73% on a Swahili
text reply to 100%; with 4 guesses a pass that would be 3.34 tokens a pass, 4.34 with 8.

Cost per pass, measured alone (`bench --pp N --tg 16`): Qwen3-0.6B 7.9 ms a token; Qwen3-8B 53 ms
a token, 73 ms for 8 rows; Qwen3-14B 104 ms a token, 134 for 8. Under load later, Qwen3-14B 2 rows
1.75x one, 5 rows 2.1x, which is why a draft that guesses badly must stop rather than guess less:
with guesses shrunk to one after a miss (and later with a pause only after misses at one guess),
the two Swahili text replies, where Qwen3-0.6B guesses ~35%, ran 23-65% slower than without it.

Accuracy: every run with the draft gave the same calls and text as without it, on all 12
requests, for Qwen3-8B and Qwen3-14B (15 runs compared, among them the 2048-token greeting reply).
A bug found by `logits_for_the_last_rows_match_per_token` (Metal's last layer gave its batched
attention the batch's first position, not that of its first query row, so checks after forced
text were computed with a wrong mask) was present in the timing runs below; after the fix the
replies were again identical (8B and 14B, 12 of 12), at the same speed.

Times: same binary with and without `--draft`, alternately, 30 s apart, a Docker VM using 0.4-2.6
cores and up to 6 GB alongside (0.2-0.7 GB free, the 14B's weights read back from disk at up to
250 MB/s when reloaded), so absolute times vary by run; compare pairs.

| model | draft | right | mean | median | max |
|---|---|---|---|---|---|
| Qwen3-14B | off | 8/12 | 6.59 s | 5.68 s | 17.45 s |
| Qwen3-14B | 6 | 8/12 | 4.47 s | 2.91 s | 15.13 s |
| Qwen3-14B | off | 8/12 | 6.35 s | 5.31 s | 14.98 s |
| Qwen3-14B | 6 | 8/12 | 4.56 s | 2.96 s | 15.02 s |
| Qwen3-8B | off | 9/12 | 19.37 s | 1.80 s | 210.47 s |
| Qwen3-8B | 6 | 9/12 | 7.49 s | 1.08 s | 75.30 s |
| Qwen3-8B | off | 9/12 | 17.62 s | 1.52 s | 192.77 s |
| Qwen3-8B | 6 | 9/12 | 7.56 s | 1.07 s | 76.81 s |

(The 8B's max is its 2048-token answer to the greeting.) Per request, time with the draft over
time without, the two pairs averaged:

| request | 14B | 8B |
|---|---|---|
| Nifungulie fomu ya mkopo, jina ni Asha Juma, kiasi laki tano | 0.69 | 0.77 |
| Open the loan application and put my phone as 0712345678 | 0.47 | 0.61 |
| Nenda kwenye ukurasa wa mwanzo | 0.68 | 0.89 |
| Take me to my profile | 0.60 | 0.86 |
| Mipangilio tafadhali (a Swahili text reply) | 0.88 | 0.73 |
| Jina langu ni John Mwangi (a Swahili text reply on the 14B) | 0.87 | 0.73 |
| Weka kiasi elfu hamsini | 0.74 | 0.82 |
| Change the amount to two million shillings | 0.45 | 0.54 |
| Namba yangu ya simu ni 0754 111 222 | 0.37 | 0.49 |
| Tuma fomu | 0.55 | 0.79 |
| Nataka mkopo wa shilingi milioni moja, jina ni Fatuma Ali, then submit it | 0.54 | 0.73 |
| Habari, unaweza kunisaidia nini? (a text reply) | 0.93 | 0.38 |

The README's request on Qwen3-8B, cold (308 prompt tokens; the draft evaluates them too, in its
first pass) then warm, twice each: without the draft 6.62 / 2.90 s and 4.33 / 2.15 s, with it
5.71 / 1.25 s and 3.45 / 1.16 s, the same two calls every time. Memory (`/usr/bin/time -l`, `--ctx 4096`, the README request and the greeting at up to
512 tokens): peak footprint 0.38 GB without the draft, 0.68 GB with it, so the draft adds 0.30
GB of KV cache and scratch (the Metal cache grows with use: up to 112 KB a position, 0.47 GB at
4096), plus its 0.64 GB of weights mapped from the file, which the footprint leaves out as it
does the 8B's 5 GB.

## 2026-11-21: evaluating the text a tool call's schema forces in one batch (M4)

Inside a `<tool_call>` block, `Constraint::jump` collects the bytes the grammar allows only one
way (the JSON between values, the rest of a name, key or enum value once its prefix is unique,
a one-value enum, the comma after a value; the optional spaces and the newlines around a call
as Qwen writes them), tokenizes them, and `Engine::generate` evaluates them in one
`forward_batch` with the token sampled before them. The last token of the forced text is left
for the model to sample, so it can merge it with what it chooses next as it would have; only
the `</tool_call>` at the end is inserted after it.

Accuracy: `scripts/eval_tool_calls.py --save`, before and after, gave the same calls and the
same text on all 12 cases for Qwen3-8B and Qwen3-14B (24 of 24 replies identical).

Speed: the old build (`2fb1bf3`) and the new one alternately, 30 s apart, with
a Docker VM running alongside (4 GB, ~40% of a core; 3 GB of swap in use), so the absolute
times are slower than the entries below. The 11 cases with calls, `max_tokens` 256:

| model | build | right | mean | median | max |
|---|---|---|---|---|---|
| Qwen3-8B | old | 8/11 | 3.49 s, 3.26 s | 2.75 s, 2.66 s | 9.22 s, 8.98 s |
| Qwen3-8B | new | 8/11 | 2.07 s, 1.85 s | 1.86 s, 1.55 s | 4.73 s, 4.05 s |
| Qwen3-14B | old | 7/11 | 8.43 s, 9.52 s | 6.88 s, 8.37 s | 25.78 s, 24.88 s |
| Qwen3-14B | new | 7/11 | 5.13 s, 4.62 s | 4.49 s, 4.30 s | 10.40 s, 9.18 s |

The README's request (one tool, so the function name is forced too; 78 reply tokens, the same
two calls from both builds), Qwen3-8B:

| backend | build | cold | warm | decode (warm) |
|---|---|---|---|---|
| Metal | old | 8.71 s | 5.03 s | 4.96 s |
| Metal | new | 4.39 s | 2.29 s | 2.23 s |
| CPU | old | 11.36 s | 6.02 s | 5.95 s |
| CPU | new | 8.42 s | 3.02 s | 2.95 s |

A batch of 8 tokens costs about one decoded token here (`bench --pp 8 --tg 16`: Qwen3-8B 75 ms
against 83, Qwen3-14B 154 against 170), so a forced run costs what one sampled token does.
`timings.predicted_per_second` counts the forced tokens as predicted.

## 2026-11-21: tool-call accuracy and latency by Qwen3 size (M4, Metal)

`scripts/eval_tool_calls.py` against `rli-server` (default flags, all layers offloaded where they
fit), 12 short English, Swahili and mixed requests to a voice-app schema (navigate, fill_field,
submit_form), `temperature: 0`, constrained decoding on, one run each after a warm-up request
(the system prompt and tools are then in the KV cache). The cases are hand-written, not taken
from the voice engine's traffic.

| model | right | median | mean | max | reply tokens (mean) |
|---|---|---|---|---|---|
| Qwen3-1.7B Q8_0 | 3/12 | 0.54 s | 1.05 s | 3.51 s | 47 |
| Qwen3-4B Q4_K_M | 7/12 | 1.01 s | 1.41 s | 3.85 s | 41 |
| Qwen3-8B Q4_K_M | 9/12 | 2.24 s | 3.55 s | 13.69 s | 64 |
| Qwen3-30B-A3B Q4_K_M | 7/12 | 2.66 s | 3.06 s | 9.86 s | 48 |
| Qwen3-14B Q4_K_M | 8/12 | 4.60 s | 5.57 s | 12.90 s | 51 |
| Qwen3-8B Q4_K_M, thinking | 8/12 | 16.09 s | 22.86 s | 80.29 s | 359 |
| Qwen3-14B Q4_K_M, thinking | 10/12 | 33.58 s | 43.63 s | 171.51 s | 295 |

Thinking is `chat_template_kwargs: {"enable_thinking": true}` (`--think`), with
`max_tokens` 2048. It cost the 8B a case and gained the 14B two: only the 14B thinking turned
"elfu hamsini" into 50000, submitted on "Tuma fomu" and filled the name from "Jina langu ni
John Mwangi". Every run sent "Mipangilio tafadhali" somewhere other than settings. The 14B
thinking's other miss reasoned for 1096 tokens and then asked for a phone number. With 12
cases a difference of one is within noise.

Qwen3-30B-A3B ran 47 of its 48 layers on the GPU (the last did not fit Metal's working set
here), and decoded at about 16 tokens/s, not the 43 it reaches fully offloaded. The 8B's misses:
"Mipangilio tafadhali" answered in text, "elfu hamsini" written as 5000, "Tuma fomu" opened the
form instead of submitting it; its 13.69 s was a 256-token text answer to a greeting (the
request's `max_tokens`). The 4B and 1.7B wrote empty amounts (`""`) for Swahili numbers and
filled `phone` with numbers nobody said; the 1.7B mostly answered in text.

## 2026-11-21: constrained tool-call decoding, cost per token (M4, CPU)

Inside a `<tool_call>` block the logits are masked to the tokens `tools::Grammar` allows. The
mask for a state is computed on first use, from the tokens starting with a byte the state
accepts (in a free string, the precomputed set of tokens without a quote, backslash or control
byte, plus the rest walked), and cached for the request.

`cargo run --release -p rli-models --example bench_tool_grammar -- models/Qwen3-8B-Q4_K_M.gguf`
(152k-token vocabulary, a reply of three calls, 93 of its tokens inside calls):

| | mean | worst | per reply |
|---|---|---|---|
| token table (once per model) | | | 9.5 ms |
| mask, cache cold (a request's first call) | 101 us | 379 us | 9.4 ms |
| mask, cache warm | 60 us | 74 us | 5.6 ms |

Against decode on the same machine, Qwen3-8B Q4_K_M: 59 ms a token on the CPU (4634 ms for 78
tokens), 50 ms on Metal (3918 ms). The mask is 0.1-0.2% of a token. The warm cost is the pass
over 152k logits that applies it.

The README's request (`rli-server`, `temperature: 0`, two `fill_field` calls, 308 prompt and
78 reply tokens), each cold (empty KV cache) then warm (system prompt and tools cached):

| backend | cold | warm |
|---|---|---|
| Metal, 36 layers | 5.65 s (prompt 1.72 s) | 3.97 s |
| CPU | 9.41 s (prompt 5.01 s) | 4.69 s |

Without the amount hint in its system prompt the model wrote `"5"` for "laki tano", with the
constraint on and off alike (same 73 tokens): the constraint did not change it. At 50 ms a token,
a 3 s turn on this machine allows about 55 decoded tokens with an 8B model: one call or two,
not three.

## 2026-11-17: NEON Q6_K row kernel with a super-block in integers

One-thread decode on the M4 is 92% `dot_rows_q8` (`sample`), and the Q6_K output head is about
30% of a Llama-3.2-1B token: its row kernel ran 34 weights/ns against Q4_K's 60. It did a float
multiply-add per 32 weights; now each 16-weight half's i8 scale times its chunk's activation
ratio multiplies the half's dot product in i32, as `k_rows` does for Q4_K, with four float
multiply-adds per super-block (a sum holds four halves before it could overflow).

`RAYON_NUM_THREADS=1 bench_matvec`, Q6_K matvec (5632 x 2048): 0.336 ms (28.1 GB/s) before,
0.302, 0.302, 0.305 ms (31.0-31.3 GB/s) after. `bench --pp 0 --tg 96 --reps 3 --threads T`,
Llama-3.2-1B Q4_K_M, 20 s rests, two rounds: one thread 38.3 tok/s before, 40.1 and 39.3 after
(llama.cpp 45.5); four threads 84.6-84.9 before, 84.7 and 84.1 after (llama.cpp 84.9).

`eval_quant models/Llama-3.2-1B-Instruct-Q4_K_M.gguf README.md --tokens 256`: KL mean 0.000732,
max 0.0035, top-1 agreement 99.22% before; 0.000769, 0.0035, 98.44% after.

## 2026-11-17: the last layer of a prompt computes one row

llama.cpp's Metal matmul kernel (`kernel_mul_mm`, Q4_K, 64 rows x 32 tokens), ported into our
harness in place of our 32-token tile, ran a 512-token Llama-3.2-1B prompt at 1207 tok/s against
our own tile's 1206, with identical logits: its lead was not in the kernel. It was in the graph:
with one output, llama.cpp takes the output row after the last layer's attention, so that
layer's FFN runs on one token. We ran every layer in full.

Now, in the last layer, rows whose output nothing reads get their keys and values only (CPU and
Metal; a batch that returns no logits stops there), and the row the logits come from goes through
the decode kernels. On CUDA those rows also keep their queries and attention, which the kernels
take together with the keys, and skip the output projection and the FFN.

Metal, M4, `bench --pp N --tg 0 --reps 5 --gpu-layers 999` against `llama-bench -p N -n 0 -r 5`
(v0.9.0), alternating with 35 s rests, two rounds, tok/s (before: the table of the next section):

| Model | Tokens | before | after | llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 512 | 1336-1372 | 1414.0, 1421.7 | 1423.3, 1420.5 |
| Llama-3.2-1B Q4_K_M | 64 | 1146-1169 | 1206.0, 1200.3 | 1277.9, 1283.6 |
| Llama-3.2-1B Q4_K_M | 16 | 696-720 | 723.9, 728.0 | 786.4, 785.7 |
| Mistral-7B Q4_K_M | 512 | 196.0 | 196.0, 194.3 | 194.5, 192.2 |
| Mistral-7B Q4_K_M | 64 | 186.7-190.7 | 190.0, 191.4 | 198.8, 200.0 |
| Mistral-7B Q4_K_M | 16 | 128.0 | 129.2, 129.1 | 142.0, 142.0 |

Logits of a 500-token prompt moved by 0.003 (the last row is now computed by the f32 decode
kernels, not half tiles). Level at 512 tokens; 4-6% behind at 64 and 8-9% at 16, where the output
head (`matvec4_q6_k`, 2.1 ms on Llama-3.2-1B) is 4% and 9% of a pass.

M4 CPU, Llama-3.2-1B Q4_K_M, `bench --pp 256 --tg 0 --reps 3 --threads T` against
`llama-bench -p 256 -n 0 -r 3 -t T` (built without BLAS, Accelerate or Metal), 30 s rests, two
rounds, tok/s:

| Threads | before | after | after, `--coarse-acts` | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 100.9 | 107.3, 107.5 | 123.8, 123.7 | 115.6, 115.7 |
| 4 | 324.6 | 345.1, 345.2 | 392.4, 392.0 | 409.3, 407.9 |

CUDA, A100, `bench --pp 512 --tg 128 --reps 5 --gpu-layers 999`, the two builds alternating,
three rounds, pp512 tok/s: Mistral-7B 4191, 4190, 4161 before and 4108 (± 260), 4243, 4239
after; Qwen3-30B-A3B 4172, 4151, 4212 and 4277, 4136 (± 314), 4168; Llama-3.2-1B too noisy to
tell (12.9k-16.9k and 14.5k-18.1k). Decode unchanged (Mistral-7B 170.5-171.4 and 170.4-170.8).
The CUDA tests pass there (152).

x86 at 98206b5, the `Benchmark` workflow (`threads=1,2`, llama.cpp v0.9.0 native build; runs
44143935896, 44143926384, 44143879584, 44143900412), Llama-3.2-1B Q4_K_M, prompt and decode tok/s:

| CPU | Threads | rli | rli `--repack` | llama.cpp |
|---|---:|---:|---:|---:|
| EPYC 9V74 (Zen 4) | 1 | 52.0 / 21.8 | 52.4 / 27.0 | 45.2 / 23.1 |
| EPYC 9V74 (Zen 4) | 2 | 99.3 / 38.2 | 98.4 / 36.8 | 88.8 / 36.3 |
| Xeon 6975P-C (AMX) | 1 | 120.2 / 16.0, 124.9 / 16.0 | 122.2 / 14.8, 127.2 / 14.9 | 138.1 / 11.8, 141.4 / 11.8 |
| Xeon 6975P-C (AMX) | 2 | 226.4 / 29.3, 233.9 / 30.3 | 223.5 / 27.9, 238.2 / 28.6 | 267.5 / 21.8, 276.5 / 22.0 |
| Xeon 8573C (AMX) | 1 | 91.1 / 11.6 | 90.3 / 11.9 | 107.1 / 9.6 |
| Xeon 8573C (AMX) | 2 | 176.9 / 22.9 | 174.3 / 23.3 | 210.2 / 18.9 |

On the AMX Xeons prompts are now 1.13-1.19x behind (1.20-1.27x at 495d66f on the 6975P-C) and
decode 1.2-1.4x ahead; on Zen 4 prompts are 12-15% ahead, and one-thread decode 6% behind
without `--repack`. Qwen2.5-0.5B is 1.5-1.8x ahead in prompts and decode on all three.

Tried on the way, on Llama-3.2-1B pp512 with Metal, none kept: the dispatch grid turned so that
neighbouring threadgroups share weight rows, as llama.cpp's is (1346-1349 tok/s against
1335-1338); weights copied into a Metal-allocated buffer instead of the wrapped mapping (1336-1341
against 1336-1337); the weight tile stored transposed and loaded plainly (1316-1339); a session
whose KV buffers had been used before (64 tokens: 1212-1215 against 1204-1209). The port of
llama.cpp's kernel gained 3% from declaring 6 KB of threadgroup memory instead of 14 KB (1246
against 1207), but our tile staging 32 columns a step to halve its 16 KB was far slower (1161-1171):
the extra barriers cost more.

## 2026-11-17: CUDA against llama.cpp again, and a 128-thread f16 GEMM tile

A100-PCIE-40GB (EPYC 7F72 host), llama.cpp v0.9.0 `-ngl 99 -p 512 -n 128 -r 3`, ours
`bench --pp 512 --tg 128 --reps 3 --gpu-layers 999`, alternating with 8 s rests, two rounds each.
At 3f55afd, tok/s:

| Model | pp512 rli | llama.cpp | tg128 rli | llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 10872, 12077 | 16262, 14499 | 592.1, 586.5 | 526.4, 536.2 |
| Mistral-7B Q4_K_M | 3537, 3507 | 4908, 4759 | 172.1, 171.8 | 155.9, 155.5 |
| Qwen3-30B-A3B Q4_K_M | 3922, 3911 | 4242, 4073 | 193.6, 194.4 | 171.0, 171.5 |

Decode at 2048 positions (`--pp 0 --tg 128 --depth 2048`): Llama-3.2-1B 463.8 against 513.8,
Mistral-7B 141.9 against 150.7.

`gemm_f16_64x128` now runs four warps of two row groups each (128 threads a block) where it ran
eight warps of one. `bench_cuda`, f16 GEMM of 512 tokens, us: 4096x4096 203.1 -> 181.9, 14336x4096
596.6 -> 552.4, 4096x14336 717.5 -> 631.8. Blocks of 128 rows (208.8 / 553.5 / 728.0), 256 tokens
(260.2 / 770.5 / 909.1) and 128 rows by 64 tokens (264.8 / 671.7 / 911.6) were no better, a
register cap of 96 or more was 40% slower (285.7 for 4096x4096), and a GEMM that decodes Q4_K on
the way into shared memory, with no dequantized copy, lost to dequantizing first (296.7 us against
45.4 + 203.1). Logits of a 541-token prompt are bit-identical before and after on Llama-3.2-1B and
Mistral-7B, and the CUDA tests pass. Same protocol after the change:

| Model | pp512 rli | llama.cpp | tg128 rli | llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 14244, 12399 | 16443, 14962 | 610.7, 607.4 | 522.8, 531.0 |
| Mistral-7B Q4_K_M | 3780, 3620 | 4561, 4657 | 172.8, 172.0 | 155.5, 155.4 |
| Qwen3-30B-A3B Q4_K_M | 3762, 3936 | 4239, 4241 | 193.7, 197.0 | 171.3, 170.8 |

Decode 11-15% ahead; prompts 1.1-1.2x behind on Llama-3.2-1B (its numbers swing by 15% from run to
run on both engines), 1.25x on Mistral-7B, 1.1x on Qwen3-30B-A3B.

Where a Mistral-7B prompt of 512 tokens goes then (`RLI_CUDA_PROF=1`, 3 reps): `gemm_f16` 57%
(504 us a launch for the 64x128 tile), `dequant` Q4_K 12.5% and Q6_K 5.8% (100 and 280 us a
matrix), `attn_scores` + `attn_pv` + `attn_softmax` 16%. Q6_K had no wide dequantizer: with a warp
per super-block, 8 weights a lane through `ld24` and one 16-byte store, a matrix takes 97 us, the
logits are bit-identical and Mistral-7B pp512 is 3860-3917 tok/s (llama.cpp 4561-4908).

## 2026-11-17: CUDA decode at long context: every read of a block issued first

Decode at 2048 positions cost 39 us a layer more than at depth 0 on Mistral-7B (llama.cpp: 6).
`RLI_CUDA_PROF=1 bench --pp 0 --tg 64 --depth D --reps 1` on the A100, us a launch:

| Model, depth | `attention_part` before | after | `attention_merge` before | after |
|---|---:|---:|---:|---:|
| Llama-3.2-1B, 192 | 21.2 | 16.5 | 13.9 | 13.9 |
| Llama-3.2-1B, 1024 | 24.4 | 20.9 | 14.8 | 12.7 |
| Llama-3.2-1B, 2048 | 35.0 | 26.0 | 16.0 | 12.3 |
| Mistral-7B, 192 | 23.3 | 15.5 | 13.0 | 11.7 |
| Mistral-7B, 1024 | 29.4 | 25.3 | 15.6 | 12.2 |
| Mistral-7B, 2048 | 45.7 | 33.4 | 19.3 | 13.1 |

(A trivial launch is about 11 us under the profiler.) `attention_part` read K, computed the
softmax, then read V in one or two rounds: three or four waits on memory in a row. Now a thread
issues its reads of K and V before the first barrier, and `attention_merge` its parts likewise;
reads that were clamped to a valid address and thrown away are skipped (6 of a thread's 8 reads of
K with heads of 64). Halving the kernel's shared memory changed nothing. Per-token logits of a
541-token prompt are bit-identical on both models and the CUDA tests pass.
`bench --pp 0 --tg 128 --depth 2048 --reps 3` against `llama-bench -p 0 -n 128 -d 2048 -r 3`,
alternating, two rounds, tok/s:

| Model | before | after | llama.cpp |
|---|---:|---:|---:|
| Llama-3.2-1B | 463.8 | 513.0, 514.0 | 522.8, 510.7 |
| Mistral-7B | 141.9 | 153.2, 153.1 | 150.4, 149.8 |

## 2026-11-17: CUDA prompt attention: tiles read in 16-byte words, a step ahead

`attn_scores` and `attn_pv` filled their shared-memory tiles a float at a time, each read followed
by its store (16 + 16 a thread in `attn_scores`; 16 + 4 per 32 positions in `attn_pv`). Now a thread
reads 4 `float4` per tile into registers before storing any, and `attn_pv` reads the next 32
positions' tiles while the current ones are multiplied. `RLI_CUDA_PROF=1 bench --pp 512 --tg 0
--reps 3` on the A100, us a launch (512 tokens):

| Model | `attn_scores` before | after | `attn_pv` before | after |
|---|---:|---:|---:|---:|
| Llama-3.2-1B | 255.3 | 202.8 | 304.4 | 181.4 |
| Mistral-7B | 354.9 | 227.9 | 365.0 | 245.4 |
| Qwen3-30B-A3B | 333.7 | 208.7 | 339.6 | 224.9 |

Logits of a 541-token prompt are bit-identical on all three and the CUDA tests pass. pp512 against
llama.cpp, alternating with 8 s rests, two rounds, tok/s: Llama-3.2-1B 12502, 15333 against 14464,
15784; Mistral-7B 3932, 3981 against 4638, 4919; Qwen3-30B-A3B 4043, 4142 against 4195, 4165.

## 2026-11-17: the 64x128 f16 GEMM tile on four warps of four row groups

A warp of `gemm_f16_64x128` now holds all 64 rows' weights for a step (four groups of 16) and
takes a quarter of the tokens, so each read of the token tile from shared memory feeds four
`mma.sync`, where it fed two. `bench_cuda` on the A100, f16 GEMM of 512 tokens, us:

| Tile (rows, tokens, warps, row groups) | 4096x4096 | 14336x4096 | 4096x14336 |
|---|---:|---:|---:|
| 64, 128, 8, 1 (to 9aac7c3) | 203.1 | 596.6 | 717.5 |
| 64, 128, 4, 2 (9aac7c3) | 181.7 | 552.4 | 631.5 |
| 64, 128, 4, 4 (now) | 168.9 | 512.4 | 597.1 |
| 64, 128, 2, 4 | 181.2 | 546.9 | 613.1 |
| 128, 128, 8, 4 | 300.6 | 770.3 | 1020.7 |
| 64, 64, 2, 4 | 195.5 | 686.6 | 682.2 |
| 64, 64, 4, 4 | 222.3 | 773.6 | 763.7 |

The register cap (80, 128, 168) made no difference to any of them, and issuing a step's reads of
both tiles before the first store did nothing either (120.3 us both ways at 256 tokens): the
kernel does not wait on global memory. Logits of a 541-token prompt are bit-identical on all three
models and the CUDA tests pass. pp512 against llama.cpp (`--reps 5`, alternating with 8 s rests,
two rounds), tok/s:

| Model | rli | llama.cpp |
|---|---:|---:|
| Llama-3.2-1B | 13923, 16784 | 15380, 16617 |
| Mistral-7B | 4230, 4138 | 4853, 4957 |
| Qwen3-30B-A3B | 4258, 4270 | 4232, 4237 |

Mistral-7B was 3520 this morning. What is left of its prompt: `gemm_f16` about 60%, `dequant`
Q4_K 14%, attention 12%.

## 2026-11-17: M4 CPU against llama.cpp at 401aeeb

Llama-3.2-1B Q4_K_M, `bench --pp 256 --tg 64 --reps 3 --threads T` against `llama-bench -ngl 0 -t T
-p 256 -n 64 -r 3` (v0.9.0, no BLAS, no Accelerate), alternating with 30 s rests, tok/s:

| Threads | Prompt rli | llama.cpp | Decode rli | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 100.9 | 114.7 | 38.3 | 45.5 |
| 4 | 324.6 | 408.6 | 84.6 | 84.9 |

With `--coarse-acts` the one-thread prompt is 116.4 tok/s.

## 2026-11-17: Metal prompts against llama.cpp by prompt length

M4, `bench --pp N --tg 0 --reps 5 --gpu-layers 999` against `llama-bench -ngl 99 -p N -n 0 -r 5`
(v0.9.0), alternating with 35 s rests, tok/s:

| Model | Tokens | rli | llama.cpp |
|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 16 | 720.0 | 654.4 (± 94) |
| Llama-3.2-1B Q4_K_M | 64 | 1169.1 | 1302.7 |
| Llama-3.2-1B Q4_K_M | 512 | 1371.6 | 1464.2 |
| Mistral-7B Q4_K_M | 16 | 128.0 | 146.0 |
| Mistral-7B Q4_K_M | 64 | 190.7 | 204.7 |
| Mistral-7B Q4_K_M | 512 | 196.0 | 200.4 |

`RLI_METAL_PROF=1` (each dispatch alone in a command buffer, timed on the GPU's clock) says
where a prompt goes: `matmul_h_q4_k_t64` 74-80% and `matmul_h_q6_k_t64` 15-18% at both lengths on
both models, attention 1.2-1.4% at 64 tokens and 4.4-5% at 512, everything else under 4%.

Tile size, Llama-3.2-1B pp512 (`--reps 5`, 30 s rests, two rounds): 32-token tiles only 1203.8,
1201.5 tok/s; 64-token tiles 1338.1, 1334.8; a 128-token half tile on 256 threads (the first 128
decoding the weights, eight simdgroups multiplying) 1271.2. So the 64-token tile stays the largest.

Per token we run 64 tokens as fast as 512 (one 64-token tile either way) and llama.cpp runs 512
slower than 64, so the gap at 512 (2-7%) understates the matmul's: at 64 tokens, where attention
is small, it is 7-11%.

## 2026-11-17: the AMX kernel's float arithmetic after its tile loop: on by default

`time_parts` (branch `parts-1117`, run 44112265695, an AMX Xeon), ns per chunk of 16 rows of Q4_K:
decode 54.2, panel fill 51.9, the AVX-512 loop 37.7 per 16 tokens, the AMX loop 52.4, of which
its arithmetic alone (`settle` on sums that stay put) 27.8. On an EPYC (run 44111663158): fill
72.2, AVX-512 loop 59.9. So the fill is 13-15% of a 128-token chunk, and a repacked copy of the
weights could save no more than that.

`settle` ran after every tile step, each token's float sums read from and written to memory.
Now `run_amx` stores the integer sums of 8 chunks (16 KB for two groups of tokens, so they stay
in L1) and `settle` then runs them through with 16 tokens' sums in registers, as `run16` holds
its four. Bit-equal to AVX-512 still (`amx_block_kernel_equals_avx512_block_kernel_exactly`
passes on the runner). Xeon 6975P-C, `Benchmark` with `base`, pp256 tok/s, two rounds:

| Run | Model, threads | before | after | after, `RLI_AMX=0` |
|---|---|---:|---:|---:|
| 44113113405 (settle after the whole panel) | Llama-3.2-1B, 1 | 92.5, 94.5 | 103.1, 102.6 | |
| 44114046932 (every 8 chunks, against that) | Llama-3.2-1B, 1 | 98.1, 98.3 | 110.7, 110.9 | |
| 44114997185 (against main) | Llama-3.2-1B, 1 | 94.7, 93.1 | 118.6, 117.7 | 112.4, 111.2 |
| 44114997185 | Llama-3.2-1B, 2 | 177.9, 167.8 | 223.8, 219.2 | 212.3, 209.0 |
| 44114997185 | Qwen2.5-0.5B, 1 | 203.3, 206.5 | 232.2, 230.2 | 218.5, 222.4 |
| 44114997185 | Qwen2.5-0.5B, 2 | 379.2, 373.5 | 422.5, 412.5 | 400.9, 403.8 |

("before" ran the old tile kernel, `RLI_AMX=1`.) The tile kernel is 4-6% ahead of AVX-512 now,
so it runs wherever the CPU has AMX; `RLI_AMX=0` turns it off.

## 2026-11-17: x86 against llama.cpp at e92dfcd, four CPUs without AMX

`Benchmark` workflow, `threads=1,2`, Llama-3.2-1B Q4_K_M, llama.cpp's native build. Prompt /
decode tok/s:

| CPU (run) | Threads | rli | rli `--repack` | llama.cpp |
|---|---:|---:|---:|---:|
| EPYC 7763, AVX2 (44117045976) | 1 | 49.3 / 17.9 | 49.2 / 19.5 | 49.3 / 17.3 |
| EPYC 7763 | 2 | 96.5 / 30.9 | 96.7 / 33.5 | 96.6 / 31.9 |
| EPYC 7763 (44117084833) | 1 | 49.3 / 18.5 | 48.9 / 19.7 | 49.0 / 17.9 |
| EPYC 7763 | 2 | 96.8 / 33.6 | 96.7 / 35.0 | 96.6 / 32.3 |
| Xeon 8370C, AVX-512 (44117026280) | 1 | 67.8 / 12.5 | 68.0 / 11.9 | 61.3 / 12.4 |
| Xeon 8370C | 2 | 129.9 / 23.8 | 129.6 / 21.0 | 120.9 / 23.2 |
| EPYC 9V74, AVX-512 (44117007792) | 1 | 97.0 / 26.3 | 96.3 / 31.8 | 83.5 / 29.9 |
| EPYC 9V74 | 2 | 188.0 / 41.9 | 186.0 / 41.6 | 164.3 / 40.5 |
| EPYC 9V45, AVX-512 (44117063465) | 1 | 170.1 / 34.5 | 167.4 / 36.6 | 156.0 / 37.4 |
| EPYC 9V45 | 2 | 312.9 / 57.4 | 326.3 / 56.3 | 312.1 / 52.4 |
| EPYC 9V45 (44117103784) | 1 | 169.8 / 34.5 | 168.4 / 36.3 | 149.8 / 34.9 |
| EPYC 9V45 | 2 | 310.3 / 53.2 | 312.6 / 53.4 | 303.3 / 50.5 |

Prompts are level on AVX2 and 3-16% ahead with AVX-512. One-thread decode on Zen 4 and Zen 5 is
0-12% behind without `--repack` (26.3 against 29.9 on the 9V74) and ahead or level with it.

## 2026-11-17: Xeons with AMX against llama.cpp, the tile kernel on (33a0b92)

`Benchmark` with `cpu_flag=amx_int8`, `threads=1,2`, llama.cpp's native build (its AMX path).
Prompt / decode tok/s:

| CPU (run) | Model | Threads | rli | llama.cpp |
|---|---|---:|---:|---:|
| Xeon 6973P-C (44122568841) | Llama-3.2-1B | 1 | 111.4 / 15.5 | 129.0 / 12.0 |
| Xeon 6973P-C | Llama-3.2-1B | 2 | 202.5 / 27.0 | 256.3 / 22.5 |
| Xeon 6973P-C | Qwen2.5-0.5B | 1 | 218.3 / 30.5 | 139.7 / 19.6 |
| Xeon 6973P-C | Qwen2.5-0.5B | 2 | 395.8 / 53.4 | 276.7 / 36.9 |
| Xeon 6975P-C (44122670519) | Llama-3.2-1B | 1 | 119.1 / 16.3 | 142.6 / 12.3 |
| Xeon 6975P-C | Llama-3.2-1B | 2 | 218.6 / 29.5 | 278.5 / 21.9 |

K-quant prompts are 1.16-1.2x behind on one thread (1.27-1.35x this morning, 1.8x before that)
and 1.27x on two; decode is 1.2-1.35x ahead, and peak memory 862 MiB against 1661.

## 2026-11-17: x86 against llama.cpp after the panel fixes (3f55afd)

`Benchmark` workflow, `threads=1,2`. The AVX2 panel got the AVX-512 one's changes (3f55afd).
Prompt / decode tok/s, rli against llama.cpp's native build:

| CPU (run) | Model | Threads | rli | llama.cpp |
|---|---|---:|---:|---:|
| EPYC 7763, AVX2 (44080708394, at c521434) | Llama-3.2-1B | 1 | 45.8 / 18.2 | 48.9 / 17.9 |
| EPYC 7763 (44080708394) | Llama-3.2-1B | 2 | 89.0 / 33.1 | 96.0 / 31.8 |
| EPYC 7763 (44085078793, at 3f55afd) | Llama-3.2-1B | 1 | 49.0 / 18.3 | 48.9 / 17.5 |
| EPYC 7763 (44085078793) | Llama-3.2-1B | 2 | 94.4 / 32.7 | 95.5 / 31.9 |
| EPYC 7763 (44085078793) | Qwen2.5-0.5B | 1 | 114.1 / 32.6 | 77.9 / 28.7 |
| EPYC 7763 (44085078793) | Qwen2.5-0.5B | 2 | 200.3 / 58.6 | 153.6 / 50.7 |
| Xeon with AMX (44085060758, at 3f55afd) | Llama-3.2-1B | 1 | 109.0 / 16.0 | 138.6 / 11.8 |
| Xeon with AMX (44085060758) | Llama-3.2-1B | 2 | 209.7 / 30.6 | 282.7 / 22.8 |
| Xeon with AMX (44085060758) | Qwen2.5-0.5B | 1 | 221.0 / 32.2 | 136.4 / 20.8 |
| Xeon with AMX (44085060758) | Qwen2.5-0.5B | 2 | 403.1 / 57.7 | 264.9 / 35.3 |

On the Xeon (rli on AVX-512; `RLI_AMX` unset) Llama-3.2-1B prompts are 1.27-1.35x behind, where
they were 1.8x this morning (78.6 against 144.2). Against llama.cpp's AVX2 build there: 111.5
against 61.1.

## 2026-11-17: the AVX-512 panel: what filling it cost (c521434)

`bench_amx` on a Xeon 6975P-C (run 44077130823): a whole AMX step (load 16 rows' weights for a
chunk, load 16 tokens' activations, `tdpbsud`, store) is 17.5 ns, 4.6 of it the multiply, and the
activations' stride (32 to 8192 bytes) changes it by 1-2 ns. The block kernel spends about 107 ns
on the same work, so neither kernel was waiting on multiplies. A diagnostic on branch `amx-parts`
timed the pieces on a Xeon 8573C, ns per chunk of 16 rows:

| Type | Decode 16 rows | Fill the panel (with decode) | AVX-512 loop, 16 tokens | AMX loop, 16 tokens |
|---|---:|---:|---:|---:|
| Q4_K | 70.2 | 150.6 | 41.5 | 59.2 |
| Q5_K | 69.8 | 157.9 | 40.9 | 59.1 |
| Q6_K | 53.9 | 152.3 | 53.2 | 77.1 |
| Q5_0 | 47.7 | 141.9 | 40.0 | 59.1 |
| Q8_0 | 43.4 | 144.4 | 45.7 | 51.8 |

A fill costs what 3-4 groups of 16 tokens do, and the AMX loop's float step (`settle`) costs more
than all of the AVX-512 loop. Filling with a transpose in registers (e11e230) measured nothing by
itself (Q4_K matmul n=64 9.5-9.8 ms either way on two Xeons). Finding a Q4_K/Q5_K super-block's
scales once, not per chunk (c521434; `base=e11e230`, one thread, AMD EPYC 9V74, runs 44080003922,
44079986104 and 44079948936):

| | Before | After |
|---|---:|---:|
| Q4_K matmul n=64, ms | 9.11-9.47 | 7.01-7.86 |
| Llama-3.2-1B pp256, tok/s | 86.6-88.1 | 97.1-98.1 |
| Qwen2.5-0.5B pp256, tok/s | 185.1-194.7 | 192.1-195.1 |

## 2026-11-17: x86 prompts: results written in place, rounding without a call (7559c77)

A profile of a Qwen2.5-0.5B prompt on a Xeon 6975P-C (`Benchmark` workflow, `profile=true`,
`profile_run="--pp 256 --tg 0 --reps 3"`, run 44072280829) had the block kernel at 42% and its
weight decode at 10%; transposing each matmul's [row][token] result took 16%, and quantizing
activations 14% (`roundf` is a call per value on x86-64's baseline). Tasks now write their rows into
the output, and x86 rounds from a truncation. Run 44072998317 (`base=6f3e480`, AMD EPYC 9V74), pp256
tok/s, both alternations:

| Model | Threads | Before | After |
|---|---:|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 1 | 178.1, 175.7 | 188.8, 185.4 |
| Qwen2.5-0.5B Q4_K_M | 2 | 335.2, 336.9 | 364.3, 351.5 |
| Llama-3.2-1B Q4_K_M | 1 | 84.3, 84.7 | 86.4, 86.9 |
| Llama-3.2-1B Q4_K_M | 2 | 161.7, 164.6 | 170.2, 167.1 |

So 4-8% on Qwen and 2-5% on Llama-3.2-1B there, less than the Intel profile's shares. M4,
Llama-3.2-1B pp128 on 4 threads: 331 tok/s, was 330.

The quantizer was still 12% of that prompt on the Xeon (run 44073808388): a block's largest
magnitude was one chain of 32 maxima. With eight running maxima (1df8566; `base=f84d3d3`, one
thread, `RLI_AMX=1` on both sides), pp256 tok/s:

| CPU (run) | Model | Before | After |
|---|---|---:|---:|
| Xeon 6975P-C (44074406644) | Qwen2.5-0.5B | 184.8, 184.7 | 191.0, 195.7 |
| Xeon 6975P-C | Llama-3.2-1B | 79.5, 81.0 | 80.8, 83.3 |
| Xeon Platinum 8573C (44074439768) | Qwen2.5-0.5B | 177.6, 177.9 | 183.1, 182.8 |
| Xeon Platinum 8573C | Llama-3.2-1B | 75.5, 75.0 | 76.2, 76.9 |

## 2026-11-17: an Intel AMX block kernel, exact but slower (opt-in, `RLI_AMX=1`)

llama.cpp's lead on Xeon prompts (below) is its AMX kernels. `run_amx` multiplies a chunk of 16
weight rows into 16 tokens with one `tdpbsud`, on the AVX-512 kernel's panel and float steps. It
agrees with that kernel bit for bit on a Xeon Platinum 8573C and a 6975P-C, and is slower
(`base=4e08472`, `cpu_flag=amx_int8`, one thread, 6975P-C unless noted):

| | AVX-512 | AMX, c6f7bdd (run 44069875416, 8573C) | AMX, e80d25a (run 44071369144) |
|---|---:|---:|---:|
| Q4_K matmul n=64, ms | 8.58-8.85 | 9.96 (base 8.65) | 9.70 |
| Q6_K matmul n=64, ms | 9.59-9.73 | 12.32 (base 9.72) | 11.88-12.49 |
| Llama-3.2-1B pp256, tok/s | 79.4-80.6 | 70.6 (base 83.1) | 68.6-70.7 |

e80d25a shares a weight tile between two groups of tokens and reads a step's sums after the next
step's tiles are issued, as llama.cpp does; it changed little, so the cost is elsewhere and not yet
found. Off unless `RLI_AMX=1`.

## 2026-11-17: x86 on an Intel Xeon 6975P-C, and an AVX-512 coarse path that did nothing (run 44063716638)

Same workflow at ebd2672, which gave `run16` a variant for `--coarse-acts` (a chunk's sum times the
rows' scale, a group's times the activations' once). The runner was an Intel Xeon 6975P-C (AVX-512
VNNI, AMX), 4 logical CPUs. Prompt / decode tok/s:

| Model | Threads | rli | rli `--coarse-acts` | llama.cpp native | llama.cpp AVX2 build |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 1 | 163.0 / 32.1 | 164.5 / 31.5 | 137.5 / 20.7 | 92.1 / 15.3 |
| Qwen2.5-0.5B Q4_K_M | 2 | 301.9 / 56.4 | 304.6 / 56.6 | 272.2 / 40.1 | 178.9 / 26.5 |
| Llama-3.2-1B Q4_K_M | 1 | 78.6 / 15.8 | 77.7 / 16.1 | 144.2 / 12.4 | 61.0 / 14.9 |
| Llama-3.2-1B Q4_K_M | 2 | 156.0 / 29.5 | 152.7 / 29.7 | 285.9 / 22.8 | 120.7 / 24.5 |

The coarse path changed nothing (77.7 against 78.6), so it was removed again; it was never measured
on AMD. On this CPU Llama-3.2-1B prompts are 1.8x behind llama.cpp's native build, against 1.2x on
the EPYC 9V45 below: llama.cpp is as fast on both (144 and 148), rli is not (79 and 124). Decode is
ahead on both models, and Qwen prompts are.

## 2026-11-17: x86 against llama.cpp at 58ff301 (run 44060706489)

`Benchmark` workflow, `threads=1,2`, llama.cpp v0.9.0 built both ways. AMD EPYC 9V45 (AVX-512
VNNI), 4 logical CPUs; prompt 256 tokens, decode 64, 3 reps. Prompt / decode tok/s:

| Model | Threads | rli | rli `--repack` | llama.cpp native | llama.cpp AVX2 build |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 1 | 262.9 / 56.2 | 263.3 / 59.0 | 187.9 / 55.4 | 118.7 / 51.2 |
| Qwen2.5-0.5B Q4_K_M | 2 | 502.6 / 88.7 | 474.6 / 83.4 | 368.0 / 71.2 | 230.3 / 67.0 |
| Llama-3.2-1B Q4_K_M | 1 | 124.1 / 33.4 | 124.4 / 35.0 | 147.9 / 35.2 | 69.6 / 34.5 |
| Llama-3.2-1B Q4_K_M | 2 | 238.9 / 45.3 | 244.2 / 45.9 | 288.3 / 45.9 | 137.3 / 45.7 |

(rli's numbers are from the tables beside the native build; beside the AVX2 build they were within
2%.) Ahead or level everywhere except Llama-3.2-1B prompts against the native build, 16-17% behind,
and its one-thread decode without `--repack`, 5% behind. First token 1.01 s against 1.63 s (Qwen)
and 2.03 against 2.16 (Llama); peak RSS 454 against 580 MiB and 864 against 1331.

## 2026-11-17: `--coarse-acts`: one activation scale per 256 values for CPU prompts (opt-in)

Off by default. `Q8Act::coarse` gives every block of a 256-value group the group's scale, as
llama.cpp's Q8_K does, and the NEON block kernel then keeps a K-quant super-block in integers
(`rows2_coarse`: a chunk's results times its 6-bit scale, and its min times the chunk's sum of
activations, one `mla` each; the float scales once per super-block). Decode keeps a scale per 32.
`RAYON_NUM_THREADS=1 bench_matvec`, 5632 x 2048, 64 tokens, ms, per-32 -> coarse: Q4_K 6.26 ->
5.43, Q5_K 7.52 -> 6.78, Q6_K 7.82 -> 6.76; the other types are unchanged (same kernel).

`bench <model> --pp 128 --tg 0 --reps 3 --threads N [--coarse-acts]`, M4 CPU, tok/s, and the
largest logit difference from the `--precise` reference over a 578-token prompt (`dump_logits`,
batched; top-1 the same in every case):

| Model | Threads | per-32 | coarse | llama.cpp | logits per-32 | coarse |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 1 | 103.1 | 119.4 | 116.4 | 0.16 | 0.32 |
| Llama-3.2-1B Q4_K_M | 4 | 328.9 | 376.4 | 411.9 | | |
| Qwen2.5-0.5B Q4_K_M | 1 | 274.5 | 283.3 | 117.2 | 0.37 | 0.78 |
| Qwen2.5-0.5B Q4_K_M | 4 | 864.8 | 882.3 | 372.7 | | |

On x86 the flag only changes the quantization: the kernels there have no coarse path (one for
AVX-512 was tried and removed, see the x86 entry of this date), so it costs accuracy for nothing.

More threads, Llama-3.2-1B Q4_K_M (`--pp 128 --tg 32 --reps 3`; llama.cpp `-t N -p 128 -n 32 -r 3`).
The M4 has 4 performance and 6 efficiency cores; rli defaults to one thread per logical core (10),
llama.cpp to 4 here:

| Threads | pp128 rli | rli `--coarse-acts` | llama.cpp | tg32 rli | llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 4 | 329.5 | 376.4 | 403.5 | 84.7 | 85.0 |
| 6 | 385.3 | | 442.1 | 101.2 | 106.0 |
| 10 | 458.7 | 523.5 | 529.1 | 105.1 | 96.1 |

So with each engine's defaults rli is ahead (458.7 against 403.5, 105.1 against 84.9); at equal
thread counts its prompts are 13-18% behind without the flag and 1-7% with it.

Mistral-7B-Instruct-v0.3 Q4_K_M (`--pp 64 --tg 16 --reps 2`; llama.cpp `-p 64 -n 16 -r 2`):

| Threads | pp64 rli | rli `--coarse-acts` | llama.cpp | tg16 rli | llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 4 | 45.9 | 53.9 | 58.4 | 16.2 | 16.2 |
| 10 | 67.8 | | 78.1 | 22.0 | 19.9 |

## 2026-11-16: CPU prompts: the steps between matmuls, off the one thread

`sample` of a four-thread prompt showed the workers waiting 6-8% of the time while the main thread
ran the per-token steps of a layer. `Rope::apply` found each angle (`powf`, `sin_cos`) again for
every head; it now finds them once per token. The norms and the rotation of a chunk's tokens run on
the pool. Llama-3.2-1B Q4_K_M, `bench --pp 128 --tg 32 --reps 3 --threads 4`, alternated, tok/s:

| | pp128 | tg32 |
|---|---:|---:|
| before | 317.7 | 83.7 |
| angles once per token | 325.6 | 84.8 |
| norms and rotation on the pool | 333.4 | 85.0 |

One thread: 102.8 -> 103.8 and 38.4 -> 38.4. llama.cpp: 411.9 and 85.2 on four threads.

## 2026-11-16: NEON block kernel: K-quant scale decode inlined

`k_scales` stayed a call from `rows2` (a `#[target_feature]` function is only inlined at the
compiler's discretion), returning 16 vectors through the stack once per super-block and row pair.
Marked `#[inline(always)]`. `RAYON_NUM_THREADS=1 bench_matvec`, 64 tokens, ms: Q4_K 6.55 -> 6.35,
Q5_K 7.83 -> 7.65. Llama-3.2-1B Q4_K_M, `bench --pp 128 --tg 0 --reps 3 --threads N`, alternated:
one thread 100.1 -> 102.9 tok/s (llama.cpp 116.4), four 309.3 -> 318.5 (411.9).

## 2026-11-16: NEON Q4_K/Q5_K row kernel: multipliers taken by lane

`k_rows` multiplied each sub-block's dot product by a multiplier it had stored as i32 and loaded
into every lane. The compiler saw through the store and, since the multipliers came from a 16-bit
product, broadcast and widened one again for every sub-block (`dup.4h` + `sshll`, 16 operations a
super-block; asking for the lane directly compiled to the same). Computed with widening multiplies
(`smull`), they are 32-bit from the start and `mla` takes its lane. The mins are also negated once
per super-block as a scalar. `RAYON_NUM_THREADS=1 bench_matvec`, 5632 x 2048, ms: Q4_K 0.226 ->
0.198, Q5_K 0.355 -> 0.315. Four integer sums a super-block instead of two changed nothing.

Llama-3.2-1B Q4_K_M, `bench --pp 0 --tg 64 --reps 3 --threads N`, alternated, tok/s: one thread
35.1 -> 38.2 (llama.cpp 45.6), two 66.3 -> 71.6, four 83.2 -> 83.5 (85.2). Logits and `eval_quant`
as before (the arithmetic is the same).

## 2026-11-16: NEON one-row kernels for Q8_0, Q4_0, Q5_0: four sums

These kernels were waiting on their one float sum after all: the same matrix laid out with longer
rows ran slower (`bench_matvec` with 2048 x 5632 turned to 32768 columns: Q8_0 0.296 -> 0.383 ms),
because shorter rows let consecutive rows overlap. Blocks now go into four sums in turn, in an inner
loop of constant length. Two earlier attempts changed nothing or lost 5-12% because the sums ended
up in memory: one indexed them by `block % 4`, the other passed the index to a closure.
`RAYON_NUM_THREADS=1 bench_matvec`, 5632 x 2048, ms: Q8_0 0.292 -> 0.231, Q4_0 0.293 -> 0.241,
Q5_0 0.324 -> 0.309.

Qwen2.5-0.5B Q4_K_M, `bench --pp 0 --tg 64 --reps 3 --threads N`, alternated: one thread 74.8 ->
78.8 tok/s (llama.cpp 80.5), four threads 155.7 -> 157.3 (156.4). Logits per token against the
`--precise` reference 0.35, top-1 the same; `eval_quant` KL mean 0.0017, top-1 agreement 96.0%.

## 2026-11-16: NEON one-row kernels for Q8_0, Q4_0, Q5_0: fewer vector operations per block

A block's f16 scale is loaded straight into a vector register (`ld16`; it went through a general
one), the multiply and add of its sum are one fused operation, and the Q5_0 decoder builds its
weights with `bsl` and `sri` from the inverted high bits. `RAYON_NUM_THREADS=1 bench_matvec`,
5632 x 2048, ms per matvec: Q8_0 0.298 -> 0.292, Q4_0 0.322 -> 0.293, Q5_0 0.354 -> 0.324.

Qwen2.5-0.5B Q4_K_M, `bench --pp 0 --tg 64 --reps 3 --threads N`, alternated: one thread 67.1 ->
74.9 tok/s, four threads 150.9 -> 155.9. Logits against the `--precise` reference 0.37 batched,
0.35 per token, top-1 the same; `eval_quant` KL mean 0.0017, top-1 agreement 96.0%.

Against llama.cpp built with `-DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_METAL=OFF`
(`llama-bench -t N -p 128 -n 64 -r 3`; the build used for the entries above had Accelerate on,
and its Qwen prompts did not change with the thread count: 511, 480, 547 tok/s at 1, 2, 4):

| Model | Threads | pp128 rli | llama.cpp | tg64 rli | llama.cpp |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 1 | 270.7 | 117.2 | 74.9 | 80.5 |
| Qwen2.5-0.5B | 4 | 814.8 | 372.7 | 155.9 | 156.4 |
| Llama-3.2-1B | 1 | 99.6 | 116.4 | 35.2 | 45.6 |
| Llama-3.2-1B | 4 | 307.5 | 411.9 | 83.5 | 85.2 |

## 2026-11-16: NEON Q5_0 decoder kept in vector registers

A Q5_0 block's 32 high bits were moved byte by byte from general registers into vector ones. `q5_0`
loads the word into every lane, spreads its bytes with a table, and turns a clear bit into 0xf0
(the nibble less 16), so there is no subtraction either. `RAYON_NUM_THREADS=1 bench_matvec`, Q5_0
5632 x 2048: matvec 0.553 -> 0.354 ms, 64-token matmul 6.54 -> 5.80 ms.

Qwen2.5-0.5B Q4_K_M (two thirds of what a token reads is Q5_0), `bench --pp 128 --tg 64 --reps 3
--threads N`, alternated, tok/s:

| Threads | pp128 before | after | tg64 before | after | llama.cpp tg64 |
|---:|---:|---:|---:|---:|---:|
| 1 | 249.9 | 268.6 | 51.7 | 67.1 | 79.7 |
| 4 | 757.1 | 805.2 | 132.8 | 151.9 | 155.7 |

Logits against the `--precise` reference unchanged (0.37, top-1 the same). Unrolling the Q8_0,
Q4_0 and Q5_0 loops over two sums changed nothing (0.298 / 0.322 / 0.551 ms), so they are not
waiting on their sums.

## 2026-11-16: NEON block kernel (prompts): token groups of 16

`dot_block` decoded each row pair's weights once per group of 8 tokens; with 16 the decode is shared
by twice as many `smmla`. `RAYON_NUM_THREADS=1 bench_matvec`, 5632 x 2048, 64 tokens, ms:

| | Q8_0 | Q4_0 | Q5_0 | Q4_K | Q5_K | Q6_K |
|---|---:|---:|---:|---:|---:|---:|
| groups of 8 | 5.54 | 6.03 | 8.14 | 6.77 | 9.70 | 10.18 |
| groups of 16 | 5.25 | 5.46 | 6.54 | 6.55 | 7.83 | 8.00 |

`bench --pp 128 --tg 0 --reps 3 --threads N`, alternated: Qwen2.5-0.5B Q4_K_M (Q5_0 and Q8_0),
4 threads, 663.1 -> 760.8 tok/s (llama.cpp 552); Llama-3.2-1B Q4_K_M (its layers are mostly Q4_K),
one thread 96.6 -> 99.8 (llama.cpp 116.3), 4 threads 311.2 -> 309.5 (411.4).

What is left on Llama-3.2-1B is the kernel: with 4 threads each spends 82% of its time in it and
6% waiting, and the kernel alone scales 3.5x (6.27 -> 1.80 ms). `smmla` costs as much per multiply
as `sdot` on the M4 (0.127 ns for 32 against 0.062 ns for 16, 16 independent chains), so a pair of
rows and tokens over 32 weights is 2.25 cycles of all four vector pipes before the three float
operations that apply the scales per 32 activations (llama.cpp has one activation scale per 256).
Writing each task's results straight into the token outputs instead of transposing afterwards
gained 1%, within noise, so it was dropped.

## 2026-11-16: NEON Q6_K decode kernel: fewer instructions per chunk

The one-row Q6_K kernel is bound by instruction count, not by a chain (about 21 vector operations
per 32 weights on four pipes). A chunk's weights now take two or three operations per 16 where they
took five (`sli` inserts the high bits), and the 16 scales are widened to i32 once per super-block
and loaded into lanes, where each was moved from a general register. `RAYON_NUM_THREADS=1
bench_matvec`, Q6_K 5632 x 2048: 0.434 -> 0.380 (decode) -> 0.354 ms (scales). Precomputing a
super-block's eight float scales per token as well was slower (0.404 ms), so that stays scalar.

Llama-3.2-1B Q4_K_M, `bench --pp 0 --tg 64 --reps 3 --threads N`, alternated: one thread 31.7 ->
35.2 tok/s (llama.cpp 45.5), four threads 82.7 -> 83.1 (85.3). Logits per token against the
`--precise` reference 0.17, top-1 unchanged; `eval_quant` KL mean 0.0005, top-1 agreement 97.6%.

## 2026-11-16: NEON decode kernel for Q4_K/Q5_K in integers, on the Apple M4 CPU

The one-row NEON kernel added each 32-weight chunk's dot product to one float sum, and subtracted
its min term from one scalar, so every chunk waited on the one before it. `k_rows` now does what the
AVX2 kernel does: sub-block scale times activation ratio as an integer multiplier, i32 sums over a
super-block (two, taken in turn), one float multiply-add per super-block, and the mins as two
vectors. The block kernel's `k_scales` (14% of a one-thread prompt in `sample`) builds its scales
with vectors instead of byte by byte, and the dense SwiGLU runs on the pool (4 threads, pp128:
299.8 -> 309.6, alternated twice).

`RAYON_NUM_THREADS=1 bench_matvec`, 5632 x 2048, ms per matvec: Q4_K 0.389 -> 0.227, Q5_K 0.474 ->
0.355; Q4_0, Q5_0, Q8_0 and Q6_K unchanged (dealing their chunks over four sums indexed by block ran
5-12% slower, so they keep one).

`bench <model> --pp 128 --tg 64 --reps 2 --threads N` (CPU), before and after alternated with 15 s
rests; llama.cpp (`-DGGML_BLAS=OFF`) `llama-bench -ngl 0 -t N -p 128 -n 64 -r 2`. Llama-3.2-1B
Q4_K_M, tok/s:

| Threads | pp128 before | after | llama.cpp | tg64 before | after | llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 85.0 | 96.4 | 116.3 | 23.4 | 31.8 | 45.5 |
| 2 | 157.9 | 178.4 | 229.2 | 45.1 | 60.5 | 81.1 |
| 4 | 273.4 | 310.7 | 411.4 | 71.2 | 82.9 | 85.3 |

Qwen2.5-0.5B Q4_K_M (mostly Q5_0 and Q8_0), 4 threads: pp128 648.7 -> 665.9, tg64 130.6 -> 130.9.

Still behind llama.cpp per core: 1.2x on prompts and 1.4x on decode with one thread. The model's
other 40% of bytes are Q6_K, whose kernel is unchanged. Logits against the `--precise` reference
(Llama-3.2-1B, 578-token prompt): 0.16 batched, 0.16 per token, top-1 unchanged; `eval_quant`
KL mean 0.0005, top-1 agreement 99.2%.

## 2026-11-16: Metal MoE decode: two-row expert matvecs, fused with what follows them

Qwen3-30B-A3B Q4_K_M, same commands and protocol as the entry below. tg48, tok/s:

| | tok/s |
|---|---|
| before | 37.9 |
| two-row `matvec_id` kernels; gate, up and SwiGLU of the chosen experts as one dispatch | 39.7 |
| the experts' down matvecs and their weighted sum as one dispatch (`matvec_id_add`) | 43.5 |
| llama.cpp | 42.0-42.3 |

The last step gained more than a saved dispatch: an expert's down matrix has 768 columns, 12
units of 64, so 20 of a simdgroup's 32 lanes had nothing to do; dealing all 8 experts' units
over the lanes gives each three.

## 2026-11-16: Metal MoE prompts: experts side by side, and 600 MB of scratch that wasn't needed

Qwen3-30B-A3B Q4_K_M (18.6 GB) on the 24 GB M4, every layer offloaded; alternating, rested.

    bench models/Qwen3-30B-A3B-Q4_K_M.gguf --pp <n> --tg 48 --reps 3 --gpu-layers 999
    llama-bench -m models/Qwen3-30B-A3B-Q4_K_M.gguf -ngl 99 -p <n> -n 48 -r 3

| | before | after | llama.cpp |
|---|---|---|---|
| pp128 | 121-125 | 254 | 284-288 |
| pp512 | | 290 | fails: Insufficient Memory |
| tg48 | 37.9 | 37.9 | 42.0 |
| peak memory footprint, pp128 | 784 MB | 185 MB | 190 MB |

- **The gate and up scratch was a chunk of vocabulary-sized rows.** `max_ff` took the most rows
  of any matrix with n_embd columns, which includes the output head: 2 x 512 x 151936 floats,
  622 MB of GPU memory (525 MB on Llama-3.2-1B, whose footprint went 682 -> 218 MB). On this
  model the machine has about 15 MB to spare, so it also decided what else could run: Metal
  fails a command buffer with "Insufficient Memory" when its buffers can't all be wired, and a
  larger scratch that still fits slows everything (the same pp128 with scratch for 512 tokens:
  165 tok/s against 253). The batch scratch is now sized for the longest chunk seen.
- **A layer's experts run side by side.** Per expert there was a gather, three matmuls, the
  activation and a scatter, each waiting for the one before: 640 waits a layer for a few rows
  of work each. Now one gather of every (token, expert) pair sorted by expert, each expert's
  gate and up over its own rows with no barrier between them, one activation, every down, and
  one combine per token (`moe_combine_rows`). With the barriers put back: 85 tok/s against 153
  (measured at 64 tokens a group).
- What remains is the small tile: a chunk of 128 tokens gives an expert 8 rows on average, so
  all 17 GB of experts are decoded for 8-token tiles, at the 37 GB/s that dense 16-token
  prompts get too (llama.cpp: 41).

## 2026-11-16: Metal prompts: direct 16-weight decoders, a matmul that adds into its output

Same protocol as the decode entry below (alternating, rested). pp512, tok/s:

| model | before | after | llama.cpp |
|---|---|---|---|
| SmolLM2-135M | 7170 | 7710 | 8500-9200 |
| Qwen2.5-0.5B | 2910 | 3146 | 3375 |
| Llama-3.2-1B | 1306 | 1327 | 1418 |
| Mistral-7B | 183 | 187.5 | 196.6 |

Decode is unchanged (363, 184.6, 106.9, 21.7).

- **Q4_0, Q5_0, Q8_0, F16 and F32 tiles decode their 16 weights directly**, a word at a time,
  where they went through the 32-weight scalar decoders and an array. Q4_K_M files of small
  models hold Q5_0 and Q8_0 matrices: Qwen2.5-0.5B 2910 -> 3086, SmolLM2 7170 -> 7607.
- **`matmul_add`**: the output and down projections add into the residual stream, as decode's
  matvecs do, saving a pass over n x n_embd per projection. A whole tile adds what is in y
  after its last step (`acc * I + y`); seeding the sums with y under `if (p.add)` put the
  matrices in memory and ran prompts 3x slower (Qwen2.5-0.5B: 828 tok/s).
- The tile step is written out twice, with and without its second 32-column chunk, in place
  of a test per step, and `add`, `axpy`, `swiglu` and the cache stores take four values a
  thread. Together with the above: Llama-3.2-1B 1306 -> 1327.

- Later the same day: a Q4_K tile step reads each word once for both of its chunks (they are
  the low and high nibbles of the same bytes; `deq16_q4_k_x2`). Llama-3.2-1B pp16 672 -> 700,
  pp512 1327 -> 1340; Mistral-7B pp512 187.5 -> 189. Short prompts against llama.cpp after
  it (pp16 / pp32 / pp64): Llama-3.2-1B 700 / 950 / 1156 against 791 / 1097 / 1280, Mistral-7B
  126.5 / 160 / 187 against 142 / 186 / 196, Qwen2.5-0.5B 1208 / 1787 / 2244 against
  1422 / 2067 / 2793. A tile matmul over 8192x2048 Q4_K costs 0.13 ms plus 9.9 us a token
  (`bench_metal`-style run over distinct matrices: 0.207, 0.277, 0.445 and 0.76 ms for 8, 16,
  32 and 64 tokens); storing a thread's weights eight halves at a time changed nothing.

Where a 512-token prompt goes (skipping one kernel class at a time): the matmuls are 90% on
Llama-3.2-1B and 80% on Qwen2.5-0.5B; on SmolLM2 they are 66%, attention 25%.

## 2026-11-16: Metal decode against llama.cpp: two-row matvecs, fewer stages per layer

Same machine and builds as the entry below. The two engines alternate with 30-45 s of rest
before each run: back to back, whichever runs second inherits the other's heat (consecutive
Mistral-7B runs fell from 20.5 to 19.0 tok/s), and an animated wallpaper was enough to add
several percent of noise.

    bench <model> --pp 512 --tg 128 --reps 3 --gpu-layers 999
    llama-bench -m <model> -ngl 99 -p 512 -n 128 -r 3

| model | tg128 before | tg128 after | llama.cpp | pp512 | llama.cpp pp512 |
|---|---|---|---|---|---|
| SmolLM2-135M | 222 | 363 | 326 | 7170 | 9180 |
| Qwen2.5-0.5B | 153.5 | 185.2 | 177.9 | 2910 | 3382 |
| Llama-3.2-1B | 92.8 | 106.8 | 107.2 | 1306 | 1422 |
| Mistral-7B | 18.4-19.1 | 21.7 | 21.3 | 183 | 196 |

Decode is ahead on three models and level on Llama-3.2-1B. Prompts are 6.5-8% behind on the
two larger models, 14% on Qwen2.5-0.5B and 22% on SmolLM2 (these rested figures replace the
"level on Mistral-7B" of the entry below, which was taken back to back).

A decoded token is weight streaming plus what each dispatch adds. Llama-3.2-1B reads 799 MB a
token; at the ~100 GB/s the kernels reach that is 8.0 ms, and the token took 10.8.

- **Two rows a simdgroup, weights a word at a time.** A lane takes 64 columns (K-quants: the
  two 32-weight chunks sharing their bytes) or one block (Q4_0, Q5_0, Q8_0) of two rows, reads
  x once for both, and assembles four weights per 32-bit word (`bench_metal`, GB/s, matvecs
  back to back): Q4_K 4096x4096 71.7 -> 85-92; Q6_K 78.5 -> 89-98; Q4_0 59 -> 78, Q5_0 66 -> 86.
  One row a lane was 87 where two reach 100: x is half the loads. Values indexed by a loop (an
  array of x, a `uint4` of weights) are kept in memory and ran 10-25% slower, so the kernels
  are written without them. Four rows a simdgroup is 8% faster on the output head (Q6_K
  128256x2048: 2347 -> 2176 us) and slower on a layer's matrices, so it is used from 16384 rows.
- **Dispatches that must wait cost 5-9 us each.** `bench_metal`, Q4_K 2048x2048: 33 us after a
  barrier, 24 when it may overlap its neighbour; a small kernel (`add`) costs 1.1-2 us and an
  8-row matvec 4.1, so it is the matvec's last threads finishing and the next one's starting,
  not the hand-over. The encoder is concurrent now with a barrier before each dispatch that
  isn't marked `free`: Q, K and V run together, as do RoPE and the cache stores. A dense layer
  went from 13 stages that wait to 8: the output and down matvecs add into the residual
  stream, gate, up and the SwiGLU are one kernel (the pair kernel's two rows taken from two
  matrices), K is rotated straight into the cache, a bias is added by its matvec, and decode
  attention over one chunk of positions writes its result without the merge pass.
- **Decode attention** (144 positions, Llama-3.2-1B): 0.41 -> 0.12 ms a token with four values
  per load and the positions dealt out over the threads sharing a dim group.
- **rmsnorm** with a thread per two values: 3.7 -> 2.7 us (256 -> 1024 threads; 32 threads took
  17 us).
- **The first layer is submitted before the rest is encoded** (`Batch::start`): +0.5%.

Not kept: one row a lane, 16-byte weight loads (87 GB/s against 100), threadgroups of 1, 2, 8
or 16 simdgroups (no change), thread QoS (no change), `sleep` then poll (oversleeps by 1 ms+).

Polling for completion instead of sleeping in `waitUntilCompleted` gave Llama-3.2-1B another
3.5% on a cool machine (106.5 -> 110.2 tok/s): with a CPU core awake the GPU itself streams
faster (Q4_K 8192x2048: 84 -> 91 GB/s). Not adopted: it holds a core at 100%. llama.cpp gets
part of this from its thread pool's polling (`llama-bench --poll 0`: 105.5 tok/s, default 107,
`--poll 100` 108.3).

## 2026-11-16: Metal prompts against llama.cpp: half tiles, a 64-row matmul, matrix-unit attention

Apple M4 (24 GB), Q4_K_M files, every layer on Metal, llama.cpp v0.9.0 (cd959ba) built with
Metal and `-DGGML_BLAS=OFF`. tok/s, one run after the other on a quiet machine:

    bench <model> --pp N --tg 128 --reps 3 --gpu-layers 999
    llama-bench -m <model> -ngl 99 -p N -n 128 -r 3

| model | test | before | after | llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B | pp512 | 757.5 | 1314.6 | 1395.0 |
| Llama-3.2-1B | pp16 | 279.1 | 611.1 | 796.1 |
| Llama-3.2-1B | tg128 | 92.5 | 92.8 | 110.6 |
| Qwen2.5-0.5B | pp512 | 1689.7 | 2896.4 | 3358.3 |
| Qwen2.5-0.5B | pp16 | | 996.2 | 1447.3 |
| Qwen2.5-0.5B | tg128 | 153.3 | 153.5 | 182.3 |
| Mistral-7B | pp512 | 117.9 | 181.6 | 181.9 |
| Mistral-7B | pp16 | | 81.4 | 116.5 |
| Mistral-7B | tg128 | 19.1 | 18.4 | 21.2 |

Prompts went from 1.6-2x behind to level on Mistral-7B, 6% behind on Llama-3.2-1B and 14% on
Qwen2.5-0.5B; short prompts are 1.3-1.45x behind and decode (untouched here) 16-19%.

What moved Llama-3.2-1B pp512, in order (tok/s): half-precision tiles with f32 sums 757 -> 791;
decoding weights into registers before the barrier 839; every thread loading the same amount
(32 weights and 32 activations) and full tiles stored straight to `y` 940; 64 columns per step
973; a 64x64 tile on four simdgroups 1044; batched attention on the matrix units with an online
softmax 1192; K and V staged per 32 keys for the query heads of a KV head 1254; 512-token chunks
1284; a kernel per head size 1344 (with run-time loop bounds the compiler keeps the matrices in
memory). A 64x128 tile on eight simdgroups was slower. The later odd-chunk fix (a matrix whose
columns are an odd multiple of 32) and the tile sizes below cost about 2%.

Short prompts: one 64-token tile cost the same however few tokens it held, so a tile is now
compiled for 8, 16, 32 and 64 tokens and the smallest that fits the rest is used. Llama-3.2-1B:

| tokens | 2 | 4 | 5 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| before (matvec under 5, else a 64-token tile) | | 126.4 | 88.2 | 140.3 | 279.1 | 549.9 | 1062.5 |
| after | 95.9 | 188.5 | 235.5 | 375.1 | 622.0 | 859.1 | 1060.2 |
| llama.cpp | | 313.9 | 388.8 | 621.4 | 802.6 | 1109.2 | 1290.2 |

A pass costs about 17 ms plus 0.68 ms a token there (a decoded token is 10.8 ms).

Where the rest of pp512 goes (Llama-3.2-1B, about 390 ms): the multiplies alone are ~275 ms
(the GPU's matrix units reach about 3.6 TFLOPS), weight reads and decode ~32 ms, activation
reads ~27 ms, tile loads ~15 ms, attention ~30 ms, other kernels ~20 ms.

Accuracy, last-token logits of a 97-token prompt against `--precise` (which keeps f32 tiles and
an f32 cache): 0.0072 on Llama-3.2-1B, 0.0111 on Qwen2.5-0.5B, 0.0035 on Mistral-7B, top-1
unchanged. `--precise` batched against `ref_forward.py`: 2.98e-5.

## 2026-11-15: CUDA prompts: experts grouped per chunk, 512-token chunks

Same A100, Q4_K_M, all layers offloaded, `bench --pp 512 --tg 128 --reps 5`, each build twice;
`--pp 2048 --tg 0 --reps 2` once. tok/s. The baseline is ab28911, so the rows include the
section below.

| Model | Measure | ab28911 | Now | llama.cpp |
|---|---|---:|---:|---:|
| Llama-3.2-1B | pp512 | 9048-9459 | 12042-15164 | 14500.7 |
| Llama-3.2-1B | pp2048 | 7238 | 10012 | |
| Mistral-7B | pp512 | 2169-2174 | 3424-3479 | 4911.9 |
| Mistral-7B | pp2048 | 1726 | 2336 | |
| Qwen3-30B-A3B | pp512 | 802-803 | 3859-3879 | 4241.7 |
| Qwen3-30B-A3B | pp2048 | 712 | 2214 | |

Llama's pp512 takes 35-45 ms and varies by ±2500 tok/s from run to run. Decode (tg128) did
not change: 595-611 / 171 / 195. Still behind llama.cpp on prompts: Mistral 1.4x, Qwen3 1.1x.

Qwen3-30B-A3B pp512, step by step (each measured twice, within 0.3%):

| Step | tok/s |
|---|---:|
| One int8 matvec per (token, expert) pair, after the section below | 828-831 |
| Pairs grouped by expert (`moe_group`), `dp4a` matmul per expert (`mmq_*_id`) | 1554-1555 |
| An expert's pairs dealt out to the 8 warps in turn, not 8 to a warp | 1812-1814 |
| Q4_K stacks decoded to f16 in the block, f16 `mma.sync` (`gemm_q4_k_id`) | 2862-2865 |
| The same for Q6_K stacks (`gemm_q6_k_id`) | 3115 |
| 512-token chunks | 3932-3947 |

- **Grouping.** A 256-token chunk has 2048 pairs over 128 experts, so each expert's three
  matrices were decoded 16 times a chunk on average. `moe_group` (one block: count, prefix
  sum, scatter) lists the pairs expert by expert, and block (row tile, expert) runs that
  expert's rows against all of its pairs.
- **Token tiles of the `dp4a` kernel.** 16 / 32 / 64 pairs per pass: 1590 / 1700 / 1810
  tok/s. Smaller tiles let more blocks share a multiprocessor but decode a busy expert again;
  the profile had the kernel at 73% of the prompt either way, bound by the multiply.
- **f16 in the block.** Writing the expert stacks out as f16 first, as the dense GEMM does,
  would move 600M weights per layer and chunk through device memory (about 160 ms a prompt
  at the dequantizer's rate). Decoding into shared memory has no such traffic.
- **512-token chunks** halve the decodes per token for every matrix, dense ones included:
  pp512 Llama 12.4k -> 14.1k, Mistral 2720 -> 3536, Qwen3 3115 -> 3940. The engine's
  cancellation poll follows (`Model::prompt_slice`), only when every layer is on CUDA.

Profile of a Qwen3 prompt before the Q6_K kernel and the larger chunk (`RLI_CUDA_PROF=1`,
ms per 512 tokens): experts 78 (Q4_K, f16) + 37 (Q6_K, `dp4a`), dense GEMM 28, attention
(`attn_scores`, `attn_pv`, `attn_softmax`) 39, dequant 10, router 8.

Logits against `--precise` (largest difference; top-1 always unchanged), on a prompt of
about 660 (Llama), 820 (Mistral) and 760 (Qwen3) tokens, so two chunks: Llama 0.063 (was
0.184), Mistral 0.075 (was 0.691). Qwen3 over eight prompt lengths from about 150 to 790
tokens: 0.37-1.04, mean 0.59 (was 0.50-0.92, mean 0.66), KL lower or equal each time; its
largest differences come with expert choices that flip. `--precise` batched against
per-token on the two-chunk prompt: 1.1e-5 / 6.3e-5 / 8.1e-6. Token counts are estimated from
the 14-sentence version of the prompt (357 / 444 / 408).

## 2026-11-15: long CUDA prompts through an f16 tensor-core GEMM

llama.cpp's CUDA backend writes a quantized matrix out as f16 and multiplies it with cuBLAS for
batches of 64+ tokens. Prompt chunks of 64+ tokens (`GEMM_MIN_TOKENS`) now do the same with our
own kernels: `to_f16` converts the activations once per matmul input, `dequant_*` writes the
matrix to an f16 scratch buffer, and `gemm_f16_*` multiplies them with `mma.sync` m16n8k16
(f16 inputs, f32 sums). Same A100, Q4_K_M, all layers offloaded, `bench --pp 512 --tg 128
--reps 3`, each build twice (Llama: `--reps 10`, three times, as its 50 ms prompt is noisy);
tok/s. The baseline is ab28911.

| Model | pp512 before | pp512 now | llama.cpp |
|---|---:|---:|---:|
| Llama-3.2-1B | 9426-9807 | 12069-12598 | 14500.7 |
| Mistral-7B | 2160-2166 | 2716-2722 | 4911.9 |
| Qwen3-30B-A3B | 811-812 | 828-831 | 4241.7 |

So prompts are still behind: 1.2x, 1.8x and 5.1x. Qwen3 barely moved because 81% of its prompt
time is the experts, which still run as one int8 matvec per (token, expert) pair.

Logits of a 357-444 token prompt against `--precise` (max difference; top-1 unchanged): Llama
0.164 -> 0.064, Mistral 0.393 -> 0.070, Qwen3 1.017 -> 1.055 (its experts are still int8).
F32 and F16 weights keep the f32 matmul: on them the GEMM's f16 activations are the only
rounding there is (0.0026 on the tiny test model, where batched and per-token otherwise agree
to 1e-3).

`bench_cuda`, one matrix against 256 tokens:

| Matrix | dequant us | GEMM us | GEMM TFLOPS |
|---|---:|---:|---:|
| Q4_K 4096x4096 | 45.8 | 120.5 | 71 |
| Q4_K 14336x4096 | 146.0 | 352.1 | 85 |
| Q4_K 4096x14336 | 148.2 | 436.0 | 69 |
| Q6_K 4096x4096 | 125.9 | 121.8 | 71 |

What was tried on the way:

- **The int8 tensor-core matmul is bound by instruction count.** On Mistral pp512 (234 ms),
  removing parts in turn: the float scaling after each `mma` is about 49% of the time, tile
  loads 25%, the `mma` itself 5%. Register cap, tile shape and software pipelining each moved
  it by 6% or less. An f16 GEMM has no per-block scaling, which is why it wins.
- **Tile shapes.** Blocks of 64 rows x 64 tokens and 64 x 128 are kept; the larger one is used
  when the matmul still fills 256 blocks (`GEMM_BLOCKS_MIN`). 128x128, 64x256, 32x64, 64x32,
  32x128 and 32x32 were slower; 128x256 needs more than 48 KB of shared memory.
- **Tile copies** were half of the GEMM's time one value at a time; they now move 16 bytes
  per thread and step.
- **Q4_K dequantizer**: a lane takes a sub-block in 16-byte reads, as the int8 matvec does.
  The other types use a one-weight-per-lane decoder, which is why Q6_K above takes 2.7x as
  long as Q4_K; a wide Q6_K one is not written yet.
- **Register cap** of the second compile: 96 -> 80 (it now holds the GEMM too).
- **Kernel profile mode misleads here**: ablations timed with `RLI_CUDA_PROF=1` gave
  contradictory results for the GEMM; the numbers above are from `bench_cuda`.

Running the tests several at once also turned up a race: graph capture was in global mode, so
an allocation on another thread's `Gpu` failed while a capture was open
(`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`). Capture is thread-local now.

## 2026-11-15: the CPU's share of a decoded token on CUDA

Timing the phases of a token showed the GPU idle for about 480 us of Llama-3.2-1B's 2.0 ms and
700 us of Qwen3-30B-A3B's 5.9 ms: 66 / 220 us re-queueing the graph, 100-190 us downloading the
logits, and 300-380 us outside the backend. Same A100, Q4_K_M, all layers offloaded,
`bench --pp 512 --tg 128 --reps 3` and `--pp 0 --tg 128 --depth 2048`, each build twice; tok/s.
The baseline is ab28911, so the Qwen3 rows include the section below.

| Model | Measure | ab28911 | Now | llama.cpp |
|---|---|---:|---:|---:|
| Llama-3.2-1B | tg128 | 503.6-521.6 | 607.7-608.3 | 524.4 |
| Llama-3.2-1B | tg128 at depth 2048 | 404.5-409.6 | 476.1-476.4 | 522.4 |
| Mistral-7B | tg128 | 164.5-165.9 | 171.5-172.4 | 155.4 |
| Mistral-7B | tg128 at depth 2048 | 137.7-139.9 | 141.8-141.9 | 150.9 |
| Qwen3-30B-A3B | tg128 | 154.2-158.6 | 194.3-197.2 | 171.5 |
| Qwen3-30B-A3B | tg128 at depth 2048 | 124.3-125.5 | 147.6-147.7 | 166.4 |

Prompts did not change (7754-9358 / 2175-2191 / 809-813 against 7657-7725 / 2161-2174 /
804-812).

- **No pool hand-off for an all-GPU pass** (`Model::forward_batch`). `pool().install` wakes a
  worker and blocks the caller once per token, for a pass that has no CPU work.
- **`argmax`** carried the index through a fold, which is not vectorized: about 100 us over
  128k logits. It now takes 16 running maxima, then finds the first position of the largest.
  Those two took the time outside the backend from 300 to 60 us (Llama 503 -> 557 tok/s,
  Qwen3 171 -> 180, 256-token runs).
- **Logits through page-locked memory** (`Gpu::read`, from 16k floats up), and the hidden
  state is not downloaded when the logits are: Llama 557 -> 571, Qwen3 180 -> 184.5.

What is left of the CPU's share is the graph replay: 49 us a token on Llama and 178 us on
Qwen3, of which updating the 4 nodes a layer whose arguments follow the position is 22 and
67 us (0.35 us each) and the launch call 6-12 us. Not changed.

Two things measured on the way and not acted on: capping registers for the main compile
(`maxrregcount` 32-56) moved the int8 matvecs by less than their run-to-run spread, and that
spread is large for Q6_K in `bench_cuda` (128256 x 2048, the output matrix: 196-305 us from
identical runs with identical device addresses), so its numbers there are not to be read
singly.

Checks: tests locally (150) and on the A100 (144, plus `read_returns_the_buffer_at_any_length`,
added because the first version of the page-locked download copied the buffer's length rather
than the request's and failed after a prompt); `dump_logits` int8 against f32 and `--precise`
batched against `--per-token` unchanged on all three models, from fresh output files.

## 2026-11-15: Qwen3-30B-A3B decode on CUDA: 17 launches a layer to 14

The profile (`RLI_CUDA_PROF=1`) put a decoded Qwen3 token at 17 launches a layer, 816 a token,
which at 2.9 us a replayed launch is 2.3 ms of its 6.4 ms. Same A100, Q4_K_M, 48 layers
offloaded, `bench --pp 512 --tg 128 --reps 3` and `--pp 0 --tg 128 --depth 2048`, the build at
ab28911 and the new one run alternately, twice each; tok/s.

| Model | Measure | ab28911 | Now | llama.cpp |
|---|---|---:|---:|---:|
| Qwen3-30B-A3B | tg128 | 155.1-156.2 | 178.1-178.6 | 171.5 |
| Qwen3-30B-A3B | tg128 at depth 2048 | 121.4-124.1 | 134.8-137.6 | 166.4 |
| Qwen3-30B-A3B | pp512 | 802.2-813.3 | 802.5-804.2 | 4241.7 |
| Mistral-7B | tg128 | 165.8-167.4 | 164.1-165.1 | 155.4 |
| Llama-3.2-1B | tg128 | 500.4-505.4 | 501.1-506.4 | 524.4 |

What changed, with decode measured after each step against 153-157 for ab28911:

- **Router matvec** (f32, 128 x 2048), 160-165 tok/s. A warp per row read one value per lane
  and used it, 64 times over. Issuing 8 steps' reads before using any took the launch from 19.7
  to 19.1 us in the profile (floor about 11.5); a block of 8 warps per row, each taking every
  8th step, took it to 12.3 (`bench_cuda`: 11.6 -> 5.2 us). f32/f16 matrices of up to 256 rows
  take the wide shape. `moe_topk` now copies its logits to shared memory once: 17.3 -> 16.1 us.
- **`norm_rope`**, 167-174 tok/s: Qwen3's per-head RMSNorm of queries and keys and the rotation
  were three launches and are one. No change to prompts.
- **Gate and up of the chosen experts as one launch**, 175-178 tok/s: `mvq_*_pair` takes a
  grid two deep. Prompt chunks keep two launches: one was 1.5% slower there (794-801 against
  807-813 tok/s).

One thing that cost more than it looked: giving the plain int8 matvec kernels the pair's three
extra parameters and a branch on `blockIdx.z` made them 2-5% slower per launch (Q4_K over a
prompt chunk 1457-1520 -> 1556-1562 us), which was 3.5% of Qwen3 prompts. The pair is a second
instantiation of the macro instead.

Checks: the GPU tests, with and without `RLI_CUDA_NO_MMA=1`; Qwen3 `dump_logits --precise` on
CUDA against the CPU (`--gpu-layers=0`), batched and `--per-token`: 1.0e-5 and 1.3e-5, so
`norm_rope` and the wide matvec agree with an independent path; int8 against f32 unchanged
(0.30 batched, 0.26 per token on Qwen3).

## 2026-11-15: reading before storing in the other CUDA kernels (not merged)

The section below found that the tensor-core kernels' tile loads were waiting out one memory
latency per row, and guessed the other CUDA kernels might be held back the same way. Three
tries on the same A100 say they are not; none was kept. `bench --reps 3`, Q4_K_M, tok/s.

| Kernel, change | Measure | Before | After |
|---|---|---:|---:|
| Q4_K decode matvec: all reads of 1 / 2 / 4 / 8 super-blocks, then the arithmetic | Llama-3.2-1B tg128 | 276.4 | 259.8 / 268.2 / 269.7 / 248.0 |
| | Mistral-7B tg128 | 73.6 | 67.6 / 68.7 / 68.2 / 60.1 |
| | Qwen3-30B-A3B tg128 | 96.2 | 91.3 / 92.0 / 89.8 / 83.5 |
| f32 matmul: a tile's 32 values of x read before the multiplies | Mistral-7B pp512 `--precise` | 227.6 | 163.4 |
| | Llama-3.2-1B pp512 `--precise` | not rerun (1537.1 at 95d536b) | 1270.3 |
| `dp4a` matmul (`RLI_CUDA_NO_MMA=1`): a block's tokens read before they are stored | Mistral-7B pp512 | 968.9 | 818.4 |
| | Llama-3.2-1B pp512 | 5119.4 ± 559.7 | 4804.9 ± 131.4 |

The decode variant's logits still matched `ref_forward.py` (6.7e-6, `--per-token`), and the
`dp4a` one passed `matmul_q_matches_f32_matmul`. Why these lose was not investigated. The
decode matvecs run 4 warps a block at 32-40 registers a thread, so a multiprocessor holds many
warps and has others to run while one waits; the tensor-core kernels at 128 x 128 held 8.
For decode the number to look at is arithmetic instead: about 13.6 ms a token on Mistral-7B
for 7.1e9 f32 multiply-adds, where llama.cpp's decode runs on int8 activations.

## 2026-11-15: a per-kernel profile on CUDA, rmsnorm with a thread per value, tiled prompt attention

Same A100 instance. `RLI_CUDA_PROF=1` waits for every launch and prints the time per kernel
when the device is dropped (a launch and its wait cost about 11-12 microseconds by themselves,
so read small kernels against `rope` or `swiglu`). Two things it showed:

**`rmsnorm` cost twice a trivial kernel** (23.2 microseconds a launch in the profile against
12.7 for `rope`), at 2 launches a layer: its 256 threads each read 8 values of a 2048-wide row
in turn, waiting out the memory latency for every one. With up to 1024 threads a block it is
15.4. Decode, before is b99a488 (`bench --reps 3 --pp 0 --tg 128 [--depth 2048]`, Q4_K_M, tok/s):

| Model | tg128 before | after | tg128 at 2048 before | after | llama.cpp tg128 / at 2048 |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 467.2 | 513.8 | 380.5 | 416.4 | 524.4 / 522.4 |
| Mistral-7B | 149.3 | 166.1 | 126.8 | 138.6 | 155.4 / 150.9 |
| Qwen3-30B-A3B (MoE) | 144.5 | 162.9 | 116.7 | 124.7 | 171.5 / 166.4 |

**Prompt attention read every cached row again for each query head and token** (a block per
head and token). It now runs as three launches of tiled products (`attn_scores`,
`attn_softmax`, `attn_pv`): a block holds 32 positions of K or V and 32 query rows (the query
heads sharing the KV head, for 32 / heads-per-KV-head tokens) in shared memory. pp512, 5 reps,
before is b99a488: Llama-3.2-1B 7663.5 ± 1409.9 -> 8801.2 ± 1442.4, Mistral-7B 1885.3 -> 2167.7,
Qwen3-30B-A3B 743.5 -> 814.8 (llama.cpp 14500.7, 4911.9, 4241.7). pp4: 672.4, 199.3, 193.0.

Where a 512-token prompt's time goes now (profile, share of the kernels' total):

| Kernel | Llama-3.2-1B | Mistral-7B | Qwen3-30B-A3B |
|---|---:|---:|---:|
| int8 matmuls (tensor cores) | 75.8% | 85.6% | 8.4% |
| int8 matvecs (a token's experts, one by one) | 0.4% | 0.0% | 81.4% |
| attention (3 kernels) | 16.5% | 9.6% | 5.9% |
| everything else | 7.3% | 4.8% | 4.3% |

So the dense models' prompts are bound by the tensor-core matmul, and Qwen3's by running each
(token, expert) pair as its own matvec, which decodes an expert's weights again for every token
that picked it.

`--precise`: Mistral-7B batched against `ref_forward.py` 4.8e-6 (36-word prompt); decode against
batched on the long prompts 9.8e-6 (Llama-3.2-1B), 8.2e-5 (Mistral-7B), 9.5e-6 (Qwen3-30B-A3B);
Llama-3.2-1B decode against the reference 7.6e-6. Int8 against f32, max logit difference:
0.154 / 0.144, 0.132 / 0.122, 0.302 / 0.519 (batched / decode), top-1 the same.

## 2026-11-15: decode replayed as a CUDA graph, and MoE experts in int8

Same A100 instance. One token's launches are captured into a CUDA graph the first time and
replayed after that (`Gpu::run_graph`): every launch still goes through `Batch`, which compares
its kernel, grid and arguments with the graph's launch of the same index and updates the node if
they differ (the KV write offsets, the RoPE position and the attention length: 4 nodes a
layer), then one `cuGraphLaunch` runs them. Launches that no longer match (the attention kernel
changes at 128 positions, a prompt may not want logits) capture a new graph. Replaying costs 2.8
microseconds a launch against 4.0 queued (`bench_cuda`, 256x256 matvecs), and the CPU thread no
longer paces the GPU. Layers routed on the CPU read back mid-pass and are not replayed.

MoE experts stored as a stack now run the int8 matvec (`matvec_q_id`) for their gate, up and
down matrices, in decode and in prompt chunks; they were the last f32 matvecs on the hot path.

Before is caf0996, `bench --gpu-layers N --reps 5` (3 at depth), Q4_K_M, tok/s:

| Model | tg128 before | graph | and int8 experts | tg128 at 2048 before | after | pp512 before | after | llama.cpp tg128 / at 2048 / pp512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 437.8 | 453.2 | 467.2 | 353.8 | 380.5 | 7295.6 ± 896.3 | 7663.5 ± 1409.9 | 524.4 / 522.4 / 14500.7 |
| Mistral-7B | 143.5 | 147.8 | 149.3 | 121.9 | 126.8 | 1881.4 | 1885.3 | 155.4 / 150.9 / 4911.9 |
| Qwen3-30B-A3B (MoE) | 114.9 | 122.3 | 144.5 | 96.9 | 116.7 | 357.8 | 743.5 | 171.5 / 166.4 / 4241.7 |

The dense models' last column of tg128 is a second run of the graph build (nothing in the expert
change touches them); the host was quieter for it. pp4: 743.7, 189.2, 182.2. Int8 logits against
f32 on Qwen3-30B-A3B, max difference: 0.483 batched, 0.451 through decode (0.461 / 0.267 with
f32 experts), top-1 the same; the dense models' are unchanged. `--precise` is unchanged.

## 2026-11-15: fewer launches per decoded token on CUDA, and a Q6_K matvec of wide reads

Same A100 instance. A launch costs about 4 microseconds however little it does (a 256x256
matvec, back to back), and a dense layer took 20 of them, so launches were 1.3 of
Llama-3.2-1B's 2.9 ms a token. Now 12:

- `rmsnorm`, `swiglu`, `attention` and `attention_merge` quantize their result on the way out
  when int8 matrices read it (`quant_block`), which was a `quant_x` launch each: 4 a layer.
- The int8 matvec adds into `y` on request, so the attention output and FFN down projections
  write the residual stream themselves: 2 `axpy` launches a layer.
- `rope` rotates the queries and the keys in one launch.
- One token's gate and up projections are one launch (`matvec_q_pair`: the int8 matvec's
  per-row matrix id, with the two tensors' distance as the stride).

The output projection now runs in int8 too (it was f32: 215 MB of Q6_K a token on
Llama-3.2-1B), and the Q6_K matvec reads 16 bytes at a time as the Q4_K one does: a lane takes
32 weights of one of 4 super-blocks in 10 loads where 16 weights took 24. Q6_K blocks are 210
bytes, so it reads the two aligned 16-byte words around each unaligned span and shifts
(`ld24`). `bench_cuda`, microseconds a matvec: Q6_K 4096x4096 35.9 -> 27.4 (f32 36.8), 4096x14336
76.8 (f32 113.1).

Before is d4622a4, `bench --gpu-layers N --reps 3 --pp 0 --tg 128 [--depth 2048]`, Q4_K_M, tok/s:

| Model | tg128 before | fused launches | and Q6_K | tg128 at 2048 before | after | llama.cpp tg128 / at 2048 |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 349.7 | 391.4 | 437.8 | 282.8 | 353.8 | 524.4 / 522.4 |
| Mistral-7B | 129.4 | 135.6 | 143.5 | 107.2 | 121.9 | 155.4 / 150.9 |
| Qwen3-30B-A3B (MoE) | 104.2 | 100.4 ± 7.1 | 114.9 | 89.5 | 96.9 | 171.5 / 166.4 |

The host's load average was 65-100 during these runs (other tenants), and decode here waits on
the CPU thread that queues launches, so a run can come out 10-20% low: one Llama-3.2-1B run of
the last build gave 354.2 ± 36.0. Prompts are unchanged (pp512 7295.6 ± 896.3, 1881.4, 357.8).
Int8 logits against f32, max difference on the 36-word prompt, batched / through decode:
Llama-3.2-1B 0.148 / 0.145, Mistral-7B 0.107 / 0.121, Qwen3-30B-A3B 0.461 / 0.267; top-1 the
same. `--precise` is unchanged (decode against batched: 7.2e-6, 1.7e-5, 6.7e-6).

The device stream is now one of our own, since the default stream cannot be captured into a
graph (the section above).

## 2026-11-15: decode attention split over the context on CUDA

Same A100 instance. Past 128 cached positions, one token's attention now runs as
`attention_part` (a block per KV head and 32 positions, scoring the query heads that share the
KV head together, so K and V are read once) and `attention_merge`. The one-launch kernel had a
block per query head walk the whole context. One layer's attention, microseconds
(`bench_cuda`, 16 layers' caches in turn), old -> new by cached positions:

| Heads / KV heads x head_dim | 128 | 512 | 2048 | 4096 |
|---|---:|---:|---:|---:|
| 32 / 8 x 64 (Llama-3.2-1B) | 9.8 -> 13.2 | 37.2 -> 19.0 | 132.2 -> 36.0 | 259.8 -> 61.3 |
| 32 / 8 x 128 (Mistral-7B) | 16.8 -> 16.1 | 54.6 -> 24.9 | 201.9 -> 49.2 | 400.6 -> 89.1 |
| 32 / 4 x 128 (Qwen3-30B-A3B) | 12.0 -> 19.6 | 51.5 -> 25.9 | 191.4 -> 42.2 | 380.3 -> 75.2 |

At 16 and 64 positions the old kernel takes 5.6-8.9 and the new pair 7.4-19.1 (the merge is a
second launch, 5-7 microseconds), so the old one still runs up to 128. Whole models, before is
0a05f6a, `bench --gpu-layers N --reps 3 --pp 0 --tg 128 [--depth 2048]`, Q4_K_M, tok/s:

| Model | tg128 before | after | tg128 at 2048 before | after | llama.cpp tg128 / at 2048 |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 339.1 | 349.7 | 198.1 | 282.8 ± 17.9 | 524.4 / 522.4 |
| Mistral-7B | 129.4 | 129.4 | 70.8 | 107.2 | 155.4 / 150.9 |
| Qwen3-30B-A3B (MoE) | 106.9 | 104.2 | 54.4 | 89.5 | 171.5 / 166.4 |

With `--precise`, a 357-token prompt through decode matches `ref_forward.py` to 6.7e-6
(Llama-3.2-1B), and decode matches the batched prompt to 1.7e-5 on Mistral-7B (444 tokens) and
6.7e-6 on Qwen3-30B-A3B (408).

Tried on the way: a block per 256 positions with a thread per position (2048 positions: 34-55
microseconds, but 8-15 at 16 positions and whole-model tg128 down 4-20%), and 64 positions with
4 threads each (the same at depth, 10-26 at 64 positions). In the kept kernel a query head's 32
scores are one warp, so the softmax needs no block-wide reduction. Issuing 8 reads before using
the first, as the tensor-core loaders do, changed nothing measurable here. At 2048 positions the
part kernel is 28-38 of the microseconds and the merge the rest; the part kernel is bound by its
arithmetic (every product reads a query value from shared memory), not by memory.

## 2026-11-15: int8 decode matvec on CUDA

Same A100 instance. Decode, and prompts of under 8 tokens, now run Q4_K and Q6_K matrices over
int8 activations too (`mvq_q4_k`, `mvq_q6_k`; `--precise` keeps f32): `quant_x` as for the prompt
matmuls, then `dp4a`. A Q4_K lane takes one 32-weight sub-block, 4 super-blocks per warp step, in
four 16-byte reads: the block's 16-byte header (both f16 scales and all 12 scale bytes, so no lane
waits on another's), its 16 bytes of weights, and two 16-byte halves of activations. Q6_K lanes
take 16 weights of one of 2 super-blocks. Before is 0948384, `bench --gpu-layers N --reps 5`
(3 at depth), Q4_K_M, tok/s:

| Model | tg128 before | after | tg128 at 2048 before | after | pp4 before | after | pp512 before | after | llama.cpp tg128 / at 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 262.3 | 339.1 | 142.9 | 198.1 | 139.8 | 596.4 | 7214.8 ± 1320.0 | 6991.5 ± 1351.3 | 524.4 / 522.4 |
| Mistral-7B | 72.4 | 129.4 | 50.4 | 70.8 | 32.1 | 173.1 | 1876.4 | 1863.2 | 155.4 / 150.9 |
| Qwen3-30B-A3B (MoE) | 93.6 | 106.9 | 51.1 | 54.4 | 86.6 | 144.6 | 353.5 | 353.5 | 171.5 / 166.4 |

llama.cpp is still 1.2-1.6x ahead on decode and 2.1-3.1x at 2048 tokens of context. Qwen3's
experts are still f32 (`matvec_id`). Short prompts gain most because the f32 matmul charged a
whole 32-token tile for 4 tokens.

One matvec (`-p rli-core --example bench_cuda`, back-to-back launches over 1 GB of weights,
microseconds, f32 -> int8): Q4_K 4096x4096 53.3 -> 18.0 (524 GB/s of weights), 14336x4096
143.7 -> 41.8, 4096x14336 166.3 -> 44.8; Q6_K 4096x4096 44.8 -> 35.9. A 256x256 matvec costs
3.7, which is the launch itself. The CPU spends about 3 microseconds queueing each launch,
2.1 ms a token on Mistral-7B, overlapping the GPU's 5.3 ms.

Logits against the GPU's f32 run, a 36-word prompt, max difference (top-1 the same in all):
Llama-3.2-1B 0.147 batched, 0.151 through decode; Mistral-7B 0.104, 0.105; Qwen3-30B-A3B 0.418,
0.201. With `--precise`, against `ref_forward.py`: Llama-3.2-1B 4.3e-6 batched and 4.0e-6 per
token, Mistral-7B 3.8e-6 and 3.3e-6.

What it took, Mistral-7B tg128 (73 with f32):

- The f32 kernel's layout (`sb_*`: 8 weights a lane, 256 a step) with `dp4a` in place of the
  float products: 77. Llama-3.2-1B lost 14% and
  Qwen3 7%, so integer arithmetic was not the cost.
- One lane decoding a sub-block's scale and sharing it by shuffle: 80.5. Issuing the next step's
  reads before using this step's: 83.
- A lane per sub-block, so each lane reads its own scale bytes: 96-101.
- The same with every read 16 bytes wide and aligned, 4 reads a lane instead of about 12 of 1-4
  bytes: 129. The count of separate loads per step was the cost. This needs the tensor at a
  multiple of 16 bytes in VRAM (`Gpu::has_int8`; GGUF aligns to 32), else f32 runs.
- Not kept: 2 or 8 rows per block instead of 4, and capping registers at 40 for all kernels,
  were within noise or slower on whole models, though the cap alone took the Q6_K matvec from
  36 to 23 microseconds.

## 2026-11-15: int8 tensor-core prompt matmul on CUDA

Same A100 instance as the next three sections. On compute capability 8.0 and up, `mma_q4_k` and
`mma_q6_k` replace the `dp4a` kernels of the next section: one `mma.sync` (inline PTX)
multiplies 16 weight rows by 8 tokens over 32 columns (Q4_K) or 16 (Q6_K) for a whole warp. A
block takes 64 rows and 128 tokens, 128 columns at a time; they are a second compile of
`cuda.cu`, capped at 96 registers per thread. `bench --gpu-layers N --reps 5`, Q4_K_M, tok/s;
"dp4a" is the same build with `RLI_CUDA_NO_MMA=1`.

| Model | pp512 dp4a | pp512 tensor cores | tg128 dp4a | tg128 tensor cores | llama.cpp pp512 |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 5119.4 ± 559.7 | 7511.1 ± 1637.1 | 276.9 | 280.9 | 14500.7 |
| Mistral-7B | 968.9 | 1895.2 | 72.7 | 73.4 | 4911.9 |
| Qwen3-30B-A3B (MoE) | 347.5 | 356.8 | 97.0 | 95.0 | 4241.7 |

llama.cpp is now 1.9x, 2.6x and 11.9x ahead on prompts. Short prompts gain too (5 reps, tensor
cores / dp4a): Mistral-7B pp8 160.0 / 109.6, pp32 543.1 / 402.5, pp128 1491.7 / 901.7;
Llama-3.2-1B pp8 463.7 / 290.9, pp32 1467.0 / 1077.6, pp128 3663.6 / 3169.9. The second compile
adds 0.5-0.8 s to attaching (2.07 s -> 2.6-2.9 s for a one-token run of Llama-3.2-1B).

Last-token logits of a 99-token prompt against the GPU's f32 (`--precise`) run: Llama-3.2-1B
max 0.173, mean 0.030, KL 3.6e-4; Mistral-7B 0.126, 0.022, 4.0e-4; Qwen3-30B-A3B 0.600, 0.105,
4.2e-3; top-1 the same in each. The integer sums are exact, but the result is not bit-equal to
the dp4a kernels' (float sums in another order), and with int8 activations that moves logits by
as much as the int8 rounding itself (0.126 between the two on Mistral-7B). Other checks: the
workspace tests with `--features rli-models/cuda`, among them a new one comparing `matmul_q`
with the f32 matmul on random Q4_K and Q6_K weights (run with and without `RLI_CUDA_NO_MMA`);
Llama-3.2-1B `--precise` against `ref_forward.py`, 421 tokens, 3.8e-5 batched and 3.3e-5 per
token.

How it got there, Mistral-7B pp512 (3 reps), each step measured by compiling parts of the
kernel out. With the kernel returning at once the prompt ran at 6200-6800 tok/s, so everything
outside these matmuls is about 0.16 ms a token.

| Step | tok/s |
|---|---:|
| `dp4a` kernel (next section) | 961 |
| `mma.sync` in the same loop, 16 columns a step, 32 rows x 64 tokens | 1282 |
| 32 columns a step for Q4_K (one scale per 32 weights) | 1349 |
| 128 x 128 tiles, weights of a warp's 16 rows held in registers, 8 warps | 784 |
| the same with the loops that load tiles unrolled | 937 |
| tile loads read everything into registers, then store | 1598 |
| 64 x 128 tiles, at most 96 registers per thread | 1885 |

- The multiplies were never the limit: with the `mma.sync` replaced by an xor the time did not
  change, and 32 columns a step in place of 16 gained 5%.
- Loading tiles was. A warp that reads global memory and stores the value before the next read
  waits out one memory latency per row: loading alone took 0.69 ms a token at 128 x 128, 0.18
  once all of a thread's reads were issued before its first store. The same change made the
  other CUDA kernels slower (section above).
- Registers set how many warps a multiprocessor holds (65536 / registers / 32). Left alone the
  compiler used 128-255 a thread for these kernels; a 96 cap gave 1611 -> 1885 at 64 x 128
  (72-104 all within 1%), and the same cap applied to the whole file took f32 (`--precise`)
  prompts from 227.6 to 177.6, hence the separate compile. 16 warps a block would not launch.
- No gain: converting the sums to float with an integer add and a float add in place of
  `(float)` (identical speed and results).

## 2026-11-15: int8 prompt matmul on CUDA (`dp4a`)

Same A100 instance as the next two sections. Prompt chunks of 8+ tokens now quantize activations
to int8 once per input (`quant_x`, one scale per 32 values) and multiply Q4_K and Q6_K matrices
with `mmq_*`: a block takes 32 weight rows and 64 tokens, decodes 256 columns of weights to int8
in shared memory, and each thread runs `dp4a` over its row and its warp's 8 tokens. `--precise`,
decode, the other weight types and MoE experts keep the f32 kernels. `bench --gpu-layers N
--reps 5`, Q4_K_M, tok/s; "before" is 95d536b rerun in the same session.

| Model | pp512 before | pp512 after | tg128 before | tg128 after | llama.cpp pp512 |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 1537.1 | 5201.6 ± 250.2 | 263.9 | 260.9 | 14500.7 |
| Mistral-7B | 219.1 | 965.5 | 70.9 | 72.0 | 4911.9 |
| Qwen3-30B-A3B (MoE) | 299.4 | 347.9 | 95.5 | 93.9 | 4241.7 |

llama.cpp is now 2.8x, 5.1x and 12.2x ahead on prompts (was 9-22x). Qwen3-30B-A3B gains only
its attention matrices: the experts are still f32, one (token, expert) pair at a time.

Last-token logits of a 99-token prompt against the GPU's own f32 (`--precise`) run, with the
CPU's int8 path (AVX2) for scale. Top-1 matched in every row.

| Model | GPU int8 max / mean abs diff | KL | CPU int8 max / mean abs diff | KL |
|---|---:|---:|---:|---:|
| Llama-3.2-1B | 0.157 / 0.030 | 2.7e-4 | 0.161 / 0.027 | 6.2e-4 |
| Mistral-7B | 0.121 / 0.021 | 4.0e-4 | 0.168 / 0.030 | 9.2e-4 |
| Qwen3-30B-A3B | 0.615 / 0.110 | 3.3e-3 | 0.418 / 0.076 | 1.2e-2 |

One prompt per model, so this shows the size of the difference, not a perplexity result;
`eval_quant` runs the decode path and does not cover this. Other checks: the workspace tests with
`--features rli-models/cuda`; Llama-3.2-1B `--precise` against `ref_forward.py`, 421 tokens,
3.8e-5 batched and 3.3e-5 per token; `scripts/cuda_cpu_check` (its new `mq` mode rebuilds
weights from the tile loaders: Q4_K 1.8e-7, Q6_K 4.1e-7 relative).

The kernel source is now compiled for compute capability 6.1 (`dp4a`), so a GPU older than
Pascal (2016) fails to attach and falls back to the CPU. Not tested on one.

What is left of the gap: llama.cpp's kernels on this GPU are not `dp4a` ones. On Turing and
newer its `ggml_cuda_should_use_mmq` always picks MMQ, and MMQ there uses int8 tensor-core
instructions (read from its source, v0.9.0; `GGML_CUDA_FORCE_MMQ` changes nothing on an A100,
which is why that build measured the same). Mistral-7B at 965 tok/s is about 7e12 int8
multiply-adds a second; the A100's 6912 cores at about 1.4 GHz give `dp4a` a ceiling near 4e13
with nothing else in the loop, and this loop spends about one instruction per multiply-add
(estimated from the source, not profiled). llama.cpp's 4912 tok/s is 3.5e13.

Tried first and dropped: giving each warp several weight rows in the f32 matmul (rows x tokens
per warp, exact f32). Best was 4 rows x 32 tokens at 1518 tok/s against 1563 for one row
(Llama-3.2-1B pp512), so it was not kept.

## 2026-11-15: CUDA against llama.cpp on the A100, and batched MoE prompts

Same instance as the next section. llama.cpp v0.9.0 (cd959ba) built with `-DGGML_CUDA=ON` against
the CUDA 12.4 toolkit; `llama-bench -ngl 99 -p 512 -n 128 -r 3 -t 8`, and `-p 0 -n 128 -d 2048`.
rli: `bench --gpu-layers N` and `--pp 0 --depth 2048`, 3 reps. Q4_K_M files, tok/s, peak VRAM
from `nvidia-smi` sampled during the prompt and decode run.

| Model | Engine | Prompt | Decode | Decode at 2048 | Peak VRAM MiB |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B | rli | 1563.5 | 264.9 | 168.3 | 1291 |
| | llama.cpp | 14500.7 | 524.4 | 522.4 | 1597 |
| Mistral-7B | rli | 221.1 | 71.4 | 49.9 | 4747 |
| | llama.cpp | 4911.9 | 155.4 | 150.9 | 5005 |
| Qwen3-30B-A3B (MoE) | rli | 299.0 | 91.8 | 50.6 | 18155 |
| | llama.cpp | 4241.7 | 171.5 | 166.4 | 18603 |

llama.cpp is 9-22x ahead on prompts, about 2x on decode and 3x on decode at 2048 tokens of
context, for 3-24% more VRAM. Its prompt numbers varied by up to 7% between repetitions and
rli's by under 1%. Why it is ahead was not profiled. Things to look at first: its prompt path
(rli's matmul is a hand-written kernel that decodes each weight once per 32 tokens and has no
tiling of x in shared memory), and rli's attention at long context, where decode loses 30-45%
against llama.cpp's 0-3%.

Batched MoE prompts, the change measured in the rli rows above: a chunk's tokens are routed on
the GPU (`moe_topk` with a warp per token) and every token's 8 experts run as rows of one launch
per matrix. Before it (previous section) MoE prompts ran one token at a time.

| Qwen3-30B-A3B | Before | After |
|---|---:|---:|
| pp512 | 94.8 | 299.0 |
| pp24 (5 reps) | not measured | 242.5 ± 20.7 |
| tg128 | 93.5 | 91.8 |
| Peak VRAM MiB, decode only / with a 512-token prompt | 17995 | 18155 |

Dense models did not move (Llama-3.2-1B 1550.6 -> 1563.5 prompt, 262.2 -> 264.9 decode;
Mistral-7B 220.5 -> 221.1, 70.7 -> 71.4). Checks on this code: the workspace tests with
`--features rli-models/cuda`; Qwen3-30B-A3B `--precise` logits for a 99-token prompt within
1.5e-5 of the CPU's with 48 layers offloaded and 9.1e-6 with 24; a 309-token prompt (two chunks)
within 7.2e-6 of the same prompt run one token at a time on the GPU; Llama-3.2-1B against
`ref_forward.py` 1.0e-5 batched and 8.3e-6 per token.

Each (token, expert) pair decodes its expert's weights again. Gathering the tokens that chose an
expert into one matmul, as Metal does, would decode them once per chunk; not tried.

The same change stopped sizing the feed-forward scratch from the vocabulary matrix, which had
made a batched prompt on a dense model allocate about 2 x 150 MB it never used (computed from
the sizes, not measured before the fix).

About the host: the GPU numbers repeat within 1%, but the machine is shared (load average 8-15
from other tenants while idle, 46 of its 96 threads ours), so its CPU numbers swing by 2-10% and
the small model's decode, which is limited by the CPU thread that launches kernels, swung by
20% under load. The CPU is a Zen 2 EPYC 7F72: AVX2 only, so it says nothing about the AVX-512
kernels.

## 2026-11-15: first CUDA runs, on an A100

The CUDA backend ran on an NVIDIA GPU for the first time: a rented A100-PCIE-40GB (driver
580.178.04, NVRTC 12.1 from the image's conda), host CPU EPYC 7F72 with 46 threads available.
`bench <model> --gpu-layers N` (pp512, tg128, 3 reps) and `--pp 0 --depth 2048`, all layers
offloaded, Q4_K_M files. tok/s:

| Model | | Prompt | Decode | Decode at 2048 |
|---|---|---:|---:|---:|
| Llama-3.2-1B | v0.2.0 | 107.4 | 88.6 | 59.6 |
| | after | 1550.6 | 262.2 | 175.8 |
| | CPU only | 260.3 | 36.7 | |
| Mistral-7B | v0.2.0 | 17.2 | 17.2 | |
| | after | 220.5 | 70.7 | 49.9 |
| | CPU only | 60.0 | 12.5 | |
| Qwen3-30B-A3B (MoE) | v0.2.0 | 27.8 | 27.0 | |
| | after | 94.8 | 93.5 | 50.6 |
| | CPU only (pp256, tg64) | 21.3 | 7.1 | |

The v0.2.0 code was correct as written: `dump_logits --precise` against `ref_forward.py` gave
max |diff| 1.0e-5 with all 16 layers of Llama-3.2-1B offloaded, 2.2e-5 with 8, and 5.7e-6 on
Mistral-7B. After the changes: Llama-3.2-1B 421 tokens (two chunks) 3.8e-5 batched and 3.3e-5 with
`--per-token`; 99 tokens 1.0e-5 batched, 8.3e-6 per token, 1.3e-5 and 1.0e-5 with 8 layers;
Mistral-7B 16 tokens 4.3e-6 batched and 5.7e-6 per token; Qwen3-30B-A3B against the CPU 2.4e-5 (48 layers) and 2.1e-5
(24). The workspace tests pass with `--features rli-models/cuda`.

What changed, in order, with the run each number came from (one instance, so comparable):

| Step | Llama-3.2-1B | Mistral-7B |
|---|---:|---:|
| Prompts one token at a time (v0.2.0), pp512 | 107.4 | 17.2 |
| Batched, a lane per 32-weight chunk, 8-token tile | 151.6 | 21.3 |
| A lane per weight, 8-token tile | 958.9 | 142.5 |
| 16-token tile | 1287.1 | 180.5 |
| 32-token tile | 1491.6 | 216.3 |
| Matvec a lane per 32-weight chunk (v0.2.0), tg128 | 88.6 | 17.2 |
| A lane per weight | 89.4 | 20.2 |
| 8 weights per lane, 256 per step (`sb_*`) | 230.4 ± 52 | 65.9 |
| Decode at 2048 with those | 71.5 | 26.4 |
| Attention's value sum split over `1024 / head_dim` threads per value | 133.5 | 41.1 |
| Attention's scores a warp per position | 172.0 | 50.0 |

- With a lane per chunk, the GPU showed 100% utilization at 105 W of 250: a warp's 32 loads of x
  were 128 bytes apart and its weight loads 18. Every workload moved weight bytes at 73-88 GB/s
  whatever the model. That was not memory (the card streams about 1500 GB/s) but instructions
  per weight, which is why decoding 8 weights per lane and a block's scales once gave 2.6-3.3x.
- A 24-token prompt ran at 860 tok/s with a 16-token tile and 864 with 32.
- Qwen3-30B-A3B decode: 27.0 -> 49.4 from the matvec kernels, -> 93.5 with the experts picked on
  the GPU (`moe_topk`, one launch per matrix for the 8 experts instead of 4 per expert, no sync
  per layer). Its prompts still ran one token at a time here.

Not measured: any other NVIDIA GPU, partial offload speed, Q4_0/Q5_0/Q8_0/Q5_K/F16 speed (their
kernels are checked by the tests and `cuda_cpu_check`, not timed), and thread count's effect on
the launch path (decode of the 1B model swung by 20% while another process used the CPU).

## 2026-11-13: `--repack`, an 8-row copy of Q4_K weights for x86 decode

`Benchmark` on the PR #11 branch (llama.cpp v0.9.0, native build), one thread, Llama-3.2-1B Q4_K_M.
The flag copies the Q4_K weights (457 MiB here) at load into groups of eight interleaved rows that
a dedicated AVX2 kernel reads for one-token matvecs; prompts still read the mapping.

| CPU (run) | Engine | Prompt tok/s | Decode tok/s | First token s | Peak RSS MiB | Peak anon MiB |
|---|---|---:|---:|---:|---:|---:|
| EPYC 9V74 (43485095711) | rli | 81.1 | 25.4 | 2.97 | 864 | 91 |
| | rli --repack | 80.8 | 30.1 | 3.26 | 1322 | 549 |
| | llama.cpp | 78.4 | 29.9 | 3.67 | 1331 | 553 |
| EPYC 9V45 (43485123307) | rli | 125.8 | 33.7 | 1.97 | 864 | 91 |
| | rli --repack | 127.5 | 36.1 | 2.21 | 1322 | 549 |
| | llama.cpp | 138.9 | 36.6 | 2.31 | 1331 | 553 |
| EPYC 7763 (43485102243) | rli | 42.0 | 17.4 | 5.21 | 866 | 93 |
| | rli --repack | 42.3 | 18.9 | 5.68 | 1319 | 550 |
| | llama.cpp | 47.9 | 17.1 | 5.61 | 1330 | 553 |
| Xeon 8573C (43485115112) | rli | 68.6 | 12.6 | 3.35 | 864 | 91 |
| | rli --repack | 68.2 | 12.6 | 3.62 | 1322 | 549 |
| | llama.cpp | 70.3 | 10.3 | 4.23 | 1331 | 553 |

- Decode gains 18% on Zen 4, 7% on Zen 5, 3-9% on Zen 3 (two more EPYC 7763 runs: 15.6 -> 16.7 and
  17.5 -> 18.0) and nothing on the Xeon, for 458 MiB of memory and 0.25-0.5 s at load.
- Qwen2.5-0.5B Q4_K_M has only 28 MiB of Q4_K weights (the rest is Q5_0 and Q6_K), so it moved by
  under 2% either way.
- Greedy text was the same with and without the flag on both models (48 tokens, EPYC 9V74 and the
  Xeon), though results differ by float rounding and can diverge on a near-tie.
- Tried just before it and dropped: Q6_K's offset term precomputed per token instead of a second
  multiply per 32 weights. `llvm-mca` predicted 6% for the loop; Llama-3.2-1B decode on the EPYC
  9V74 went 25.5 -> 24.4 in both runs (43482959603, 43482996129) and was level elsewhere.

## 2026-11-13: decode on Zen 4 against llama.cpp's

Two changes to the AVX2 row kernel, `Benchmark` with `base=main`, one thread, decode tok/s (prompts
unchanged in both):

| Change (run) | CPU | Llama-3.2-1B | Qwen2.5-0.5B |
|---|---|---:|---:|
| Kernel set up once per 16 rows, PR #9 (43367028654) | EPYC 9V74 | 24.7 -> 24.8 | 40.3 -> 42.2 |
| (43367061182) | EPYC 9V45 | 32.7 -> 34.1 | 57.8 -> 61.4 |
| (43367038062) | EPYC 7763 | 17.0 -> 17.5 | 29.5 -> 31.3 |
| (43367042601) | Xeon 8573C | 12.6 -> 12.9 | 24.9 -> 25.3 |
| f16 scale loaded with `vmovd`, PR #10 (43472418497) | EPYC 9V74 | 24.9 -> 26.0 | 43.2 -> 43.5 |
| (43472451322) | EPYC 9V45 | 32.4 -> 33.0 | 56.6 -> 57.6 |
| (43472427574) | EPYC 7763 | 17.8 -> 18.1 | 32.3 -> 32.6 |
| (43472435357) | Xeon 6975P-C | 15.7 -> 16.1 | 31.4 -> 31.4 |

What the measurements behind them showed (scratch branches, deleted):

- A row cost a fixed 11-14 ns on the EPYC 9V74 on top of about 5.2 ns per 256 Q4_K weights, 7.8
  for Q6_K and 6.9 for Q8_0 (run 43363411780). In RAM instead of cache the per-weight cost rose 8%.
- `perf annotate` of decode on the EPYC 9V74 (run 43471675407): the Q6_K loop took 42% of the
  kernel's samples for 33% of Llama-3.2-1B's weights, and a third of that sat on a `vpinsrw` the
  compiler made of the scale's load and the three instructions after it. Hence PR #10.
- llama.cpp's own decode profile on the same machine (run 43470015824): 53% in
  `ggml_gemv_q4_K_8x8_q8_K` and 31% in `ggml_vec_dot_q6_K_q8_K`. The first runs on a copy of the
  Q4_K weights interleaved eight rows at a time, made at load (`repack_q4_K_to_q4_K_8_bl`), which
  is most of its 553 MiB against rli's 91. Per weight it spent about 20% less than rli on Q4_K and
  about 27% less on Q6_K, by these shares and the tok/s of the comparison below.
- `llvm-mca -mcpu=znver4` put the Q4_K loop at 18 cycles per 256 weights, which is what the EPYC
  measured, with the four vector pipes as the limit.

Tried and dropped, no gain:

- VNNI `vpdpwssd` in the Q4_K loop (256-bit): 3% in the loop on the EPYC 9V74, 0-4% slower on the
  EPYC 9V45, 7-13% faster in cache on the Xeon 6975P-C (runs 43367018119, 43366525353, 43366520289).
- Decoding the Q4_K scales in 8 fewer instructions per super-block: no change on four CPUs (runs
  43468821016 to 43468864401).
- Working the multipliers out one super-block ahead: more instructions and slower in `llvm-mca`;
  not run.

Left: Llama-3.2-1B decode on the EPYC 9V74 is at about 26 tok/s against llama.cpp's 30. An idea
not tried: Q6_K's offset of 32 costs a second `maddubs` per 32 weights, which could come from the
activations once per matvec.

## 2026-11-12: x86 CPU against llama.cpp after the 128-token chunk, one thread

`Benchmark` workflow on `main` at f8057bd, llama.cpp v0.9.0 built natively. Prompt 256 tokens,
decode 64, 3 reps. One run per CPU, so compare within a row only.

| CPU (run) | Model | rli prompt | llama.cpp prompt | rli decode | llama.cpp decode |
|---|---|---:|---:|---:|---:|
| EPYC 7763, AVX2 only (43277552926) | Qwen2.5-0.5B | 99.4 | 77.7 | 28.8 | 28.3 |
| | Llama-3.2-1B | 42.7 | 48.1 | 17.1 | 16.5 |
| EPYC 9V74 (43277586143) | Qwen2.5-0.5B | 171.8 | 140.8 | 40.3 | 36.3 |
| | Llama-3.2-1B | 82.1 | 79.4 | 24.5 | 30.1 |
| EPYC 9V45 (43277578138) | Qwen2.5-0.5B | 259.0 | 186.4 | 55.6 | 55.9 |
| | Llama-3.2-1B | 132.0 | 137.7 | 33.2 | 36.4 |
| Xeon 6975P-C (43277570337) | Qwen2.5-0.5B | 158.4 | 130.6 | 29.8 | 19.7 |
| | Llama-3.2-1B | 77.9 | 143.0 | 15.2 | 11.4 |

All tok/s. Peak anonymous memory: rli 67-93 MiB, llama.cpp 101-882 MiB.

Where rli is still behind: Llama-3.2-1B prompts on the Xeon (1.8x), on the EPYC 7763 (11%) and on
the EPYC 9V45 (4%), and Llama-3.2-1B decode on the two Zen 4 CPUs (9-19%). On the Xeon,
llama.cpp's native build reports `AMX_INT8 = 1` and runs matmuls on AMX tiles
(`ggml/src/ggml-cpu/amx/mmq.cpp`: Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, weights repacked at
load, hence its 882 MiB); its AVX2 build manages 60.4 tok/s there. rli has no AMX kernel.

## 2026-11-12: CPU prompts in chunks of 128 tokens

`CPU_CHUNK` 64 -> 128 (PR #8). `Benchmark` with `base=main` on scratch branches, one thread, prompt
of 256 tokens; decode did not change.

| CPU (run) | Chunk | Llama-3.2-1B prompt tok/s | Qwen2.5-0.5B prompt tok/s |
|---|---|---:|---:|
| EPYC 9V74 (43274603182) | 64 -> 128 | 65.8 -> 81.5 | 140.5 -> 171.3 |
| EPYC 9V45 (43274641028) | 64 -> 256 | 100.5 -> 127.4 | 206.7 -> 237.0 |
| Xeon 8573C (43274633974) | 64 -> 256 | 68.0 -> 88.4 | 141.2 -> 163.9 |
| Xeon 6975P-C (43274648611) | 64 -> 256 | 66.5 -> 81.4 | 139.1 -> 145.8 |
| EPYC 9V74 (43275713291) | 128 -> 256 | 82.2 -> 84.7 | 173.0 -> 166.3 |
| Xeon 6975P-C (43275721192) | 128 -> 256 | 76.8 -> 81.7 | 154.2 -> 151.2 |
| EPYC 7763 (43275729603) | 128 -> 256 | 41.9 -> 43.7 | 96.7 -> 96.2 |
| EPYC 9V45 (43275744600) | 128 -> 256 | 135.7 -> 140.0 | 279.2 -> 263.3 |

The x86 block kernels decode each group of weight rows once per chunk, which the profile below put
at 37% of prompt time, so more tokens per chunk spread it thinner. 256 helped one model and hurt
the other, so 128. On the Apple M4 (NEON), prompts were the same at 64, 128 and 256 (Llama-3.2-1B
45.6, 46.4, 46.0 tok/s on one thread), and peak memory for a 256-token prompt rose by 1.6 MB.

Ruled out on the way: matmul speed does not depend on the matrix shape (`bench_matvec` at 8192 x
2048, 2048 x 8192 and 2048 x 2048 stayed within 10% of 5632 x 2048 in GOP/s on four CPUs), apart
from a fixed cost per call that shows on small matrices (512 x 2048: about 30% lower).

## 2026-11-11: prefetching rows on Intel (decode), one thread

`Benchmark` workflow with `base=main` on the PR #7 branch (run 43075955195), Intel Xeon 6975P-C.

| Model | Decode before tok/s | Decode after tok/s | Prompt tok/s |
|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 9.2 | 15.8 | 69 (unchanged) |
| Qwen2.5-0.5B Q4_K_M | 17.6 | 30.8 | 145 (unchanged) |

This answers the open question in the next section. Decode reads every weight once per token, and
on Intel runners the one-row kernel slowed down once the weights no longer fit in cache. Scratch
branch `intel-probe` (deleted) ran `bench_matvec` with 400000 rows instead of 5632 (run 43064994879,
Xeon 6975P-C against run 43064986231, EPYC 9V74):

| Format | Xeon, 5632 rows GB/s | Xeon, 400000 rows GB/s | EPYC, 5632 rows GB/s | EPYC, 400000 rows GB/s |
|---|---:|---:|---:|---:|
| Q8_0 | 23.2 | 11.8 | 30.7 | 30.6 |
| Q4_K | 17.1 | 5.5 | 20.3 | 18.9 |
| Q6_K | 18.4 | 11.9 | 21.4 | 21.7 |

llama.cpp (native build) was slow on the same Xeon: Llama-3.2-1B decode 11.5 tok/s against rli's
8.7, where on the EPYC 9V74 it was 30.3 against 25.0. Why the Xeon's own prefetching does not keep
up was not investigated.

The fix asks for the bytes 1152 ahead of each row before the row kernel runs, on Intel CPUs only.
Distances tried on Xeon 6973P-C and 6975P-C (runs 43070276411, 43070287058, 43073436141,
43073570890), Llama-3.2-1B decode tok/s: off 8.5, 1152 bytes 14.8, 2304 14.7, 4608 10.2, 9216 11.9,
18432 12.1; starting at the next row instead 14.1. With two threads on the runner's one core,
Llama-3.2-1B went 15.8 -> 16.4 and Qwen2.5-0.5B 27.6 -> 32.4.

The same prefetch made AMD slower, so it is off there: EPYC 9V74 decode 25.0 -> 20.3 at 1152 bytes
(run 43068339866), EPYC 9V45 33.9 -> 32.3, EPYC 7763 17.1 -> 16.3. With the vendor check, six
`base=main` runs on those three CPUs showed no change.

Not measured: Intel generations before Granite Rapids (the Xeon 8370C and 8573C runners showed the
same slow decode, 10-11 tok/s, but no run with the prefetch landed on them), and the NEON kernel.

## 2026-11-11: AVX-512 VNNI block kernel (prompts), one thread

`Benchmark` workflow with `base=main` on eebd36d (run 42961812565), AMD EPYC 9V74.

| Model | Prompt before tok/s | Prompt after tok/s | Decode tok/s |
|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 51.9 | 67.1 | 25.2 (unchanged) |
| Qwen2.5-0.5B Q4_K_M | 119.4 | 142.6 | 40.6 -> 41.1 |

64-token matmul (`bench_matvec`, 5632 x 2048): Q8_0 15.2 -> 8.9 ms, Q4_0 12.3 -> 9.2, Q5_0 12.3 ->
9.0, Q4_K 12.6 -> 9.2, Q5_K 12.3 -> 9.3, Q6_K 16.1 -> 9.8.

The kernel takes 16 rows per panel and uses `vpdpbusd`; CPUs without AVX-512 VNNI keep the AVX2
kernel. `llvm-mca -mcpu=znver4` put its inner loop at 2.2-2.5x the AVX2 one per row; the measured
matmul gain was 1.3-1.7x.

A perf profile of a 256-token prompt after the change (Llama-3.2-1B, run 43050339226, EPYC 9V74,
`profile=true`, `profile_run="--pp 256 --tg 0 --reps 6"`, with the fill and inner loop kept out of
line): inner loop 39%, panel fill 24%, block decode 13%, `Q8Act::new` and `roundf` 7%.

Transposing the panel's rows in registers instead of through memory (PR #6, not merged) did not
recover the fill's share: Xeon Platinum 8573C prompt +1% and +4% (run 43050974549); a slower EPYC
9V74 instance -4% and 0%, with the Q4_K matmul 5% slower (run 43052040901). The fill is where a
matmul first reads its weights, so its share is probably memory, not the interleaving. Not
measured.

Open question from run 43050974549: on the Xeon Platinum 8573C, Llama-3.2-1B decoded at 10.1 tok/s
against about 25 on the EPYC 9V74, while prompts ran at 60 tok/s against 52 (AVX2 kernel on both).
The Q4_K matvec was only 1.4x slower (0.445 ms against 0.322), so the row kernel alone does not
explain it. Answered above: the weights do not fit in cache during decode.

## 2026-11-11: x86 CPU against llama.cpp, one thread

`Benchmark` workflow on `main` at 679b213 (run 42957871229), AMD EPYC 9V45 (AVX-512), llama.cpp
v0.9.0 built natively and restricted to AVX2. Prompt 256 tokens, decode 64, 3 reps.

| Model | Engine | Prompt tok/s | Decode tok/s | First token s | Peak anon MiB |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B Q4_K_M | rli | 172.0 | 61.2 | 1.34 | 64 |
| | llama.cpp native | 199.3 | 61.3 | 1.44 | 101 |
| | llama.cpp AVX2 only | 126.5 | 55.9 | 2.02 | 101 |
| Llama-3.2-1B Q4_K_M | rli | 77.2 | 35.4 | 2.86 | 87 |
| | llama.cpp native | 148.2 | 39.7 | 2.18 | 553 |
| | llama.cpp AVX2 only | 74.9 | 37.5 | 3.54 | 553 |

Decode is level on Qwen2.5-0.5B and 5-11% behind on Llama-3.2-1B. Before the row-kernel work below it
was 2-2.4x behind on Llama-3.2-1B. The open gap is prompt speed on AVX-512 hosts: rli has no AVX-512
kernel.

Reproduce: run the `Benchmark` workflow with no `base`.

## 2026-11-10/11: AVX2 row kernel (decode), one thread

`Benchmark` workflow with `base=main`, AMD EPYC 9V74, decode tok/s. Each step is one run comparing
the commit with its parent; prompt speed was unchanged in all of them.

| Step | Llama-3.2-1B Q4_K_M | Qwen2.5-0.5B Q4_K_M |
|---|---:|---:|
| Before (e6fcc25) | 16.5 | 33.8 |
| Independent running sums (c278b7b, run 42861186821) | 19.2 | 37.1 |
| Integer K-quant super-blocks (9ff501d, run 42955285665) | 24.1 | 39.5 |

Single-matrix decode time (`bench_matvec`, 5632 x 2048), before the first step and after the last:

| Format | Before ms | After ms |
|---|---:|---:|
| Q8_0 | 0.462 | 0.399 |
| Q4_0 | 0.527 | 0.404 |
| Q5_0 | 0.714 | 0.574 |
| Q4_K | 0.523 | 0.323 |
| Q5_K | 0.617 | 0.396 |
| Q6_K | 0.669 | 0.445 |

The two columns come from different runs on the same CPU model, so read them as approximate.

What changed:

- One running sum per row held the kernel to a multiply-add's latency per 32 weights. Blocks now go
  to four sums (32-weight formats) or stay in i32 within a super-block (K-quants).
- Each activation block's scale is its 256-value group's largest block scale times r/256, so the
  K-quant kernels multiply by r as an integer and convert to float once per super-block.

`llvm-mca -mcpu=znver3` predicted larger gains than were measured each time (Q4_K first step:
predicted 1.45x, measured 1.18x). Use it for direction only.

### Accuracy of the r/256 activation scales

`eval_quant`, 384 tokens (Mistral-7B 192), NEON kernel on an Apple M4, int8 against f32 activations.
"Before" has a free scale per 32 values.

| Model, text | KL mean before | KL mean after | Top-1 before | Top-1 after |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M, `CLAUDE.md` | 0.000723 | 0.000753 | 97.92% | 98.70% |
| Llama-3.2-1B Q4_K_M, `sampler.rs` | 0.000512 | 0.000631 | 99.22% | 98.96% |
| Qwen2.5-0.5B Q4_K_M, `CLAUDE.md` | 0.002118 | 0.002141 | 97.14% | 96.35% |
| Qwen2.5-0.5B Q4_K_M, `sampler.rs` | 0.001731 | 0.001353 | 97.92% | 97.92% |
| TinyLlama-1.1B Q4_0, `CLAUDE.md` | 0.000568 | 0.000582 | 98.70% | 99.22% |
| TinyLlama-1.1B Q4_0, `sampler.rs` | 0.000460 | 0.000480 | 99.48% | 99.22% |
| Qwen3-0.6B Q8_0, `CLAUDE.md` | 0.002200 | 0.002202 | 98.18% | 98.44% |
| Qwen3-0.6B Q8_0, `sampler.rs` | 0.001825 | 0.001683 | 97.92% | 97.66% |
| Mistral-7B Q4_K_M, `CLAUDE.md` | 0.000306 | 0.000345 | 98.44% | 98.44% |

The texts are the files at e6fcc25 (`CLAUDE.md`, `crates/models/src/sampler.rs`). Perplexity stayed
within 0.35% of f32 in every row.

## 2026-11-11: thread scaling on Apple M4, CPU only

`bench --pp 0 --tg 32 --reps 1 --threads N`, built with `--no-default-features`, at 679b213. Fastest
of five runs. The M4 has 4 performance and 6 efficiency cores.

| Threads | Llama-3.2-1B Q4_K_M tok/s | Mistral-7B Q4_K_M tok/s |
|---:|---:|---:|
| 1 | 23.5 | 4.2 |
| 2 | 44.8 | 7.6 |
| 3 | 56.6 | 8.8 |
| 4 | 70.3 | 10.1 |
| 6 | 73.7 | 11.3 |
| 10 | 77.7 | 12.9 |

Llama-3.2-1B reaches 3.0x on the 4 performance cores. Mistral-7B reaches 2.4x; each token reads
about 4.4 GB of weights, so memory speed is the likely limit (not measured). Thread scaling on x86
has not been measured: CI runners have 2 vCPUs on one core.

## 2026-11-10: sharing KV rows across query heads (`attn-group`, not merged)

Branch `attn-group` (f4a890a) converts each KV head's f16 rows to f32 once per 256 positions for all
of its query heads, and splits long contexts into spans for threads. It was slower than `main`:

- x86, one thread, decode at 2048 tokens of context (run 42707591562, EPYC 9V74): Llama-3.2-1B
  12.4 -> 11.7 tok/s, Qwen2.5-0.5B 26.5 -> 25.2.
- Apple M4, attention step alone, fastest of 40-400 runs: decode at 2048 positions 60-75% slower
  with 4 threads; a 64-token prompt chunk at 2048 positions 33-60% slower with 4 threads. Only
  one-thread decode at 8192 positions was faster (about 28%, Llama-3.2-1B shape).

## 2026-11-17: a few-token Metal matmul (`matmul_few_*`)

llama.cpp does not run its tile kernel on 3 to 16 tokens: `kernel_mul_mv_mma_gen` stages nothing
in threadgroup memory, so a step has no barrier. Ours padded those prompts into 8- and 16-token
tiles. `matmul_few_*` takes that layout (16 rows by 8, 16 or 24 tokens a threadgroup, 8
simdgroups sharing the columns, f32) for a rest of up to 24 tokens. M4, Metal, all layers,
`bench <model> --pp N --tg 0 --reps 5 --gpu-layers 999` against `llama-bench -p N -n 0 -r 5`,
before, after and llama.cpp in turn with 20 s rests; prompt tok/s:

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 4 | 220.5 | 310.4 | 317.5 | 42.5 | 58.2 | 61.8 |
| 8 | 443.8 | 606.4 | 603.6 | 84.5 | 112.9 | 115.8 |
| 16 | 727.0 | 866.0 | 787.8 | 129.2 | 144.5 | 142.6 |
| 20 | 624.4 | 721.3 | 684.7 | 104.6 | 115.2 | 117.6 |
| 24 | 749.6 | 863.1 | 820.1 | 124.6 | 137.5 | 141.5 |
| 64 | 1206.1 | 1206.2 | 1282.9 | 192.2 | 192.1 | 200.1 |
| 88 | 1065.3 | 1106.4 | 1245.6 | 167.3 | 171.9 | 184.4 |
| 512 | 1429.5 | 1429.8 | 1433.9 | 195.2 | 194.7 | 193.4 |

Sizes tried: 8 simdgroups and 16 are level, 4 is 13-30% slower at 16 tokens; 8 rows a
threadgroup instead of 16 is 14-18% slower at 16 tokens, 32 rows the same as 16; four token
tiles (32 tokens) ran 800 and 127 tok/s where the 32-token tile kernel runs 992 and 164.
Logits of a 12-token prompt are within 0.009 of the half-precision tiles', and under `--precise`
within 3e-5 of the CPU's.

## 2026-11-17: a Metal matmul's rest runs beside its whole tiles

The rest of a matmul (after whole 64-token tiles) writes other rows of the output, so its
dispatch no longer waits for the tiles'. It then reads weights the tiles have just read. Same
runs as above (before, after, llama.cpp in turn, 20 s rests, 5 reps);
"before" is a962da6, so the 72- to 200-token rows include the few-token kernel on their rest
(88 tokens: 1066 at a962da6, 1106 with the few-token kernel, 1204 with this).

| Tokens | Llama-3.2-1B a962da6 | now | llama.cpp | Mistral-7B a962da6 | now | llama.cpp |
|---|---|---|---|---|---|---|
| 40 | 768.4 | 767.4 | 815.8 | 122.5 | 122.6 | 123.2 |
| 72 | 1054.0 | 1192.4 | 1004.3 | 168.9 | 187.6 | 152.3 |
| 88 | 1066.4 | 1204.1 | 1236.0 | 167.2 | 183.2 | 184.2 |
| 100 | 981.0 | 1063.0 | 1099.7 | 151.5 | 160.1 | 159.0 |
| 200 | 1330.8 | 1403.6 | 1278.7 | 191.9 | 198.8 | 179.9 |

llama.cpp's own switches, on its 64-token Llama-3.2-1B prompt (1276-1286 tok/s): no residency
sets 1281-1284, no fusion 1280, no graph reordering 1250, no concurrency 1241, private buffers
1235. None of them is the 6% it has on us there.

## 2026-11-17: a Metal matmul's rest of 32 to 48 tokens as a 32-token tile and the few-token kernel

Such a rest was padded into a 64-token tile, which costs its weight decode and 64 tokens of
products whatever it holds. Before (fcfd8a1), after, llama.cpp in turn, 20 s rests, 5 reps:

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 32 | 983.1 | 990.3 | 1095.2 | 164.8 | 164.6 | 187.6 |
| 40 | 769.0 | 1012.7 | 806.4 | 122.7 | 162.0 | 127.0 |
| 48 | 919.8 | 1092.4 | 972.8 | 146.8 | 163.3 | 151.3 |
| 56 | 1052.2 | 1052.9 | 1126.4 | 168.3 | 168.4 | 175.2 |
| 100 | 1062.3 | 1215.4 | 1101.5 | 159.5 | 181.3 | 159.1 |
| 112 | 1185.2 | 1287.1 | 1230.1 | 178.4 | 188.4 | 177.5 |

A rest of 56 as 32 and 24 ran 1087 against 1051 on Llama-3.2-1B and 161.8 against 168.1 on
Mistral-7B, so 49 to 63 stay in one 64-token tile.

### Looked for and not found: the one-tile gap (32, 56 and 64 tokens)

At 32 tokens both engines run one 32-token tile per 64 rows and llama.cpp is 10-14% ahead
(1095 against 990 tok/s on Llama-3.2-1B, 187.6 against 164.6 on Mistral-7B). None of these
accounts for it:

- llama.cpp's `kernel_mul_mm` for Q4_K ported into this harness in place of
  `matmul_h_q4_k_t32`: 1000 against 980 and 166.7 against 163.3 (2%).
- Its graph for that prompt is the same work: 225 matmuls a pass on Mistral-7B, ours 219 and
  the last layer's single-row matvecs.
- Its thread count (the number of command buffers a pass is split into): 186.6-187.1 from 1 to 8.
- A session reused across repetitions here instead of a fresh one: under 1.3%.
- 28 or 32 tokens as a 16- or 8-token tile beside the few-token kernel: 5-22% slower than the
  32-token tile.
- A per-kernel profile (`RLI_METAL_PROF=1`) of the 32-token Mistral-7B prompt is 96% the two
  tile kernels, Q6_K 17% slower per weight than Q4_K.

## 2026-11-18: the one-tile Metal gap: llama.cpp's 32-token tile, and threadgroup memory

Found by timing every op inside llama.cpp (a local patch to `ggml_metal_graph_compute` that
encodes each node in its own command buffer, as `RLI_METAL_PROF` does here, optionally 16 times
over). Mistral-7B, 32 tokens, us per matmul dispatch:

| | Q4_K alone | Q4_K repeated 16x | Q6_K repeated 16x |
|---|---|---|---|
| llama.cpp `kernel_mul_mm` in llama.cpp | 1060 | 772 | 873 |
| our `matmul_h_*_t32` (12 KB staged) | 961 | 871 | 1139 |
| ... declaring 4 KB more / 12 KB more | | 876 / 1010 | |
| ... staged 32 columns at a time (8 KB, twice the barriers) | | 931 | |
| llama.cpp's kernel ported here, 14 KB declared | 954 | 844 | |
| ... 8 KB (edge output shares the staging) | | 811 | 942 |
| ... 8 KB, our `deq16_*` decoders | | 851 | 1060 |

So alone ours was the faster kernel and in sequence the slower one, which is why the earlier
port "ran as fast as ours". `MATMUL_K32` is the 8 KB port, for Q4_K and Q6_K half tiles of 32
tokens; 49 to 64 tokens use it too. Prompt tok/s (before = 815c673; before, after, llama.cpp
in turn, 20 s rests, 5 reps):

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 32 | 985.8 | 1055.9 | 1091.6 | 163.8 | 180.0 | 187.0 |
| 40 | 1012.0 | 1066.2 | 814.9 | 160.9 | 170.5 | 126.3 |
| 48 | 1086.7 | 1126.5 | 960.2 | 166.9 | 175.6 | 150.5 |
| 56 | 1051.1 | 1128.5 | 1127.3 | 168.2 | 169.3 | 175.1 |
| 64 | 1208.1 | 1248.8 | 1282.6 | 192.1 | 192.3 | 196.3 |
| 88 | 1205.8 | 1204.7 | 1243.0 | 183.0 | 183.0 | 183.7 |
| 512 | 1426.7 | 1426.7 | 1426.2 | 194.8 | 193.1 | 192.2 |

That tile as the whole tile at every length: 64 tokens 1247 against 1200 (Llama-3.2-1B) and
191.5 against 190.9 (Mistral-7B); 100 tokens level and 2% slower; 128 tokens level and 4%
slower; 192 and 512 tokens 3-6% slower. Hence 49 to 64 only.

## 2026-11-18: Metal tiles stage out-of-range rows without a test

Both tile kernels staged `row_ok ? weight : 0` and `tok_ok ? x : 0`. Rows and tokens past
the end already read row or token 0, and an edge tile writes only what is in range, so the
tests are gone. `RLI_METAL_PROF=1 RLI_METAL_PROF_REPEAT=16`, Mistral-7B, us per dispatch:

| | before | after | llama.cpp |
|---|---|---|---|
| 32 tokens, Q4_K (`MATMUL_K32`) | 815 | 788 | 786 |
| 32 tokens, Q6_K | 937 | 890 | 880 |
| 128 tokens, Q4_K (`matmul_h_q4_k_t64`) | 2875 | 2818-2855 | |
| 128 tokens, Q6_K | 3222 | 3139-3165 | |

Tried on the way: the grid turned as llama.cpp's is (tokens on x): 821-823 against 815;
the add-into-y path skipped: no change. Prompt tok/s (before = 451b0da; before, after,
llama.cpp in turn, 20 s rests, 5 reps; the 32-token Llama-3.2-1B "after" was one disturbed
run of 904 +- 179, run again twice):

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 32 | 1061.9 | 1092.6, 1094.5 | 1092.7 | 180.2 | 186.4 | 187.1 |
| 56 | 1124.6 | 1144.4 | 1126.2 | 169.0 | 171.2 | 174.8 |
| 64 | 1249.1 | 1274.8 | 1283.5 | 189.1 | 198.4 | 199.4 |
| 128 | 1351.2 | 1366.3 | 1397.0 | 202.4 | 204.6 | 200.7 |
| 512 | 1425.8 | 1440.8 | 1421.9 | 194.2 | 192.6 | 191.7 |

## 2026-11-18: llama.cpp's Q4_K and Q6_K decoders in the few-token Metal kernel

`matmul_few_q4_k_*` and `_q6_k_*` decode through `ref_deq_*` (as `MATMUL_K32` does, here in
f32) instead of `deq16_*`. `RLI_METAL_PROF_REPEAT=16`, Mistral-7B, 4 tokens, us per
dispatch: Q4_K 299 -> 279 (llama.cpp's few-row kernel 263), Q6_K 381 -> 307 (291). `--precise`
logits of a 12-token prompt stay within 3e-5 of the CPU's. Prompt tok/s (before = d0f0890;
before, after, llama.cpp in turn, 20 s rests, 5 reps):

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 4 | 312.2 | 327.6 | 319.4 | 58.0 | 62.3 | 62.6 |
| 8 | 600.3 | 662.9 | 593.9 | 112.6 | 121.1 | 115.9 |
| 16 | 866.2 | 869.4 | 788.2 | 144.4 | 144.2 | 142.2 |
| 24 | 860.9 | 848.8 | 824.2 | 137.3 | 136.5 | 141.5 |
| 88 | 1218.6 | 1221.3 | 1237.3 | 185.3 | 185.2 | 183.8 |

## 2026-11-18: the 8 KB tile at 64 tokens (`MATMUL_K` with MT = 64)

The 32-token tile's layout with four token blocks a simdgroup, not two: still 32-column
steps and 8 KB (an edge tile's output goes through it 32 tokens at a time), llama.cpp-style
decoders. It replaces `MATMUL`'s 64-token half tile (16 KB) for Q4_K and Q6_K.
`RLI_METAL_PROF_REPEAT=16`, Mistral-7B, 128 tokens, us per dispatch: Q4_K 2818-2855 -> 2684,
Q6_K 3139-3165 -> 2803. With it, 49 to 64 tokens as 32-token tiles (the rule of 451b0da) lost:
64 tokens 198.6 against 204.4 and 56 tokens 170.5 against 179.4 on Mistral-7B, level on
Llama-3.2-1B; the rule is gone. Prompt tok/s (before = fc8b3fd; before, after, llama.cpp in
turn, 20 s rests, 5 reps):

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 56 | 1144.3 | 1131.5 | 1092.5 | 171.6 | 179.7 | 175.2 |
| 64 | 1285.2 | 1289.6 | 1282.2 | 198.8 | 204.4 | 199.5 |
| 88 | 1221.4 | 1255.2 | 1230.6 | 185.1 | 187.1 | 183.8 |
| 128 | 1370.5 | 1426.9 | 1399.8 | 202.4 | 212.8 | 201.3 |
| 200 | 1427.0 | 1457.5 | 1278.9 | 201.2 | 206.8 | 178.7 |
| 512 | 1441.9 | 1468.3 | 1425.9 | 195.1 | 198.8 | 191.8 |

Logits of a 193-token prompt (three 64-token tiles and a one-token rest) are within 0.008 of
the CPU's `--precise` ones.

## 2026-11-18: 17 to 24 tokens of Q4_K and Q6_K on the 32-token Metal tile

A rest of 17 to 24 tokens took the few-token kernel (3 token blocks); for half Q4_K and Q6_K
it now takes the 8 KB 32-token tile (`few_max` in `matmul_impl`). Faster on Mistral-7B, 2%
slower on Llama-3.2-1B. The other lengths are here because they had not been run since
3bb15f6; they do not change. Prompt tok/s (before = 3bb15f6; before, after, llama.cpp in
turn, 20 s rests, 5 reps):

| Tokens | Llama-3.2-1B before | after | llama.cpp | Mistral-7B before | after | llama.cpp |
|---|---|---|---|---|---|---|
| 20 | 711.6 | 695.6 | 683.2 | 114.8 | 117.7 | 117.8 |
| 24 | 848.2 | 832.3 | 824.4 | 136.5 | 141.6 | 141.6 |
| 40 | 1121.6 | 1119.2 | 818.4 | 179.8 | 179.8 | 127.0 |
| 48 | 1177.8 | 1178.4 | 973.6 | 181.4 | 181.3 | 151.3 |
| 72 | 1265.4 | 1262.4 | 1026.3 | 194.9 | 196.9 | 152.3 |
| 100 | 1309.7 | 1303.3 | 1101.4 | 193.4 | 194.1 | 158.8 |
| 112 | 1363.7 | 1365.7 | 1232.4 | 199.4 | 199.2 | 177.2 |

## 2026-11-18: what the CUDA f16 GEMM is short of (A100; nothing changed in the kernel)

Mistral-7B pp512 is 4131 tok/s here against llama.cpp's 4850-4960; `RLI_CUDA_PROF=1` puts 61%
of it in `gemm_f16` and 16% in `dequant`. cuBLAS's f16 GEMM on the same GPU (PyTorch
`half @ half`, 200 runs, us) against ours (`bench_cuda`, which now runs these shapes at 512
and 128 tokens):

| Matrix | 512 tokens: ours | cuBLAS | 128 tokens: ours | cuBLAS |
|---|---:|---:|---:|---:|
| 4096x4096 | 168.8 | 155.9 | 91.4 | 69.6 |
| 14336x4096 | 512.7 | 422.3 | 225.3 | 158.5 |
| 4096x14336 | 603.5 | 313.7 | 304.0 | 120.7 |
| 2048x2048 | 61.5 | 36.0 | 34.3 | 18.1 |
| 8192x2048 | 171.8 | 94.1 | 65.4 | 40.6 |
| 2048x8192 | 236.5 | 99.8 | 169.6 | 46.4 |

A Mistral-7B layer is 2297 us of GEMM here and 1782 with cuBLAS: 16 ms of a 124 ms prompt,
most of the gap. Diagnostics on the 64x128 tile (512 tokens; 4096x4096 / 14336x4096 /
4096x14336, us):

| Variant | | | |
|---|---:|---:|---:|
| as it is | 168.9 | 512.7 | 603.5 |
| every block reads the same 64 weight rows (weights in L2) | 164.8 | 475.8 | 558.6 |
| tiles staged at the first step only, barriers kept | 110.1 | 304.6 | 360.6 |
| ... and no barriers | 102.6 | 279.2 | 333.8 |
| tokens staged once, weights every step | 123.1 | 411.1 | 410.0 |
| weights staged once, tokens every step | 148.8 | 416.6 | 500.7 |
| column steps outermost (16 sums between revisits, not 4) | 199.9 | 603.9 | 696.4 |
| operands through `ldmatrix.x4` (weights only: 179.5 / 529.9 / 628.5) | 184.6 | 542.1 | 634.7 |
| rows 32 words apart, 16-byte chunks swizzled | 187.7 | 563.1 | 669.1 |

So the products alone run at 156-215 TFLOPS and the copy into shared memory is 35-40% of the
time, the token tile (two thirds of the bytes) more than the weights; not memory latency,
not the shared-memory loads, not the register cap (80, 168 and 224 give the same times).
Every shape and tile moves 2.2-2.7 TB/s from global to shared memory.

Other tiles, with rows chosen so the block count is a multiple of the 108 multiprocessors
(x 4096 columns, 512 tokens, us):

| Tile (rows x tokens, warps) | 13824 | 6912 | 3456 | 14336 | 4096 | 4096x14336 |
|---|---:|---:|---:|---:|---:|---:|
| 64x128, 4 (as it is) | 507.9 | 294.5 | 159.7 | 512.7 | 169.0 | 606.1 |
| 128x128, 4 | 415.6 | 222.1 | 168.5 | 590.8 | 194.6 | 672.9 |
| 128x128, 8 | | | | 770.1 | 300.4 | 1020.4 |
| 64x256, 8 | | | | 830.7 | 317.3 | 1097.9 |
| 128x128, 4, `cp.async` into two buffers | 403.7 | 208.0 | 129.3 | 507.7 | 183.1 | 605.4 |
| 64x128, 4, `cp.async` (2 blocks a multiprocessor) | 611.2 | 294.5 | 149.8 | 687.0 | 265.9 | 894.5 |
| 128x256, 8, `cp.async` | 369.7 | 193.0 | 187.7 | 545.9 | 184.6 | 619.1 |
| 256x128, 8, `cp.async` | 376.2 | 193.2 | 190.6 | 557.7 | 187.7 | 630.9 |

The larger tiles reach 135-157 TFLOPS where the blocks divide evenly (13824 and 6912 rows)
and lose it otherwise: 14336 rows are 16 blocks more than 13824 and cost 175 us more, a
second wave that takes a block's whole time with most of the GPU idle. Letting the caller
give a block fewer rows and tokens than its tile, so the count fits (4096x512 as 215 blocks
of 96x104), did not help: 180.3 / 557.1 / 622.0, because a block that multiplies 59% of a
tile still copies 78% of it. An earlier run of the `cp.async` kernels that looked 15-25%
better staged half of each step's columns by mistake; the numbers above are the corrected
ones. Not tried: splitting the columns over blocks (more, shorter blocks, so a last wave
costs less; needs the partial sums added).

## 2026-11-18: the CUDA f16 GEMM on a 128x128 tile, columns in parts

`gemm_f16_128x128` where `gemm_plan` can fill the GPU with its blocks (A100: 432 at once,
and an even number per multiprocessor): the columns of a matrix of few rows are split into
parts whose blocks add their sums into y (`atomicAdd`: the same times as separate buffers),
a matrix of more rows than 432 blocks take goes 432 blocks first and the rest in parts, and
the output and down projections add into the residual stream directly. Probes on the way,
128x128 tile, 512 tokens, us: 4096x4096 in 1 / 2 / 3 / 4 / 6 parts 194.7 / 207.2 / 155.7 /
174.2 / 166.1; 4096x14336 674.3 / 654.9 / 479.2 / 534.3 / 487.0; 2048x8192 316.7 / 195.7 /
141.7 / 187.3 / 151.5. Passing the choices at run time to the 64-row kernels made them 4-8%
slower, so the tile that adds is a kernel of its own. `bench_cuda`, us (before = c5fd822;
"adding" is `gemm_add`):

| Matrix | 512 tokens before | after | adding | cuBLAS | 128 tokens before | after | adding | cuBLAS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096x4096 | 168.8 | 165.2 | 156.1 | 155.9 | 91.4 | 63.1 | 58.6 | 69.6 |
| 14336x4096 | 512.7 | 450.0 | 454.4 | 422.3 | 225.3 | 170.2 | 161.8 | 158.5 |
| 4096x14336 | 603.5 | 491.2 | 479.9 | 313.7 | 304.0 | 147.6 | 143.1 | 120.7 |
| 2048x2048 | 61.5 | 49.7 | 44.1 | 36.0 | 34.3 | 25.7 | 22.1 | 18.1 |
| 8192x2048 | 171.8 | 162.4 | 164.0 | 94.1 | 65.4 | 57.6 | 51.6 | 40.6 |
| 2048x8192 | 236.5 | 147.6 | 142.0 | 99.8 | 169.6 | 52.8 | 49.3 | 46.4 |

Prompt tok/s on the A100 (`bench --pp N --tg 0 --reps 5 --gpu-layers 999` before and after,
`llama-bench -ngl 99 -p N -n 0 -r 5`, in turn with 6 s rests, two rounds; this host's runs
swing by up to 10%):

| Model, tokens | before | after | llama.cpp |
|---|---:|---:|---:|
| Mistral-7B 512 | 4310, 4275 | 4658, 4680 | 4799, 4823 |
| Mistral-7B 256 | 3243, 3160 | 3712, 3901 | 3927, 4073 |
| Mistral-7B 128 | 2012, 1957 | 2430, 2323 | 3088, 3155 |
| Mistral-7B 64 | 1105, 1143 | 1324, 1353 | 2240, 2318 |
| Llama-3.2-1B 512 | 17363, 13706 | 16778, 16384 | 15917, 15588 |
| Llama-3.2-1B 256 | 10745, 12144 | 11329, 11923 | 11767, 11390 |
| Llama-3.2-1B 128 | 6974, 6448 | 7773, 8463 | 8871, 9443 |
| Llama-3.2-1B 64 | 3443, 3480 | 4750, 4673 | 6920, 6651 |
| Qwen3-30B-A3B 512 | 4271, 4318 | 4444, 4435 | 4148, 4245 |
| Qwen3-30B-A3B 256 | 3522, 3557 | 3565, 3660 | 2861, 2924 |
| Qwen3-30B-A3B 128 | 2118, 2052 | 2124, 2139 | 1765, 1766 |
| Qwen3-30B-A3B 64 | 1300, 1319 | 1318, 1376 | 1501, 1504 |

Short prompts had not been compared on CUDA before: the dense models are 1.4-1.7x behind at
64 tokens and 1.1-1.3x at 128. The CUDA tests pass with and without `RLI_CUDA_NO_MMA=1`
(152). Logits of a 601-token prompt (Mistral-7B) and a 540-token one (Llama-3.2-1B) against
`--precise`: 0.076 and 0.159 before, 0.085 and 0.174-0.194 after, top-1 the same. The order
in which parts add their sums is not fixed, so the logits now differ between runs.

## 2026-11-18: short CUDA prompts on the int8 tensor-core matmul, columns in parts

llama.cpp (0.9.0, cd959ba) no longer takes cuBLAS on this GPU: `ggml_cuda_should_use_mmq`
returns true for any NVIDIA GPU from Turing on, so every prompt length runs its int8 kernel
on the quantized weights. Our f16 path writes each matrix out first, which `bench_cuda`
puts at 46 / 146 us for 4096x4096 / 14336x4096 against 44 / 136 us for the product at 64
tokens (cuBLAS: 43 / 127), and `mma_q4_k` was slower still: 64 blocks for a 4096-row matrix
on 108 multiprocessors, each staging 128 tokens. Now a block is 128 rows by 64 tokens and a
matrix's columns go in parts that add their sums (`mma_parts`). `bench_cuda`, us, Q4_K by
64 tokens, by number of parts (0 = the 64x128 tile as it was):

| Matrix | 0 | 1 | 2 | 3 | 6 | 8 | 12 | 16 | 24 | f16: dequant + gemm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096x4096 | 137.2 | 179.2 | 93.7 | 67.2 | 61.2 | 62.6 | 60.0 | 55.8 | 62.1 | 89.9 |
| 14336x4096 | 317.0 | 284.8 | 224.1 | 187.9 | 175.9 | 165.6 | 165.0 | 165.9 | 183.4 | 282.0 |
| 4096x14336 | 499.1 | 650.0 | 330.2 | 227.5 | 177.7 | 201.5 | 176.9 | 165.9 | 169.0 | 270.6 |

The f16 GEMM stays from 129 tokens (`GEMM_MIN_TOKENS`, was 64). Int8 against f16 by prompt
length, tok/s: Mistral-7B 64: 1996 / 1401, 96: 2300 / 2000, 128: 2715 / 2551, 192: 2955 /
3027, 256: 2904 / 3802; Llama-3.2-1B 64: 6276 / 4907, 128: 8750 / 8683, 256: 11893 / 11393.

Prompt tok/s (as the table above; "before" is the build before the 128x128 f16 tile, two
commits back):

| Model, tokens | before | after | llama.cpp |
|---|---:|---:|---:|
| Mistral-7B 16 | 299, 314 | 633, 619 | 1088, 972 |
| Mistral-7B 32 | 562, 600 | 1181, 1209 | 1556, 1686 |
| Mistral-7B 64 | 1094, 1202 | 2001, 1858 | 2222, 2225 |
| Mistral-7B 128 | 2119, 1979 | 2508, 2493 | 2952, 3236 |
| Llama-3.2-1B 16 | 866, 882 | 2149, 2126 | 2641, 3031 |
| Llama-3.2-1B 32 | 1603, 1593 | 3872, 3853 | 4404, 4387 |
| Llama-3.2-1B 64 | 3389, 3401 | 6308, 6256 | 6438, 6430 |
| Llama-3.2-1B 128 | 6102, 6146 | 8150, 8574 | 8100, 8149 |
| Qwen3-30B-A3B 16 | 371, 384 | 456, 396 | 833, 834 |
| Qwen3-30B-A3B 32 | 577, 580 | 649, 623 | 1182, 1176 |
| Qwen3-30B-A3B 64 | 1386, 1324 | 1401, 1386 | 1501, 1202 |
| Qwen3-30B-A3B 128 | 2109, 2069 | 2320, 2280 | 1663, 1762 |

The CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (152). Logits of a ~110-token
prompt against `--precise`: Mistral-7B 0.059 before (f16), 0.146-0.190 now (int8, two
runs); Llama-3.2-1B 0.129 and 0.207-0.217; top-1 the same.

## 2026-11-18: 16- and 32-token blocks for the CUDA int8 tensor-core matmul

Kernels of 16 and 32 tokens a block for chunks that fit (`MMA_FEW`), and in the 16-token
Q4_K one each lane reads its operands from the matrix instead of through shared memory.
`bench_cuda`, Q4_K by 16 tokens, us: 64-token blocks 39.3 / 109.1 / 112.2 (4096x4096 /
14336x4096 / 4096x14336) -> direct 34.1 / 91.3 / 94.8; direct reads at 32 tokens 44.8 /
128.9 / 131.5 against 45.5 / 129.2 / 130.9 staged, and at 64 tokens 68.6 / 197.5 / 204.6
against 59.2 / 170.2 / 169.3, so only the 16-token kernel has them. More parts than
`mma_parts` gives change nothing at these sizes. Prompt tok/s, A100, 8 reps:

| Model, tokens | 64-token blocks | 16/32-token blocks | and direct reads | llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B 8 | 1130 | 1248, 1245, 1241 | 1325, 1352 | 1427, 1365 |
| Llama-3.2-1B 16 | 2162 | 2348, 2344, 2364 | 2520, 2559 | 2743, 2726 |
| Llama-3.2-1B 24 | 3071 | 3263, 3293, 3317 | 3265, 3289 | 3803, 3674 |
| Llama-3.2-1B 32 | 3874 | 4104, 4255, 4102 | 4165, 4342 | 4675, 4650 |
| Mistral-7B 8 | 325 | 339, 339, 439 | 381, 425 | 475, 486 |
| Mistral-7B 16 | 732 | 804, 657, 706 | 654, 701 | 1122, 1168 |
| Mistral-7B 24 | 1048 | 1144, 928, 1095 | 1068, 1060 | 1365, 1385 |
| Mistral-7B 32 | 1168 | 1367, 1305, 1165 | 1168, 1165 | 1801, 1788 |

Mistral-7B's runs on this host spread by 10-30% within a run; Llama-3.2-1B's by under 1%.
The CUDA tests pass (152).

Tried and dropped: reading the next step's weights while the 16-token kernel multiplies the
current ones (16 more registers a lane): 41.2 / 113.3 / 105.3 us against 34.1 / 91.3 / 94.8.
Both engines' short-prompt figures on this host rise with the number of repetitions (the
GPU's clocks): Mistral-7B at 16 tokens is 642 / 828 / 924 / 1047 tok/s here and 979 / 1083 /
1175 / 1289 for llama.cpp over 3 / 8 / 20 / 60 repetitions, so the table's Mistral-7B rows
overstate the gap (19% at 60 repetitions, not 40%).

## 2026-11-18: CUDA prompts against llama.cpp with the GPU warmed up (A100, 847ca5a)

`bench --pp N --tg 0 --reps R --gpu-layers 999` and `llama-bench -ngl 99 -p N -n 0 -r R` in
turn with 3 s rests, R = 2400 / N between 8 and 60, two rounds; tok/s. These replace the
8-repetition short-prompt figures above, which caught both engines before the GPU's clocks
came up.

| Tokens | Mistral-7B | llama.cpp | Llama-3.2-1B | llama.cpp | Qwen3-30B-A3B | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 574, 572 | 526, 528 | 1847, 1807 | 1919, 1761 | 442, 445 | 523, 514 |
| 16 | 1046, 1049 | 1293, 1279 | 3216, 3508 | 3789, 3918 | 611, 617 | 836, 861 |
| 32 | 1620, 1620 | 2106, 2074 | 5834, 5905 | 6604, 6428 | 735, 739 | 1207, 1208 |
| 64 | 2365, 2379 | 2942, 2871 | 8608, 8375 | 8422, 9043 | 1669, 1675 | 1501, 1507 |
| 128 | 2723, 2749 | 3518, 3333 | 9457, 10535 | 10958, 11462 | 2574, 2544 | 1780, 1780 |
| 256 | 3817, 3738 | 4267, 4158 | 12643, 12121 | 12469, 12070 | 3658, 3529 | 2941, 2941 |
| 512 | 4812, 4757 | 4817, 4859 | 20317, 20980 | 19818, 19099 | 4402, 4408 | 4259, 4178 |

Ahead or level: 512 tokens on all three, Mistral-7B at 8, Llama-3.2-1B at 8, 64 and 256,
Qwen3-30B-A3B from 64. Behind: Mistral-7B 19-23% at 16 to 128 and 10% at 256;
Llama-3.2-1B 9-13% at 16, 32 and 128; Qwen3-30B-A3B 14% at 8, 28% at 16, 39% at 32.

## 2026-11-18: CUDA MoE expert matmuls grouped by expert from 20 tokens (was 64)

`MOE_GROUP_TOKENS` 64 -> 20. Qwen3-30B-A3B on the A100, `bench --pp N --tg 0 --reps 60
--gpu-layers 999`, tok/s, a pair at a time / grouped: 8 tokens 435 / 344, 16: 621 / 594,
20: 650 / 686, 24: 691 / 808, 28: 718 / 919, 32: 740 / 997, 48: 791 / 1337. Against
llama.cpp (`-r 60`, in turn, two rounds):

| Tokens | before | after | llama.cpp |
|---|---:|---:|---:|
| 8 | 442, 445 | 461, 447 | 548, 548 |
| 16 | 611, 617 | 616, 621 | 861, 861 |
| 24 | 691, 691 | 810, 810 | 1030, 1019 |
| 32 | 735, 739 | 996, 1001 | 1202, 1185 |
| 48 | 791 | 1337, 1352 | 1370, 1399 |

The CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (152). Logits of a 32-token prompt
against `--precise`: 0.83 before, 0.89 after, top-1 the same. Also tried and dropped for the
dense int8 matmul: a 128-token block for chunks of 65 to 128 (64 sums a lane under the
80-register cap): 121.9 / 382.4 / 345.0 us at 128 tokens against 103.1 / 314.3 / 311.4 as
two 64-token blocks.

## 2026-11-18: the MoE router of a short CUDA prompt chunk as matvecs

The router (F32, 128 x 2048 on Qwen3-30B-A3B) ran a prompt chunk through `matmul_f32`, one
warp walking each row's 64 column steps for a tile of 32 tokens: 75 us a launch at 16 tokens
(`RLI_CUDA_PROF=1`), 9% of the prompt. Chunks of up to 64 tokens (`ROUTER_MATVEC_TOKENS`) now
take the decode kernel, a block of 8 warps per row and token: 26 us. `bench --pp N --tg 0
--gpu-layers 999`, 60 / 60 / 60 / 18 / 8 reps, matmul against matvecs in turn, two rounds,
tok/s: 8 tokens 451, 454 -> 495, 500; 16: 615, 626 -> 660, 653; 32: 997, 999 -> 1072, 1072;
128: 2555, 2509 against 2575, 2517; 512: 4375, 4373 against 4176, 4184 (so not there).
`--precise` logits of a 32-token prompt are the old build's to 7e-6. CUDA tests pass with and
without `RLI_CUDA_NO_MMA=1` (152). Also tried on the dense int8 matmul and dropped: one
16-byte load for a token pair's scale and sum and one 8-byte load for its two operand words
(170.0 us against 170.2 for 14336x4096 by 64 tokens); a register cap of 64, 96, 112 or 128+
(the same to 96, 3% slower at 112, 1.4x slower from 128, where a multiprocessor holds two
blocks). With the float arithmetic after each `mma` reduced to one add that matmul takes
103 us, and with the tiles staged once 123: those are where its time is.

## 2026-11-18: CUDA prompt chunks of 24 to 192 tokens on f16 tensor cores, weights decoded in the block

`gemm_q4_k_dense` / `gemm_q6_k_dense` are the MoE experts' kernel (`GEMM_ID`: 64 rows by 64
tokens, a step's weights decoded to f16 on the way into shared memory) over every token of a
chunk, the columns in parts that `atomicAdd` into y (`dense_parts`, up to 8). Nothing is
written out first, which is what `dequant_*` + `gemm_f16_*` could not afford under 129
tokens. `bench_cuda` (`RLI_DENSE=1` for this kernel), us a matmul, int8 tensor cores against
this at its best part count: 4096x4096 by 64 tokens 59.3 -> 40.4, 14336x4096 170.4 -> 121.4,
4096x14336 169.5 -> 121.4; by 128 tokens 103 -> 70, 315 -> 216, 312 -> 215; by 16 tokens
34.3 against 32.4, 91.6 against 93.0 (so not there). By 256 tokens 129 / 414 / 398 against
dequant + GEMM's 133 / 453 / 396, by 512 it loses (234 / 796 / 784 against 210 / 595 / 644):
a block decodes its weights again for every 64 tokens.

`bench --pp N --tg 0 --gpu-layers 999`, R = 2400 / N repetitions (at most 60), before and
after in turn (two rounds each, tok/s). Mistral-7B: 16 tokens 1040, 1041 against 953, 965
(not used); 24: 1283, 1283 -> 1366, 1365; 32: 1609, 1643 -> 1735, 1755; 48: 2015, 2006 ->
2389, 2353; 64: 2365, 2428 -> 2841, 2861; 96: 2343, 2324 -> 2829, 2813; 128: 2742, 2754 ->
3236, 3324; 192: 3120, 3150 -> 3422, 3471; 256: 3702, 3812 against 3552, 3575 (not used).
Llama-3.2-1B was noisy that hour (±20%): 48 tokens 7535, 7840 -> 8831, 8663; 64: 9328, 7990
-> 10436, 8992; the rest within noise. Logits of a 400-character prompt against `--precise`:
Mistral-7B 0.27 -> 0.085, Llama-3.2-1B 0.20 -> 0.10 (f16 activations, not int8).

Against llama.cpp after it (ours / llama.cpp, two rounds in turn, means): Mistral-7B 24:
1382 / 1717; 32: 1763 / 2074; 48: 2387 / 2600; 64: 2817 / 2904; 96: 2776 / 3322; 128: 3361 /
3379; 192: 3442 / 4036. Llama-3.2-1B 24: 4762 / 5080; 32: 6176 / 6340; 48: 8197 / 8263; 64:
9187 / 9026; 96: 11188 / 10929; 128: 11194 / 11142; 192: 11835 / 12812. Qwen3-30B-A3B 24:
877 / 1037; 32: 1098 / 1183; 48: 1441 / 1391; 64: 1778 / 1518; 96: 2195 / 1693; 128: 2595 /
1774; 192: 3213 / 2783. CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (152 each);
`gemm_matches_f32_matmul` now covers the new kernel, stored and added.

## 2026-11-18: zeroing folded into the f16 conversion ahead of the in-block CUDA matmuls

`RLI_CUDA_PROF=1` on a 32-token Mistral-7B prompt: `zero_rows` 6.1% and `to_f16` 4.9% of the
time, nine launches a layer between them. `to_f16_zero` converts a matmul's input and zeroes
up to three results in one launch (Q, K and V; gate and up), five launches fewer a layer.
`bench --pp N --tg 0 --gpu-layers 999`, R = 2400 / N repetitions (at most 60), before and
after in turn, tok/s on Mistral-7B: 24 tokens 1350, 1359 -> 1401, 1420; 32: 1746, 1762 ->
1813, 1783; 64: 2834, 2865 -> 2898, 2923; 128: 3282, 3269 -> 3315, 3419. Against llama.cpp
after it (ours / llama.cpp, means of two rounds): Mistral-7B 24: 1393 / 1734; 32: 1809 / 2105;
48: 2423 / 2563. Qwen3-30B-A3B 24: 888 / 1028; 32: 1110 / 1201; 48: 1480 / 1375. CUDA tests
pass with and without `RLI_CUDA_NO_MMA=1` (152 each).

Tried and dropped there: a block of 128 rows by 32 tokens for chunks of up to 32 (at 24 and
32 tokens half of the 64x64 block's warps have no tokens): 14336x4096 by 32 tokens 102.7 ->
94.7 us, 4096x14336 104.1 -> 108.0, 4096x4096 34.5 -> 35.6. And a diagnostic: with the
per-weight decode (int to float, multiply-add, f16) replaced by a mask and an add, 14336x4096
by 32 tokens takes 91.4 us, not 102.8, so the decode arithmetic is a tenth of that matmul.

## 2026-11-18: the in-block CUDA f16 matmul's Q4_K scales, and where its time goes

Diagnostics on `gemm_q4_k_dense`, 14336x4096 by 32 tokens (102.7 us; `RLI_DENSE=1
bench_cuda`): weights and tokens staged on the first step only 46.1; one `mma` a step in
place of up to 16: 88.2; weights staged once 90.4; tokens staged once 100.9; the per-weight
arithmetic replaced by a mask 91.4. The parts don't add up to the whole, and neither waiting
less (step ks + 1's global reads issued before step ks is multiplied: 101.7, and 126.9
against 122.0 at 64 tokens) nor fewer barriers (128-column steps: 95.8 and 121.2 on
14336x4096, 103.8 and 129.6 on 4096x14336 against 104.3 and 121.4) gained. Both dropped.

Kept: `gq4_k_hdr` converts a super-block's d and dmin from f16 once, not in each of its four
steps, and `gq4_k_dec` takes a step's two sub-block scales out of the header together:
14336x4096 by 32 tokens 102.7 -> 98.9 us, 4096x14336 104.3 -> 98.8, 4096x4096 35.2 -> 33.6;
by 64 tokens 122.0 -> 120.7, 121.4 -> 119.6, 40.5 -> 39.8. CUDA tests pass with and without
`RLI_CUDA_NO_MMA=1` (152 each).

Against llama.cpp after it (`bench --pp N --tg 0 --gpu-layers 999` and `llama-bench -p N -n 0`
in turn, R = 2400 / N repetitions (at most 60), means of two rounds, ours / llama.cpp):
Mistral-7B 8 tokens 558 / 524; 16: 1047 / 1306; 32: 1845 / 2087; 96: 2907 / 3271.
Llama-3.2-1B (±20% that hour) 8: 1910 / 1956; 16: 3250 / 3603; 32: 6679 / 6161; 96: 10036 /
10054. Qwen3-30B-A3B 8: 500 / 537; 16: 658 / 850; 32: 1129 / 1196; 96: 2234 / 1671.

Also tried on that kernel and dropped (same day, same commands). Blocks of 128 tokens (a warp
takes 16 rows by 64 tokens): 14336x4096 by 64 tokens 121.5 -> 158.3 us, 96: 195.0 -> 182.5,
128: 215.2 -> 209.4, 192: 312.8 -> 325.1, 256: 400.1 -> 383.5; a gain only where the 64-token
block's second tile is half empty. And not quantizing results that only the f16 matmuls read
(`quant_x` after a prompt's attention, the warp reductions in `rmsnorm` and `swiglu`): Mistral-7B
32 tokens 1840, 1823 against 1842, 1848 tok/s, 64: 2957, 2918 against 2941, 2936, 128 and 512
the same; the launches around the matmuls are not where a short prompt's time is.

## 2026-11-18: llama.cpp's matmul alone, and a CUDA kernel for chunks of 8 to 32 tokens

llama.cpp's `test-backend-ops perf -o MUL_MAT -b CUDA0` (0.9.0, cd959ba, built with
`-DLLAMA_BUILD_TESTS=ON`) with our shapes added to `make_test_cases_perf`, us a run on the
A100, next to ours from `bench_cuda` (`RLI_DENSE=1` for the f16 kernel) before this change.
Q4_K 14336x4096 by 16 / 24 / 32 / 64 / 96 / 128 tokens: llama.cpp 66.5 / 79.1 / 90.6 / 137.5 /
184.0 / 230.4; ours 91.6 (int8) / 99.5 / 98.9 / 120.7 / 195.0 / 215.2. 4096x4096: 23.2 / 27.0 /
30.7 / 46.8 / 60.7 / 76.4 against 34.1 (int8) / 33.4 / 33.6 / 39.8 / 63.6 / 70.4. Q6_K
14336x4096: 89.4 / 105.2 / 114.5 / 162.2 / 207.5 / 259.9. So its matmul was ahead only under
64 tokens; from 64 the gap is elsewhere. Run in a Mistral-7B prompt four times each
(`bench --pp N`), attention's three launches cost 23 us a layer at 32 tokens of 545 and 99 at
192 of 1670, an RMSNorm 7 and 14.

In our kernels the cost is shared memory, not arithmetic: sharing a row's decoded scales
through it in the 16-token int8 kernel (each lane decodes all eight of its two rows' every
step) made 14336x4096 by 16 tokens 106.8 us from 91.6. `gemm_q4_k_direct` goes the other
way: f16 tensor cores, blocks of 128 rows by 32 tokens, each lane decoding from the matrix
the 16 weights of each of its two rows that its multiplies take; only the tokens are staged.
14336x4096 by 8 / 16 / 24 / 32 tokens: 71.1 / 74.2 / 77.8 / 82.4 us; 4096x14336 72.5 / 76.7 /
80.6 / 85.4; 4096x4096 25.9 / 26.7 / 29.0 / 31.5. Parts: `8 * multiprocessors / tiles`, at
most 16 (14336x4096 by 16 tokens 83.3 us in 4, 74.2 in 8, 77.6 in 12; 4096x14336 131.0 in 4,
85.5 in 8, 76.8 in 16). It takes Q4_K matrices in chunks of 8 to 32 tokens
(`GEMM_DIRECT_TOKENS`); `mm_each` now picks a kernel per matrix, so the Q6_K ones of a group
keep the int8 kernels under 24 tokens. The int8 matmuls of a group are zeroed by one launch.

`bench --pp N --tg 0 --gpu-layers 999`, 60 repetitions, before and after in turn, tok/s.
Mistral-7B 8 tokens 571, 569 -> 617, 620; 12: 820, 796 -> 877, 882; 16: 1079, 1061 -> 1150,
1169; 20: 1090, 1087 -> 1376, 1383; 24: 1432, 1424 -> 1589, 1600; 32: 1837, 1817 -> 1998,
2014. Llama-3.2-1B (±20%) 16: 3392, 3663 -> 3791, 3852; 20: 4172, 3821 -> 4656, 4392.
Qwen3-30B-A3B 8 to 20 tokens: the same within 1% (its experts). Logits of a 16-token prompt
against `--precise`: Mistral-7B 0.21 -> 0.13, Llama-3.2-1B 0.31 -> 0.15. CUDA tests pass with
and without `RLI_CUDA_NO_MMA=1` (152 each).

Against llama.cpp after it (R = 2400 / N repetitions, at most 60; means of two rounds in turn,
ours / llama.cpp): Mistral-7B 8: 612 / 521; 16: 1158 / 1287; 24: 1589 / 1718; 32: 1993 / 2087;
48: 2462 / 2589. Llama-3.2-1B 8: 1957 / 1942; 16: 3430 / 3546; 24: 5066 / 5228; 32: 6979 /
6331; 48: 9127 / 8226. Qwen3-30B-A3B 8: 513 / 539; 16: 660 / 862; 24: 904 / 1010; 32: 1130 /
1207; 48: 1472 / 1402.

## 2026-11-18: the MoE down projection grouped by expert from 12 tokens on CUDA

`RLI_CUDA_PROF=1` on a 16-token Qwen3-30B-A3B prompt: the expert matvecs are 61% of the
time, and the Q6_K ones (the down projection in half the layers: 2048 rows by 768 columns
for each of 128 pairs) take 315 us a launch where the gate and up ones take 138 for as many
weights. Grouped by expert on f16 tensor cores (`gemm_*_id`), as every expert matrix is from
20 tokens: `bench --pp N --tg 0 --gpu-layers 999`, 60 repetitions, in turn, tok/s: 16 tokens
660, 663 -> 727 (the Q6_K layers alone: 705, 701); 12 tokens 604, 613 -> 625; 8 tokens 500,
503 -> 475 (so from 12, `MOE_GROUP_DOWN_TOKENS`). CUDA tests pass with and without
`RLI_CUDA_NO_MMA=1` (152 each). Against llama.cpp after it (means of two rounds in turn,
ours / llama.cpp): 12 tokens 615 / 667; 16: 729 / 862; 20: 774 / 891.

Tried and dropped the same day: `gemm_q4_k_direct` with blocks of 64 tokens for chunks of
33 to 64 (14336x4096 by 40 / 48 / 64 tokens 112.6 / 117.6 / 129.9 us against the 64-row
block's 106.0 / 109.5 / 120.5); the one-launch `attention` kernel in place of the three
tiled ones for short prompts (Mistral-7B 8 tokens 616 -> 633 tok/s, 16 tokens level, 32
tokens 2017 -> 1984, 64 tokens 2950 -> 2807).

## 2026-11-18: the direct CUDA kernel for Q6_K, chunks of 16 to 32 tokens

`gemm_q6_k_direct`: `gemm_q4_k_direct` with Q6_K's bytes, a lane reading 2 bytes of low
nibbles per column pair and 2 of high bits per two pairs, once for the two 64-column steps
that share them. `bench_cuda` with Q6_K shapes (us a matmul, A100; direct / int8 tensor
cores), 14336x4096 by 8 / 16 / 24 / 32 tokens: 113.7 / 119.5 / 124.1 / 128.7 against 114.1 /
126.0 / 140.6 / 153.4; 4096x4096: 38.1 / 39.5 / 41.0 / 42.6 against 38.6 / 42.1 / 47.3 / 51.4.
(llama.cpp, above: 89.4 / 105.2 / 114.5 at 16 / 24 / 32, so Q6_K is still behind it; the
kernel is 60% slower than the Q4_K one for 1.5x the bytes.) `bench --pp N --tg 0
--gpu-layers 999`, 60 repetitions, without and with in turn, tok/s, Mistral-7B: 8 tokens 611,
611 -> 602, 599 (so from 16, `GEMM_DIRECT_Q6_K_MIN`); 16: 1152, 1140 -> 1173, 1147; 24: 1570,
1563 -> 1628, 1662; 32: 2014, 2011 -> 2061, 2090. Llama-3.2-1B: within its noise. On
Qwen3-30B-A3B's 2048-column `attn_v` it is 25.9 us at 16 tokens (int8 26.5) and 29.3 at 32
(the 64-row block 24.9): 0.1 ms of a 28 ms prompt, left alone. CUDA tests pass with and
without `RLI_CUDA_NO_MMA=1` (152 each).

Against llama.cpp after it (means of two rounds in turn, ours / llama.cpp): Mistral-7B 16:
1158 / 1326; 24: 1644 / 1719; 32: 2077 / 2066. Qwen3-30B-A3B 16: 713 / 862; 24: 904 / 1020;
32: 1133 / 1190.

## 2026-11-18: one 8-byte read per row and step in the direct CUDA kernels

`gemm_q4_k_direct` at 16 tokens with a part taken out (`bench_cuda`, us a 14336x4096 matmul):
whole 74.2; tokens staged once, no barriers 67.5; weights not decoded (the bytes still read)
67.0; no `mma.sync` 76.8. So it is the reads of the weights. Each lane took four 2-byte reads
per row and step, as the tensor core's layout has lane gj hold columns 2gj and 2gj + 1 of
every 8. Dealing the columns differently (lane gj's 16 are those of the word at 8gj: multiply
k's columns 8half + 2gj.. are the matrix's 8gj + 4k + 2half.., and the tokens are staged in
that order, four 4-byte stores a thread where it was one of 16) makes it one 8-byte read:
14336x4096 by 16 tokens 74.2 -> 70.1 us, by 32 tokens 82.2 -> 76.3 (llama.cpp 66.5 and 90.6);
4096x14336 by 16 tokens 76.6 -> 70.3. Q6_K (three unaligned 8-byte reads per row and two
steps, and one scale for a lane's columns) 14336x4096 by 16 tokens 119.5 -> 115.3, by 32
tokens 128.7 -> 125.0. CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (152 each).

Against llama.cpp after it (means of two rounds in turn, ours / llama.cpp): Mistral-7B 8:
638 / 518; 16: 1203 / 1293; 24: 1750 / 1753; 32: 2195 / 2094. Llama-3.2-1B 8: 1886 / 1945;
16: 3748 / 3827; 24: 5206 / 5032; 32: 6771 / 6504. Qwen3-30B-A3B 8: 504 / 546; 16: 718 /
850; 24: 908 / 1014; 32: 1126 / 1191.

## 2026-11-18: Q6_K bytes read once per two steps in the in-block CUDA matmul

`RLI_CUDA_PROF=1` on Mistral-7B prompts of 96 and 192 tokens: `gemm_q6_k_dense` took 241 and
345 us a launch where `gemm_q4_k_dense` took 165 and 245 (46% more; llama.cpp's Q6_K matmul
is 13% slower than its Q4_K one). Steps 2n and 2n + 1 of a Q6_K super-block are the two
nibbles of the same 96 bytes, which `gq6_k_load` read in each; it now reads in the first
only (`GEMM_ID` keeps `raw` between steps; the MoE expert kernels are the same macro).
`RLI_DENSE=1 bench_cuda` with Q6_K shapes, us a matmul, 14336x4096 by 48 / 64 / 96 / 128
tokens: 168.0 / 178.9 / 309.3 / 332.6 -> 150.7 / 162.0 / 278.1 / 300.6 (llama.cpp 162.2 at 64,
207.5 at 96, 259.9 at 128); 4096x4096: 52.8 / 56.2 / 91.7 / 100.0 -> 47.7 / 51.5 / 82.9 / 90.7.
CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (152 each).

Against llama.cpp after it (means of two rounds in turn, ours / llama.cpp): Mistral-7B 48:
2512 / 2617; 96: 2990 / 3370; 192: 3597 / 3868. Qwen3-30B-A3B 48: 1502 / 1401; 96: 2260 /
1688; 192: 3303 / 2736.

## 2026-11-18: blocks of 128 tokens for CUDA chunks of 65 to 128 (Q6_K: from 65)

`gemm_*_dense` with a part taken out, 14336x4096 Q4_K by 64 tokens (`RLI_DENSE=1 bench_cuda`,
us): whole 120.6; weights read, decoded and staged in a block's first step only 97.5; read but
not decoded 103.5; tokens staged once 113.6; no `mma.sync` 128.5. Against llama.cpp's matmul
(above) ours has the same slope, 46 us per 32 tokens of this matrix, and loses where a chunk
ends in a tile of few tokens: 96 tokens 195 against 184, though 64 and 128 are ahead. So the
128-token block dropped earlier today (a warp takes 16 rows by 64 tokens; `GEMM_ID`'s T) is
back for the chunks it helps. `bench_cuda`, us a matmul, 64-token blocks -> 128-token blocks,
14336x4096 Q4_K by 72 / 80 / 96 / 112 / 128 / 160 / 192 tokens: 180.1 / 184.6 / 194.9 / 204.2 /
215.1 / 292.8 / 312.5 -> 165.4 / 169.3 / 182.2 / 195.6 / 209.4 / 299.9 / 325.3; Q6_K: 262.0 /
266.7 / 278.2 / 289.6 / 301.1 / 414.8 / 436.9 -> 202.3 / 207.0 / 220.5 / 233.5 / 248.7 / 383.1 /
411.4. So Q4_K takes them for 65 to 128 tokens (`GEMM_DENSE_WIDE_MAX`) and Q6_K from 65 on.
`bench --pp N --tg 0 --gpu-layers 999`, R = 2400 / N, without and with in turn, Mistral-7B
tok/s: 72 tokens 2422, 2434 -> 2705, 2704; 96: 3004, 2986 -> 3245, 3174; 128: 3377, 3412 ->
3560, 3584; 160: 3309, 3275 -> 3329, 3395; 192: 3572, 3669 -> 3583, 3732. CUDA tests pass
with and without `RLI_CUDA_NO_MMA=1` (152 each).

Against llama.cpp after it (means of two rounds in turn, ours / llama.cpp): Mistral-7B 72:
2718 / 2933; 96: 3249 / 3240; 128: 3626 / 3454; 192: 3670 / 3919. Llama-3.2-1B 72: 9608 / 8974;
96: 11261 / 10394; 128: 11185 / 10699; 192: 13813 / 12341.

Tried and dropped the same day (Mistral-7B, same command): dequant + GEMM from 65 tokens in
place of the in-block kernel (80 tokens 2610 -> 1811 tok/s, 96: 2933 -> 2087, 128: 3410 ->
2635, 192: 3601 -> 3146); the in-block kernel past 192 tokens (224: 3449 -> 3544, 256: 3774 ->
3801, 320: 3906 -> 3843, 384: 4373 -> 3735, 512: 4720 -> 3710).

## 2026-11-18: the direct CUDA kernel by expert, for few pairs an expert

A prompt chunk's MoE experts ran `gemm_*_id` (64 rows of an expert by its pairs, 64 at a
time, weights staged) from 20 tokens. But 32 tokens of Qwen3-30B-A3B are 256 pairs over 128
experts: every tile is nearly empty, the case `gemm_*_direct` exists for. `gemm_*_direct_id`
is that kernel taking an expert and its pairs (`GEMM_DIRECT`, one macro for the four now).
`bench --pp N --tg 0 --gpu-layers 999`, R = 2400 / N (at most 60), staged and direct in
turn, Qwen3-30B-A3B tok/s: 16 tokens (its down projection only) 745, 740 -> 767, 758; 24:
926, 923 -> 1042, 1033; 32: 1171, 1163 -> 1277, 1282; 48: 1497, 1526 -> 1575, 1587; 64: 1843,
1860 -> 1886, 1868; 80: 1997, 1992 -> 1972, 1966; 96: 2276, 2248 -> 2173, 2142; 112: 2458,
2429 -> 2321, 2317; 128: 2626, 2709 -> 2500, 2473; 512: 4493, 4490 -> 3514, 3514. So up to 4
pairs an expert on average (`GEMM_DIRECT_ID_PAIRS`: 64 tokens of this model). Grouping gate
and up from 8, 12 or 16 tokens, or down from 8, was still slower than their matvecs (8 tokens
508 -> 403 tok/s, 12 tokens 651 -> 583, 16 tokens 760 -> 735). CUDA tests pass with and
without `RLI_CUDA_NO_MMA=1` (152 each; `matmul_q_id_matches_matvec_q_id` now also runs 9
tokens, which take the new kernel).

Against llama.cpp after it (means of two rounds in turn, ours / llama.cpp): Qwen3-30B-A3B 8:
508 / 527; 16: 767 / 862; 24: 1033 / 1038; 32: 1293 / 1199; 48: 1576 / 1401; 64: 1882 / 1529.
Mistral-7B 8: 640 / 520; 16: 1203 / 1302; 24: 1731 / 1728; 32: 2181 / 2080; 48: 2496 / 2534;
64: 2994 / 2908.

## 2026-11-18: Q6_K's offset once per super-block in the AVX2 row kernel: faster kernel, same decode

The idea left on 2026-11-13: the AVX2 one-row Q6_K kernel takes the format's offset of 32 off
with a second `maddubs` and a subtract per 32 weights; with the sum of each 16 activations
kept in `Q8Act` (16 i16 per 256 values) it is one `madd` per super-block instead, and the
unsigned weights then need four i32 sums a super-block instead of two. Scratch branch
`q6k-offset-once` (deleted), `Benchmark` with `base=main`, one thread (runs 44385171538,
44385181496, 44385192268; two rounds each). `bench_matvec` Q6_K matvec, ms: Xeon 6975P-C
0.490, 0.476 -> 0.441, 0.452 and 0.520, 0.485 -> 0.442, 0.460; EPYC 7763 0.518, 0.501 -> 0.476,
0.473 (and 0.538 -> 0.484 on an EPYC 7F72). Llama-3.2-1B decode, tok/s: Xeon 15.9, 16.2 ->
16.1, 15.7 and 17.2, 16.5 -> 16.3, 16.4; EPYC 7763 17.7, 17.9 -> 18.1, 17.8. Qwen2.5-0.5B
(Q5_0/Q8_0, no Q6_K) the same, as it should be. A kernel 5-10% faster on a third of the
model's weights and no decode gain to show for it: not merged. No Zen 4 runner came up.

For the record of where one-thread decode on Zen 4 stands (table of 2026-11-17 above): 21.8
tok/s against llama.cpp's 23.1 by default, 27.0 with `--repack`. llama.cpp's figure is with
its own repacked copy of the Q4_K weights (553 MiB peak against our 91, 549 with `--repack`),
so at equal memory we are 17% ahead, and 6% behind for a sixth of the memory.

## 2026-11-18: prompt attention on f16 tensor cores (CUDA)

Mistral-7B prompts of 160 to 512 tokens were 3-19% behind llama.cpp (ours / llama.cpp, tok/s,
two rounds in turn: 160: 3391 / 3726; 224: 3370 / 4177; 256: 3857 / 4237; 320: 3961 / 4252;
384: 4382 / 4633; 512: 4744 / 4899), though llama.cpp's own matmul there is no faster than
ours (`test-backend-ops perf`, Q4_K 14336x4096 by 72 / 160 / 192 / 224 / 256 / 384 / 512
tokens: 156.4 / 296.5 / 340.0 / 378.9 / 418.2 / 606.4 / 797.8 us; 4096x4096: 52.7 / 90.4 /
107.2 / 120.8 / 141.4 / 195.1 / 254.4; Q6_K 14336x4096: 190.0 / 357.9 / 385.8 / 434.1 / 469.1 /
678.9 / 892.7; ours at 192 tokens 312.5 and 100.3). At 192 tokens a layer's seven matmuls
come to about 1450 us of llama.cpp's 1530 and 1350 of our 1635: the rest of a layer cost us
285 us and llama.cpp 80. `RLI_CUDA_PROF=1` at 512 tokens: `attn_pv` 252 us a layer,
`attn_scores` 234, `attn_softmax` 67, `swiglu` 110, 14% of the prompt in attention.

`attn_scores_h` and `attn_pv_h` are those two on f16 `mma.sync` with f32 sums, the tiles
staged as f16 (V with a row per value, since the product wants it packed along positions);
not under `precise`, head sizes a multiple of 32. At 512 tokens `attn_scores` 234 -> 74 us a
launch and `attn_pv` 252 -> 152; reading the next step's tiles while this one is multiplied
144; 64 query rows a block, so V is staged half as often, 124 (256 tokens: 94 -> 52). `bench
--pp N --tg 0 --gpu-layers 999`, f32 kernels and these in turn (with the 32-row sums),
Mistral-7B tok/s: 64 tokens 2981, 2969 -> 3025, 3062; 192: 3715, 3738 -> 3695, 3807; 256: 3771,
3701 -> 3837, 3941; 512: 4720, 4779 -> 5045, 5073. Logits of a 900-character prompt against
`--precise`: 0.083 -> 0.063, top-1 the same. CUDA tests pass with and without
`RLI_CUDA_NO_MMA=1` (153 each, with the new `half_attention_matches_f32_attention`).

Against llama.cpp after it (means of two rounds in turn, ours / llama.cpp): Mistral-7B 64:
3026 / 2931; 128: 3678 / 3460; 192: 3754 / 3920; 256: 3895 / 4297; 384: 4683 / 4595; 512: 5155 /
4947. Llama-3.2-1B 64: 10630 / 8740; 128: 10362 / 9992; 192: 15435 / 12671; 256: 15003 / 14992;
384: 17442 / 16135; 512: 20631 / 17701. Qwen3-30B-A3B 64: 1912 / 1529; 128: 2770 / 1770; 192:
3420 / 2724; 256: 3804 / 2915; 384: 4680 / 3860; 512: 5007 / 4255.

## 2026-11-19: f16 activations written by the kernel that makes them (CUDA)

After the tensor-core attention, `RLI_CUDA_PROF=1` on a 256-token Mistral-7B prompt still showed
`to_f16` 500 launches of 17.6 us (four a layer: the input of Q/K/V, of the output projection, of
gate/up and of down), `quant_x` 128 of 19.7 (the attention result quantized for an output
projection that reads f16) and the int8 copies `rmsnorm` and `swiglu` wrote for nobody. With
those launches skipped (wrong results, an upper bound): 256 tokens 3850 -> 4326 tok/s, 512
tokens 5120 -> 5763.

`rmsnorm`, `swiglu` and `attn_pv_h` now write f16 into `Scratch::xh` when the matmuls that
follow read that (`fed` / `fed_add` in rli-models' cuda.rs mirror `mm_each` / `mm_add`), and
quantize only for int8 matmuls. At 256 tokens `to_f16` and `quant_x` are gone from the profile,
`swiglu` 59.8 -> 47.6 us, `rmsnorm` 28.7 -> 22.4. `bench --pp N --tg 0 --gpu-layers 999`, the
build before and this one in turn, Mistral-7B tok/s: 64 tokens 3057, 3054 -> 3035, 3099; 192:
3789, 3821 -> 3789, 3894; 256: 3829, 3803 -> 4075, 3899; 512: 5195, 5160 -> 5391, 5239. Logits
against `--precise` (900-, 300- and 60-character prompts): 0.060, 0.062, 0.085, top-1 the same.
CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (153 each).

Against llama.cpp (means of two rounds in turn, ours / llama.cpp): Mistral-7B 16: 1272 / 1302;
64: 3091 / 2931; 128: 3682 / 3416; 160: 3480 / 3804; 192: 3849 / 3884; 224: 3553 / 4081; 256:
3970 / 4192; 320: 4243 / 4213; 384: 4842 / 4587; 512: 5400 / 4845. Llama-3.2-1B 5-27% ahead at
16 to 512. Qwen3-30B-A3B 16: 786 / 861; 64 to 512: 18-54% ahead. What is left on Mistral-7B
is at lengths that are not whole 64-token blocks (160: 9% behind, 224: 13%).

Tried after it and dropped (Mistral-7B, A100, same command, each pair run in turn twice):
- A tail of 8 to 32 tokens past whole 64-token blocks through `gemm_*_direct`, the rest through
  the in-block kernel (two launches adding into y; with the in-block kernel allowed up to 224
  tokens): 96 tokens 3276, 3305 -> 3002, 2914 tok/s; 160: 3444, 3490 -> 3584, 3444; 224: 3710,
  3775 -> 3518, 3525. A prompt's cost still goes up a step per started 64-token block (128
  tokens 34.8 ms, 160 46.0, 192 49.9, 224 63.0, 256 64.5) where llama.cpp's is a line (37.5,
  42.1, 49.4, 54.9, 61.1): that step is the 9% and 13% at 160 and 224.
- Upper bounds from skipping work (wrong results): no `zero_rows` launches, 256 tokens 4025,
  4019 -> 4037, 3935; 512: 5282, 5381 -> 5747, 5656. `swiglu` storing f16 only: nothing at
  either length.

## 2026-11-19: the in-block CUDA matmul up to 256 tokens; where a 160-token prompt goes

Per matrix (`bench_cuda` with its loops set to these lengths, Q4_K, us; in-block / dequant +
GEMM / llama.cpp's `test-backend-ops perf`): 4096x4096 by 160 tokens 92.7 / 124.9 / 90.4; by
224: 118.1 / 131.9 / 120.8; by 256: 126.2 / 133.5 / 141.4. 14336x4096 by 160: 292.8 / 420.2 /
296.5; by 224: 377.6 / 450.6 / 378.9; by 256: 399.9 / 452.8 / 418.2. 4096x14336 by 160: 285.3 /
391.3; by 224: 372.7 / 398.1; by 256: 400.1 / 395.7. Whole Mistral-7B prompts, `bench --pp N
--tg 0 --reps 30 --gpu-layers 999`, the in-block kernel up to 192 tokens and up to 320 in
turn three times: 224 tokens 3662, 3625, 3651 -> 3878, 3862, 3862 tok/s; 256: 4085, 4030, 4039
-> 4114, 4128, 4090; 320: 4266, 4216, 4238 -> 4163, 4175, 4155. So `GEMM_DENSE_TOKENS` ends at
256 (the trial of 2026-11-18 that found nothing there used runs of 8 to 10).

A fully offloaded chunk that returns no logits no longer downloads the hidden states nobody
reads. With both, previous build and this one in turn twice: 64 tokens 3014, 3010 -> 3104,
3096; 160: 3515, 3516 -> 3547, 3524; 224: 3639, 3656 -> 3832, 3860; 256: 4037, 4052 -> 4097,
4110. CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (153 each). Against llama.cpp
(two rounds in turn, ours / llama.cpp): Mistral-7B 16: 1276 / 1300; 72: 2788 / 2938; 160: 3535 /
3785; 224: 3845 / 4099; 256: 3976 / 4111.

Where a 160-token Mistral-7B prompt goes (44.8 ms; a launch skipped by kernel name, `--reps
400`, so each runs in sequence, not alone as under `RLI_CUDA_PROF`): with every matmul
skipped 4.3 ms, and of that `attn_pv_h` 0.76, `swiglu` 0.55, `rmsnorm` 0.46, `attn_softmax`
0.38, `attn_scores_h` 0.29, `rope` 0.27, `to_f16_zero` 0.18; with those skipped too 0.9 ms
(embeddings up, hidden states down). The matmuls are 39.5 ms, which is also what the
per-matrix times above add up to, for llama.cpp's as for ours.

## 2026-11-19: f16 written by the producing kernel in MoE layers too (CUDA)

`moe` took its chunk through `to_f16` twice a layer: the normalized input for the grouped
gate and up stacks (20+ tokens), and the SwiGLU result for the grouped down (12+). `rmsnorm`
and `swiglu` now write both (and `rmsnorm` no longer quantizes for stacks that read f16).
Qwen3-30B-A3B, `bench --pp N --tg 0 --reps 1600/N --gpu-layers 999`, the build before and this
one in turn twice: 16 tokens 777, 777 -> 790, 789 tok/s; 24: 1050, 1056 -> 1064, 1078; 32: 1325,
1296 -> 1309, 1314; 64: 1875, 1930 -> 1879, 1932; 192: 3348, 3468 -> 3511, 3567. Logits against
`--precise` differ from run to run on this model as before (100-, 60- and 40-character
prompts, two runs each: 0.18, 0.19 / 0.93, 0.69 / 1.59, 1.69 before; 0.18, 0.75 / 0.78, 0.78 /
1.68, 1.51 after). CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (153 each). Against
llama.cpp (two rounds, ours / llama.cpp): 8 tokens 519 / 548; 16: 778 / 861; 24: 1062 / 1026.

Tried and dropped the same day:
- `gemm_*_dense96`, the in-block kernel with 96 tokens a block, for chunks of 65 to 96 and
  the like (Mistral-7B, in turn twice, tok/s): 72 tokens 2788, 2783 -> 2807, 2825; 80: 3015,
  2952 -> 3025, 3021; 96: 3303, 3379 -> 3358, 3295; 160: 3570, 3520 -> 3519, 3552.
- The MoE grouping thresholds again, `--reps 100` (gate/up from 20 and down from 12 / both
  from 8 / down from 8): 16 tokens 783 / 753 / 783; 12: 668 / 601 / 677; 8: 529 / 421 / 521.

Where a 16-token Qwen3-30B-A3B prompt goes (20.1 ms; launches skipped by kernel name,
`--reps 200`): without the experts' int8 gate and up matvecs 10.0 ms, without the tensor-core
matmuls (Q/K/V/O and the grouped down) 13.1, without both 4.3, of which attention 0.95,
`rmsnorm` 0.45, the router 0.45, `moe_topk` 0.3, the rest 0.2 or less each, and 0.9 with every
launch skipped. So half the prompt is two launches a layer of 128 (token, expert) matvecs.

Tried for them and dropped: `mvq_q4_k_grp`, the int8 matvec over pairs grouped by expert, a
row's weights read and decoded once for up to 4 (or 2) of the expert's tokens. Same logits
path as before (a prompt differs by the usual MoE noise). With 4 tokens a pass, old / new
tok/s: 4 tokens 374 / 306; 8: 530 / 463; 12: 682 / 611; 16: 784 / 734. With 2: 8 tokens 529 /
497; 16: 786 / 779, and 126.7 us a launch where the plain matvec takes 125. Reading a third
less weight did not make the launch any shorter: the matvec is not waiting on its weights.

## 2026-11-19: the Q4_K int8 matvec reads 8 super-blocks before using any (CUDA decode)

The grouped trial above said the matvec is not waiting on its weights; what a warp of a
token's matvec does wait on is each step's reads. `mvq_q4_k_step8` issues the reads of both
halves of 8 super-blocks, then does their arithmetic. `bench --pp 0 --tg 256 --reps 3
--gpu-layers 999` on the A100, before and after in turn twice: Llama-3.2-1B 581.6, 583.8 ->
609.9, 608.8 tok/s; Qwen3-30B-A3B 190.3, 192.7 -> 196.1, 198.5; Mistral-7B 170.6, 170.6 ->
173.9, 173.6. Over the 128 (token, expert) rows of a 16-token Qwen3-30B-A3B chunk it was 2%
slower (796 -> 780), so launches of 32 grid rows or more (`MVQ_MANY`) keep 4 a step
(`mvq_q4_k_many`); with that, prompts are as before (Qwen3-30B-A3B 4 / 8 / 16 tokens 378, 530,
785 -> 381, 529, 790; Mistral-7B 4 / 6 tokens 251, 275 -> 257, 276). Decode-path logits against
`--precise` (`dump_logits --per-token`, 200 characters): Llama-3.2-1B 0.31, Mistral-7B 0.17,
top-1 the same. CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (153 each).

## 2026-11-19: CUDA prompts of 2 to 7 tokens

Never compared before: under 8 tokens (`MMQ_MIN_TOKENS`) a chunk ran one int8 matvec a token
and matrix, each reading the matrix again. Ours / llama.cpp, tok/s, two rounds in turn
(`cmp_only.sh`, A100): Mistral-7B 2 tokens 209 / 271; 4: 254 / 424; 6: 276 / 492.
Llama-3.2-1B 2: 575 / 671; 4: 1009 / 1291; 6: 1225 / 1646. Qwen3-30B-A3B 2: 246 / 290; 4: 365 /
405; 6: 436 / 484.

- `mvq_q4_k_multi`: a warp takes a weight row and up to 4 tokens a pass, the row read and
  decoded once. `RLI_CUDA_PROF=1`, Mistral-7B, a launch: 36.4 us for one token, 43.4 for two,
  54.4 for four.
- `gemm_*_direct` takes about as long for 4 tokens as for 16, so it is ahead from 5 tokens
  for Q4_K (`GEMM_DIRECT_TOKENS`, was 8) and from 3 for Q6_K, which has no multi-token
  matvec (`GEMM_DIRECT_Q6_K_FEW`).

`bench --pp N --tg 0 --reps 150 --gpu-layers 999`, tok/s (a matvec a token as before / multi
/ multi and Q6_K direct / the direct kernel for both types): Mistral-7B 2 tokens 213 / 224 /
215 / 177; 3: 239 / 283 / 295 / 267; 4: 258 / 321 / 356 / 346; 5: 270 / 321 / 368 / 434; 6: 278 /
345 / - / 519; 7: 284 / 366 / - / 601. Llama-3.2-1B 2: 633 / 715 / 685 / 566; 3: 954 / 959 / 975 /
857; 4: 1115 / 1217 / 1304 / 1112; 5: 1313 / 1314 / 1406 / 1456; 6: 1402 / 1518 / - / 1612; 7:
1468 / 1722 / - / 1930. CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (153 each; the
int8 test now has a 3-token case beside the 5-token one).

Against llama.cpp after it (two rounds, ours / llama.cpp): Mistral-7B 2: 216 / 272; 3: 288 /
362; 4: 349 / 427; 5: 428 / 469; 6: 518 / 488; 7: 584 / 526. Llama-3.2-1B 2: 646 / 704; 3: 736 /
883; 4: 1037 / 1270; 5: 1344 / 1445; 6: 1538 / 1586; 7: 1648 / 1920. Qwen3-30B-A3B 2: 243 / 295;
3: 310 / 369; 4: 365 / 421; 5: 405 / 445; 6: 455 / 495; 7: 486 / 519. Still behind at 2 to 5
tokens: a 2-token Mistral-7B chunk takes 9.2 ms where a decoded token takes 5.75.

Two more for those chunks, each against the build before it (`--reps 200`, in turn twice):
- A multi-token matvec kernel per token count (`mvq_q4_k_multi2`, `3`, `4`): the one that
  holds four tokens' activations ran two tokens slower. Mistral-7B 2 tokens 223, 224 -> 238,
  239 tok/s; 3: 297, 297 -> 306, 307; 4: 358, 356 -> 357, 358.
- The one `attention` launch under 8 tokens (`ATTN_TILED_MIN`), which also quantizes its
  result, in place of the three tiled ones and `quant_x`: Mistral-7B 2 tokens 237, 241 -> 249,
  248; 3: 308, 304 -> 317, 319; 4: 359, 357 -> 366, 367; 6: 524, 527 -> 534, 535. Llama-3.2-1B
  2: 795, 778 -> 855, 863; 3: 1075, 1054 -> 1128, 1079; 4: 1273, 1303 -> 1416, 1353; 6: 1859,
  1853 -> 1845, 1922.

Where a short Mistral-7B chunk went before these two (launches skipped by kernel name,
`--reps 200`; 1 / 2 / 4 tokens): whole 5.79 / 8.95 / 11.06 ms; the Q4_K matvecs 3.20 / 5.27 /
6.90; Q6_K (matvecs; the direct kernel at 4) 1.26 / 1.93 / 2.15; everything else 1.31 / 1.94 /
2.01, of which attention 0.21 / 0.73 / 0.63. One token is replayed as a CUDA graph with gate
and up in one launch.

CUDA tests pass with and without `RLI_CUDA_NO_MMA=1` (153 each). Against llama.cpp (two
rounds, ours / llama.cpp): Mistral-7B 2: 233 / 266; 3: 311 / 354; 4: 358 / 416; 5: 434 / 463; 6:
514 / 495; 7: 591 / 532. Llama-3.2-1B 2: 642 / 613; 3: 826 / 947; 4: 1015 / 1202; 5: 1308 / 1399;
6: 1543 / 1702; 7: 1885 / 1852. Qwen3-30B-A3B 2: 272 / 294; 3: 327 / 364; 4: 386 / 421; 5: 421 /
455; 6: 471 / 497; 7: 503 / 538.

Tried and dropped: the multi-token matvecs reading 8 super-blocks before using any, as the
one-token kernel does (`--reps 200`, in turn twice, 4 a step / 8): Mistral-7B 2 tokens 254,
257 / 251, 249 tok/s; 3: 322, 322 / 311, 311; 4: 374, 373 / 343, 347. Llama-3.2-1B 2: 832, 856 /
880, 878; 3: 1140, 1135 / 1074, 1072; 4: 1405, 1362 / 1330, 1257. With several tokens a warp
has arithmetic enough per step that it is no longer just waiting for its reads: a second
token adds half again to the Q4_K matvecs' time (3.2 -> 4.7 ms a chunk) with no more weight
read.

Q6_K has the multi-token matvecs too (`mvq_q6_k_multi2`, `3`, `4`), and its direct kernel
starts at 5 tokens, not 3 (`--reps 200`, in turn twice: before / direct from 3 / multi to 4):
Mistral-7B 2 tokens 253, 256 / 267, 267 / 267, 265 tok/s; 3: 325, 323 / 317, 317 / 331, 332; 4:
371, 371 / 371, 371 / 392, 389; 5: 451, 447 / 447, 454 / 446, 448. Llama-3.2-1B within its noise
(2: 844, 837 / 888, 862 / 875, 861; 4: 1429, 1383 / 1389, 1369 / 1414, 1440). CUDA tests pass
both ways (153 each). Against llama.cpp (two rounds, ours / llama.cpp): Mistral-7B 2: 247 /
269; 3: 320 / 355; 4: 378 / 423; 5: 428 / 453. Llama-3.2-1B 2: 678 / 670; 3: 958 / 1014; 4: 1149 /
1141; 5: 1320 / 1460. Qwen3-30B-A3B 2: 269 / 301; 3: 340 / 365; 4: 400 / 421; 5: 418 / 455.

Tried and dropped on the same chunks: the int8 tensor-core matmul from 2 tokens in place of
the matvecs and the direct kernel (Mistral-7B 2 tokens 255 -> 160 tok/s, 4: 376 -> 315, 6:
539 -> 469); the direct kernel staging only the token rows a chunk has, by eights (5 to 24
tokens: within 1% either way).

Chunks of up to 32 tokens (`GRAPH_TOKENS`) are replayed as CUDA graphs, one per chunk
length, as a decoded token is. Launched one by one / replayed (`--reps 200` up to 7 tokens,
1600 / N above; in turn twice): Mistral-7B 2 tokens 264, 264 / 280, 280 tok/s; 4: 391, 391 /
406, 402; 7: 624, 625 / 647, 649; 8: 692, 694 / 725, 731; 16: 1282, 1308 / 1339, 1333; 24: 1837,
1812 / 1878, 1847; 32: 2284, 2249 / 2371, 2363. Llama-3.2-1B 2: 877, 861 / 956, 911; 4: 1477,
1447 / 1528, 1487; 7: 2150, 2143 / 2295, 2308; 8: 2434, 2396 / 2709, 2625; 16: 4197, 4332 /
4871, 4846; 24: 5925, 6100 / 6482, 6233. Qwen3-30B-A3B 2: 280, 283 / 322, 316; 4: 417, 420 /
449, 456; 7: 517, 516 / 546, 545; 8: 531, 533 / 566, 569; 16: 787, 788 / 813, 811; 24: 1072,
1062 / 1127, 1144; 32: 1315, 1314 / 1362, 1375.
**The benchmark repeats one length, which is the best case.** A graph captured anew every
run (launched one by one / captured each time): Mistral-7B 2 tokens 264 / 253; 8: 670 / 626;
32: 1934 / 1779. Llama-3.2-1B 2: 881 / 760; 8: 1730 / 1739. Qwen3-30B-A3B 2: 286 / 252; 8: 515 /
486; 32: 1192 / 1156. So a length gets its graph the second time it comes up: its first chunk
runs as before, its second pays the capture.

CUDA tests pass both ways (154 each, with `short_chunk_repeated_matches_its_first_run`).
Against llama.cpp (two rounds, ours / llama.cpp): Mistral-7B 2: 270 / 274; 3: 323 / 373; 4:
399 / 411; 5: 447 / 444; 6: 542 / 492; 7: 623 / 533; 8: 702 / 517; 16: 1333 / 1300; 24: 1858 /
1716; 32: 2331 / 2083. Llama-3.2-1B 2: 719 / 715; 3: 947 / 910; 4: 1208 / 1191; 5: 1426 / 1358;
6: 1630 / 1485; 7: 1770 / 1912; 8: 2029 / 1940; 16: 4129 / 3760; 24: 5652 / 5264; 32: 8016 /
6098. Qwen3-30B-A3B 2: 290 / 302; 3: 365 / 376; 4: 428 / 420; 5: 461 / 444; 6: 503 / 485; 7:
536 / 529; 8: 550 / 529; 16: 817 / 862; 24: 1125 / 1023; 32: 1379 / 1188.

`RLI_CUDA_PROF=1` on Mistral-7B at 2 / 3 / 4 tokens: the Q4_K multi-token matvec 34.1 / 40.1 /
47.4 us a launch, the Q6_K one 54.5 / 69.4 / 55.6. So Q6_K takes its 4-token kernel for 3
tokens and has none for 3 (`--reps 200`, in turn twice): Mistral-7B 3 tokens 343, 348 ->
359, 361 tok/s; Llama-3.2-1B 1294, 1201 -> 1298, 1277; Qwen3-30B-A3B 392, 386 -> 387, 387.
CUDA tests pass both ways (154 each). Against llama.cpp (two rounds, ours / llama.cpp):
Mistral-7B 2: 267 / 273; 3: 348 / 365; 4: 391 / 422. Llama-3.2-1B 2: 761 / 684; 3: 986 / 923; 4:
1219 / 1200. Qwen3-30B-A3B 2: 301 / 297; 3: 367 / 357; 4: 428 / 421.

Tried and dropped: graphs for chunks of up to 256 tokens (`--reps 30`, in turn twice, at 32 /
at 256): Mistral-7B 48 tokens 2551, 2470 / 2567, 2597 tok/s; 72: 2744, 2822 / 2788, 2832; 160:
3559, 3485 / 3559, 3572; 256: 4120, 4068 / 4094, 4119. Qwen3-30B-A3B 48: 1611, 1610 / 1635,
1687; 72: 1924, 1935 / 1950, 1961; 160: 3173, 3214 / 3256, 3215; 256: 4045, 4048 / 4102, 4112.
One or two percent at most, inside the runs' spread: a chunk that long is its matmuls.

Tried and dropped: the multi-token Q4_K matvec reading each token's activations just before
their products, not all tokens' first (fewer values held at once; `--reps 200`, in turn
twice): Mistral-7B 2 tokens 280, 279 -> 257, 257 tok/s; 3: 356, 362 -> 332, 328; 4: 404, 406 ->
398, 399. With the read-ahead trial above, the kernel sits between the two: more reads in
flight than a step's cost it registers, fewer cost it waits.

All lengths again after the day's changes (two rounds, ours / llama.cpp; `cmp_only.sh`, runs
of 2400 / N capped at 60): Mistral-7B 2: 265 / 274; 3: 342 / 348; 4: 399 / 419; 16: 1332 / 1292;
48: 2575 / 2579; 72: 2758 / 2936; 96: 3329 / 3310; 160: 3468 / 3647; 192: 3886 / 3853; 224: 3776 /
4118; 256: 3998 / 4254; 320: 4230 / 4226. Llama-3.2-1B 2-19% ahead at 2 to 320 but for 2-4% at
4 and 96. Qwen3-30B-A3B 2: 281 / 287; 3: 357 / 376; 4: 425 / 415; 16: 817 / 861; 48 to 320:
16-38% ahead.

What Mistral-7B is behind by at 72, 160, 224 and 256 tokens is not in a matrix product. Per
matrix, ours (`bench_cuda` with `RLI_DENSE=1`, its loop set to these lengths) / llama.cpp's
`test-backend-ops perf`, us: Q4_K 4096x4096 by 160 / 224 / 256 tokens 92.8, 118.2, 126.4 /
89.5, 120.0, 141.3; 14336x4096: 292.4, 377.3, 400.0 / 296.4, 379.3, 416.9; 4096x14336: 285.1,
373.2, 400.0 / 294.8, 379.7, 420.3. Q6_K 4096x4096: 116.1, 132.4, 142.5 / 109.5, 138.8, 158.7;
14336x4096: 383.0, 438.4, 469.2 / 358.1, 431.7, 468.1; 4096x14336: 371.7, 415.3, 445.2 / 355.8,
432.5, 476.3. Only Q6_K at 160 is behind (4-7%; about half the layers' down projections).
In sequence (launches skipped by kernel name, `--reps 40`): a 192-token prompt is 49.2 ms,
6.3 without its matmuls, 4.2 without attention too, 1.4 with nothing but the transfers; a
256-token one 62.6, 8.9, 5.5 and 1.5. So attention goes from 2.1 to 3.4 ms and the matmuls
from 42.9 to 53.7, 7% more than their separate times add up to.

## 2026-11-19: 128-token blocks on 16 warps for Q4_K (CUDA)

`gemm_q4_k_dense128` had 8 warps take 16 rows by 64 tokens each: twice the sums and token
tiles per thread of the 64-token block. On 16 warps of 16 rows by 32 tokens (the first 8
decode; `NW` in `GEMM_ID`) a thread holds what it does there. Per matrix (`bench_cuda` with
`RLI_DENSE=1`, its loop set to these lengths; us; 64-token blocks / 128 on 8 warps / on 16):
Q4_K 4096x4096 by 72 tokens - / 61.6 / 58.0; 96: - / 69.7 / 62.3; 128: - / 81.1 / 70.8; 160:
95.5 / 103.9 / 104.3; 192: 103.7 / 112.2 / 110.7; 224: 123.8 / 120.7 / 118.3; 256: 132.2 /
131.0 / 127.3. 14336x4096 by 72: - / 191.9 / 180.0; 96: - / 214.3 / 194.2; 128: - / 244.4 /
219.4; 160: 301.0 / 347.3 / 329.0; 192: 326.7 / 379.8 / 353.2; 224: 397.0 / 414.2 / 378.4; 256:
418.2 / 448.7 / 403.5. 4096x14336 by 72: - / 195.9 / 192.9; 128: - / 246.6 / 214.8; 224: 397.3 /
378.7 / 365.7; 256: 422.6 / 406.0 / 389.7. Q6_K 4096x14336 on 16 warps is slower at every
length (72: 206.1 -> 295.4; 128: 250.7 -> 332.0; 256: 432.3 -> 602.0), so it keeps 8.
Q4_K now takes 128-token blocks where the last holds more than 64 tokens (65 to 128 and 193
to 256; `GEMM_DENSE_WIDE_REST`). Whole prompts, `bench --pp N --tg 0 --reps 30 --gpu-layers
999`, before and after in turn twice: Mistral-7B 72 tokens 2595, 2582 -> 2615, 2647 tok/s; 96:
3062, 3066 -> 3224, 3195; 128: 3586, 3522 -> 3722, 3762; 224: 3708, 3686 -> 3936, 3909; 256:
3990, 3928 -> 4151, 4127. Llama-3.2-1B within its spread (128: 12843, 14604 -> 14787, 13412;
224: 18082, 18100 -> 19108, 18732).

CUDA tests pass both ways (154 each; `gemm_matches_f32_matmul` has a two-block case).
Against llama.cpp (two rounds, ours / llama.cpp): Mistral-7B 64: 2924 / 2881; 72: 2654 / 2934;
96: 3210 / 3314; 128: 3686 / 3428; 160: 3424 / 3701; 192: 3785 / 4008; 224: 3915 / 4141; 256:
4084 / 4144. Llama-3.2-1B 4-17% ahead at 64 to 256; Qwen3-30B-A3B 17-53%. (The GPU ran both
engines a few percent slower than in the morning's runs.) A block of either kind costs
nearly the same whatever it holds (14336x4096: 124 us by 64 tokens in 64-token blocks, 180
by 72 in a 128-token one), which is the 10% at 72 tokens.

Tried and dropped: a Q4_K block sized to the chunk, 32 NW tokens on 4 NW warps for NW 3 and 5
to 8 (`gemm_q4_k_dense96` .. `256`), one block a row tile. Per matrix, us, as it is / sized:
14336x4096 by 72 tokens 180.1 / 177.5; 96: 194.3 / 197.6; 160: 301.3 / 358.0; 192: 326.8 /
403.6; 224: 378.1 / 442.9; 256: 403.3 / 482.1 (4096x4096 and 4096x14336 the same way). So
nothing for 72 tokens and a loss from 160. The module's register cap (80) is not what holds
these kernels back: at 64, 56 and 48 every one of those times is the same to the microsecond.
A 16-warp block fits 120 + 0.78 n us for n tokens of 14336x4096 and a 64-token block is 124
full, so the cost of a block is mostly not its tokens, and not its thread count either (96
tokens on 12 warps cost what they do on 16).

## 2026-11-19: the in-block CUDA matmul reads a step ahead (Q4_K)

`GEMM_ID` with `AHEAD` issues a step's reads of weights and activations before the step
before it multiplies, so they are under way meanwhile (a warp runs on past a read until it
needs the value). Per matrix (`bench_cuda` with `RLI_DENSE=1`, its loop set to these lengths;
us; before / after): Q4_K 4096x4096 by 64 tokens 46.7 / 40.9; 72: 58.1 / 53.4; 128: 71.0 /
66.2; 160: 95.9 / 95.4; 256: 127.3 / 122.9. 14336x4096: 124.3 / 118.8; 180.1 / 164.2; 219.0 /
203.3; 301.5 / 297.9; 403.7 / 376.8. 4096x14336: 145.3 / 122.1; 193.7 / 159.3; 215.0 / 195.1;
298.6 / 295.7; 389.6 / 373.5. Q6_K 4096x14336 is slower for it (159.8 / 165.4; 206.2 / 216.9;
250.9 / 260.9; 363.2 / 390.7; 432.6 / 464.9) and keeps the old order.
Whole prompts, `bench --pp N --tg 0 --reps 30 --gpu-layers 999`, before and after in turn
twice: Mistral-7B 48 tokens 2398, 2469 -> 2544, 2545 tok/s; 64: 2891, 2985 -> 3057, 2980; 72:
2636, 2628 -> 2845, 2758; 96: 3263, 3217 -> 3399, 3324; 128: 3741, 3751 -> 3945, 3948; 160:
3493, 3426 -> 3468, 3454; 192: 3753, 3771 -> 3813, 3811; 224: 3921, 3908 -> 4032, 4067; 256:
4173, 4138 -> 4267, 4282. The Q4_K expert kernel (`gemm_q4_k_id`) the same way,
Qwen3-30B-A3B: 24 tokens 1074, 1065 -> 1086, 1102; 32: 1317, 1370 -> 1352, 1387; 64: 1924,
1923 -> 1957, 1908; 128: 2721, 2745 -> 2790, 2783; 256: 3926, 3917 -> 3981, 4005.

CUDA tests pass both ways (154 each). Against llama.cpp (two rounds, ours / llama.cpp):
Mistral-7B 32: 2335 / 2073; 48: 2600 / 2573; 64: 3041 / 2901; 72: 2794 / 2923; 96: 3318 / 3228;
128: 3787 / 3448; 160: 3442 / 3772; 192: 3761 / 3953; 224: 3976 / 4042; 256: 4261 / 4163.
Llama-3.2-1B 2-22% ahead at 32 to 256; Qwen3-30B-A3B 15-58%.

## 2026-11-19: where the engine stands against llama.cpp, and against 2026-11-15

A summary of the entries above, not a new run: each figure is the last one measured for
that case, with its date, beside the same case before 2026-11-16 (commit 061dbf3) or, where
a case had not been measured then, the first time it was. tok/s throughout; llama.cpp is
v0.9.0. Q4_K_M files. "Then" and "now" were measured on different days, so compare each
with the llama.cpp figure taken beside it, not across the two.

### CUDA (A100), all layers offloaded

Prompts of 512 tokens and decode, then (2026-11-15) and now (2026-11-19; decode from the
8-super-block matvec entry, 512 tokens from the f16-activations entry):

| Model | pp512 then | llama.cpp | pp512 now | llama.cpp | tg128 then | tg128 now |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 12042-15164 | 14501 | 20631 (11-18) | 17701 | 595-611 | 609 |
| Mistral-7B | 3424-3479 | 4912 | 5400 | 4845 | 171 | 174 |
| Qwen3-30B-A3B | 3859-3879 | 4242 | 5007 (11-18) | 4255 | 195 | 197 |

Decode was 10-16% ahead of llama.cpp then and has not been compared since. Decode at 2048
positions was 6-11% behind then; level on Llama-3.2-1B and 2% ahead on Mistral-7B on
2026-11-17.

Shorter prompts were first measured warm on 2026-11-18 (847ca5a), and 2 to 4 tokens on
2026-11-19 before the multi-token matvecs. Ours / llama.cpp, first and last:

| Tokens | Mistral-7B first | now | Llama-3.2-1B first | now | Qwen3-30B-A3B first | now |
|---:|---|---|---|---|---|---|
| 2 | 209 / 271 | 265 / 274 | | 729 / 664 | | 281 / 287 |
| 4 | 254 / 424 | 399 / 419 | | 1286 / 1260 | | 425 / 415 |
| 8 | 573 / 527 | 702 / 517 | 1827 / 1840 | 2029 / 1940 | 444 / 519 | 550 / 529 |
| 16 | 1048 / 1286 | 1332 / 1292 | 3362 / 3854 | 4145 / 3675 | 614 / 849 | 817 / 861 |
| 32 | 1620 / 2090 | 2335 / 2073 | 5870 / 6516 | 7418 / 6462 | 737 / 1208 | 1377 / 1197 |
| 64 | 2372 / 2907 | 3041 / 2901 | 8492 / 8733 | 10003 / 9314 | 1672 / 1504 | 1964 / 1517 |
| 72 | | 2794 / 2923 | | 9618 / 9441 | | 1926 / 1461 |
| 128 | 2736 / 3426 | 3787 / 3448 | 9996 / 11210 | 11592 / 10739 | 2559 / 1780 | 2790 / 1766 |
| 160 | 3391 / 3726 | 3442 / 3772 | | 12141 / 11678 | | 3091 / 2557 |
| 192 | | 3761 / 3953 | | 14550 / 13353 | | 3486 / 2751 |
| 224 | 3370 / 4177 | 3976 / 4042 | | 14237 / 13299 | | 3702 / 2805 |
| 256 | 3778 / 4213 | 4261 / 4163 | 12382 / 12270 | 17434 / 14507 | 3594 / 2941 | 3858 / 2909 |

Behind now: Mistral-7B at 160 tokens (9%), 192 (5%), 72 (4%), 224 (2%) and 2 to 4 (2-5%);
Qwen3-30B-A3B at 3 tokens (357 / 376) and 16 (5%). Runs differ by about 5% (more on
Llama-3.2-1B).

### Metal (Apple M4)

| Case | Then (2026-11-16, before the first change) | llama.cpp | Now | llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B pp512 | 757.5 | 1395.0 | 1468.3 (11-18) | 1425.9 |
| Llama-3.2-1B pp64 | | | 1289.6 (11-18) | 1282.2 |
| Llama-3.2-1B pp16 | 279.1 | 796.1 | 720.0 (11-17) | 654.4 |
| Llama-3.2-1B tg128 | 92.5 | 110.6 | 106.8 (11-16) | 107.2 |
| Mistral-7B pp512 | 117.9 | 181.9 | 198.8 (11-18) | 191.8 |
| Mistral-7B pp64 | | | 204.4 (11-18) | 199.5 |
| Mistral-7B pp20 | | | 117.7 (11-18) | 117.8 |
| Mistral-7B tg128 | 19.1 | 21.2 | 21.7 (11-16) | 21.3 |
| Qwen2.5-0.5B pp512 | 1689.7 | 3358.3 | 2910 (11-16) | 3382 |
| Qwen2.5-0.5B tg128 | 153.3 | 182.3 | 185.2 (11-16) | 177.9 |
| SmolLM2-135M pp512 | | | 7170 (11-16) | 9180 |
| SmolLM2-135M tg128 | 222 | 326 | 363 (11-16) | 326 |
| Qwen3-30B-A3B tg48 | 37.9 | 42.0-42.3 | 43.5 (11-16) | 42.0-42.3 |

Behind now: prompts on the two small models, Qwen2.5-0.5B 14% and SmolLM2-135M 22%, which
were last measured on 2026-11-16 and not again after the tile work of 2026-11-17 and 18.

### Apple M4 CPU, Llama-3.2-1B

| Threads | Prompt then (11-16) | llama.cpp | Prompt now (11-17) | llama.cpp | Decode then | llama.cpp | Decode now | llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 85.0 | 116.3 | 100.9 | 114.7 | 23.4 | 45.5 | 38.3 | 45.5 |
| 4 | 273.4 | 411.4 | 324.6 | 408.6 | 71.2 | 85.3 | 84.6 | 84.9 |

(Prompts of 128 tokens then, 256 now.) Behind now: prompts 12% on one thread and 21% on
four, one-thread decode 16%; `--coarse-acts`, off by default, takes the one-thread prompt
to 116.4. Qwen2.5-0.5B (Q5_0 and Q8_0) prompts are 2.2x ahead and its decode level on four
threads (2026-11-16).

### x86 CPU (GitHub runners), Llama-3.2-1B, one thread, prompt / decode

Runners differ from run to run, so each row is one run.

| CPU | Then | llama.cpp | Now (2026-11-17, e92dfcd) | llama.cpp |
|---|---|---|---|---|
| EPYC 7763 (AVX2) | 42.7 / - (11-12) | 48.1 / - | 49.3 / 17.9 | 49.3 / 17.3 |
| EPYC 9V74 (Zen 4) | - / 26 (11-13) | - / 30 | 97.0 / 26.3 | 83.5 / 29.9 |
| EPYC 9V45 (Zen 5) | 124.1 / 33.4 (11-17, 58ff301) | 147.9 / 35.2 | 170.1 / 34.5 | 156.0 / 37.4 |
| Xeon 6975P-C (AMX) | 78.6 / - (11-17 morning) | 144.2 / - | 119.1 / 16.3 | 142.6 / 12.3 |

Behind now: one-thread decode on Zen 4 and Zen 5 without `--repack` (0-12%; 31.8 against
29.9 on the 9V74 with it), and K-quant prompts on Xeons with AMX (1.16-1.2x).

### What is behind, in one place

- CUDA: Mistral-7B prompts at 72, 160, 192 and 224 tokens (2-9%) and 2 to 4 tokens (2-5%);
  Qwen3-30B-A3B at 3 and 16 tokens (5%).
- Metal: prompts on Qwen2.5-0.5B (14%) and SmolLM2-135M (22%), not measured since 2026-11-16.
- M4 CPU: K-quant prompts (12-21%) and one-thread decode (16%), with one activation scale
  per 32 values kept by decision.
- x86: one-thread decode on Zen 4 and 5 unless `--repack` (opt-in for its memory), and
  K-quant prompts on AMX Xeons.

## 2026-11-19: first runs on an RTX 5090 (Windows), against llama.cpp: the baseline

The first build on Windows and the first GPU other than the A100: GeForce RTX 5090 (32 GB,
driver 610.60, WDDM), Core Ultra 9 285, Windows 11, MSVC, CUDA Toolkit 12.9 for NVRTC. The
engine built and passed its tests (`--no-default-features --features rli-models/cuda`, and
`matmul_q_matches_f32_matmul` with and without `RLI_CUDA_NO_MMA=1`) with no change, at 77dc776.
llama.cpp is cd959ba built there with `-DGGML_CUDA=ON`. Q4_K_M files, every layer offloaded.

`bench --pp N --tg 0 --reps R --gpu-layers 999` and `llama-bench -ngl 99 -p N -n 0 -r R` in turn
with 3 s rests, two rounds (they agree within 1%), mean tok/s. R is sized for about 4 s of work
a run (60 to 3171). **With R = 2400 / N, as on the A100, a run lasted a fraction of a second**
and the GPU stayed at 0-13% utilization and under 120 W of 575; sized this way it is at 80-88%
and 380-470 W for both engines. Its clock still falls to 400-650 MHz in each rest. Decode is
`--tg 256 --reps 10`.

| Test | Llama-3.2-1B | llama.cpp | ratio | Mistral-7B | llama.cpp | ratio |
|---|---:|---:|---:|---:|---:|---:|
| Prompt, 2 | 1656 | 1786 | 0.93 | 476 | 516 | 0.92 |
| Prompt, 4 | 2896 | 3336 | 0.87 | 782 | 954 | 0.82 |
| Prompt, 8 | 4769 | 4830 | 0.99 | 1142 | 1542 | 0.74 |
| Prompt, 16 | 8694 | 8778 | 0.99 | 2144 | 2816 | 0.76 |
| Prompt, 32 | 15284 | 15200 | 1.01 | 3894 | 4908 | 0.79 |
| Prompt, 64 | 20428 | 23936 | 0.85 | 5340 | 7603 | 0.70 |
| Prompt, 96 | 25980 | 28796 | 0.90 | 6174 | 8978 | 0.69 |
| Prompt, 128 | 26090 | 32226 | 0.81 | 6936 | 10173 | 0.68 |
| Prompt, 192 | 35435 | 42550 | 0.83 | 7639 | 11354 | 0.67 |
| Prompt, 256 | 38066 | 47180 | 0.81 | 8104 | 12494 | 0.65 |
| Prompt, 384 | 34995 | 56422 | 0.62 | 7550 | 14455 | 0.52 |
| Prompt, 512 | 39780 | 61792 | 0.64 | 7710 | 14641 | 0.53 |
| Decode, 256 | 966.3 | 975.1 | 0.99 | 267.6 | 278.2 | 0.96 |

Decode is level on Llama-3.2-1B and 4% behind on Mistral-7B. Prompts are level only on
Llama-3.2-1B at 8 to 32 tokens; elsewhere 7-19% behind on it up to 256 tokens and 36-38% at 384
and 512, and 8-48% behind on Mistral-7B, more the longer the prompt. On the A100 the same
commit was level or ahead on Llama-3.2-1B and between 9% behind and 11% ahead on Mistral-7B.
From the A100 to this card llama.cpp's Mistral-7B pp512 went from 4845 to 14641 tok/s (3.0x)
and ours from 5400 to 7710 (1.4x): the kernels and thresholds were chosen by measuring on an
A100 and do not carry over. Our speed stops rising past 256 tokens, where the dequantize +
`gemm_f16_*` path takes over.

## 2026-11-19: why the RTX 5090 gap: llama.cpp's matmul alone, and what was ruled out

Nothing changed in the engine. Same machine and builds as the entry above.

`RLI_CUDA_PROF=1 bench --pp N --tg 0 --reps 20` on Mistral-7B: the matmuls are 82-87% of a
prompt (512 tokens: `gemm_f16 128x128` 69%, `dequant` 18%; 128: the in-block kernels 81%;
8: `gemm direct Q4_K` 59%, the int8 Q6_K matmul 11%). A trivial launch costs 8-10 us timed
alone here, where it was about 4 on the A100 (WDDM).

llama.cpp's `test-backend-ops perf -o MUL_MAT -b CUDA0` with our shapes added, Q4_K, us a run,
next to ours from `bench_cuda` (in-block f16 with `RLI_DENSE=1` up to 128 tokens; dequantize
plus `gemm_f16` from 256):

| Shape | Tokens | llama.cpp | ours | on the A100: llama.cpp | ours |
|---|---:|---:|---:|---:|---:|
| 14336x4096 | 32 | 26.5 | 48.9 | 90.6 | 98.9 |
| 14336x4096 | 64 | 37.8 | 63.3 | 137.5 | 120.7 |
| 14336x4096 | 128 | 63.0 | 106.6 | 230.4 | 215.2 |
| 14336x4096 | 256 | 115.0 | 297 | | |
| 14336x4096 | 512 | 218.1 | 465 | | |
| 4096x4096 | 32 | 14.1 | 18.8 | 30.7 | 33.6 |
| 4096x4096 | 64 | 19.8 | 25.0 | 46.8 | 39.8 |
| 4096x4096 | 128 | 32.0 | 41.2 | 76.4 | 70.4 |
| 4096x4096 | 512 | 74.6 | 157 | | |

llama.cpp at 2 / 4 / 8 / 16 tokens of 14336x4096: 12.9 / 20.2 / 17.1 / 19.9 us (its test
repeats one matrix, so the weights are in cache; ours run 16 distinct ones, and one matrix
repeated runs the same). Its Q6_K is 20-35% slower than its Q4_K.

**From the A100 to this card llama.cpp's kernel runs 3.4-3.7x faster and ours 2x.** Its
kernel is one code for both (`mmq-config-blackwell.cuh` has only the FP4 types; Q4_K takes
the Ampere table: 256 threads, 128 rows by up to 128 tokens a block, 256 columns a step,
stream-k). So it scales with the multiprocessors and their clock (170 at 2.9 GHz against
108 at 1.4), and ours does not, at any length. As time per matrix it is about 12 us + 0.40
us a token for 14336x4096; ours in-block 35 + 0.45 (64-token blocks) or 0.69 (128-token
ones), dequantize + GEMM 106 + 0.66.

What its kernel does that ours don't: weights go into shared memory as int8, a 4-bit
quant per byte, with two masks per 8 weights (ours: a float multiply, a subtraction and an
f16 conversion per weight); the scales are applied to the integer sums; activations are
int8, a tile of them one contiguous copy; `mma` takes 32 columns an instruction where f16
takes 16; and the gate and up matrices of an FFN are one kernel with the activation fused
(`has_fusion`).

Ruled out here, by measurement:

- **Blocks in flight.** Column parts forced to 1 / 2 / 4 / 8 / 16 / 32 (in-block f16,
  14336x4096 by 64 tokens): 95.6 / 70.1 / 67.8 / 63.3 / 62.8 / 63.3 us; by 128: 139.8 /
  109.0 / 108.4 / 106.3 / 119.2 / 119.0. The int8 tensor-core kernel the same shape. What
  `dense_parts` and `mma_parts` choose is at the floor.
- **Memory.** One matrix repeated against 16 distinct ones: within 3% for every kernel, and
  a matrix's weights are read at 0.3-0.5 TB/s of the card's 1.8.
- **Steps of 128 columns** in the in-block Q4_K kernel (64-token blocks, `GEMM_ID` with two
  quarters a step): 4096x4096 by 64 tokens 25.0 -> 27.0 us, 14336x4096 63.3 -> 69.0,
  4096x14336 78.7 -> 82.2. Not merged.

## 2026-11-19: lean int8 tensor-core matmuls for the RTX 5090 (`MATMUL_MMK`)

Same machine as the baseline above (RTX 5090, Windows, driver 610.60), llama.cpp cd959ba,
runs of about 4 s alternated with 3 s rests, two rounds, the better kept. Commands as in
the baseline section (`bench --pp N --tg 0 --reps R --gpu-layers 999` against
`llama-bench -ngl 99 -p N -n 0 -r R`).

**What was wrong.** `nvdisasm` on the 32-token int8 kernel (`mma_q4_k_t32`, compiled with
`nvcc -DRLI_MMA -arch=sm_80 -cubin`): 2136 instructions, about 1500 of them in a
128-column step, of which the multiply is 16 `IMMA`. The rest is loading: a scale decode
that 4 lanes of 32 take part in, every word read as two 16-bit halves, 64-bit address
arithmetic per read, 160 spills under the 80-register cap. Replacing the `mma` or the float
arithmetic with nothing, or the global reads with constants, changed a step by under 0.1 us
of 2.2. With one part (a block alone on a multiprocessor) a step took 2.2 us whatever the
block count, and blocks beyond one per multiprocessor took proportionally longer: this card
is short of instructions executed, not of memory or tensor cores.

**The kernels** (`mmk_q4_k_t32/64/128`, `mmk_q6_k_*`; a third compile, no register cap,
on by default from compute capability 12.0, `RLI_CUDA_LEAN=0/1`): llama.cpp's layout in
our terms. Quants go to shared memory as int8 through 16-byte reads with every lane busy;
`ldmatrix` fills the multiply's registers; three float operations a result (`fmaf`); at 64
and 128 tokens a warp takes two groups of 16 rows against one load of the tokens; and the
work is dealt evenly to one block per multiprocessor (units = a tile's 128-column steps,
block b takes units bU/B to (b+1)U/B, every block adds into y). Q6_K's scales are integers,
so the two products of a 32-column block are combined as integers before the one float.

Q4_K matmul alone (`bench_cuda`, us, 16 distinct matrices, our zeroing launch included;
llama.cpp from `test-backend-ops perf`, one matrix repeated):

| shape x tokens | old int8 `mma` | old in-block f16 | lean | llama.cpp |
|---|---|---|---|---|
| 4096x4096 x 32 / 64 / 128 | 26.6 / 31.5 / 47.0 | 18.8 / 25.0 / 41.2 | 16.6 / 20.9 / 31.2 | 14.1 / 19.8 / 32.0 |
| 14336x4096 x 32 / 64 / 128 | 54.1 / 72.0 / 120.3 | 48.9 / 63.3 / 106.6 | 34.6 / 42.4 / 70.5 | 26.5 / 37.8 / 63.0 |
| 4096x4096 x 256 / 512 | | 157 (512, dequant + GEMM) | 45.6 / 76.3 | 45.2 / 74.6 |
| 14336x4096 x 256 / 512 | | 297 / 465 (dequant + GEMM) | 126.8 / 236.0 | 115.0 / 218.1 |

Q6_K (4096x4096 and 4096x14336, us): old int8 `mma` at 32 / 64 / 128 / 256 / 512 tokens
29.2, 72.0 / 35.2, 84.4 / 51.4, 127.4 / 83.9, 223.2 / 140.6, 432.9; lean 24.2, 56.0 /
29.2, 66.9 / 41.6, 108.8 / 62.3, 175.1 / 105.0, 318.6.

Steps on the way (14336x4096, us at 32 / 64 / 128 tokens, no zeroing launch): lean loads
and even split 45.1 / 53.5 / 76.8; `ldmatrix`, `fmaf` and 32-bit split arithmetic 34.9 /
44.3 / 85.9; two row groups a warp at 64 and 128 tokens: 128 tokens 85.9 -> 72. With the
zeroing launch: 38.9 / 49.4 / 76.3; the next step's reads issued before this one's
products 34.8 / 42.6 / 84.3 (the 128-token block has no registers left: 512 tokens 246 ->
290), so the 128-token block reads only its weights ahead: 70.5, 512 tokens 236.0. For
Q6_K any read-ahead was slower (4096x14336 by 512 tokens 319 -> 334): off. With only 8
tokens of a block multiplied the 32-, 64- and 128-token blocks took 26.5 / 30.6 / 38.8
us: loading, not multiplying, is most of a short prompt's matmul.

Tried: two blocks a multiprocessor (whole prompts 3-6% slower at 48 to 128 tokens); a
forced tile size per length, which set `lean_tile` (192 tokens 8-10% faster as three
64-token tiles than two of 128; Llama-3.2-1B 128 tokens 7% faster in 64-token tiles, 64
tokens 3.5% in 32-token ones; Mistral-7B at 48 to 128 tokens best with the smallest tile
that holds the prompt).

Whole prompts, tok/s, ours against llama.cpp (ratio; the baseline's ratio in brackets):

| tokens | Mistral-7B Q4_K_M | Llama-3.2-1B Q4_K_M |
|---|---|---|
| 8 | 1571 / 1561 = 1.01 (0.74) | 5474 / 4892 = 1.12 (0.99) |
| 16 | 3025 / 2831 = 1.07 (0.76) | 10312 / 8945 = 1.15 (0.99) |
| 32 | 5633 / 4961 = 1.14 (0.79) | 18778 / 14991 = 1.25 (1.01) |
| 48 | 6203 / 6520 = 0.95 | 16685 / 20641 = 0.81 |
| 64 | 7496 / 7687 = 0.98 (0.70) | 21293 / 24141 = 0.88 (0.85) |
| 96 | 8755 / 9087 = 0.96 (0.69) | 29303 / 29059 = 1.01 (0.90) |
| 128 | 9993 / 10168 = 0.98 (0.68) | 30647 / 32744 = 0.94 (0.81) |
| 192 | 10544 / 11396 = 0.93 (0.67) | 44527 / 42563 = 1.05 (0.83) |
| 256 | 11732 / 12594 = 0.93 (0.65) | 49874 / 47164 = 1.06 (0.81) |
| 384 | 12218 / 14484 = 0.84 (0.52) | 52071 / 51047 = 1.02 (0.62) |
| 512 | 12663 / 14658 = 0.86 (0.53) | 56864 / 62198 = 0.91 (0.64) |

(Llama-3.2-1B at 8 tokens is from the run before, where both engines were steady; in the
last run llama.cpp read 3675 there. Its 384-token figure was 56113 in the run before, which
would make that row 0.93.) Decode was not changed; in this run it read 268.4 against 253.8
(Mistral-7B) and 975.8 against 895.5 (Llama-3.2-1B), llama.cpp lower than in the baseline
(278.2, 975.1), so not a result.

Against our own old path (measured before the read-ahead and the tile rule, 8 to 512
tokens): Mistral-7B 17-52% faster at every length; Llama-3.2-1B 6% slower at 64 tokens and
1.5-39% faster at the others.

**Accuracy.** `dump_logits` on the 5090: `--precise` against `ref_forward.py`, batched
and `--per-token`, 4e-6 to 8e-6 (Llama-3.2-1B at 98 and 294 tokens, Mistral-7B at 102).
Default logits against `--precise`: lean 0.154 / 0.190 / 0.142, the old path (f16
activations at these lengths) 0.085 / 0.097 / 0.072; top-1 the same in all. The lean
kernels are int8 activations at every length from 8 tokens, as llama.cpp's are.

Tests on the 5090 (`cargo test --workspace --release --no-default-features --features
rli-models/cuda`): pass by default, with `RLI_CUDA_LEAN=0` and with `RLI_CUDA_NO_MMA=1`.

**Still behind:** Mistral-7B from 48 tokens (2-16%), Llama-3.2-1B at 48, 64, 128 and 512
(6-19%). A 512-token Mistral-7B prompt is 79% lean matmuls; by the table above they are
within 8% of llama.cpp's, so the rest of the gap is outside them (attention, `swiglu`,
`rmsnorm`, the zeroing launches: 20% of the prompt) and in Q6_K. Not yet looked at on this
card: Qwen3-30B-A3B's expert kernels, prompts of 2 to 4 tokens, decode.

## 2026-11-19: prompt chunks of every length replayed as CUDA graphs (RTX 5090)

A 512-token Mistral-7B layer is about 19 launches, and under Windows (WDDM) a launch
costs 8-10 us where a replayed graph node costs 1.3-7: the kernels of a layer summed to
what the layer took. `GRAPH_TOKENS` was 32, the lengths at which we were already ahead of
llama.cpp (which replays graphs at every length). Now any chunk length is replayed, with
at most 64 graphs kept for lengths over 32 (`GRAPH_LONG_MAX`). Ours alone, tok/s, limit 32
against no limit (`own.py`, runs of 3 s alternated, two rounds):

| tokens | Mistral-7B | Llama-3.2-1B |
|---|---|---|
| 48 | 6239 -> 7413 | 16623 -> 25736 |
| 64 | 7455 -> 8600 | 21478 -> 31992 |
| 128 | 9965 -> 10701 | 30434 -> 36883 |
| 256 | 11578 -> 12192 | 48821 -> 55822 |
| 512 | 12668 -> 12782 | 55971 -> 59712 |
| 1024 | 12246 -> 12253 | 54855 -> 55773 |
| 1536 | 11699 -> 11639 | 52287 -> 53548 |

A graph is captured the second time a length comes up, so the benchmark's one repeated
length is the best case; 1024 and 1536 tokens (512-token chunks at different positions)
show the replay holds across positions. Not measured on Linux, where a launch is about 4 us.

Against llama.cpp with it (same method as above), Mistral-7B Q4_K_M, tok/s:

| tokens | ours | llama.cpp | ratio |
|---|---|---|---|
| 2 | 483 | 523 | 0.92 |
| 4 | 790 | 969 | 0.82 |
| 8 | 1557 | 1561 | 1.00 |
| 16 | 3012 | 2842 | 1.06 |
| 32 | 5602 | 4939 | 1.13 |
| 48 | 7327 | 6528 | 1.12 |
| 64 | 8504 | 7688 | 1.11 |
| 96 | 9483 | 9053 | 1.05 |
| 128 | 10604 | 10189 | 1.04 |
| 192 | 11060 | 11388 | 0.97 |
| 256 | 12252 | 12594 | 0.97 |
| 384 | 12630 | 14537 | 0.87 |
| 512 | 12946 | 14720 | 0.88 |
| decode, 256 | 267.8 | 279.9 | 0.96 |

Llama-3.2-1B: 2 tokens 1663 / 1818 (0.92), 4: 2881 / 3377 (0.85), 8: 5545 / 4877 (1.14),
16: 10298 / 8893 (1.16), 32: 18678 / 15398 (1.21); the link to the machine dropped before
the longer lengths ran. Tests on the 5090 pass by default and with `RLI_CUDA_LEAN=0`;
`dump_logits --precise` against `ref_forward.py` 6.7e-6 batched, 5.7e-6 per token.

## 2026-11-20: the lean matmuls over MoE experts (RTX 5090, Qwen3-30B-A3B)

The machine is now reached over Tailscale (its network drops UDP, and ZeroTier's TCP
fallback stopped carrying traffic on 2026-11-19); same GPU, driver and llama.cpp build.

Llama-3.2-1B with the two changes above, against llama.cpp (tok/s, the run cut off on
2026-11-19): 48 tokens 25533 / 20564 (1.24), 64: 31596 / 24141 (1.31), 96: 38669 / 29046
(1.33), 128: 38010 / 32575 (1.17), 192: 50993 / 42385 (1.20), 256: 57050 / 47110 (1.21),
384: 56963 / 54723 (1.04), 512: 62189 / 62017 (1.00), decode 979.4 / 986.9 (0.99).

Qwen3-30B-A3B before this change (the dense matrices lean, the experts on `gemm_*_id`
and `gemm_*_direct_id`): 2 tokens 530 / 513 (1.03), 4: 775 / 780 (0.99), 8: 1157 / 1108
(1.04), 16: 1720 / 1775 (0.97), 32: 2098 / 3021 (0.69), 64: 3042 / 4236 (0.72), 96: 3687 /
4660 (0.79), 128: 4491 / 4951 (0.91), 192: 5778 / 7589 (0.76), 256: 6720 / 8478 (0.79),
384: 7888 / 10884 (0.72), 512: 8562 / 12626 (0.68), decode 326.6 / 346.9 (0.94).
`RLI_CUDA_PROF=1`: the expert matmuls were 67% of a 512-token prompt (396 us a launch for
Q4_K), 75% at 64 tokens (260 us) and 73% at 32 (211 us).

`MATMUL_MMK` and `MATMUL_MMK6` now have a by-expert form (`mmk_*_id32`, `_id64`): the
same step, a block per (row tile of 128, expert) over the pairs `moe_group` listed for
the expert, int8 activations. Under the profiler a Q4_K expert launch went 396 -> 269 us
at 512 tokens (32 pairs a block), 260 -> 102 at 64, 211 -> 140 at 32.

Pairs a block, whole prompts, ours alone (`own.py`, tok/s, 32 / 64): 32 tokens 3073 /
2972, 64: 4751 / 4748, 128: 5668 / 5938, 256: 8404 / 9074, 512: 10238 / 11635. So 64 where
experts average more than 4 pairs. 64 / 128 a block: 128 tokens 5886 / 5665, 192: 7747 /
7430, 256: 9099 / 8804, 384: 10624 / 10604: not kept.

Against llama.cpp with it (tok/s; the link dropped after 192 tokens):

| tokens | ours | llama.cpp | ratio | before |
|---|---|---|---|---|
| 16 (not this kernel) | 1720 | 1833 | 0.94 | 0.97 |
| 32 | 3086 | 3035 | 1.02 | 0.69 |
| 64 | 4792 | 4314 | 1.11 | 0.72 |
| 96 | 4865 | 4794 | 1.01 | 0.79 |
| 128 | 5978 | 5097 | 1.17 | 0.91 |
| 192 | 7770 | 7727 | 1.01 | 0.76 |

Measured side by side afterwards (a job started detached on the machine, so a dropped
link no longer ends it): 256 tokens 9170 / 8557 (1.07), 384: 10758 / 11029 (0.98), 512:
11753 / 12912 (0.91).

Logits (`dump_logits`, default against `--precise`, max difference): 98 tokens 0.448 (the
old kernels 0.270), 392 tokens 0.561 (0.629); top-1 the same in all four. Tests on the 5090
pass by default, with `RLI_CUDA_LEAN=0` and with `RLI_CUDA_NO_MMA=1` (154 each).

## 2026-11-20: storing the lean matmuls' tiles instead of zeroing y first (dropped)

The lean kernels add into y, so a matmul that doesn't add into the residual stream has y
zeroed first (`to_f16_zero`, one launch for a layer's results). Skipping that launch (wrong
results, timing only; `own.py`, tok/s) made prompts faster: Mistral-7B 64 tokens 8745 ->
8934, 128: 10867 -> 11294, 256: 12218 -> 13008, 512: 12860 -> 13771; Llama-3.2-1B 64: 31872
-> 32417, 128: 38175 -> 38919, 256: 56535 -> 57903, 512: 59839 -> 63029.

Tried: a block that takes a whole tile stores it; the pieces of a tile split between blocks
leave their sums in scratch, count themselves on a counter per tile, and the last to finish
adds the others' and stores (llama.cpp's stream-k fixup, done in the kernel). Correct (tests
three ways, logits 0.138 and 0.204 from `precise` on Mistral-7B and Llama-3.2-1B, top-1 the
same), but slower than zeroing on the same build (storing / zeroing): Llama-3.2-1B 64 tokens
28691 / 31513, 128: 40899 / 43340, 192: 43664 / 45113, 256: 53987 / 56261, 512: 59667 /
60007; Mistral-7B 64: 8074 / 8522, 128: 10414 / 10781, 192: 10856 / 10940, 256: 12060 /
12241, 512: 13018 / 12907. A split piece writes a whole tile of sums to scratch and fences;
with one block per multiprocessor that wait is not hidden. Not merged.

The lean kernels' shared arrays were 16-byte aligned by chance: a 4-byte `__shared__`
declared before them gave `CUDA_ERROR_MISALIGNED_ADDRESS` on their 16-byte accesses.
Declare `__align__(16)` on such arrays when changing the kernels.

## 2026-11-20: decode reads its position from the device (RTX 5090, Windows)

A replayed decode graph updated 4 nodes a layer every token (the K and V matvecs' cache
offset, the rotation's position, attention's length): 128 a token on Mistral-7B, 192 on
Qwen3-30B-A3B. With the GPU idle between tokens timed (read of the logits done to
`cuGraphLaunch` returned): Mistral-7B 170 us of a 3717 us token (4.6%), Llama-3.2-1B 79 of
1019 (7.8%), Qwen3-30B-A3B 302 of 3061 (9.9%); of a Mistral-7B token's host time, the
queueing closure 38 us, the updates 32, `cuGraphLaunch` 77 (Qwen3-30B-A3B 67, 50, 149).

Now the position is a device word written before the graph (`Scratch::pos`), the kernels add
it to their argument (`RopeArgs::pos_dev`, `AttnParams::pos_dev`), K and V go to scratch and
`rope` / `norm_rope` store them into the cache, and `attention_part`'s grid grows in steps of
8 parts with the blocks past the context left empty. Node updates a token: 0.2 and 0.4; GPU
idle 139 and 243 us. Logits unchanged in every printed digit (per-token against batched,
precise: Qwen3-30B-A3B 7.63e-06, Mistral-7B 7.87e-06, Llama-3.2-1B 7.63e-06; Llama-3.2-1B
per-token against NumPy 7.6e-06 over 294 tokens).

Decode, 128 tokens, best of 3 alternating runs (`tgc.py`; SM clock, power):

| model | context | before | after |
|---|---|---|---|
| Mistral-7B | 0 | 269.5 (2902 MHz, 468 W) | 270.3 (2902 MHz, 466 W) +0.3% |
| Mistral-7B | 1024 | 257.9 (2887 MHz, 503 W) | 259.4 (2884 MHz, 512 W) +0.6% |
| Llama-3.2-1B | 0 | 985.4 (2858 MHz, 189 W) | 992.2 (2895 MHz, 276 W) +0.7% |
| Llama-3.2-1B | 1024 | 936.0 (2887 MHz, 200 W) | 944.7 (2887 MHz, 214 W) +0.9% |
| Qwen3-30B-A3B | 0 | 330.8 (2902 MHz, 360 W) | 334.5 (2902 MHz, 362 W) +1.1% |
| Qwen3-30B-A3B | 1024 | 313.6 (2880 MHz, 388 W) | 318.3 (2887 MHz, 391 W) +1.5% |

A first estimate that skipped the updates (results wrong) gained 2.7% and 5.7%: with stale
arguments attention read only the positions of the token the graph was captured at.

Measured in the same session: GPU idle between tokens is now mostly `cuGraphLaunch` (69 us
Mistral-7B, 129 us Qwen3-30B-A3B), which grows with the graph's nodes. Attention's share of a
prompt, by skipping it (results wrong; Mistral-7B / Llama-3.2-1B): 256 tokens 6.3% / 8.8%,
512 tokens 7.6% / 13.4%, 1024 tokens 12.9% / 20.8%. Qwen3-30B-A3B's grouped expert tiles
are 91% padding at 16 tokens, 76% at 64, 66% at 256, 48% at 512 (the busiest expert holds at
most 6 tiles, so the load is even enough).

## 2026-11-20: skipping f32 results nothing reads (RTX 5090, dropped)

`rmsnorm` (attention norm; FFN norm of a dense layer) and the dense FFN's `swiglu` write
their result in f32 and, for int8 matmuls, quantized; where the next matmul reads only the
int8 copy, the f32 store was skipped (a mode bit). Correct (tests three ways, logits from
`precise` unchanged), but no faster: best of 3 alternating runs, about 3 s each (before /
after, tok/s): Mistral-7B 64 tokens 8725 / 8775, 256: 12340 / 12314, 512: 12976 / 13047;
Llama-3.2-1B 64: 31700 / 31788, 256: 57191 / 57151, 512: 61432 / 61525; Qwen3-30B-A3B 64:
4761 / 4736, 256: 9094 / 9112, 512: 11712 / 11709; Mistral-7B decode 269.9 / 270.1. The
stores are 4 bytes a value against the matmuls' reads of the same rows; not merged.

## 2026-11-20: flash attention for prompt chunks (RTX 5090, Windows)

Prompt attention was three launches per chunk (`attn_scores_h`, `attn_softmax`, `attn_pv_h`)
with every score written to memory and read twice. `attn_flash_64` / `attn_flash_128` (the
lean compile) do it in one: a block takes a KV head and 64 query rows, a warp 16 of them with
their queries in registers as f16; each 32-position step stages K and V^T in f16, multiplies
on tensor cores, keeps a running maximum and sum per row and rescales its sums. Tests three
ways pass (the f16-vs-f32 attention test gained a 300-token prompt, a 64-token chunk after
517 cached positions and a 9-token chunk; within 5e-3). Logits with int8 activations against
`precise`: Llama-3.2-1B 0.183 (was 0.191), Mistral-7B 0.136 (was 0.179); top-1 the same.

Prompts, the same binary with and without `RLI_CUDA_FLASH=0`, best of 2 alternating runs of
about 3 s (`ownc.py`; tok/s, SM clock and power of the flash run):

| model | 64 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| Mistral-7B, three kernels | 8696 | 12245 | 12999 | 12234 | 10881 |
| Mistral-7B, flash | 8882 +2.1% | 12524 +2.3% | 13412 +3.2% | 12854 +5.1% | 12581 +15.6% |
| (flash: clock, power) | 2842 MHz 574 W | 2752 575 | 2688 576 | 2707 574 | 2700 574 |
| Llama-3.2-1B, three kernels | 31626 | 56881 | 61155 | 57257 | 49750 |
| Llama-3.2-1B, flash | 32768 +3.6% | 59381 +4.4% | 65336 +6.8% | 64238 +12.2% | 67312 +35.3% |
| (flash: clock, power) | 2880 MHz 473 W | 2857 537 | 2842 537 | 2842 533 | 2835 569 |
| Qwen3-30B-A3B, three kernels | 4762 | 9061 | 11692 | 10464 | 8972 |
| Qwen3-30B-A3B, flash | 4774 +0.3% | 9285 +2.5% | 12066 +3.2% | 11110 +6.2% | 10773 +20.1% |
| (flash: clock, power) | 2887 MHz 339 W | 2865 469 | 2850 474 | 2850 439 | 2850 433 |

Mistral-7B runs at the 575 W limit from 256 tokens either way. The KV cache is still f32,
converted to f16 as it is staged.

Against llama.cpp (cd959ba, its default `-fa auto`, i.e. flash attention on) on the same
GPU right after, best of 2 alternating rounds (`cmpc.py`; tok/s, ours / llama.cpp, power):

| model | 64 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| Mistral-7B | 8845 / 7677 1.15 | 12531 / 12547 1.00 | 13351 / 14711 0.91 | 12903 / 14773 0.87 | 12550 / 14087 0.89 |
| (power) | 575 / 516 W | 575 / 575 | 575 / 574 | 574 / 574 | 574 / 575 |
| Llama-3.2-1B | 32677 / 24045 1.36 | 59354 / 47008 1.26 | 65705 / 61614 1.07 | 64045 / 65546 0.98 | 67106 / 60601 1.11 |
| (power) | 479 / 379 W | 538 / 440 | 544 / 496 | 534 / 534 | 570 / 515 |
| Qwen3-30B-A3B | 4855 / 4294 1.13 | 9326 / 8416 1.11 | 12145 / 12757 0.95 | 11116 / 12872 0.86 | 10770 / 12192 0.88 |
| (power) | 503 / 541 W | 473 / 575 | 478 / 575 | 441 / 575 | 441 / 577 |

Mistral-7B from 512 tokens runs at the power limit in both engines; Qwen3-30B-A3B from 512
draws 100-135 W less than llama.cpp, so its kernels leave the GPU waiting.

## 2026-11-20: a tiled f32 matmul for the MoE router (RTX 5090, Qwen3-30B-A3B)

`RLI_CUDA_PROF=1` on Qwen3-30B-A3B prompts: the F32 router (128 x 2048) was 5.5-6% of a 32-
or 64-token prompt (the matvec, 20-28 us a launch) and 11% of a 256- or 512-token one (the
matmul with a warp per row, 125-130 us: 2 TFLOPS); the expert matmuls 56-65%, flash
attention 3-5%. `matmul_f32_tiled`: 32 rows by 32 tokens a block of 256 threads, 32 columns
a step through shared memory, a thread 2 rows by 2 tokens, the columns in as many parts as
give every multiprocessor two blocks, adding into y zeroed by `to_f16_zero`. All f32: tests
three ways pass (`tiled_f32_matmul_matches_matmul`, within 1e-3 of the old matmul), per-token
against batched with `precise` 1.1e-05 (was 7.63e-06: the sums run in another order), int8
0.763, top-1 the same.

Prompts, best of 2 alternating runs of about 3 s (`ownc.py`; tok/s, SM clock and power;
"tiled from 65" and "from 8" were a temporary switch for the cutover):

| tokens | old router | tiled from 65 | tiled from 8 |
|---|---|---|---|
| 16 | 1749 (2842 MHz, 524 W) | 1750 | 1770 (2857, 475 W) +1.2% |
| 32 | 3151 (2917, 408) | 3152 | 3252 (2902, 292) +3.2% |
| 64 | 4872 (2902, 488) | 4860 | 5128 (2902, 473) +5.3% |
| 128 | 6034 (2872, 422) | 7798 (2895, 520) +29.2% | 7645 +26.7% |
| 256 | 9319 (2872, 428) | 10975 (2880, 513) +17.8% | 11074 +18.8% |
| 512 | 11945 (2857, 467) | 13022 (2857, 491) +9.0% | 13187 +10.4% |
| 1024 | 10970 (2865, 432) | 11699 (2865, 444) +6.6% | 11744 +7.1% |

The cutover is 16 tokens (`ROUTER_TILED_TOKENS`). Against llama.cpp's numbers from the same
afternoon: 256 tokens 1.3x (8416), 512 1.02-1.03x (12757), 1024 0.91 (12872).

## 2026-11-20: reading flash attention's next K/V step ahead (RTX 5090, dropped)

`attn_flash` with a step's 32 positions of K and V read into registers while the step
before them multiplies (one read before the loop, the next after the barrier that follows
staging). Logits unchanged, tests pass three ways. Prompts, best of 2 alternating runs
(`ppc.py`; before / after tok/s):

| model | 64 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| Qwen3-30B-A3B | 5133 / 5150 | 13305 / 13345 | 12086 / 12051 | 11688 / 11717 |
| Mistral-7B | 8836 / 8844 | 13397 / 13437 | 12959 / 12984 | 12598 / 12620 |
| Llama-3.2-1B | 32935 / 33055 | 65592 / 66372 | 64415 / 65300 | 67291 / 67135 |

-0.3% to +0.4% everywhere except Llama-3.2-1B at 512 and 1024 (+1.2%, +1.4%), which is
-0.2% at 2048, where attention is the largest share: the kernel is not waiting on its K/V
reads. Mistral-7B runs at the 575 W limit from 64 tokens (2677-2700 MHz from 512); Qwen3
draws 440-450 W at 1024-2048 where llama.cpp draws 575.

## 2026-11-20: a graph per length and per logits (RTX 5090, Windows)

Qwen3-30B-A3B prompts lost 10% from 512 to 1024 tokens while llama.cpp gained 1%, and
`RLI_CUDA_PROF=1` (which runs without graphs) showed no such loss in the kernels. Timing each
chunk's host side (a temporary counter in `run_graph`): a 1024-token prompt is two 512-token
chunks, the second returning logits, and they launch different kernels (the last layer's one
row, the output head), so with one graph per length each chunk recaptured it. A recapture
was 3.2 ms of CPU per chunk on Qwen3-30B-A3B (1.0 ms on Mistral-7B) with the GPU idle; a
replay 0.33-0.56 ms, of which the 175-240 node updates were 0.04-0.18 ms. With a graph each
for chunks with and without logits, no chunk recaptures after the first passes.

Prompts, best of 2 alternating runs (`ppc.py`; before / after tok/s, and after against
llama.cpp's numbers from the same day):

| model | 512 | 1024 | 2048 |
|---|---|---|---|
| Qwen3-30B-A3B | 13324 / 13324 (1.04) | 12142 / 12768 +5.2% (0.99) | 11731 / 12030 +2.6% (0.99) |
| Mistral-7B | 13423 / 13266 -1.2% (0.90) | 12855 / 13159 +2.4% (0.89) | 12535 / 12679 +1.2% (0.90) |
| Llama-3.2-1B | 62597 / 62703 (1.02) | 61715 / 65397 +6.0% (1.00) | 66117 / 67613 +2.3% (1.12) |

512 tokens is one chunk, so unchanged (Mistral-7B's -1.2% at the 575 W limit is noise).
GPU utilization at 1024-2048 tokens rose 2-5 points with the idle time gone.

Logits unchanged on Llama-3.2-1B and Mistral-7B. On Qwen3-30B-A3B the precise batched
logits vary from run to run since the tiled f32 router (6e1a75f) adds its column parts with
`atomicAdd`: of four runs, one was 1.28e-04 from the others, which were within 1e-05 of each
other and of the per-token path (per-token runs bit-identical); top-1 the same throughout.

## 2026-11-20: lean Q6_K reads both nibbles of every word (RTX 5090, Windows)

`MATMUL_MMK6` read, for each lane and row, a word of low bits and a word of high bits, and
used one nibble and one bit pair of them: half of every read. Now a lane decodes both
nibbles of its words into two (llama.cpp's `load_tiles_q6_K`), so a row takes 16 lanes and
a warp's load covers two rows; the second row's lanes store their high word first, so the
two halves of the warp write different banks.

Matmul alone (`bench_cuda`, us, best of two runs alternated; 2925-2940 MHz, 204-212 W;
llama.cpp `test-backend-ops perf` from the same day for reference):

| Q6_K shape x tokens | before | after | llama.cpp |
|---|---|---|---|
| 1024x4096 x 128 / 512 | 17.7 / 37.2 | 18.5 / 37.2 | |
| 4096x4096 x 128 / 512 | 41.3 / 104.4 | 41.2 / 102.4 | 38.5 / 93.5 |
| 4096x14336 x 128 / 512 | 108.9 / 316.9 | 95.6 / 307.2 | 84.8 / 292.0 |

Whole prompts (`bench --pp N --tg 0`, before and after alternated, tok/s; ratio to llama.cpp
from the same day):

| model | 128 | 512 | 1024 |
|---|---|---|---|
| Mistral-7B | 11113 -> 11233 (+1.1%, 1.10) | 13439 -> 13482 (+0.3%, 0.92) | 13250 -> 13276 (+0.2%, 0.90) |
| Qwen3-30B-A3B | 7772 -> 7768 | 13346 -> 13316 (1.04) | 12779 -> 12806 (0.99) |
| Llama-3.2-1B | 39408 -> 39531 (1.21) | 66130 -> 65858 (1.07) | 67734 -> 67937 (1.04) |

Q6_K is 15% of a Mistral-7B prompt, so the matmul's gain is small in the whole. Tests pass
by default, with `RLI_CUDA_LEAN=0` and with `RLI_CUDA_NO_MMA=1`; logits: Llama-3.2-1B
`--precise` 7.6e-6 from NumPy batched and per-token, lean 0.190 from `precise`; Mistral-7B
lean 0.140; Qwen3-30B-A3B int8 0.763 (precise batched against per-token 1.28e-4, the router's
known run-to-run spread). Top-1 unchanged in all.

## 2026-11-20: lean matmul tiles stored whole, partial ones fixed up after (RTX 5090, dropped)

The lean kernels add every block's sums into y with `atomicAdd`, so y is zeroed first (59 MB
for Mistral-7B's gate and up at 512 tokens). Tried llama.cpp's stream-k fixup instead: the
block whose work starts a tile stores it (or adds it to the residual stream) without atomics,
a block whose first tile starts mid-way writes it to its own slot of a scratch buffer, and a
second kernel (`mmk_fixup`) adds the slots into y; no zeroing. `bench_cuda`, us, best of two
alternated runs (2917-2932 MHz, 194-216 W), before -> after:

| Q4_K shape x tokens | 128 | 512 |
|---|---|---|
| 4096x4096 | 31.4 -> 39.6 | 76.2 -> 82.4 |
| 14336x4096 | 70.0 -> 76.2 | 234.8 -> 231.9 |
| 4096x14336 | 65.9 -> 74.1 | 221.4 -> 229.7 |
| 2048x2048 | 17.5 -> 18.8 | 31.0 -> 39.3 |
| 8192x2048 | 31.2 -> 39.5 | 82.6 -> 85.8 |

Q6_K 4096x14336: 95.7 -> 98.3 (128 tokens), 308.0 -> 300.9 (512). The fixup costs about 8 us a
matmul (up to one 128x128 slot of atomics per block, 170 of them), and the zeroing it saves
was worth at most 3 us even on the 14336-row matrix: zeroing is not the tall matrices' gap
to llama.cpp. Not run on whole models.

## 2026-11-21: lean Q4_K matmul against llama.cpp's under Nsight Compute (RTX 5090)

`ncu` (Nsight Compute 2025.2.1, clocks held by it) on `mmk_q4_k_t128` (a temporary example
launching one `matmul_q` three times, the third profiled) and llama.cpp's `mul_mat_q<Q4_K,
128>` (`test-backend-ops perf -o MUL_MAT -p ...`, its third launch). Both are 170 blocks of
256 threads, 255 registers, 8 warps a multiprocessor, L2 hit rate 88-90% at 512 tokens.

| Q4_K shape x tokens | ours: us, SM cycles, instructions | llama.cpp | instructions / cycle (ours, llama.cpp) |
|---|---|---|---|
| 14336x4096 x 128 | 92.2, 164.5 k, 48.4 M | 88.7, -, 46.1 M | 1.73, - |
| 14336x4096 x 512 | 316.1, 614.8 k, 188.5 M | 280.5, 503.0 k, 182.4 M | 1.80, 2.13 |
| 8192x2048 x 512 | 104.6, 190.5 k, 56.2 M | 91.8, 158.1 k, 53.5 M | 1.74, 1.99 |
| 4096x4096 x 512 | 103.6, 185.1 k, 55.1 M | 90.3, 155.1 k, 52.6 M | 1.75, 2.00 |

The profiler ran ours at about 2.0 GHz and llama.cpp's at 1.91, so the microseconds hide
part of it: in cycles ours is 16-22% behind at 512 tokens on every shape, square ones too,
for 3-6% more instructions. The gap is in how often a warp can issue (4.43 cycles an
instruction against 3.74). Stall reasons per issued instruction, ours / llama.cpp, on
14336x4096 x 512: fixed-latency wait 0.78 / 0.57, short scoreboard (shared memory results)
0.32 / 0.09, dispatch 0.41 / 0.31, MIO throttle 0.28 / 0.20, long scoreboard (global
memory) 0.42 / 0.35, barrier 0.17 / 0.10, math pipe throttle 0.38 / 0.49 (llama.cpp keeps
the tensor cores busier).

Warp stall samples per SASS instruction (`--page source --print-source sass`; ours 25183
samples, llama.cpp 20566):

- One instruction, the first `STS.128` of a step's tokens, holds 9% of ours: it waits on
  the token reads issued just before it (the 128-token block reads only its weights a step
  ahead). llama.cpp's equivalent wait is 7.5%, on a shift.
- `I2FP` (the int sums to float) waiting on the `IMMA` before it: 4.7% of ours, 1.0% of
  llama.cpp's, which issues its products well before using them.
- Address and loop arithmetic (`MOV`, `UMOV`, `LEA`, `IADD`, `UIADD3`, `BRA`): 25.5 M
  instructions and 20% of our samples, about 6.6 M and 5% of llama.cpp's, which spends what
  that saves on `HADD2` scale arithmetic (18.4 M).

So the next things to port are a token tile copied a step ahead without registers
(`cp.async` into a second buffer) and products issued ahead of their conversion, not a
different split of the work.

## 2026-11-21: lean Q4_K 128-token block's tokens by `cp.async` (RTX 5090, dropped)

The stall samples above put 9% of the 128-token block on the store of the tokens it reads at
the start of each step. Tried copying them a step ahead with `cp.async` into a second buffer
(64-70 KB of dynamic shared memory, past what a block can declare). `bench_cuda`, us, best of
two alternated runs (2917-2932 MHz, 199-216 W); ncu on 14336x4096 by 512 tokens:

| Q4_K shape x tokens | before | quants, scales and sums copied | sums through registers |
|---|---|---|---|
| 4096x4096 x 128 / 512 | 31.1 / 76.3 | 31.0 / 76.3 | 34.8 / 84.3 |
| 14336x4096 x 128 / 512 | 70.3 / 234.9 | 72.0 / 238.0 | 77.0 / 260.7 |
| 8192x2048 x 128 / 512 | 31.2 / 82.5 | 31.2 / 83.8 | 34.0 / 91.4 |
| ncu: cycles, instructions | 614.8 k, 188.5 M | 614.6 k, 209.4 M | 683.5 k, 195.3 M |
| ncu: long / short scoreboard stalls an instruction | 0.42 / 0.32 | 0.23 / 0.33 | 0.14 / 0.46 |

Copying everything took the wait on global memory away, but the sums by 16 then have to be
added in pairs where they are read (7.3 M `FADD`, 6 M more shared loads; 13 M of the 21 M
instructions added), and the cycles stayed where they were. Reading the sums a step ahead
into registers instead (4 lanes a token, 8 registers) left the block with too few: 11% slower.
The wait is worth taking away only with the sums by 32 already in memory, which `quant_block`
would have to write (every kernel that quantizes its output). `matmul_q_matches_f32_matmul`
now has a shape (1100x2560 by 200 tokens) that runs the 128-token blocks; before, none did.

## 2026-11-21: lean Q4_K products issued before their conversion (RTX 5090)

The stall samples (above) had 4.7% of the lean Q4_K block on `I2FP` waiting for the `IMMA`
just before it, against 1.0% in llama.cpp's kernel. A warp now loads the tokens of all four
sub-blocks of a step, then issues a row group's four products before converting any (sums
added in the same order as before). `bench_cuda`, us, best of two alternated runs
(2917-2932 MHz, 202-211 W), before -> after:

| Q4_K shape | 128 tokens | 512 tokens |
|---|---|---|
| 4096x4096 | 31.1 -> 31.0 | 76.1 -> 75.1 |
| 1024x4096 | 17.1 -> 15.7 | 31.0 -> 29.2 |
| 14336x4096 | 70.3 -> 68.5 | 234.8 -> 232.0 |
| 4096x14336 | 65.9 -> 65.8 | 221.7 -> 219.5 |
| 2048x2048 | 16.9 -> 14.8 | 30.9 -> 29.3 |
| 8192x2048 | 31.2 -> 31.0 | 82.7 -> 81.7 |
| 2048x8192 | 31.4 -> 31.0 | 75.3 -> 74.1 |

ncu on 14336x4096 by 512 tokens: 614.8 k -> 604.4 k cycles, 188.5 M -> 187.9 M instructions,
the fixed-latency wait 0.78 -> 0.70 an instruction. Whole prompts (`bench --pp N --tg 0`, best
of three alternated, tok/s; ratio to llama.cpp from 2026-11-20):

| model | 128 | 512 | 1024 |
|---|---|---|---|
| Mistral-7B | 11207 -> 11362 (+1.4%, 1.11) | 13576 -> 13716 (+1.0%, 0.94) | 13319 -> 13452 (+1.0%, 0.91) |
| Llama-3.2-1B | 39117 -> 39475 (+0.9%, 1.21) | 66091 -> 66717 (+0.9%, 1.08) | 67806 -> 68153 (+0.5%, 1.04) |
| Qwen3-30B-A3B | 7814 -> 7824 (+0.1%) | 13263 -> 13343 (+0.6%, 1.04) | 12731 -> 12876 (+1.1%, 1.00) |

Tests pass by default, with `RLI_CUDA_NO_MMA=1` and with `RLI_CUDA_LEAN=0`. Logits (196-203
tokens): Llama-3.2-1B `--precise` 8.6e-6 from NumPy batched, 9.1e-6 per-token, lean 0.170
from `precise`; Mistral-7B lean 0.163-0.263 over five runs (the atomics' order); Qwen3-30B-A3B
per-token against batched precise 3.0e-4, int8 0.638. Top-1 unchanged in all.

## 2026-11-21: lean Q4_K token tile read through a 32-bit shared address (RTX 5090)

The SASS of `mmk_q4_k_t128` (ncu `--page source --print-source sass`) showed each of a step's
8 token groups rebuilding the tile's address in 64 bits from the shared window (`S2UR
SR_SWINHI`, `IMAD.WIDE`, three `IADD.64`, four `MOV`, two `UMOV`) before its four `ldmatrix`:
`ldm2` takes a generic pointer. A lane now converts its row of the tile to a shared address
once a step (`shared_addr`) and `ldm2s` loads at constant offsets from it. `bench_cuda`, us,
best of two alternated runs (2917-2925 MHz, 209-218 W), before -> after:

| Q4_K shape | 128 tokens | 512 tokens |
|---|---|---|
| 4096x4096 | 31.0 -> 30.5 | 75.9 -> 74.1 |
| 1024x4096 | 18.4 -> 18.4 | 29.6 -> 29.1 |
| 14336x4096 | 68.7 -> 68.0 | 232.8 -> 226.9 |
| 4096x14336 | 65.8 -> 63.7 | 219.4 -> 213.3 |
| 2048x2048 | 18.6 -> 14.7 | 29.2 -> 29.1 |
| 8192x2048 | 30.8 -> 31.0 | 81.9 -> 80.2 |
| 2048x8192 | 31.0 -> 31.0 | 74.2 -> 72.2 |

ncu on 14336x4096 by 512 tokens: 187.9 M -> 173.5 M instructions, 604.4 k -> 588.6 k cycles.
Whole prompts (best of three alternated, tok/s; ratio to llama.cpp's 2026-11-20 numbers):

| model | 128 | 512 | 1024 |
|---|---|---|---|
| Mistral-7B | 11347 -> 11530 (+1.6%, 1.13) | 13494 -> 13710 (+1.6%, 0.94) | 13442 -> 13676 (+1.7%, 0.93) |
| Llama-3.2-1B | 37864 -> 38057 (+0.5%) | 62794 -> 63533 (+1.2%) | 66381 -> 66931 (+0.8%) |
| Qwen3-30B-A3B | 7761 -> 7902 (+1.8%) | 13332 -> 13568 (+1.8%, 1.06) | 12878 -> 13082 (+1.6%, 1.01) |

Llama-3.2-1B ran 3-5% below the day's earlier runs in both builds (GPU 76-80% busy where it
was 81-83%), so it has no ratio here. Tests pass by default, with `RLI_CUDA_NO_MMA=1` and with
`RLI_CUDA_LEAN=0`. Logits: Llama-3.2-1B `--precise` 8.6e-6 from NumPy batched, 9.1e-6
per-token, lean 0.220; Mistral-7B lean 0.170-0.192 over five runs; Qwen3-30B-A3B per-token
against batched precise 1.05e-5, int8 0.638. Top-1 unchanged in all.

## 2026-11-29: Spark-X2.6-4B on the CPU (Apple M4)

First run of `spark2_5` (XHToken/Spark-X2.6-4B-GGUF, Q4_K_M: Q6_K fused QKV and FFN down,
Q4_K gate and up, Q8_0 attention output and output head, BF16 embeddings and head gates; CPU
only, the GPU backends refuse it). `bench --pp 256 --tg 64 --reps 3 --threads 4`, one after
another with 20 s rests, tok/s:

| model | pp256 | tg64 |
|---|---|---|
| Spark-X2.6-4B Q4_K_M | 60.8 ± 1.1 | 21.0 ± 0.1 |
| Qwen3-4B Q4_K_M | 75.8 ± 2.4 | 25.9 ± 0.4 |
| Qwen3-8B Q4_K_M | 36.2 ± 2.1 | 12.8 ± 0.5 |

Logits with `--precise` against `scripts/ref_forward.py` (written from the model's
`modeling_spark.py`): 4.2e-5 on a 12-token prompt, 9.7e-5 on 1013 tokens (past the 512-position
window on 27 of 36 layers), batched and `--per-token` alike; the reference without the window
was 15.3 off on the long prompt. Tokenizer 17/17 against HF, chat template 4/4 against its Jinja.

## 2026-11-29: Spark-X2.6-4B on the 60 tool-call cases (M4, CPU)

Spark's own call format (`<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>`), with no
grammar: the constraint knows only Qwen's JSON. v3 prompt, `--digits`, temperature 0, CPU (the
GPU backends refuse `spark2_5`), one run each:

    python3 scripts/eval_tool_calls.py --url ... --cases scripts/tool_cases.json --digits --max-tokens 512 [--think --max-tokens 2048]

| thinking | right | mean | median | max | reply tokens |
|---|---|---|---|---|---|
| off | 35/60 | 1.43 s | 1.24 s | 4.96 s | 25 |
| on | 51/60 | 11.04 s | 8.41 s | 59.03 s | 129 |

Against Qwen3-8B's 56/60 thinking off (2026-11-21, Metal). Every reply parsed; the misses are
the model's. Thinking off, it answers 15 requests in Swahili text instead of calling a tool
(often saying it acted: "Tumewasilisha fomu yako"), never calls `submit_form` (it navigates to
the form instead), drops the `navigate` a request opens with, and twice adds an empty `phone`
fill. Thinking on, 7 of its 9 misses are a dropped first or last call (the `navigate`, or the
`submit_form` after the fields), and "Nifungulie maombi ya mkopo" submits the form. The thinking
run shared the CPU with the test suite for a while, so its latency is high by some amount.

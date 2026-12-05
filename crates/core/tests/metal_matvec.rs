//! Metal matvec/matmul kernels against the CPU reference (f32 activations) for every supported
//! weight type.
#![cfg(all(feature = "metal", target_os = "macos"))]

use rli_core::half::f32_to_f16;
use rli_core::metal::{Batch, Gpu};
use rli_core::{GgmlType, QMatrix};
use std::alloc::{Layout, alloc_zeroed, dealloc};

const PAGE: usize = 16 * 1024;

/// Page-aligned, page-rounded memory, like a file mapping.
struct Pages(*mut u8, Layout);
impl Pages {
    fn new(len: usize) -> Self {
        let layout = Layout::from_size_align(len.div_ceil(PAGE) * PAGE, PAGE).unwrap();
        Pages(unsafe { alloc_zeroed(layout) }, layout)
    }
    fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.0, self.1.size()) }
    }
}
impl Drop for Pages {
    fn drop(&mut self) {
        unsafe { dealloc(self.0, self.1) }
    }
}

const ROWS: usize = 37; // not a multiple of the 4-row threadgroup
const COLS: usize = 512;
const TYPES: [GgmlType; 9] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q5_0,
    GgmlType::Q8_0,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
];

/// Random `ROWS x COLS` matrices of every type, back to back at 32-byte-aligned offsets (as in a
/// GGUF), with small finite f16 scales.
fn fixture() -> (Pages, Vec<usize>) {
    fixture_of(ROWS, COLS, &TYPES)
}

fn fixture_of(rows: usize, cols: usize, types: &[GgmlType]) -> (Pages, Vec<usize>) {
    // Lay all matrices out back to back at 32-byte-aligned offsets, as in a GGUF.
    let mut offsets = Vec::new();
    let mut end = 0usize;
    for &ty in types {
        end = end.div_ceil(32) * 32;
        offsets.push(end);
        end += ty.row_bytes(cols) * rows;
    }
    let mut mem = Pages::new(end);
    let buf = mem.bytes();
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for (&ty, &off) in types.iter().zip(&offsets) {
        let n = ty.row_bytes(cols) * rows;
        let region = &mut buf[off..off + n];
        match ty {
            GgmlType::F32 => region.as_chunks_mut::<4>().0.iter_mut().for_each(|c| {
                c.copy_from_slice(&((rnd() % 2000) as f32 / 1000.0 - 1.0).to_le_bytes())
            }),
            GgmlType::F16 => region.as_chunks_mut::<2>().0.iter_mut().for_each(|c| {
                c.copy_from_slice(&f32_to_f16((rnd() % 2000) as f32 / 1000.0 - 1.0).to_le_bytes())
            }),
            GgmlType::BF16 => region.as_chunks_mut::<2>().0.iter_mut().for_each(|c| {
                let v = (rnd() % 2000) as f32 / 1000.0 - 1.0;
                c.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes())
            }),
            GgmlType::NVFP4 => {
                region.iter_mut().for_each(|b| *b = rnd() as u8);
                // UE4M3 scale bytes of about 0.06 to 0.23 (exponent fields 4 and 5).
                for blk in region.chunks_exact_mut(ty.block_bytes()) {
                    blk[..4]
                        .iter_mut()
                        .for_each(|d| *d = 0x20 + (rnd() % 16) as u8);
                }
            }
            _ => {
                region.iter_mut().for_each(|b| *b = rnd() as u8);
                let scale_offs: &[usize] = match ty {
                    GgmlType::Q6_K => &[208],
                    GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
                    _ => &[0],
                };
                for blk in region.chunks_exact_mut(ty.block_bytes()) {
                    for &o in scale_offs {
                        blk[o..o + 2].copy_from_slice(
                            &f32_to_f16((rnd() % 1000) as f32 * 1e-5).to_le_bytes(),
                        );
                    }
                }
            }
        }
    }
    (mem, offsets)
}

fn input(n: usize) -> Vec<f32> {
    (0..n * COLS)
        .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
        .collect()
}

fn cpu_matvec(buf: &[u8], ty: GgmlType, off: usize, x: &[f32]) -> Vec<f32> {
    cpu_matvec_of(buf, ty, off, ROWS, x)
}

fn cpu_matvec_of(buf: &[u8], ty: GgmlType, off: usize, rows: usize, x: &[f32]) -> Vec<f32> {
    let cols = x.len();
    let m = QMatrix::new(ty, rows, cols, &buf[off..off + ty.row_bytes(cols) * rows]);
    let mut y = vec![0.0; rows];
    m.matvec_with(x, &mut y, true);
    y
}

fn assert_close(ty: GgmlType, what: &str, got: &[f32], want: &[f32]) {
    assert_close_to(ty, what, got, want, 1e-3);
}

fn assert_close_to(ty: GgmlType, what: &str, got: &[f32], want: &[f32], tol: f32) {
    for (r, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{ty:?} {what} row {r}: gpu {g} vs cpu {w}"
        );
    }
}

#[test]
fn metal_matvec_matches_cpu_for_every_supported_type() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let x = input(1);
    let gpu =
        unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
    for (&ty, &off) in TYPES.iter().zip(&offsets) {
        assert!(gpu.supports(ty));
        let mut got = vec![0.0; ROWS];
        gpu.matvec(ty, ROWS, COLS, off, &x, &mut got);
        assert_close(ty, "matvec", &got, &cpu_matvec(buf, ty, off, &x));
    }
}

#[test]
fn metal_matmul_matches_cpu_matvec_per_token_for_every_supported_type() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let gpu =
        unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
    // 1: a matvec; 2, 5, 12, 16 and 20: the few-token kernel (one to three 8-token tiles, always
    // f32); 30, 64: the 32- and 64-token tiles; 40: a 32-token tile, then the few-token kernel;
    // 56 and 60: a 64-token tile with tokens to spare; 70: a 64-token tile, then the few-token
    // kernel.
    // Half tiles round every weight and activation to f16: about 5e-4 of each product, where
    // the fixture's products reach 10 to 40 (random K-quant scales) and 512 of them cancel to
    // sums near 1; the largest error seen was 0.05. A misplaced tile would be off by whole
    // products.
    for (n, half) in [1, 2, 5, 12, 16, 20, 30, 40, 56, 60, 64, 70]
        .into_iter()
        .flat_map(|n| [(n, false), (n, true)])
    {
        let x = input(n);
        for (&ty, &off) in TYPES.iter().zip(&offsets) {
            let mut got = vec![0.0; n * ROWS];
            gpu.matmul(ty, ROWS, COLS, off, &x, &mut got, n, half);
            // The same product added into a buffer that holds something.
            let base: Vec<f32> = (0..n * ROWS)
                .map(|i| (i % 97) as f32 * 0.125 - 6.0)
                .collect();
            let (xb, added) = (gpu.upload(&x), gpu.upload(&base));
            let mut batch = gpu.batch();
            batch.half = half;
            batch.matmul_add(ty, ROWS, COLS, off, (&xb).into(), (&added).into(), n);
            batch.finish();
            // SAFETY: the batch has finished.
            let added = unsafe { added.as_slice() };
            let tol = if half { 0.1 } else { 1e-3 };
            for t in 0..n {
                let (at, label) = (
                    t * ROWS..(t + 1) * ROWS,
                    format!("n={n} half={half} token {t}"),
                );
                let want = cpu_matvec(buf, ty, off, &x[t * COLS..(t + 1) * COLS]);
                assert_close_to(ty, &label, &got[at.clone()], &want, tol);
                let sum: Vec<f32> = want
                    .iter()
                    .zip(&base[at.clone()])
                    .map(|(w, b)| w + b)
                    .collect();
                assert_close_to(ty, &format!("added, {label}"), &added[at], &sum, tol);
            }
        }
    }
}

/// Whole 64-row tiles beside an edge one: the fixture above has 37 rows, so only edge tiles.
#[test]
fn metal_matmul_add_over_whole_and_edge_tiles_matches_cpu() {
    let (rows, cols, n) = (64 * 2 + 5, 256, 70);
    let (mut mem, offsets) = fixture_of(rows, cols, &TYPES);
    let buf = mem.bytes();
    let gpu =
        unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
    let x: Vec<f32> = input(n).into_iter().take(n * cols).collect();
    let base: Vec<f32> = (0..n * rows)
        .map(|i| (i % 97) as f32 * 0.125 - 6.0)
        .collect();
    for (&ty, &off) in TYPES.iter().zip(&offsets) {
        let (xb, added) = (gpu.upload(&x), gpu.upload(&base));
        let mut batch = gpu.batch();
        batch.matmul_add(ty, rows, cols, off, (&xb).into(), (&added).into(), n);
        batch.finish();
        // SAFETY: the batch has finished.
        let added = unsafe { added.as_slice() };
        for t in 0..n {
            let at = t * rows..(t + 1) * rows;
            let want = cpu_matvec_of(buf, ty, off, rows, &x[t * cols..(t + 1) * cols]);
            let sum: Vec<f32> = want
                .iter()
                .zip(&base[at.clone()])
                .map(|(w, b)| w + b)
                .collect();
            assert_close(ty, &format!("token {t}"), &added[at], &sum);
        }
    }
}

/// The decode path's variants: a matvec that adds into its output, one that adds a bias, and
/// the gate and up matvecs of a SwiGLU as one kernel (here rows `r` and `r + 1` of one matrix).
#[test]
fn metal_matvec_add_bias_and_swiglu_match_cpu() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let gpu =
        unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
    let x = input(1);
    let base: Vec<f32> = (0..ROWS).map(|r| r as f32 * 0.25 - 4.0).collect();
    for (&ty, &off) in TYPES.iter().zip(&offsets) {
        let want = cpu_matvec(buf, ty, off, &x);
        let sum: Vec<f32> = want.iter().zip(&base).map(|(w, b)| w + b).collect();
        let (xb, bias) = (gpu.upload(&x), gpu.upload(&base));
        let (added, biased, act) = (gpu.upload(&base), gpu.alloc(ROWS), gpu.alloc(ROWS - 1));
        let swiglu = Batch::has_matvec_swiglu(ty);
        let mut b = gpu.batch();
        b.matvec_add(ty, ROWS, COLS, off, (&xb).into(), (&added).into());
        b.matvec_bias(
            ty,
            ROWS,
            COLS,
            off,
            (&xb).into(),
            (&biased).into(),
            (&bias).into(),
        );
        if swiglu {
            let up = off + ty.row_bytes(COLS);
            b.matvec_swiglu(ty, ROWS - 1, COLS, off, up, (&xb).into(), (&act).into());
        }
        b.finish();
        // SAFETY: the batch has finished.
        let (added, biased, act) = unsafe { (added.as_slice(), biased.as_slice(), act.as_slice()) };
        assert_close(ty, "matvec_add", added, &sum);
        assert_close(ty, "matvec_bias", biased, &sum);
        if swiglu {
            let silu: Vec<f32> = (0..ROWS - 1)
                .map(|r| want[r] / (1.0 + (-want[r]).exp()) * want[r + 1])
                .collect();
            assert_close(ty, "matvec_swiglu", act, &silu);
        }
    }
}

/// MoE decode: the fixture's rows as three stacked experts of 12 rows, of which two are chosen.
/// `matvec_id` gives each slot its expert's product (11 rows: an odd count for the two-row
/// kernels), `matvec_swiglu_id` the SwiGLU of a gate and an up stack (the same rows, one down),
/// and `matvec_id_add` adds the slots' products of their own inputs, weighted, into a buffer.
#[test]
fn metal_matvec_id_and_swiglu_id_match_cpu() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let gpu =
        unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
    let (rows, n_expert, chosen) = (11, 3, [2u32, 0]);
    let x = input(1);
    let (xb, ids) = (gpu.upload(&x), gpu.alloc(chosen.len()));
    // SAFETY: nothing is in flight.
    unsafe { ids.write_u32(0, &chosen) };
    for (&ty, &off) in TYPES.iter().zip(&offsets) {
        if !gpu.has_matvec_id(ty) {
            continue;
        }
        let row_bytes = ty.row_bytes(COLS);
        let stride = 12 * row_bytes;
        let want = cpu_matvec(buf, ty, off, &x);
        let (y, act) = (gpu.alloc(2 * 16), gpu.alloc(2 * 16));
        let swiglu = Batch::has_matvec_swiglu(ty);
        let mut b = gpu.batch();
        let (i, xa) = ((&ids).into(), (&xb).into());
        b.matvec_id(
            ty,
            rows,
            COLS,
            off,
            stride,
            n_expert,
            i,
            xa,
            0,
            (&y).into(),
            16,
            2,
        );
        if swiglu {
            let (at, strides) = ([off, off + row_bytes], [stride, stride]);
            b.matvec_swiglu_id(
                ty,
                rows,
                COLS,
                at,
                strides,
                n_expert,
                i,
                xa,
                (&act).into(),
                16,
                2,
            );
        }
        let (x2, wts) = (input(2), [0.5f32, -1.25]);
        let base: Vec<f32> = (0..rows).map(|r| r as f32 * 0.25 - 1.0).collect();
        let (x2b, wt, sum) = (gpu.upload(&x2), gpu.upload(&wts), gpu.upload(&base));
        if swiglu {
            let (x2a, wt, sum) = ((&x2b).into(), (&wt).into(), (&sum).into());
            b.matvec_id_add(
                ty, rows, COLS, off, stride, n_expert, i, wt, x2a, COLS, sum, 2,
            );
        }
        b.finish();
        // SAFETY: the batch has finished.
        let (y, act) = unsafe { (y.as_slice(), act.as_slice()) };
        if swiglu {
            let mut want_sum = base.clone();
            for (slot, &e) in chosen.iter().enumerate() {
                let y = cpu_matvec(buf, ty, off, &x2[slot * COLS..(slot + 1) * COLS]);
                for (r, s) in want_sum.iter_mut().enumerate() {
                    *s += wts[slot] * y[e as usize * 12 + r];
                }
            }
            // SAFETY: the batch has finished.
            assert_close(ty, "matvec_id_add", unsafe { sum.as_slice() }, &want_sum);
        }
        for (slot, &e) in chosen.iter().enumerate() {
            let at = e as usize * 12;
            let label = format!("slot {slot}");
            assert_close(
                ty,
                &label,
                &y[slot * 16..slot * 16 + rows],
                &want[at..at + rows],
            );
            if swiglu {
                let silu: Vec<f32> = (at..at + rows)
                    .map(|r| want[r] / (1.0 + (-want[r]).exp()) * want[r + 1])
                    .collect();
                assert_close(
                    ty,
                    &format!("swiglu {label}"),
                    &act[slot * 16..slot * 16 + rows],
                    &silu,
                );
            }
        }
    }
}

/// From 16384 rows a quantized matvec takes four rows a simdgroup (the output head); the row
/// count here leaves the last simdgroup with three.
#[test]
fn metal_matvec_of_a_tall_matrix_matches_cpu() {
    let (rows, cols) = (16384 + 3, 256);
    let types = [GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::Q6_K];
    let (mut mem, offsets) = fixture_of(rows, cols, &types);
    let buf = mem.bytes();
    let gpu =
        unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
    let x: Vec<f32> = input(1)[..cols].to_vec();
    for (&ty, &off) in types.iter().zip(&offsets) {
        let mut got = vec![0.0; rows];
        gpu.matvec(ty, rows, cols, off, &x, &mut got);
        assert_close(
            ty,
            "tall matvec",
            &got,
            &cpu_matvec_of(buf, ty, off, rows, &x),
        );
    }
}

/// Each matrix its own unit, buffers capped at six pages: the matrices land in several
/// buffers (neighbours sharing a page), and each matvec must bind the right one.
#[test]
fn metal_matvec_across_several_buffers_matches_cpu() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let units: Vec<_> = TYPES
        .iter()
        .zip(&offsets)
        .map(|(ty, &off)| off..off + ty.row_bytes(COLS) * ROWS)
        .collect();
    let spans = rli_core::metal::buffer_spans(&units, 6 * PAGE).unwrap();
    assert!(spans.len() >= 3, "only {} buffers", spans.len());
    let gpu = unsafe { Gpu::new_capped(buf, &units, 6 * PAGE) }.expect("Metal device");
    let x = input(1);
    for (&ty, &off) in TYPES.iter().zip(&offsets) {
        let mut got = vec![0.0; ROWS];
        gpu.matvec(ty, ROWS, COLS, off, &x, &mut got);
        assert_close(
            ty,
            "multi-buffer matvec",
            &got,
            &cpu_matvec(buf, ty, off, &x),
        );
    }
}

/// Wrapping only part of the mapping, starting mid-page: offsets stay file-relative.
#[test]
fn metal_matvec_on_a_partial_span_matches_cpu() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let start = offsets[2];
    assert!(
        start % PAGE != 0 && start > PAGE,
        "span must start mid-page, past page 0"
    );
    let end = offsets[TYPES.len() - 1] + TYPES[TYPES.len() - 1].row_bytes(COLS) * ROWS;
    let gpu = unsafe { Gpu::new(buf, std::slice::from_ref(&(start..end))) }.expect("Metal device");
    let x = input(1);
    for (&ty, &off) in TYPES.iter().zip(&offsets).skip(2) {
        let mut got = vec![0.0; ROWS];
        gpu.matvec(ty, ROWS, COLS, off, &x, &mut got);
        assert_close(
            ty,
            "partial-span matvec",
            &got,
            &cpu_matvec(buf, ty, off, &x),
        );
    }
}

#[test]
#[should_panic(expected = "weights out of range")]
fn metal_matvec_outside_the_span_panics() {
    let (mut mem, offsets) = fixture();
    let buf = mem.bytes();
    let gpu = unsafe { Gpu::new(buf, std::slice::from_ref(&(offsets[2]..buf.len()))) }
        .expect("Metal device");
    let mut got = vec![0.0; ROWS];
    gpu.matvec(TYPES[1], ROWS, COLS, offsets[1], &input(1), &mut got);
}

/// GPU MoE routing against a CPU reference with 128 experts (four per lane), a tie (the lower
/// index wins), with and without renormalization, and the shared expert's sigmoid gate.
#[test]
fn moe_topk_matches_cpu_routing_with_many_experts() {
    use rli_core::metal::At;
    let mut mem = Pages::new(PAGE);
    let gpu = unsafe { Gpu::new(mem.bytes(), std::slice::from_ref(&(0..PAGE))) }.unwrap();
    let (ne, k) = (128, 8);
    let mut seed = 0x9e37_79b9u32;
    let mut logits: Vec<f32> = (0..ne)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 10_000) as f32 / 1000.0 - 5.0
        })
        .collect();
    // A tie for a top place between experts 70 and 101: 70 must win.
    logits[70] = 9.0;
    logits[101] = 9.0;
    let gate = 0.3f32;
    for norm in [false, true] {
        let (lx, sg) = (gpu.upload(&logits), gpu.upload(&[gate]));
        let (ids, w) = (gpu.alloc(k), gpu.alloc(k + 1));
        let mut b = gpu.batch();
        b.moe_topk(
            At(&lx, 0),
            At(&sg, 0),
            At(&ids, 0),
            At(&w, 0),
            ne,
            k,
            norm,
            true,
        );
        b.finish();
        let (got_ids, got_w): (Vec<u32>, Vec<f32>) = unsafe {
            (
                ids.as_slice().iter().map(|v| v.to_bits()).collect(),
                w.as_slice().to_vec(),
            )
        };
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|l| (l - mx).exp()).sum();
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let want_ids: Vec<u32> = order[..k].iter().map(|&e| e as u32).collect();
        let probs: Vec<f32> = order[..k]
            .iter()
            .map(|&e| (logits[e] - mx).exp() / sum)
            .collect();
        let total: f32 = if norm { probs.iter().sum() } else { 1.0 };
        assert_eq!(got_ids, want_ids, "norm={norm}");
        assert_eq!(&got_ids[..2], &[70, 101]);
        for (g, p) in got_w.iter().zip(&probs) {
            assert!(
                (g - p / total).abs() < 1e-6,
                "norm={norm}: {g} vs {}",
                p / total
            );
        }
        let sigmoid = 1.0 / (1.0 + (-gate).exp());
        assert!((got_w[k] - sigmoid).abs() < 1e-6);
    }
}

/// NaN router logits pick no expert; the ids must still index the stack, since the expert
/// kernels read at id * stride with no bounds check.
#[test]
fn moe_topk_with_nan_logits_stays_inside_the_stack() {
    use rli_core::metal::At;
    let mut mem = Pages::new(PAGE);
    let gpu = unsafe { Gpu::new(mem.bytes(), std::slice::from_ref(&(0..PAGE))) }.unwrap();
    let (ne, k) = (64, 4);
    let (lx, sg) = (gpu.upload(&vec![f32::NAN; ne]), gpu.upload(&[0.0]));
    let (ids, w) = (gpu.alloc(k), gpu.alloc(k));
    let mut b = gpu.batch();
    b.moe_topk(
        At(&lx, 0),
        At(&sg, 0),
        At(&ids, 0),
        At(&w, 0),
        ne,
        k,
        true,
        false,
    );
    b.finish();
    let got: Vec<u32> = unsafe { ids.as_slice().iter().map(|v| v.to_bits()).collect() };
    assert!(got.iter().all(|&e| (e as usize) < ne), "{got:?}");
}

/// NVFP4's kernels against the CPU, with the tensor scale they take from `Gpu::set_scale`: a
/// matvec, one adding into its output, one adding a bias, and the matmul tiles (f32 and half;
/// whole 64-row tiles and edge ones) for the token counts that reach each kernel.
#[test]
fn metal_nvfp4_kernels_match_cpu_with_their_tensor_scale() {
    let ty = GgmlType::NVFP4;
    for (rows, cols, scale) in [(ROWS, COLS, 0.37f32), (64 * 2 + 5, 256, 1.0)] {
        let (mut mem, offsets) = fixture_of(rows, cols, &[ty]);
        let buf = mem.bytes();
        let off = offsets[0];
        let mut gpu =
            unsafe { Gpu::new(buf, std::slice::from_ref(&(0..buf.len()))) }.expect("Metal device");
        gpu.set_scale(off, scale);
        let want = |x: &[f32]| -> Vec<f32> {
            cpu_matvec_of(buf, ty, off, rows, x)
                .into_iter()
                .map(|v| v * scale)
                .collect()
        };
        let x: Vec<f32> = input(1).into_iter().take(cols).collect();
        let base: Vec<f32> = (0..rows).map(|r| r as f32 * 0.25 - 4.0).collect();
        let w1 = want(&x);
        let sum: Vec<f32> = w1.iter().zip(&base).map(|(w, b)| w + b).collect();
        let (xb, bias) = (gpu.upload(&x), gpu.upload(&base));
        let (plain, added, biased) = (gpu.alloc(rows), gpu.upload(&base), gpu.alloc(rows));
        let mut b = gpu.batch();
        b.matvec(ty, rows, cols, off, (&xb).into(), (&plain).into());
        b.matvec_add(ty, rows, cols, off, (&xb).into(), (&added).into());
        b.matvec_bias(
            ty,
            rows,
            cols,
            off,
            (&xb).into(),
            (&biased).into(),
            (&bias).into(),
        );
        b.finish();
        // SAFETY: the batch has finished.
        let (plain, added, biased) =
            unsafe { (plain.as_slice(), added.as_slice(), biased.as_slice()) };
        assert_close(ty, "matvec", plain, &w1);
        assert_close(ty, "matvec_add", added, &sum);
        assert_close(ty, "matvec_bias", biased, &sum);
        for (n, half) in [2, 12, 20, 30, 40, 64, 70]
            .into_iter()
            .flat_map(|n| [(n, false), (n, true)])
        {
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
                .collect();
            let mut got = vec![0.0; n * rows];
            gpu.matmul(ty, rows, cols, off, &x, &mut got, n, half);
            let tol = if half { 0.1 } else { 1e-3 };
            for t in 0..n {
                let label = format!("{rows} rows, n={n} half={half} token {t}");
                let w = want(&x[t * cols..(t + 1) * cols]);
                assert_close_to(ty, &label, &got[t * rows..(t + 1) * rows], &w, tol);
            }
        }
    }
}

/// DeepSeek's latent attention kernel against a plain softmax over the cache rows, with queries
/// past the first chunk of positions and a row count that isn't a multiple of 8, over f32 and
/// f16 caches.
#[test]
fn metal_attention_mla_matches_cpu() {
    use rli_core::metal::{At, BatchAttnParams};
    const ROPE: usize = 64;
    const LAT: usize = 512;
    const ROW: usize = ROPE + LAT;
    let (nh, pos, n): (usize, usize, usize) = (16, 300, 13);
    let mut page = Pages::new(PAGE);
    // SAFETY: page-aligned memory that outlives the device; no weights are read.
    let gpu = unsafe { Gpu::new(page.bytes(), &[]) }.expect("Metal device");
    let wave = |i: usize, k: usize| ((i * k) % 997) as f32 / 498.5 - 1.0;
    let rows = (pos + n).next_multiple_of(8);
    let cache: Vec<f32> = (0..rows * ROW).map(|i| wave(i, 31) * 0.5).collect();
    let q: Vec<f32> = (0..n * nh * ROW).map(|i| wave(i, 17)).collect();
    let scale = 1.0 / (192f32).sqrt();
    for half in [false, true] {
        // f16 rounds the cache; the reference sees what the kernel sees.
        let seen: Vec<f32> = if half {
            cache
                .iter()
                .map(|&v| rli_core::half::f16_to_f32(f32_to_f16(v)))
                .collect()
        } else {
            cache.clone()
        };
        let kv = gpu.alloc_kv(rows * ROW, half);
        let (qb, src, out) = (gpu.upload(&q), gpu.upload(&cache), gpu.alloc(n * nh * ROW));
        let mut b = gpu.batch();
        b.store_kv(At(&src, 0), &kv, 0, rows * ROW);
        let p = BatchAttnParams {
            n_head: nh as u32,
            n_kv: 1,
            head_dim: ROW as u32,
            pos: pos as u32,
            kv_dim: ROW as u32,
            scale,
        };
        b.attention_mla(At(&qb, 0), &kv, At(&out, 0), n, &p);
        b.finish();
        // SAFETY: the batch has completed.
        let got = unsafe { out.as_slice() };
        let mut err = 0f32;
        for t in 0..n {
            for h in 0..nh {
                let qh = &q[(t * nh + h) * ROW..][..ROW];
                let mut s: Vec<f32> = (0..=pos + t)
                    .map(|j| {
                        scale
                            * qh.iter()
                                .zip(&seen[j * ROW..])
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                    })
                    .collect();
                let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                s.iter_mut().for_each(|v| *v = (*v - mx).exp());
                let sum: f32 = s.iter().sum();
                for d in 0..LAT {
                    let want: f32 = s
                        .iter()
                        .enumerate()
                        .map(|(j, w)| w * seen[j * ROW + ROPE + d])
                        .sum::<f32>()
                        / sum;
                    err = err.max((got[(t * nh + h) * ROW + ROPE + d] - want).abs());
                }
            }
        }
        // f16 queries and probabilities on the f16 path.
        let tol = if half { 2e-3 } else { 1e-5 };
        assert!(err < tol, "half {half}: max |diff| = {err}");
    }
}

/// Qwen4's sparse attention: block scores, the top blocks (scores clipped at 0 tie, so the
/// lower block must win) and attention over their positions, against the same on the CPU. One
/// query takes several parts merged; a pass of several, more than one chunk of positions each,
/// some of them still attending to every block.
#[test]
fn metal_sparse_attention_matches_cpu() {
    use rli_core::metal::{At, AttnParams, Blocks, attention_part_len};
    let (nh, nkv, hd, ih, di) = (4usize, 2usize, 64usize, 2usize, 32usize);
    let (ratio, keep) = (4usize, 128usize);
    let kv_dim = nkv * hd;
    let mut page = Pages::new(PAGE);
    // SAFETY: page-aligned memory that outlives the device; no weights are read.
    let gpu = unsafe { Gpu::new(page.bytes(), &[]) }.expect("Metal device");
    let wave = |i: usize, k: usize| ((i * k) % 997) as f32 / 498.5 - 1.0;
    for (pos, n) in [(700, 1), (500, 20)] {
        let end = pos + n;
        let nb = end / ratio;
        let rows = end.next_multiple_of(8);
        let k: Vec<f32> = (0..rows * kv_dim).map(|i| wave(i, 31)).collect();
        let v: Vec<f32> = (0..rows * kv_dim).map(|i| wave(i, 53)).collect();
        let q: Vec<f32> = (0..n * nh * hd).map(|i| wave(i, 17)).collect();
        let qi: Vec<f32> = (0..n * ih * di).map(|i| wave(i, 41)).collect();
        let blocks: Vec<f32> = (0..nb * di).map(|i| wave(i, 29)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let blk = Blocks {
            n,
            pos,
            ratio,
            keep,
        };
        // Each query's positions, as the CPU picks them.
        let picked: Vec<Vec<usize>> = (0..n)
            .map(|t| {
                let np = pos + t + 1;
                let nv = np / ratio;
                let qt = &qi[t * ih * di..][..ih * di];
                let score: Vec<f32> = (0..nv)
                    .map(|b| {
                        let kb = &blocks[b * di..][..di];
                        qt.chunks(di)
                            .map(|qh| qh.iter().zip(kb).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                            .sum::<f32>()
                            / (di as f32).sqrt()
                    })
                    .collect();
                let mut order: Vec<usize> = (0..nv).collect();
                order.sort_by(|&x, &y| score[y].total_cmp(&score[x]).then(x.cmp(&y)));
                let mut kept = order[..keep.min(nv)].to_vec();
                kept.sort_unstable();
                let mut ps: Vec<usize> = kept
                    .iter()
                    .flat_map(|b| b * ratio..(b + 1) * ratio)
                    .collect();
                ps.extend(np - np % ratio..np);
                ps
            })
            .collect();
        let skips = |t: usize| picked[t].len() < pos + t + 1;
        assert!(skips(n - 1), "the last query must skip blocks");
        assert!(
            picked.iter().all(|p| p.len() > 256),
            "every query over several chunks"
        );
        for half in [false, true] {
            let round = |x: &[f32]| -> Vec<f32> {
                if half {
                    x.iter()
                        .map(|&v| rli_core::half::f16_to_f32(f32_to_f16(v)))
                        .collect()
                } else {
                    x.to_vec()
                }
            };
            let (ks, vs) = (round(&k), round(&v));
            let (kc, vc) = (
                gpu.alloc_kv(rows * kv_dim, half),
                gpu.alloc_kv(rows * kv_dim, half),
            );
            let (kb, vb) = (gpu.upload(&k), gpu.upload(&v));
            let (qb, qib, bb) = (gpu.upload(&q), gpu.upload(&qi), gpu.upload(&blocks));
            let (scores, sel) = (gpu.alloc(n * nb), gpu.alloc(n * keep));
            let part = gpu.alloc(attention_part_len(nh, hd, pos + 1));
            let out = gpu.alloc(n * nh * hd);
            let mut b = gpu.batch();
            b.store_kv(At(&kb, 0), &kc, 0, rows * kv_dim);
            b.store_kv(At(&vb, 0), &vc, 0, rows * kv_dim);
            b.index_scores(At(&qib, 0), &bb, &scores, blk, ih, di);
            b.index_topk(&scores, &sel, blk);
            let p = AttnParams {
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                n_pos: 0,
                kv_dim: kv_dim as u32,
                scale,
            };
            b.attention_sparse(At(&qb, 0), &kc, &vc, At(&out, 0), &part, &sel, &p, blk);
            b.finish();
            // SAFETY: the batch has completed.
            let got = unsafe { out.as_slice() };
            let mut err = 0f32;
            for (t, ps) in picked.iter().enumerate() {
                for h in 0..nh {
                    let at = (h / (nh / nkv)) * hd;
                    let qh = &q[(t * nh + h) * hd..][..hd];
                    let mut s: Vec<f32> = ps
                        .iter()
                        .map(|&j| {
                            let kr = &ks[j * kv_dim + at..][..hd];
                            scale * qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>()
                        })
                        .collect();
                    let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    s.iter_mut().for_each(|x| *x = (*x - mx).exp());
                    let sum: f32 = s.iter().sum();
                    for d in 0..hd {
                        let want: f32 = ps
                            .iter()
                            .zip(&s)
                            .map(|(&j, w)| w * vs[j * kv_dim + at + d])
                            .sum::<f32>()
                            / sum;
                        err = err.max((got[(t * nh + h) * hd + d] - want).abs());
                    }
                }
            }
            assert!(
                err < 1e-5,
                "pos {pos} n {n} half {half}: max |diff| = {err}"
            );
        }
    }
}

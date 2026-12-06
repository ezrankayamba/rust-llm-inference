//! SIMD f32 dot products, also against f16 weights. NEON is architecturally guaranteed on
//! aarch64; on x86_64 AVX2+FMA+F16C is detected at runtime. Every path has the scalar version as
//! its fallback and test reference.

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; lengths checked above.
        unsafe { dot_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; lengths checked above.
            unsafe { x86::dot_avx2(a, b) }
        } else {
            dot_scalar(a, b)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_scalar(a, b)
    }
}

/// The dot products of 4 rows `w` with 3 vectors `x`, all of one length: `[row][vector]`. Each
/// loaded value serves 3 or 4 products, where a dot at a time loads two per product.
#[inline]
pub fn dot_4x3(w: [&[f32]; 4], x: [&[f32]; 3]) -> [[f32; 3]; 4] {
    let n = x[0].len();
    assert!(w.iter().chain(&x).all(|v| v.len() == n));
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; lengths checked above.
        unsafe { dot_4x3_neon(w, x) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; lengths checked above.
            unsafe { x86::dot_4x3_avx2(w, x) }
        } else {
            dot_4x3_scalar(w, x)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_4x3_scalar(w, x)
    }
}

/// Dot product of BF16 weights (`2 * x.len()` little-endian bytes) with `x`, each weight widened
/// in a register: through `dequantize_row` 64 at a time it was 8% of Qwen4-35B-A3B's CPU decode.
#[inline]
pub fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
    assert_eq!(w.len(), 2 * x.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; lengths checked above.
        unsafe { dot_bf16_neon(w, x) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; lengths checked above.
            unsafe { x86::dot_bf16_avx2(w, x) }
        } else {
            dot_bf16_scalar(w, x)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_bf16_scalar(w, x)
    }
}

fn bf16(c: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(c) as u32) << 16)
}

pub fn dot_bf16_scalar(w: &[u8], x: &[f32]) -> f32 {
    w.as_chunks::<2>()
        .0
        .iter()
        .zip(x)
        .map(|(&c, x)| bf16(c) * x)
        .sum()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_neon(w: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let (pw, px) = (w.as_ptr() as *const u16, x.as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    // SAFETY: every load stays within `n` elements, which `w` (as halves) and `x` share.
    unsafe {
        while i + 16 <= n {
            for h in 0..2 {
                let v = vld1q_u16(pw.add(i + 8 * h));
                let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(v)));
                let hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(v));
                acc[2 * h] = vfmaq_f32(acc[2 * h], lo, vld1q_f32(px.add(i + 8 * h)));
                acc[2 * h + 1] = vfmaq_f32(acc[2 * h + 1], hi, vld1q_f32(px.add(i + 8 * h + 4)));
            }
            i += 16;
        }
        let s = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
        vaddvq_f32(s) + dot_bf16_scalar(&w[2 * i..], &x[i..])
    }
}

pub fn dot_4x3_scalar(w: [&[f32]; 4], x: [&[f32]; 3]) -> [[f32; 3]; 4] {
    w.map(|w| x.map(|x| dot_scalar(w, x)))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_4x3_neon(w: [&[f32]; 4], x: [&[f32]; 3]) -> [[f32; 3]; 4] {
    use std::arch::aarch64::*;
    let n = x[0].len();
    let k = n / 4 * 4;
    let mut acc = [[vdupq_n_f32(0.0); 3]; 4];
    let mut i = 0;
    while i < k {
        // SAFETY: i + 4 <= n, the length of every slice.
        let xv = x.map(|x| unsafe { vld1q_f32(x.as_ptr().add(i)) });
        for r in 0..4 {
            let wv = unsafe { vld1q_f32(w[r].as_ptr().add(i)) };
            for t in 0..3 {
                acc[r][t] = vfmaq_f32(acc[r][t], wv, xv[t]);
            }
        }
        i += 4;
    }
    let mut out = [[0.0; 3]; 4];
    for r in 0..4 {
        for t in 0..3 {
            out[r][t] = vaddvq_f32(acc[r][t]) + dot_scalar(&w[r][k..], &x[t][k..]);
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    // SAFETY: every load stays within `n`, which both slices share.
    unsafe {
        while i + 16 <= n {
            for (k, slot) in acc.iter_mut().enumerate() {
                let off = i + 4 * k;
                *slot = vfmaq_f32(*slot, vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off)));
            }
            i += 16;
        }
        while i + 4 <= n {
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut s = vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        ));
        while i < n {
            s += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        s
    }
}

/// `Σ w·x` with `w` as little-endian IEEE halves (`2 * x.len()` bytes).
#[inline]
pub fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    assert_eq!(w.len(), 2 * x.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; lengths checked above.
        unsafe { dot_f16_neon(w, x) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; lengths checked above.
            unsafe { x86::dot_f16_avx2(w, x) }
        } else {
            dot_f16_scalar(w, x)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_f16_scalar(w, x)
    }
}

pub fn dot_f16_scalar(w: &[u8], x: &[f32]) -> f32 {
    w.as_chunks::<2>()
        .0
        .iter()
        .zip(x)
        .map(|(h, &v)| crate::half::f16_to_f32(u16::from_le_bytes(*h)) * v)
        .sum()
}

/// Eight halves to two f32 vectors with `fcvtl`/`fcvtl2` (base AArch64; Rust's f16 vector
/// intrinsics are not stable yet).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn widen(
    h: std::arch::aarch64::uint16x8_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    let (lo, hi);
    // SAFETY: register-only conversions.
    unsafe {
        std::arch::asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            h = in(vreg) h,
            // `out`, not `lateout`: `h` is still read after `lo` is written.
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

/// Whether row `last`, `row_bytes` long at byte `last * stride`, ends within `rows`. Checked:
/// in release builds a wrapped product would pass a plain comparison.
fn rows_fit(rows: &[u8], last: usize, stride: usize, row_bytes: usize) -> bool {
    last.checked_mul(stride)
        .and_then(|o| o.checked_add(row_bytes))
        .is_some_and(|end| end <= rows.len())
}

/// `out[t] = x · row_t`, row `t` being `x.len()` little-endian halves at byte `t * stride` of
/// `rows` (attention's scores against cached keys). Each equals [`dot_f16`] of that row exactly;
/// one call for all rows saves a dispatch per row that cost more than a 64-128 element dot.
pub fn dot_f16_rows(x: &[f32], rows: &[u8], stride: usize, out: &mut [f32]) {
    if let Some(last) = out.len().checked_sub(1) {
        assert!(rows_fit(rows, last, stride, 2 * x.len()), "rows too short");
    }
    let row = |t: usize| {
        // SAFETY: checked above: row `t < out.len()` ends within `rows`.
        unsafe { rows.get_unchecked(t * stride..t * stride + 2 * x.len()) }
    };
    #[cfg(target_arch = "aarch64")]
    for (t, o) in out.iter_mut().enumerate() {
        // SAFETY: NEON is mandatory on aarch64; the row holds `x.len()` halves.
        *o = unsafe { dot_f16_neon(row(t), x) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; bounds checked above.
            unsafe { x86::dot_f16_rows_avx2(x, rows, stride, out) }
        } else {
            for (t, o) in out.iter_mut().enumerate() {
                *o = dot_f16_scalar(row(t), x);
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (t, o) in out.iter_mut().enumerate() {
        *o = dot_f16_scalar(row(t), x);
    }
}

/// The f16 dot, converting eight halves per step and fusing them into the multiply-adds.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_f16_neon(w: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let (pw, px) = (w.as_ptr() as *const u16, x.as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    // SAFETY: every load stays within `n` elements, which `w` (as halves) and `x` share. `w`
    // may be only byte-aligned: `vld1q_u16` doesn't require alignment, and the scalar tail
    // reads unaligned.
    unsafe {
        while i + 16 <= n {
            let (a, b) = widen(vld1q_u16(pw.add(i)));
            let (c, d) = widen(vld1q_u16(pw.add(i + 8)));
            acc[0] = vfmaq_f32(acc[0], a, vld1q_f32(px.add(i)));
            acc[1] = vfmaq_f32(acc[1], b, vld1q_f32(px.add(i + 4)));
            acc[2] = vfmaq_f32(acc[2], c, vld1q_f32(px.add(i + 8)));
            acc[3] = vfmaq_f32(acc[3], d, vld1q_f32(px.add(i + 12)));
            i += 16;
        }
        let mut s = vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        ));
        while i < n {
            s += crate::half::f16_to_f32(pw.add(i).read_unaligned()) * *px.add(i);
            i += 1;
        }
        s
    }
}

/// `y += a * w` with `w` as little-endian IEEE halves (`2 * y.len()` bytes).
#[inline]
pub fn axpy_f16(y: &mut [f32], a: f32, w: &[u8]) {
    assert_eq!(w.len(), 2 * y.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; lengths checked above.
        unsafe { axpy_f16_neon(y, a, w) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; lengths checked above.
            unsafe { x86::axpy_f16_avx2(y, a, w) }
        } else {
            axpy_f16_scalar(y, a, w)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        axpy_f16_scalar(y, a, w)
    }
}

pub fn axpy_f16_scalar(y: &mut [f32], a: f32, w: &[u8]) {
    for (o, h) in y.iter_mut().zip(w.as_chunks::<2>().0) {
        *o += a * crate::half::f16_to_f32(u16::from_le_bytes(*h));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_f16_neon(y: &mut [f32], a: f32, w: &[u8]) {
    use std::arch::aarch64::*;
    let n = y.len();
    let (pw, py) = (w.as_ptr() as *const u16, y.as_mut_ptr());
    let mut i = 0;
    // SAFETY: every access stays within `n` elements, which `w` (as halves) and `y` share. `w`
    // may be only byte-aligned: `vld1q_u16` doesn't require alignment, and the scalar tail
    // reads unaligned.
    unsafe {
        while i + 8 <= n {
            let (lo, hi) = widen(vld1q_u16(pw.add(i)));
            vst1q_f32(py.add(i), vfmaq_n_f32(vld1q_f32(py.add(i)), lo, a));
            vst1q_f32(py.add(i + 4), vfmaq_n_f32(vld1q_f32(py.add(i + 4)), hi, a));
            i += 8;
        }
        while i < n {
            *py.add(i) += a * crate::half::f16_to_f32(pw.add(i).read_unaligned());
            i += 1;
        }
    }
}

/// `out = Σ_t w[t] · row_t`, row `t` being `out.len()` little-endian halves at byte `t * stride`
/// of `rows` (attention's weighted sum of cached values). Bit-identical to zeroing `out` and
/// calling [`axpy_f16`] per row, but the SIMD paths keep the outputs in registers across all rows
/// instead of loading and storing them for each one.
pub fn weighted_rows_f16(out: &mut [f32], w: &[f32], rows: &[u8], stride: usize) {
    if let Some(last) = w.len().checked_sub(1) {
        assert!(
            rows_fit(rows, last, stride, 2 * out.len()),
            "rows too short"
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; bounds checked above.
        unsafe { weighted_rows_f16_neon(out, w, rows, stride) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::has_avx2() {
            // SAFETY: CPU support verified at runtime; bounds checked above.
            unsafe { x86::weighted_rows_f16_avx2(out, w, rows, stride) }
        } else {
            weighted_rows_f16_scalar(out, w, rows, stride)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        weighted_rows_f16_scalar(out, w, rows, stride)
    }
}

pub fn weighted_rows_f16_scalar(out: &mut [f32], w: &[f32], rows: &[u8], stride: usize) {
    out.fill(0.0);
    for (t, &a) in w.iter().enumerate() {
        axpy_f16_scalar(out, a, &rows[t * stride..t * stride + 2 * out.len()]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn weighted_rows_f16_neon(out: &mut [f32], w: &[f32], rows: &[u8], stride: usize) {
    use std::arch::aarch64::*;
    /// Columns `c..c + 4 * N` over every row, accumulated in `N` registers.
    #[inline(always)]
    unsafe fn cols<const N: usize>(
        out: *mut f32,
        w: &[f32],
        rows: *const u8,
        stride: usize,
        c: usize,
    ) {
        // SAFETY: the caller checked that every row holds these columns.
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); N];
            for (t, &a) in w.iter().enumerate() {
                let r = rows.add(t * stride + 2 * c) as *const u16;
                for j in 0..N / 2 {
                    let (lo, hi) = widen(vld1q_u16(r.add(8 * j)));
                    acc[2 * j] = vfmaq_n_f32(acc[2 * j], lo, a);
                    acc[2 * j + 1] = vfmaq_n_f32(acc[2 * j + 1], hi, a);
                }
            }
            for (j, v) in acc.iter().enumerate() {
                vst1q_f32(out.add(c + 4 * j), *v);
            }
        }
    }
    let n = out.len();
    let (po, pr) = (out.as_mut_ptr(), rows.as_ptr());
    let mut c = 0;
    // SAFETY: `weighted_rows_f16` checked the bounds; `rows` may be only byte-aligned, and the
    // loads are unaligned-safe.
    unsafe {
        while c + 32 <= n {
            cols::<8>(po, w, pr, stride, c);
            c += 32;
        }
        while c + 8 <= n {
            cols::<2>(po, w, pr, stride, c);
            c += 8;
        }
        for i in c..n {
            let mut s = 0.0;
            for (t, &a) in w.iter().enumerate() {
                s += a * crate::half::f16_to_f32(
                    (pr.add(t * stride + 2 * i) as *const u16).read_unaligned(),
                );
            }
            *po.add(i) = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    /// Every CPU with AVX2 has FMA and F16C too, so all the x86 kernels share one check.
    pub fn has_avx2() -> bool {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        })
    }

    /// AVX-VNNI: VNNI's `vpdpbusd` on 256-bit vectors, on top of [`has_avx2`] (Alder Lake and
    /// later Core CPUs, which have no AVX-512). `RLI_AVX_VNNI=0` turns it off.
    pub fn has_avx_vnni() -> bool {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| {
            has_avx2()
                && is_x86_feature_detected!("avxvnni")
                && std::env::var_os("RLI_AVX_VNNI").is_none_or(|v| v != "0")
        })
    }

    /// AVX-512 with VNNI's `vpdpbusd`, on top of [`has_avx2`] (Ice Lake and Zen 4 onwards).
    pub fn has_avx512_vnni() -> bool {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| {
            has_avx2()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vnni")
        })
    }

    /// Intel AMX int8 tiles (Sapphire Rapids onwards), on top of [`has_avx512_vnni`], and usable:
    /// Linux hands a process the tile state only when asked. `RLI_AMX=0` turns the tile kernel
    /// off (it gives the AVX-512 one's results exactly, 5% sooner on a Xeon 6975P-C).
    pub fn has_amx() -> bool {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| {
            // CPUID 7.0 EDX: AMX-TILE is bit 24, AMX-INT8 bit 25.
            has_avx512_vnni()
                && std::env::var_os("RLI_AMX").is_none_or(|v| v != "0")
                && __cpuid_count(7, 0).edx >> 24 & 3 == 3
                && tile_permission()
        })
    }

    /// `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`: without it the first tile
    /// instruction is a SIGILL. The grant is for the whole process.
    #[cfg(target_os = "linux")]
    fn tile_permission() -> bool {
        let ret: i64;
        // SAFETY: a system call that takes two integers and touches no memory of ours; the
        // kernel clobbers rcx and r11.
        unsafe {
            std::arch::asm!(
                "syscall",
                inlateout("rax") 158i64 => ret,
                // As u64: an untyped literal is an i32, which leaves the upper half undefined.
                in("rdi") 0x1023u64,
                in("rsi") 18u64,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret == 0
    }

    #[cfg(not(target_os = "linux"))]
    fn tile_permission() -> bool {
        false
    }

    /// Whether rows should be prefetched ahead of the one-row kernel: Intel CPUs only. Measured
    /// on Xeon 6973P-C and 6975P-C (Granite Rapids), where decode over weights larger than the
    /// cache ran 1.7-1.8x faster with it; on EPYC 9V74 and 9V45 (Zen 4) it was 3-18% slower.
    pub fn prefetch_rows() -> bool {
        static INTEL: OnceLock<bool> = OnceLock::new();
        *INTEL.get_or_init(|| {
            let id = __cpuid(0);
            // "GenuineIntel", in the order the registers hold it.
            (id.ebx, id.edx, id.ecx) == (0x756e_6547, 0x4965_6e69, 0x6c65_746e)
        })
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub fn hsum(v: __m256) -> f32 {
        let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
    }

    /// [`super::dot_bf16`]: each 8 weights widened to f32 by a zero extension and a shift.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_bf16_avx2(w: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let (pw, px) = (w.as_ptr(), x.as_ptr());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let widen = |p: *const u8| {
            // SAFETY: the caller's loop bound keeps 16 bytes readable at `p`.
            let v = unsafe { _mm_loadu_si128(p.cast()) };
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v)))
        };
        let mut i = 0;
        // SAFETY: every load stays within `n` elements, which `w` (as halves) and `x` share.
        unsafe {
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(widen(pw.add(2 * i)), _mm256_loadu_ps(px.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    widen(pw.add(2 * i + 16)),
                    _mm256_loadu_ps(px.add(i + 8)),
                    acc1,
                );
                i += 16;
            }
        }
        hsum(_mm256_add_ps(acc0, acc1)) + super::dot_bf16_scalar(&w[2 * i..], &x[i..])
    }

    /// [`super::dot_4x3`]: 12 sums in registers, 3 vectors and a row's 8 values at a time
    /// (16 registers in all).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_4x3_avx2(w: [&[f32]; 4], x: [&[f32]; 3]) -> [[f32; 3]; 4] {
        let n = x[0].len();
        let k = n / 8 * 8;
        let mut acc = [[_mm256_setzero_ps(); 3]; 4];
        let mut i = 0;
        while i < k {
            // SAFETY: i + 8 <= n, the length of every slice.
            let xv = x.map(|x| unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) });
            for r in 0..4 {
                let wv = unsafe { _mm256_loadu_ps(w[r].as_ptr().add(i)) };
                for t in 0..3 {
                    acc[r][t] = _mm256_fmadd_ps(wv, xv[t], acc[r][t]);
                }
            }
            i += 8;
        }
        let mut out = [[0.0; 3]; 4];
        for r in 0..4 {
            for t in 0..3 {
                out[r][t] = hsum(acc[r][t]) + super::dot_scalar(&w[r][k..], &x[t][k..]);
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: every load stays within `n`, which both slices share.
        unsafe {
            while i + 16 <= n {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    acc1,
                );
                i += 16;
            }
            let mut s = hsum(_mm256_add_ps(acc0, acc1));
            while i < n {
                s += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            s
        }
    }

    /// Eight halves at `p`, which may be only byte-aligned, as f32s.
    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn load_halves(p: *const u16) -> __m256 {
        // SAFETY: the caller guarantees eight readable halves; the load is unaligned-safe.
        _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p.cast()) })
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    pub unsafe fn dot_f16_avx2(w: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let (pw, px) = (w.as_ptr() as *const u16, x.as_ptr());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: every load stays within `n` elements, which `w` (as halves) and `x` share.
        unsafe {
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(load_halves(pw.add(i)), _mm256_loadu_ps(px.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    load_halves(pw.add(i + 8)),
                    _mm256_loadu_ps(px.add(i + 8)),
                    acc1,
                );
                i += 16;
            }
            let mut s = hsum(_mm256_add_ps(acc0, acc1));
            while i < n {
                s += crate::half::f16_to_f32(pw.add(i).read_unaligned()) * *px.add(i);
                i += 1;
            }
            s
        }
    }

    /// [`super::dot_f16_rows`], with the per-row dot inlined.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_rows_avx2(x: &[f32], rows: &[u8], stride: usize, out: &mut [f32]) {
        for (t, o) in out.iter_mut().enumerate() {
            // SAFETY: the caller checked that row `t` ends within `rows`.
            *o = unsafe {
                dot_f16_avx2(rows.get_unchecked(t * stride..t * stride + 2 * x.len()), x)
            };
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn axpy_f16_avx2(y: &mut [f32], a: f32, w: &[u8]) {
        let n = y.len();
        let (pw, py) = (w.as_ptr() as *const u16, y.as_mut_ptr());
        let va = _mm256_set1_ps(a);
        let mut i = 0;
        // SAFETY: every access stays within `n` elements, which `w` (as halves) and `y` share.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_fmadd_ps(load_halves(pw.add(i)), va, _mm256_loadu_ps(py.add(i)));
                _mm256_storeu_ps(py.add(i), v);
                i += 8;
            }
            while i < n {
                *py.add(i) += a * crate::half::f16_to_f32(pw.add(i).read_unaligned());
                i += 1;
            }
        }
    }

    /// Columns `c..c + 8 * N` over every row, accumulated in `N` registers.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn weighted_cols<const N: usize>(
        out: *mut f32,
        w: &[f32],
        rows: *const u8,
        stride: usize,
        c: usize,
    ) {
        // SAFETY: the caller checked that every row holds these columns.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            for (t, &a) in w.iter().enumerate() {
                let r = rows.add(t * stride + 2 * c) as *const u16;
                let va = _mm256_set1_ps(a);
                for (j, slot) in acc.iter_mut().enumerate() {
                    *slot = _mm256_fmadd_ps(load_halves(r.add(8 * j)), va, *slot);
                }
            }
            for (j, v) in acc.iter().enumerate() {
                _mm256_storeu_ps(out.add(c + 8 * j), *v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn weighted_rows_f16_avx2(out: &mut [f32], w: &[f32], rows: &[u8], stride: usize) {
        let n = out.len();
        let (po, pr) = (out.as_mut_ptr(), rows.as_ptr());
        let mut c = 0;
        // SAFETY: `weighted_rows_f16` checked the bounds.
        unsafe {
            while c + 64 <= n {
                weighted_cols::<8>(po, w, pr, stride, c);
                c += 64;
            }
            while c + 8 <= n {
                weighted_cols::<1>(po, w, pr, stride, c);
                c += 8;
            }
            for i in c..n {
                let mut s = 0.0;
                for (t, &a) in w.iter().enumerate() {
                    s += a * crate::half::f16_to_f32(
                        (pr.add(t * stride + 2 * i) as *const u16).read_unaligned(),
                    );
                }
                *po.add(i) = s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    #[test]
    fn dot_bf16_matches_scalar_for_all_tail_lengths() {
        let mut rng = Rng::new(10);
        for n in (0..40).chain([256, 1000]) {
            let w: Vec<u8> = rng
                .vec(n)
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let x = rng.vec(n);
            let (got, want) = (dot_bf16(&w, &x), dot_bf16_scalar(&w, &x));
            assert!(
                (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "n={n}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn dot_4x3_matches_scalar_for_all_tail_lengths() {
        let mut rng = Rng::new(9);
        for n in (0..40).chain([256, 1000]) {
            let v: Vec<Vec<f32>> = (0..7).map(|_| rng.vec(n)).collect();
            let w = [&v[0][..], &v[1], &v[2], &v[3]];
            let x = [&v[4][..], &v[5], &v[6]];
            let (got, want) = (dot_4x3(w, x), dot_4x3_scalar(w, x));
            for (g, e) in got.iter().flatten().zip(want.iter().flatten()) {
                assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "n={n}: {g} vs {e}");
            }
        }
    }

    #[test]
    fn dot_f16_matches_scalar_for_all_tail_lengths() {
        let mut rng = Rng::new(8);
        // Long rows too: many 16-wide iterations, where a register clash in the conversion
        // shows up (one did, as `lateout` let `lo` overwrite the input).
        for n in (0..70).chain([512, 1000]) {
            let w: Vec<u8> = rng
                .vec(n)
                .iter()
                .flat_map(|&v| crate::half::f32_to_f16(v).to_le_bytes())
                .collect();
            let x = rng.vec(n);
            let (fast, slow) = (dot_f16(&w, &x), dot_f16_scalar(&w, &x));
            assert!(
                (fast - slow).abs() <= 1e-4 * (1.0 + slow.abs()),
                "n={n} {fast} vs {slow}"
            );
        }
    }

    #[test]
    fn axpy_f16_matches_scalar_for_all_tail_lengths() {
        let mut rng = Rng::new(9);
        for n in (0..40).chain([128, 1000]) {
            let w: Vec<u8> = rng
                .vec(n)
                .iter()
                .flat_map(|&v| crate::half::f32_to_f16(v).to_le_bytes())
                .collect();
            let y0 = rng.vec(n);
            let (mut fast, mut slow) = (y0.clone(), y0);
            axpy_f16(&mut fast, 0.37, &w);
            axpy_f16_scalar(&mut slow, 0.37, &w);
            for (f, s) in fast.iter().zip(&slow) {
                assert!((f - s).abs() <= 1e-6 * (1.0 + s.abs()), "n={n} {f} vs {s}");
            }
        }
    }

    #[test]
    fn dot_f16_rows_equals_per_row_dot_exactly() {
        let mut rng = Rng::new(12);
        for (n, rows) in [
            (0, 3),
            (5, 0),
            (7, 4),
            (16, 9),
            (64, 300),
            (128, 17),
            (70, 5),
        ] {
            let stride = 2 * n + 6; // rows padded apart, as K/V heads are inside a cache row
            let bytes: Vec<u8> = rng
                .vec(rows * stride / 2 + n)
                .iter()
                .flat_map(|&v| crate::half::f32_to_f16(v).to_le_bytes())
                .collect();
            let x = rng.vec(n);
            let mut got = vec![1.0; rows];
            dot_f16_rows(&x, &bytes, stride, &mut got);
            let want: Vec<f32> = (0..rows)
                .map(|t| dot_f16(&bytes[t * stride..t * stride + 2 * n], &x))
                .collect();
            assert_eq!(got, want, "n={n} rows={rows}");
        }
    }

    #[test]
    fn weighted_rows_f16_equals_per_row_axpy_exactly() {
        let mut rng = Rng::new(11);
        for (n, rows) in [
            (0, 3),
            (5, 0),
            (7, 4),
            (8, 9),
            (40, 33),
            (64, 300),
            (128, 17),
            (70, 5),
        ] {
            let stride = 2 * n + 6; // rows padded apart, as K/V heads are inside a cache row
            let bytes: Vec<u8> = rng
                .vec(rows * stride / 2 + n)
                .iter()
                .flat_map(|&v| crate::half::f32_to_f16(v).to_le_bytes())
                .collect();
            let w = rng.vec(rows);
            let mut got = vec![1.0; n];
            weighted_rows_f16(&mut got, &w, &bytes, stride);
            let mut want = vec![0.0; n];
            for (t, &a) in w.iter().enumerate() {
                axpy_f16(&mut want, a, &bytes[t * stride..t * stride + 2 * n]);
            }
            assert_eq!(got, want, "n={n} rows={rows}");
        }
    }

    #[test]
    fn dot_matches_scalar_for_all_tail_lengths() {
        let mut rng = Rng::new(7);
        for n in 0..70 {
            let a = rng.vec(n);
            let b = rng.vec(n);
            let (fast, slow) = (dot(&a, &b), dot_scalar(&a, &b));
            assert!(
                (fast - slow).abs() <= 1e-4 * (1.0 + slow.abs()),
                "n={n} {fast} vs {slow}"
            );
        }
    }

    /// `last * stride` wraps here in release builds; a plain comparison let this through.
    #[test]
    #[should_panic(expected = "rows too short")]
    fn dot_f16_rows_rejects_a_stride_that_overflows() {
        let stride = usize::MAX / 3 + 1;
        // 3 * stride wraps to 2, so the last row "ends" at byte 4 of 4.
        dot_f16_rows(&[1.0], &[0; 4], stride, &mut [0.0; 4]);
    }
}

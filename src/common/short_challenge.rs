//! Short ternary challenge sampler for the ring `R`: `Z[X]/(X^N + 1)`, or
//! `Z[X]/(X^N - X^{N/2} + 1)` of conductor `3N = 288` for the trinomial family.
//!
//! Each challenge has a fixed weight and operator norm bounded by a rejection
//! threshold, TAU and T_OP_NORM_BOUND by default. The operator norm is the canonical one, the
//! largest `|c(zeta^k)|` over the primitive roots `zeta^k` of the ring's conductor `f`
//! (`f = 2N`, `k` odd; `f = 288`, `k` coprime to 288). For a sparse `c = sum_k eps_k * X^{p_k}`,
//!
//! ```text
//! c(zeta^u) = sum_k eps_k * T[(u * p_k) mod f]
//! ```
//!
//! with `T[m] = exp(2*pi*i*m/f)`. The hot path uses this directly via a length-`f`
//! phase LUT instead of a full FFT. `c` is real, so `u` and `f - u` give conjugate values and
//! half of the units, `N/2` of them, are evaluated: `u = 2j + 1 < N` for `X^N + 1`, and the units
//! below 144 for conductor 288.

use crate::common::config::{DEGREE, MOD_Q};
use crate::common::hash::HashWrapper;
use crate::common::ring_arithmetic::{Representation, RingElement};
use num::Complex;
use std::sync::LazyLock;

include!(concat!(env!("OUT_DIR"), "/challenge.rs"));

const N: usize = DEGREE;
#[cfg(not(rokoko_family = "trinomial"))]
const LOG_N: usize = N.trailing_zeros() as usize;
/// The conductor `f` of the ring, the length of the phase table.
#[cfg(not(rokoko_family = "trinomial"))]
const PHASE_LEN: usize = 2 * N;
#[cfg(rokoko_family = "trinomial")]
const PHASE_LEN: usize = 3 * N;
#[cfg(not(rokoko_family = "trinomial"))]
const PHASE_MASK: usize = PHASE_LEN - 1;

/// The units of `Z/288` below 144, in increasing order: the exponents `u` of the primitive 288th
/// roots `zeta^u` the operator norm is taken over, one of each conjugate pair `{u, 288 - u}`.
#[cfg(rokoko_family = "trinomial")]
const UNITS: [usize; N / 2] = {
    let mut units = [0; N / 2];
    let (mut u, mut count) = (0, 0);
    while u < PHASE_LEN / 2 {
        if u % 2 == 1 && u % 3 != 0 {
            units[count] = u;
            count += 1;
        }
        u += 1;
    }
    // phi(288) / 2 = N / 2 of them.
    assert!(count == N / 2);
    units
};

#[cfg(not(rokoko_family = "trinomial"))]
static PRE_TWIST: LazyLock<[Complex<f64>; N]> = LazyLock::new(|| {
    let mut arr = [Complex::new(0.0, 0.0); N];
    for j in 0..N {
        let angle = std::f64::consts::PI * (j as f64) / (N as f64);
        arr[j] = Complex::new(angle.cos(), angle.sin());
    }
    arr
});

/// The angle `2 pi m / f` of `T[m]`.
#[cfg(not(rokoko_family = "trinomial"))]
fn phase_angle(m: usize) -> f64 {
    std::f64::consts::PI * (m as f64) / (N as f64)
}
#[cfg(rokoko_family = "trinomial")]
fn phase_angle(m: usize) -> f64 {
    2.0 * std::f64::consts::PI * (m as f64) / (PHASE_LEN as f64)
}

static PHASE_RE: LazyLock<[f64; PHASE_LEN]> = LazyLock::new(|| {
    let mut arr = [0.0f64; PHASE_LEN];
    for m in 0..PHASE_LEN {
        let angle = phase_angle(m);
        arr[m] = angle.cos();
    }
    arr
});
static PHASE_IM: LazyLock<[f64; PHASE_LEN]> = LazyLock::new(|| {
    let mut arr = [0.0f64; PHASE_LEN];
    for m in 0..PHASE_LEN {
        let angle = phase_angle(m);
        arr[m] = angle.sin();
    }
    arr
});

#[cfg(not(rokoko_family = "trinomial"))]
static BIT_REVERSE: LazyLock<[usize; N]> = LazyLock::new(|| {
    let mut arr = [0usize; N];
    for i in 0..N {
        let mut x = i;
        let mut r = 0usize;
        for _ in 0..LOG_N {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        arr[i] = r;
    }
    arr
});

#[cfg(not(rokoko_family = "trinomial"))]
fn fft_in_place(a: &mut [Complex<f64>; N]) {
    let br = &*BIT_REVERSE;
    for i in 0..N {
        let j = br[i];
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= N {
        let half = len / 2;
        let theta = 2.0 * std::f64::consts::PI / (len as f64);
        let w_step = Complex::new(theta.cos(), theta.sin());
        let mut start = 0usize;
        while start < N {
            let mut w = Complex::new(1.0_f64, 0.0_f64);
            for j in 0..half {
                let t = w * a[start + half + j];
                let u = a[start + j];
                a[start + j] = u + t;
                a[start + half + j] = u - t;
                w *= w_step;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[cfg(not(rokoko_family = "trinomial"))]
pub fn op_norm(c: &[i8; N]) -> f64 {
    let pt = &*PRE_TWIST;
    let mut a = [Complex::new(0.0, 0.0); N];
    for j in 0..N {
        if c[j] != 0 {
            let s = c[j] as f64;
            a[j] = pt[j] * s;
        }
    }
    fft_in_place(&mut a);
    let mut max_sq = 0.0f64;
    for k in 0..(N / 2) {
        let m = a[k].norm_sqr();
        if m > max_sq {
            max_sq = m;
        }
    }
    max_sq.sqrt()
}

/// Length of the radix-2 transforms of the trinomial [`op_norm`]: `zeta^18` is a primitive
/// `FFT_LEN`-th root of unity.
#[cfg(rokoko_family = "trinomial")]
const FFT_LEN: usize = PHASE_LEN / 18;
#[cfg(rokoko_family = "trinomial")]
const _: () = assert!(FFT_LEN.is_power_of_two() && 18 * FFT_LEN == PHASE_LEN);

/// `a[j] <- sum_u a[u] exp(2 pi i j u / FFT_LEN)`, radix 2.
#[cfg(rokoko_family = "trinomial")]
fn fft_in_place(a: &mut [Complex<f64>; FFT_LEN]) {
    let bits = FFT_LEN.trailing_zeros();
    for i in 0..FFT_LEN {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= FFT_LEN {
        let half = len / 2;
        let theta = 2.0 * std::f64::consts::PI / (len as f64);
        let w_step = Complex::new(theta.cos(), theta.sin());
        let mut start = 0usize;
        while start < FFT_LEN {
            let mut w = Complex::new(1.0_f64, 0.0_f64);
            for j in 0..half {
                let t = w * a[start + half + j];
                let u = a[start + j];
                a[start + j] = u + t;
                a[start + half + j] = u - t;
                w *= w_step;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// The canonical operator norm of `c`, its largest absolute value over the primitive 288th
/// roots, by radix-2 FFTs. The units of `Z/288` are the `18 j + r` with `r` a unit of `Z/18` and
/// `j < FFT_LEN`, and
///
/// ```text
/// c(zeta^{18 j + r}) = sum_{u < FFT_LEN} a_r[u] * exp(2 pi i j u / FFT_LEN),
/// a_r[u] = sum_{m = u mod FFT_LEN} c_m * zeta^{r m}:
/// ```
///
/// one transform of the coefficients twisted by `zeta^{r m}` and folded modulo `FFT_LEN` per
/// residue `r`. The residues `r` and `18 - r` give conjugate values, so `r` in `{1, 7, 13}`
/// covers all six.
#[cfg(rokoko_family = "trinomial")]
pub fn op_norm(c: &[i8; N]) -> f64 {
    let (phase_re, phase_im) = (&*PHASE_RE, &*PHASE_IM);
    let mut max_sq = 0.0f64;
    for r in [1, 7, 13] {
        let mut a = [Complex::new(0.0, 0.0); FFT_LEN];
        for m in 0..N {
            if c[m] != 0 {
                let idx = (r * m) % PHASE_LEN;
                a[m % FFT_LEN] += Complex::new(phase_re[idx], phase_im[idx]) * (c[m] as f64);
            }
        }
        fft_in_place(&mut a);
        for value in a {
            max_sq = max_sq.max(value.norm_sqr());
        }
    }
    max_sq.sqrt()
}

#[inline(always)]
pub fn op_norm_sq_sparse<const W: usize>(positions: &[u8; W], signs: &[i8; W]) -> f64 {
    let in_range = positions.iter().all(|&p| (p as usize) < N);
    assert!(in_range, "position out of range");
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        return op_norm_sq_sparse_avx512(positions, signs);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    op_norm_sq_sparse_scalar(positions, signs)
}

#[cfg(not(rokoko_family = "trinomial"))]
pub fn op_norm_sq_sparse_scalar<const W: usize>(positions: &[u8; W], signs: &[i8; W]) -> f64 {
    let phase_re: &[f64; PHASE_LEN] = &PHASE_RE;
    let phase_im: &[f64; PHASE_LEN] = &PHASE_IM;

    let mut v_re = [0.0f64; N / 2];
    let mut v_im = [0.0f64; N / 2];

    for k in 0..W {
        let p = positions[k] as usize;
        let s = signs[k] as f64;
        let step = (2 * p) & PHASE_MASK;
        let mut idx = p & PHASE_MASK;
        for j in 0..(N / 2) {
            let pr = unsafe { *phase_re.get_unchecked(idx) };
            let pi = unsafe { *phase_im.get_unchecked(idx) };
            v_re[j] += s * pr;
            v_im[j] += s * pi;
            idx = (idx + step) & PHASE_MASK;
        }
    }

    let mut max_sq = 0.0f64;
    for j in 0..(N / 2) {
        let m = v_re[j] * v_re[j] + v_im[j] * v_im[j];
        if m > max_sq {
            max_sq = m;
        }
    }
    max_sq
}

/// The squared operator norm of the sparse `c = sum_k signs[k] X^{positions[k]}` over the
/// primitive 288th roots: each nonzero adds its row of [`PHASE_ROWS`], the phases at the units
/// below 144.
#[cfg(rokoko_family = "trinomial")]
pub fn op_norm_sq_sparse_scalar<const W: usize>(positions: &[u8; W], signs: &[i8; W]) -> f64 {
    let rows: &[f64] = &PHASE_ROWS;

    let mut v_re = [0.0f64; N / 2];
    let mut v_im = [0.0f64; N / 2];

    for k in 0..W {
        let s = signs[k] as f64;
        let row = &rows[N * positions[k] as usize..][..N];
        let (row_re, row_im) = row.split_at(N / 2);
        for j in 0..(N / 2) {
            v_re[j] += s * row_re[j];
            v_im[j] += s * row_im[j];
        }
    }

    let mut max_sq = 0.0f64;
    for j in 0..(N / 2) {
        let m = v_re[j] * v_re[j] + v_im[j] * v_im[j];
        if m > max_sq {
            max_sq = m;
        }
    }
    max_sq
}

/// Row `p` holds `T[p u_j mod f]` for the `N/2` evaluated units `u_j`, real parts then imaginary
/// parts: `u_j = 2j + 1` for `X^N + 1`, the phases [`op_norm_sq_sparse_scalar`] steps through
/// for a nonzero at position `p`, and `u_j = UNITS[j]` for conductor 288.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx512f"),
    rokoko_family = "trinomial"
))]
static PHASE_ROWS: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let mut rows = vec![0.0f64; N * N];
    for (p, row) in rows.chunks_exact_mut(N).enumerate() {
        for j in 0..N / 2 {
            #[cfg(not(rokoko_family = "trinomial"))]
            let idx = (p * (2 * j + 1)) & PHASE_MASK;
            #[cfg(rokoko_family = "trinomial")]
            let idx = (p * UNITS[j]) % PHASE_LEN;
            row[j] = PHASE_RE[idx];
            row[N / 2 + j] = PHASE_IM[idx];
        }
    }
    rows
});

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
unsafe fn op_norm_sq_sparse_avx512<const W: usize>(positions: &[u8; W], signs: &[i8; W]) -> f64 {
    use std::arch::x86_64::*;

    const NUM_BATCHES: usize = N / 16;
    const _: () = assert!(N % 16 == 0 && NUM_BATCHES * 2 <= 32);

    let rows = PHASE_ROWS.as_ptr();

    let mut vr = [_mm512_setzero_pd(); NUM_BATCHES];
    let mut vi = [_mm512_setzero_pd(); NUM_BATCHES];

    for k in 0..W {
        let s_v = _mm512_set1_pd(signs[k] as f64);
        let row = rows.add(N * positions[k] as usize);
        for b in 0..NUM_BATCHES {
            let pre = _mm512_loadu_pd(row.add(8 * b));
            let pim = _mm512_loadu_pd(row.add(N / 2 + 8 * b));
            vr[b] = _mm512_fmadd_pd(s_v, pre, vr[b]);
            vi[b] = _mm512_fmadd_pd(s_v, pim, vi[b]);
        }
    }

    let mut mm = _mm512_fmadd_pd(vr[0], vr[0], _mm512_mul_pd(vi[0], vi[0]));
    for b in 1..NUM_BATCHES {
        let m = _mm512_fmadd_pd(vr[b], vr[b], _mm512_mul_pd(vi[b], vi[b]));
        mm = _mm512_max_pd(mm, m);
    }
    _mm512_reduce_max_pd(mm)
}

#[cfg(not(rokoko_family = "trinomial"))]
pub fn op_norm_direct(c: &[i8; N]) -> f64 {
    let mut max_sq = 0.0f64;
    let two_n = 2 * N;
    for j in (1..two_n).step_by(2) {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for k in 0..N {
            if c[k] == 0 {
                continue;
            }
            let angle = std::f64::consts::PI * (j as f64) * (k as f64) / (N as f64);
            let s = c[k] as f64;
            re += s * angle.cos();
            im += s * angle.sin();
        }
        let m = re * re + im * im;
        if m > max_sq {
            max_sq = m;
        }
    }
    max_sq.sqrt()
}

/// The canonical operator norm of `c` from its definition: the largest `|c(zeta^k)|` over every
/// `k` coprime to 288, `zeta = exp(2 pi i / 288)`.
#[cfg(rokoko_family = "trinomial")]
pub fn op_norm_direct(c: &[i8; N]) -> f64 {
    let coprime = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a == 1
    };
    let mut max_sq = 0.0f64;
    for k in (1..PHASE_LEN).filter(|&k| coprime(k, PHASE_LEN)) {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for m in 0..N {
            if c[m] == 0 {
                continue;
            }
            let angle = 2.0 * std::f64::consts::PI * ((k * m) as f64) / (PHASE_LEN as f64);
            let s = c[m] as f64;
            re += s * angle.cos();
            im += s * angle.sin();
        }
        let m = re * re + im * im;
        if m > max_sq {
            max_sq = m;
        }
    }
    max_sq.sqrt()
}

pub const ATTEMPT_LABEL: &[u8] = b"short-ternary-challenge-attempt";
const ATTEMPT_BUF_LEN: usize = 128;

const _: () = assert!(N <= 256, "Fisher-Yates uses one byte per index sample");

#[allow(unused_assignments)]
fn sample_attempt<const W: usize>(hasher: &mut HashWrapper, label: &[u8]) -> ([u8; W], [i8; W]) {
    let mut buf = [0u8; ATTEMPT_BUF_LEN];
    hasher.fill_from_xof(label, &mut buf);
    let mut idx: usize = 0;

    macro_rules! next_byte {
        () => {{
            if idx >= ATTEMPT_BUF_LEN {
                hasher.fill_from_xof(label, &mut buf);
                idx = 0;
            }
            let b = buf[idx];
            idx += 1;
            b
        }};
    }

    let mut perm: [u8; N] = std::array::from_fn(|i| i as u8);
    for i in 0..W {
        let range = (N - i) as u32;
        let cutoff: u32 = 256 - (256 % range);
        let r = loop {
            let b = next_byte!() as u32;
            if b < cutoff {
                break b;
            }
        };
        let j = i + (r % range) as usize;
        perm.swap(i, j);
    }

    let mut positions = [0u8; W];
    let mut signs = [0i8; W];
    let mut sign_byte = 0u8;
    for i in 0..W {
        if i % 8 == 0 {
            sign_byte = next_byte!();
        }
        positions[i] = perm[i];
        let bit = (sign_byte >> (i % 8)) & 1;
        signs[i] = if bit == 1 { 1 } else { -1 };
    }
    (positions, signs)
}

pub fn sample_fixed_weight_challenge<const W: usize>(
    hasher: &mut HashWrapper,
    op_norm_bound: f64,
    label: &[u8],
) -> ([i8; N], usize) {
    assert!(0 < W && W <= N);
    let bound_sq = op_norm_bound * op_norm_bound;
    let mut attempts: usize = 0;
    loop {
        attempts += 1;
        let (positions, signs) = sample_attempt::<W>(hasher, label);
        if op_norm_sq_sparse(&positions, &signs) <= bound_sq {
            let mut c = [0i8; N];
            for i in 0..W {
                c[positions[i] as usize] = signs[i];
            }
            return (c, attempts);
        }
    }
}

pub fn sample_fixed_weight_challenge_into<const W: usize>(
    hasher: &mut HashWrapper,
    op_norm_bound: f64,
    label: &[u8],
    output: &mut RingElement,
) -> usize {
    let (c, attempts) = sample_fixed_weight_challenge::<W>(hasher, op_norm_bound, label);
    output.representation = Representation::Coefficients;
    for j in 0..N {
        output.v[j] = match c[j] {
            -1 => MOD_Q - 1,
            0 => 0,
            1 => 1,
            _ => unreachable!(),
        };
    }
    output.to_representation(Representation::IncompleteNTT);
    attempts
}

pub fn sample_short_challenge(hasher: &mut HashWrapper) -> ([i8; N], usize) {
    sample_fixed_weight_challenge::<TAU>(hasher, T_OP_NORM_BOUND, ATTEMPT_LABEL)
}

pub fn sample_short_challenge_into(hasher: &mut HashWrapper, output: &mut RingElement) -> usize {
    sample_fixed_weight_challenge_into::<TAU>(hasher, T_OP_NORM_BOUND, ATTEMPT_LABEL, output)
}

pub fn repetition_rate() -> f64 {
    let mut hasher = HashWrapper::new();
    let mut total_attempts: usize = 0;
    let trials = 10_000;
    for _ in 0..trials {
        let (_, attempts) = sample_short_challenge(&mut hasher);
        total_attempts += attempts;
    }
    (total_attempts as f64) / (trials as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_op_norm_rejects_positions_past_the_degree() {
        if N > u8::MAX as usize {
            return;
        }
        let mut positions = [0u8; TAU];
        positions[TAU - 1] = N as u8;
        let run = || op_norm_sq_sparse(&positions, &[1i8; TAU]);
        assert!(std::panic::catch_unwind(run).is_err());
    }

    fn weight(c: &[i8; N]) -> usize {
        c.iter().filter(|&&x| x != 0).count()
    }

    fn fixed_test_vector() -> ([u8; TAU], [i8; TAU]) {
        let mut positions = [0u8; TAU];
        let mut signs = [0i8; TAU];
        for i in 0..TAU {
            positions[i] = ((i * 13 + 1) % N) as u8;
            signs[i] = if i % 3 == 0 { -1 } else { 1 };
        }
        (positions, signs)
    }

    #[test]
    fn fft_op_norm_matches_direct_on_fixed_vector() {
        let (positions, signs) = fixed_test_vector();
        let mut c = [0i8; N];
        for i in 0..TAU {
            c[positions[i] as usize] = signs[i];
        }
        let fft = op_norm(&c);
        let direct = op_norm_direct(&c);
        assert!(
            (fft - direct).abs() < 1e-10,
            "fft={} direct={}",
            fft,
            direct
        );
    }

    #[test]
    fn sparse_op_norm_matches_dense_fft() {
        let mut hasher = HashWrapper::new();
        let top: [u8; TAU] = std::array::from_fn(|i| (N - 1 - i) as u8);
        for attempt in 0..2_000 {
            let (positions, signs) = match attempt {
                0 => fixed_test_vector(),
                1 => (top, [1i8; TAU]),
                2 => (top, [-1i8; TAU]),
                _ => sample_attempt::<TAU>(&mut hasher, b"sparse-vs-dense"),
            };
            let mut c = [0i8; N];
            for i in 0..TAU {
                c[positions[i] as usize] += signs[i];
            }
            let dense = op_norm(&c);
            let sparse = op_norm_sq_sparse(&positions, &signs).sqrt();
            assert!(
                (dense - sparse).abs() < 1e-10,
                "dense={dense} sparse={sparse}"
            );
        }
    }

    /// The operator norm against values computed outside this crate, from the definition
    /// `max |c(zeta^k)|` over the `k` coprime to 288: four weight-40 elements of
    /// `Z[X]/(X^96 - X^48 + 1)`. The same elements have norms 17.28, 37.21, 13.56 and 27.78 over
    /// the odd 192nd roots, the roots of `X^96 + 1`.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn op_norm_matches_the_reference_at_the_288th_roots() {
        const W: usize = 40;
        let stride_13: [(usize, i8); W] =
            std::array::from_fn(|i| ((13 * i + 1) % N, if i % 3 == 0 { -1 } else { 1 }));
        let low_run: [(usize, i8); W] = std::array::from_fn(|i| (i, 1));
        let stride_37: [(usize, i8); W] = std::array::from_fn(|i| {
            let sign = if (0xB5_3C_A9_66_D1u64 >> i) & 1 == 1 {
                1
            } else {
                -1
            };
            ((37 * i + 11) % N, sign)
        });
        let coupled: [(usize, i8); W] = std::array::from_fn(|i| (i % 20 + 48 * (i / 20), 1));
        for (name, element, expected) in [
            ("stride 13", stride_13, 22.523449956687486),
            ("low run", low_run, 38.743556740983976),
            ("stride 37", stride_37, 14.11014473379416),
            ("coupled halves", coupled, 34.36755259261666),
        ] {
            let positions: [u8; W] = std::array::from_fn(|i| element[i].0 as u8);
            let signs: [i8; W] = std::array::from_fn(|i| element[i].1);
            let mut c = [0i8; N];
            for (position, sign) in element {
                assert_eq!(c[position], 0, "{name}: positions are distinct");
                c[position] = sign;
            }
            for (path, norm) in [
                ("fft", op_norm(&c)),
                ("direct", op_norm_direct(&c)),
                ("sparse", op_norm_sq_sparse(&positions, &signs).sqrt()),
                (
                    "sparse scalar",
                    op_norm_sq_sparse_scalar(&positions, &signs).sqrt(),
                ),
            ] {
                assert!(
                    (norm - expected).abs() < 1e-9,
                    "{name}, {path}: {norm} instead of {expected}"
                );
            }
        }
    }

    /// The sampler of `rings/goldilocks_k5.toml`, fixed weight 40 and bound 12.4 at the 288th
    /// roots (proposal, section 2.4), takes about 3.05 attempts per challenge, which leaves
    /// `C(96, 40) 2^40 / 3.05 = 2^128.86` challenges after rejection. The spec's figures come from
    /// 10^8 attempts, of which 32.811% are at most 12.4 (3.0477 attempts per challenge). The
    /// number of attempts for `n` challenges at acceptance rate `p` has mean `n / p` and variance
    /// `n (1 - p) / p^2`, a standard deviation of 0.0177 attempts per challenge for the 20000
    /// drawn here: the window is five of them wide on each side. Over the same 10^8 attempts a
    /// bound of 12.3 takes 3.3075 attempts per challenge and one of 12.5 takes 2.8227, each more
    /// than eight of its own standard deviations outside the window. The challenges are drawn at
    /// the weight and the bound of the spec, so the window is a test of the spec's constants.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn weight_40_bound_12_4_takes_about_3_05_attempts() {
        let accepted = 20_000;
        let mut hasher = HashWrapper::new();
        let mut attempts = 0;
        for _ in 0..accepted {
            let (c, tries) =
                sample_fixed_weight_challenge::<TAU>(&mut hasher, T_OP_NORM_BOUND, b"rate");
            assert_eq!(weight(&c), 40);
            assert!(op_norm_direct(&c) <= 12.4 + 1e-9);
            attempts += tries;
        }
        let per_challenge = attempts as f64 / accepted as f64;
        assert!(
            (2.96..=3.136).contains(&per_challenge),
            "{per_challenge} attempts per challenge at weight {TAU} and bound {T_OP_NORM_BOUND}"
        );
    }

    /// Every position is equally likely to carry a nonzero: over 20000 attempts, each position's
    /// count stays within six binomial standard deviations of `attempts * TAU / N`. Reducing the
    /// index bytes modulo the range without rejecting the top of the byte range moves some counts
    /// by more than ten.
    #[test]
    fn positions_are_uniform() {
        let attempts = 20_000;
        let mut hasher = HashWrapper::new();
        let mut counts = [0u32; N];
        for _ in 0..attempts {
            let (positions, _) = sample_attempt::<TAU>(&mut hasher, b"uniform-positions");
            for position in positions {
                counts[position as usize] += 1;
            }
        }
        let rate = TAU as f64 / N as f64;
        let mean = attempts as f64 * rate;
        let deviation = (attempts as f64 * rate * (1.0 - rate)).sqrt();
        for (position, &count) in counts.iter().enumerate() {
            let z = (count as f64 - mean) / deviation;
            assert!(
                z.abs() <= 6.0,
                "position {position}: {count} of {attempts}, z = {z}"
            );
        }
    }

    #[test]
    fn samples_have_correct_weight_and_op_norm() {
        let mut hasher = HashWrapper::new();
        for _ in 0..10_000 {
            let (c, _) = sample_short_challenge(&mut hasher);
            assert_eq!(weight(&c), TAU);
            for &x in &c {
                assert!(x == -1 || x == 0 || x == 1);
            }
            let n = op_norm(&c);
            assert!(n <= T_OP_NORM_BOUND, "op_norm {} > {}", n, T_OP_NORM_BOUND);
        }
    }

    #[test]
    fn parametrized_samples_have_correct_weight_and_op_norm() {
        const W: usize = 23;
        const BOUND: f64 = 8.357;
        let label = b"parametrized-challenge-test";
        let mut hasher = HashWrapper::new();
        let mut total_attempts = 0usize;
        for _ in 0..1_000 {
            let (c, attempts) = sample_fixed_weight_challenge::<W>(&mut hasher, BOUND, label);
            total_attempts += attempts;
            assert_eq!(weight(&c), W);
            for &x in &c {
                assert!(x == -1 || x == 0 || x == 1);
            }
            let n = op_norm(&c);
            assert!(n <= BOUND, "op_norm {} > {}", n, BOUND);
        }
        assert!(total_attempts > 1_000);
    }

    #[test]
    fn parametrized_sampling_is_deterministic_and_label_separated() {
        const W: usize = 23;
        const BOUND: f64 = 8.357;
        let mut h1 = HashWrapper::new();
        let mut h2 = HashWrapper::new();
        let mut h3 = HashWrapper::new();
        for _ in 0..20 {
            let (c1, _) = sample_fixed_weight_challenge::<W>(&mut h1, BOUND, b"label-a");
            let (c2, _) = sample_fixed_weight_challenge::<W>(&mut h2, BOUND, b"label-a");
            let (c3, _) = sample_fixed_weight_challenge::<W>(&mut h3, BOUND, b"label-b");
            assert_eq!(c1, c2);
            assert_ne!(c1, c3);
        }
        assert_eq!(h1.sample_bytes(64), h2.sample_bytes(64));
    }

    #[test]
    fn full_weight_bound_accepts_first_attempt() {
        const W: usize = 21;
        let mut hasher = HashWrapper::new();
        for _ in 0..100 {
            let (c, attempts) = sample_fixed_weight_challenge::<W>(&mut hasher, W as f64, b"t");
            assert_eq!(attempts, 1);
            assert_eq!(weight(&c), W);
        }
    }

    #[test]
    fn sampling_is_deterministic_and_post_state_matches() {
        let mut h1 = HashWrapper::new();
        let mut h2 = HashWrapper::new();
        for _ in 0..20 {
            let (c1, _) = sample_short_challenge(&mut h1);
            let (c2, _) = sample_short_challenge(&mut h2);
            assert_eq!(c1, c2);
        }
        assert_eq!(h1.sample_bytes(64), h2.sample_bytes(64));
    }

    #[test]
    fn challenge_stream_fingerprint() {
        let mut hasher = HashWrapper::new();
        let mut digest = blake3::Hasher::new();
        for _ in 0..100 {
            let (c, _) = sample_short_challenge(&mut hasher);
            let bytes: [u8; N] = std::array::from_fn(|i| c[i] as u8);
            digest.update(&bytes);
        }
        let actual = digest.finalize().to_hex().to_string();
        assert_eq!(
            actual, EXPECTED_FINGERPRINT,
            "challenge stream changed; update EXPECTED_FINGERPRINT if intentional"
        );
    }

    #[cfg(not(rokoko_family = "trinomial"))]
    const EXPECTED_FINGERPRINT: &str =
        "5670da5c3578390a8e449b8d42526135dcdb708c95054a31c5767281218c42b1";

    /// The stream of `rings/goldilocks_k5.toml`: 40 nonzero coefficients, kept when the largest
    /// absolute value over the primitive 288th roots is at most 12.4. It moves with either
    /// parameter, with the position and sign draws, and with any accept or reject decision.
    #[cfg(rokoko_family = "trinomial")]
    const EXPECTED_FINGERPRINT: &str =
        "78e6e3cdfaba21dc77181aaf45b93dd5800c235bee6e025d60ca493ba45ff331";

    #[test]
    fn ring_output_encoding_is_consistent() {
        let mut hasher = HashWrapper::new();
        let mut elem = RingElement::new(Representation::Coefficients);
        let _ = sample_short_challenge_into(&mut hasher, &mut elem);
        assert_eq!(elem.representation, Representation::IncompleteNTT);
        elem.to_representation(Representation::Coefficients);
        let mut nonzero = 0;
        for &v in &elem.v {
            assert!(v == 0 || v == 1 || v == MOD_Q - 1);
            if v != 0 {
                nonzero += 1;
            }
        }
        assert_eq!(nonzero, TAU);
    }
}

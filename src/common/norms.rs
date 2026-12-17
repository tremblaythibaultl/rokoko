use crate::common::{
    config::{RingFamily, MOD_Q, RING_FAMILY},
    ring_arithmetic::RingElement,
    short_challenge::T_OP_NORM_BOUND,
};

/// Whether a norm over its bound rejects the proof. `soft-norms`, which `calibration` turns on,
/// only reports it. A crate depending on rokoko reads this rather than its own features: Cargo
/// unifies features across the build, so another crate may have turned `soft-norms` on here.
pub const NORMS_ENFORCED: bool = !cfg!(feature = "soft-norms");

macro_rules! maybe_assert {
    ($cond:expr $(,)?) => {
        if NORMS_ENFORCED {
            assert!($cond);
        } else if !($cond) {
            eprintln!("Assertion failed: {}", stringify!($cond));
        }
    };
    ($cond:expr, $($arg:tt)+) => {
        if NORMS_ENFORCED {
            assert!($cond, $($arg)+);
        } else if !($cond) {
            eprintln!(
                "Assertion failed: {} | {}",
                stringify!($cond),
                format_args!($($arg)+)
            );
        }
    };
}


pub fn inf_norm(vec: &[RingElement]) -> u64 {
    vec.iter()
        .map(|el| {
            let mut el_cloned = el.clone();
            el_cloned.from_incomplete_ntt_to_strided_coefficients();
            el_cloned
                .v
                .map(|x| x)
                .iter()
                .map(|&x| {
                    if x > MOD_Q / 2 {
                        MOD_Q - x as u64
                    } else {
                        x as u64
                    }
                })
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

/// Adds the squared centered coefficients to `sum`, reporting `false` if the sum leaves `u128`.
///
/// A centered coefficient is up to `MOD_Q / 2`, so a single square already exceeds `u64` once the
/// coefficient passes `2^32`, and the sum of many smaller ones exceeds it too. Both callers turn
/// a `false` here into an infinite norm, so a vector too large to measure is rejected by every
/// bound rather than accepted on a wrapped value.
fn accumulate_squares(sum: &mut u128, coefficients: &[u64]) -> bool {
    for &x in coefficients {
        let centered = (if x > MOD_Q / 2 { MOD_Q - x } else { x }) as u128;
        match sum.checked_add(centered * centered) {
            Some(next) => *sum = next,
            None => return false,
        }
    }
    true
}

pub fn l2_norm(vec: &[RingElement]) -> f64 {
    let mut sum = 0u128;
    for el in vec {
        let mut el_cloned = el.clone();
        el_cloned.from_incomplete_ntt_to_strided_coefficients();
        if !accumulate_squares(&mut sum, &el_cloned.v) {
            return f64::INFINITY;
        }
    }
    (sum as f64).sqrt()
}

pub fn l2_norm_coeffs(vec: &[RingElement]) -> f64 {
    let mut sum = 0u128;
    for el in vec {
        if !accumulate_squares(&mut sum, &el.v) {
            return f64::INFINITY;
        }
    }
    (sum as f64).sqrt()
}

pub fn assert_norm_bounded(label: &str, value: f64, bound: f64) {
    tracing::debug!("L2 norm of {label}: {value} (bound {bound})");
    #[cfg(feature = "calibration")]
    calibration::record(label, value, bound);
    maybe_assert!(
        value <= bound,
        "L2 norm of {label} = {value} exceeds the registered bound {bound}"
    );
}

// Norm accounting across the ring families.
//
// A norm bound of a config (`norm_bound`, `most_inner_norm_bound`, `projection_norm_bound`,
// `witness_norm_bound`) is a bound `B` on a coefficient norm: the Euclidean norm of the centred
// coefficients of the ring elements. The verifier sees the folded witness and the projection image
// of the last rounds in the clear and measures that norm directly (`l2_norm_coeffs`). A norm claim
// `v = <w, conj(w)>` of a sumcheck or intermediate round is read through the trace instead,
// `Tr(v) / phi` (`RingElement::trace_over_degree`), which is the squared canonical norm of `w` over
// the degree `phi`. For `X^N + 1` the two agree, `Tr(w conj(w)) / N = |w|^2`, and every factor
// below is 1. For the trinomial family `X^{2n} - X^n + 1`, of conductor `f = 9 * 2^k` and degree
// `phi = 2n = 3 * 2^k`,
//
//     Tr(w conj(w)) / phi = |w|^2 + <w_lo, w_hi>,    w = w_lo + X^n w_hi,
//
// which lies between `|w|^2 / 2` (at `w_hi = -w_lo`) and `3 |w|^2 / 2` (at `w_hi = w_lo`). With
// `fhat = f / 2 = 144` and `rad(f) = 6` for `f = 288`, these ends are `f / (rad(f) phi) = 1/2` and
// `fhat / phi = 3/2`. The helpers below carry the two constants through the norm chain:
//
// - the verifier accepts `Tr(v) / phi <= (fhat / phi) B^2`, so that an honest `w` with
//   `|w| <= B` passes whatever the coupling of its halves (`exact_norm_bound`);
// - a `w` that passes has `|w|^2 <= 2 Tr(v) / phi <= (fhat rad(f) / f) B^2 = 3 B^2`
//   (`extracted_norm_bound`);
// - the trace is read modulo `q`, and it is the integer above only below the modulus
//   (`exact_norm_does_not_wrap`);
// - multiplication by a fold challenge `c` stretches a coefficient norm by at most
//   `sqrt(fhat rad(f) / f)` times the canonical operator norm the sampler bounds
//   (`expansion_factor`).

/// `fhat / phi`, the largest `Tr(x conj(x)) / (phi |x|^2)`: 1 for `X^N + 1`, and `144 / 96` for
/// conductor 288 (it is `3/2` for every conductor `9 * 2^k`, `k >= 1`).
pub const TRACE_NORM_FACTOR: f64 = match RING_FAMILY {
    RingFamily::PowerOfTwo => 1.0,
    RingFamily::Trinomial => 1.5,
};

/// `fhat rad(f) / f`, the largest ratio between two values of `Tr(x conj(x)) / (phi |x|^2)`, which
/// is the squared condition number of the coefficient-to-canonical map: 1 for `X^N + 1`, and
/// `144 * 6 / 288 = 3` for conductor 288.
pub const EXTRACTION_NORM_FACTOR: f64 = match RING_FAMILY {
    RingFamily::PowerOfTwo => 1.0,
    RingFamily::Trinomial => 3.0,
};

/// The bound on `sqrt(Tr(v) / phi)` the verifier holds a norm claim `v = <w, conj(w)>` to, for a
/// config bound `bound` on the coefficient norm of `w`: `sqrt(fhat / phi) * bound`.
///
/// `Tr(w conj(w)) / phi <= (fhat / phi) |w|^2`, with equality at `w_hi = w_lo`, so the factor is
/// what an honest `w` of norm `bound` needs. On the power-of-two rings it is the bound itself.
#[inline(always)]
pub fn exact_norm_bound(bound: f64) -> f64 {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => bound,
        RingFamily::Trinomial => TRACE_NORM_FACTOR.sqrt() * bound,
    }
}

/// The verifier's check of a norm claim `v = <w, conj(w)>`, from `trace_over_degree = Tr(v) / phi
/// mod q` as `RingElement::trace_over_degree` reads it: `Tr(v) / phi <= (fhat / phi) bound^2`,
/// compared as square roots.
///
/// The residue is taken in `[0, q)` and is not centred, so a negative trace reads as a value
/// near `q` and is refused. A trace past the modulus is another matter: it reads as its residue,
/// which can be small (see [`exact_norm_does_not_wrap`]).
///
/// Under `calibration` this records `sqrt(Tr(v) / phi)` against the bound it is held to,
/// `exact_norm_bound(bound)`.
#[inline(always)]
pub fn assert_exact_norm_bounded(label: &str, trace_over_degree: u64, bound: f64) {
    assert_norm_bounded(
        label,
        (trace_over_degree as f64).sqrt(),
        exact_norm_bound(bound),
    );
}

/// A bound on the coefficient norm of any `w` whose norm claim the verifier accepts under the
/// config bound `bound`: `sqrt(fhat rad(f) / f) * bound`, which is `sqrt(3) * bound` for the
/// trinomial family and `bound` on the power-of-two rings.
///
/// The check is `Tr(w conj(w)) / phi <= (fhat / phi) bound^2`, and
/// `|w|^2 <= (rad(f) phi / f) Tr(w conj(w)) / phi = 2 Tr(w conj(w)) / phi` for every `w`, with
/// equality at `w_hi = -w_lo`. So this, and not `bound`, is the norm a round hands to the next
/// one and to the SIS estimate. It does not compound: each round decomposes afresh and has its own
/// claim.
///
/// The inequality holds coefficient by coefficient pair, `a^2 + b^2 <= 2 (a^2 + a b + b^2)`, so it
/// bounds any subset of the coefficients of `w` whatever the others are. That covers the fine
/// projection image a sumcheck round commits: 256 of the `3 * 96` coefficients of a block's image
/// are rows of the projection and the last 32 are padding, which no relation constrains there. A
/// prover can lower the claim with the padding (a padding coefficient `b = -a / 2` against the
/// coefficient `a` half an element below it brings `a^2` down to `3 a^2 / 4`), but not below half
/// of the squared norm of the 256 rows.
#[inline(always)]
pub fn extracted_norm_bound(bound: f64) -> f64 {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => bound,
        RingFamily::Trinomial => EXTRACTION_NORM_FACTOR.sqrt() * bound,
    }
}

/// The expansion factor `gamma` of a fold challenge: `|c x| <= gamma |x|` in the coefficient norm
/// for every challenge `c` the sampler returns.
///
/// The sampler bounds the canonical operator norm, `max_k |c(zeta^k)| <= T_OP_NORM_BOUND`, under
/// which multiplication by `c` is diagonal. For `X^N + 1` the coefficient and canonical norms
/// differ by the constant `sqrt(N)`, so the bound of the sampler is the expansion factor. For the
/// trinomial family the coefficient-to-canonical map has singular values between
/// `sqrt(phi / 2)` and `sqrt(3 phi / 2)`, and going through it costs their ratio:
/// `gamma = sqrt(fhat rad(f) / f) * T_OP_NORM_BOUND = sqrt(3) * T_OP_NORM_BOUND`. The bound of the
/// ring spec enters as it is, so a recalibrated `op_norm_bound` moves `gamma` with it.
#[inline(always)]
pub fn expansion_factor() -> f64 {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => T_OP_NORM_BOUND,
        RingFamily::Trinomial => EXTRACTION_NORM_FACTOR.sqrt() * T_OP_NORM_BOUND,
    }
}

/// The no-wrap condition of the exact norm check: whether a witness `w` known beforehand to have
/// `|w|^2 <= squared_norm_bound` (the `r' beta'^2` of the extraction analysis, which comes from
/// the projection) has a norm claim whose trace the verifier reads without reduction modulo `q`,
///
/// ```text
/// (fhat / phi) * squared_norm_bound <= q / 2,
/// ```
///
/// that is `squared_norm_bound < q / 2` for `X^N + 1` and `1.5 * squared_norm_bound <= q / 2` for
/// the trinomial family. `q` is an odd prime, so no integer `|w|^2` meets either with equality:
/// the strict comparison of the first and the weak one of the second are the same condition.
///
/// The verifier holds the residue `Tr(v) / phi mod q` of a claim `v = <w, conj(w)> mod q` to its
/// bound. That says something about `w` only if the residue is the integer `Tr(w conj(w)) / phi`
/// itself, which takes two facts: that this is an integer, and that it is below `q`.
///
/// **Lemma.** Let `f = 9 * 2^k` with `k >= 1`, `zeta` a primitive `f`-th root of unity,
/// `phi = phi(f) = 3 * 2^k`, and `x = sum_{i < phi} x_i zeta^i` with integers `x_i`. Then
///
/// ```text
/// Tr(x conj(x)) = phi * (sum_{i < phi} x_i^2 + sum_{i < phi/2} x_i x_{i + phi/2}),
/// ```
///
/// and in particular `Tr(x conj(x))` is a multiple of `phi`.
///
/// *Proof.* `x conj(x) = sum_{i,j} x_i x_j zeta^{i-j}`, so
/// `Tr(x conj(x)) = sum_{i,j} x_i x_j Tr(zeta^d)` with `d = i - j` and `-phi < d < phi`. A root of
/// unity of order `m` in `Q(zeta)` has trace `mu(m) phi / phi(m)`: its conjugates are the
/// primitive `m`-th roots, each `phi / phi(m)` times, and those sum to `mu(m)`. The order of
/// `zeta^d` is `m = f / gcd(d, f)`, and `mu(m)` is zero unless `m` is squarefree, that is unless
/// `m` divides 6, since `f = 2^k 3^2`. For `m = 1`, `f` divides `d`, so `d = 0`, and
/// `Tr(1) = phi`. For `m` in `{2, 3, 6}`, `gcd(d, f) = f / m` divides `d != 0`, so
/// `f / m <= |d| < phi = f / 3`, which leaves `m = 6`: `d` is a multiple of `f / 6 = phi / 2`
/// with `0 < |d| < phi`, so `d = +-phi / 2`, and `Tr(zeta^{+-phi/2}) = mu(6) phi / phi(6) =
/// phi / 2`. The pairs `(i, j)` with `i - j = phi / 2` and those with `j - i = phi / 2` each
/// contribute `(phi / 2) sum_{i < phi/2} x_i x_{i + phi/2}`. ∎
///
/// (For `k = 0`, `f = 9`, the same count gives `d = +-3` of order 3 and trace `-phi / 2`: the
/// trace is still a multiple of `phi`, with the opposite sign on the second sum.)
///
/// So `Tr(x conj(x)) / phi = |x|^2 + <x_lo, x_hi>` is an integer, and it is at most
/// `(3/2) |x|^2 = (fhat / phi) |x|^2` because `|<x_lo, x_hi>| <= |x_lo| |x_hi| <= |x|^2 / 2`. Under
/// the condition above it is at most `q / 2 < q`, so its residue is the integer and the check
/// bounds it.
///
/// The lemma is what lets the condition scale with `fhat / phi` rather than `fhat`. For a general
/// conductor only `Tr(x conj(x))` is known to be an integer, at most `fhat |x|^2`, so the
/// reduction that must not happen is that of the trace itself, and the condition is
/// `fhat r' beta'^2 <= q / 2`. Conductor 15 shows that the lemma does fail: `x = 1 + zeta` has
/// `Tr(x conj(x)) = 2 phi + 2 Tr(zeta) = 16 + 2 mu(15) = 18`, which `phi = 8` does not divide, and
/// `18 / 8 mod q` is no norm.
///
/// The condition is sufficient, and on the verifier's reading it has a factor 2 to spare. The
/// verifier takes `Tr(v) / phi` as a residue in `[0, q)` and does not centre it
/// ([`assert_exact_norm_bounded`]), so the readout differs from the integer `Tr(w conj(w)) / phi`
/// only once that integer reaches `q`: a claim with `q / 2 < Tr / phi < q` is past the condition
/// and still reads as itself. The bound `q / 2` is the one of the proposal (section 2.3 item 4)
/// and of the extraction of `Pi_fold-split` in the paper (section 6, knowledge soundness, step 1).
/// At `Tr / phi = q` the claim does wrap: over the Goldilocks prime `p = 2^64 - 2^32 + 1`,
/// `w = 2^32 - X^n` has `|w|^2 = 2^64 + 1` and `Tr(w conj(w)) / phi = 2^64 - 2^32 + 1 = p`, which
/// reads as a norm claim of zero.
///
/// The power-of-two arm is the condition for `X^N + 1`, where `fhat = phi = N`.
#[inline(always)]
pub fn exact_norm_does_not_wrap(squared_norm_bound: f64) -> bool {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => squared_norm_bound < (MOD_Q as f64 / 2f64),
        RingFamily::Trinomial => TRACE_NORM_FACTOR * squared_norm_bound <= MOD_Q as f64 / 2f64,
    }
}

/// Measures the norm schedule a run actually produces, in the shape `assign_norm_bounds`
/// consumes: one row per round of the chain, `[first column, second column]`.
///
/// A norm claim is measured as the verifier reads it, `sqrt(Tr / phi)`, against the bound it is
/// held to, `exact_norm_bound` of the config bound. A config bound is a bound `B` on a coefficient
/// norm, which the verifier holds the readout of a claim to as `Tr / phi <= (fhat / phi) B^2`
/// (`assign_norm_bounds`). On the power-of-two rings the readout is that coefficient norm, so a
/// measured row calibrates `B`. For the trinomial family it is not one: it is the canonical norm
/// over `sqrt(phi)`, between `sqrt(1/2)` and `sqrt(3/2)` times the coefficient norm of the same
/// data, and a row pasted from it sets `B = NORM_MARGIN * sqrt(Tr / phi)`, held to
/// `Tr / phi <= 1.5 B^2`. That is what calibration records for that family, the readout as the
/// verifier takes it, and not `sqrt(Tr / (1.5 phi))`:
///
/// - `B` stays a bound on the coefficient norm of honest data with the margin `NORM_MARGIN`, which
///   the proposal's check `Tr / phi <= 1.5 B^2` is written for, the `1.5` being what completeness
///   needs whatever the coupling of the halves (section 2.3 item 3). The readout is the
///   coefficient norm of data whose halves are uncoupled, `Tr / phi = |w|^2 + <w_lo, w_hi>`.
/// - On the p-26 and p-28 chains of `rings/goldilocks_k5.toml`, a calibration run against the
///   coefficient norms a `debug-hardness` run prints for the same witness: the readout of the
///   norm claim of rounds 0 to 4 is within 0.2% of the coefficient norm of the composed witness.
///   Where a digit window is wider than the 64 bits of the modulus, the top digit of a uniform
///   residue is off-centre in every coefficient, which couples the halves and puts the readout
///   above the coefficient norm: by 3.0% to 3.5% for the most inner claims of rounds 0 to 3
///   (22 digits of 3 bits, a 66-bit window), and by 3.5% (p-26) and 4.2% (p-28) for both claims
///   of round 5, which its single levels of 6 digits of 11 bits and 5 of 13 (66 and 65 bits)
///   dominate. The most inner claim of round 4, whose 16 digits of 4 bits are exactly 64 bits,
///   is within 0.4% of its coefficient norm. Recording `sqrt(Tr / (1.5 phi))` instead would
///   take 0.29 bits off every bound read through the trace, and set `B` at `0.81` to `0.85`
///   times `NORM_MARGIN` times the coefficient norm of the measured data, which `B` would then
///   no longer bound with the margin.
///
/// The extraction side does not depend on the choice: `extracted_norm_bound(B)` bounds whatever
/// the check accepts, for any `B`.
#[cfg(feature = "calibration")]
pub mod calibration {
    use std::sync::Mutex;

    static MEASURED: Mutex<Vec<(String, f64, f64)>> = Mutex::new(Vec::new());

    /// Where a measurement belongs in a round's row. `Column` matches the field order
    /// `assign_norm_bounds` assigns: `[norm_bound, most_inner_norm_bound]` for a sumcheck round,
    /// `[norm_bound, projection_norm_bound]` for an intermediate one, and
    /// `[witness_norm_bound, projection_norm_bound]` for a simple one. `Projection` is the exact
    /// projection-image claim a sumcheck round makes, and fills the third column.
    enum Slot {
        Column(usize),
        Projection,
    }

    fn slot(label: &str) -> Slot {
        match label {
            "norm claim via inner-product"
            | "norm claim via inner-product (intermediate)"
            | "folded witness in simple verifier" => Slot::Column(0),
            "most inner norm claim via inner-product"
            | "projection image in intermediate verifier"
            | "projection image in simple verifier" => Slot::Column(1),
            "projection image norm claim via inner-product" => Slot::Projection,
            other => panic!("calibration: unknown norm label {other:?}; add it to `slot`"),
        }
    }

    /// One round's measurements: the two calibrated columns plus the optional projection claim.
    struct Row {
        columns: [(f64, f64); 2],
        projection: Option<(f64, f64)>,
    }

    pub(super) fn record(label: &str, value: f64, bound: f64) {
        MEASURED
            .lock()
            .unwrap()
            .push((label.to_string(), value, bound));
    }

    /// Print what this run measured, as a table of headroom against the registered bounds and as
    /// an array literal to paste over the chain's `NB_*` constant. The literal holds the raw
    /// measurements; `assign_norm_bounds` applies `NORM_MARGIN` on top. For a norm claim the raw
    /// measurement is the readout `sqrt(Tr / phi)`: the coefficient norm an `NB_*` entry stands
    /// for on the power-of-two rings, and on the trinomial family that of data with uncoupled
    /// halves (see the module documentation).
    ///
    /// A round contributes a variable number of measurements, so rows are cut at each column-0
    /// label rather than by counting.
    pub fn print_table() {
        let measured = MEASURED.lock().unwrap();
        if measured.is_empty() {
            println!("\ncalibration: no norms were measured");
            return;
        }

        let mut rows: Vec<Row> = Vec::new();
        for (label, value, bound) in measured.iter() {
            match slot(label) {
                Slot::Column(0) => rows.push(Row {
                    columns: [(*value, *bound), (f64::NAN, f64::NAN)],
                    projection: None,
                }),
                Slot::Column(col) => {
                    let row = rows.last_mut().unwrap_or_else(|| {
                        panic!("calibration: {label:?} arrived before its round's first column")
                    });
                    assert!(
                        row.columns[col].0.is_nan(),
                        "calibration: two measurements for column {col} in one round ({label})"
                    );
                    row.columns[col] = (*value, *bound);
                }
                Slot::Projection => {
                    let row = rows.last_mut().unwrap_or_else(|| {
                        panic!("calibration: {label:?} arrived before its round's first column")
                    });
                    assert!(
                        row.projection.is_none(),
                        "calibration: two projection measurements in one round"
                    );
                    row.projection = Some((*value, *bound));
                }
            }
        }

        println!("\n=== calibration: measured norms vs registered bounds ===");
        for (i, row) in rows.iter().enumerate() {
            for (col, (value, bound)) in row.columns.iter().enumerate() {
                if value.is_nan() {
                    println!("round {i} col {col}: not measured");
                    continue;
                }
                let flag = if value > bound { "  OVER" } else { "" };
                println!(
                    "round {i} col {col}: measured {value:.6}  bound {bound:.6}  ratio {:.4}{flag}",
                    value / bound
                );
            }
            if let Some((value, bound)) = row.projection {
                let flag = if value > bound { "  OVER" } else { "" };
                println!(
                    "round {i} projection: measured {value:.6}  bound {bound:.6}  ratio {:.4}{flag}",
                    value / bound
                );
            }
        }

        // The rows are the measurements as they are: for a norm claim, the readout
        // `sqrt(Tr / phi)`.
        println!("\n=== calibration: paste over this chain's NB_* constant ===");
        println!("[[f64; 3]; {}] = [", rows.len());
        for row in rows.iter() {
            // A round that makes no projection claim leaves its upper bound unset.
            let projection = match row.projection {
                Some((value, _)) => value.to_string(),
                None => "f64::INFINITY".to_string(),
            };
            println!(
                "    [{}, {}, {}],",
                row.columns[0].0, row.columns[1].0, projection
            );
        }
        println!("];");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{
        arithmetic::{inner_product, signed_mod_q},
        config::{DEGREE, HALF_DEGREE},
        hash::HashWrapper,
        init_common,
        ring_arithmetic::Representation,
        short_challenge::{op_norm_direct, sample_short_challenge},
    };

    /// `NORMS_ENFORCED` is what this build does with a norm over its bound, `calibration` included.
    #[test]
    fn norms_enforced_is_what_a_norm_over_its_bound_does() {
        let rejected = std::panic::catch_unwind(|| maybe_assert!(2.0 <= 1.0, "over its bound"));
        assert_eq!(rejected.is_err(), NORMS_ENFORCED);
        assert_eq!(
            NORMS_ENFORCED,
            !cfg!(any(feature = "soft-norms", feature = "calibration"))
        );
    }

    /// `fhat / phi` of the ring, written out: `N / N` for `X^N + 1` (`f = 2N`, `fhat = phi = N`),
    /// and `144 / 96` for conductor 288.
    const FHAT_OVER_PHI: f64 = match RING_FAMILY {
        RingFamily::PowerOfTwo => 1.0,
        RingFamily::Trinomial => 144.0 / 96.0,
    };

    /// `fhat rad(f) / f` of the ring, written out: `N * 2 / 2N` for `X^N + 1`, and
    /// `144 * 6 / 288` for conductor 288.
    const FHAT_RAD_OVER_F: f64 = match RING_FAMILY {
        RingFamily::PowerOfTwo => 1.0,
        RingFamily::Trinomial => 144.0 * 6.0 / 288.0,
    };

    /// A fixed stream of values in `[-bound, bound)` (SplitMix64).
    struct Values(u64);

    impl Values {
        fn next(&mut self, bound: i64) -> i64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z % (2 * bound as u64)) as i64 - bound
        }

        /// A ring element by its coefficients: a lower half in `[-bound, bound)` and the upper
        /// half `sign` times the lower one, or independent of it when `sign` is zero.
        fn halves(&mut self, bound: i64, sign: i64) -> Vec<i64> {
            let lo: Vec<i64> = (0..HALF_DEGREE).map(|_| self.next(bound)).collect();
            let hi: Vec<i64> = match sign {
                0 => (0..HALF_DEGREE).map(|_| self.next(bound)).collect(),
                sign => lo.iter().map(|x| sign * x).collect(),
            };
            [lo, hi].concat()
        }
    }

    /// The ring element with centred coefficients `x`.
    fn element(x: &[i64]) -> RingElement {
        assert_eq!(x.len(), DEGREE);
        let mut element = RingElement::zero(Representation::Coefficients);
        for (v, &x) in element.v.iter_mut().zip(x) {
            *v = signed_mod_q(x);
        }
        element.to_representation(Representation::IncompleteNTT);
        element
    }

    /// `Tr(<w, conj(w)>) / phi mod q` for `w` given by its centred coefficients: the norm claim
    /// as a prover computes it, read as the verifier reads it.
    fn norm_claim_trace(w: &[Vec<i64>]) -> u64 {
        let w: Vec<RingElement> = w.iter().map(|x| element(x)).collect();
        let conjugate: Vec<RingElement> = w.iter().map(RingElement::conjugate).collect();
        inner_product(&w, &conjugate).trace_over_degree()
    }

    /// `|w|^2`, the squared coefficient norm.
    fn squared_norm(w: &[Vec<i64>]) -> u128 {
        w.iter()
            .flatten()
            .map(|&x| (x as i128 * x as i128) as u128)
            .sum()
    }

    /// The integer `Tr(w conj(w)) / phi`: `|w|^2`, plus `<w_lo, w_hi>` summed over the elements
    /// for the trinomial family.
    fn canonical_square(w: &[Vec<i64>]) -> i128 {
        let coupling: i128 = w
            .iter()
            .map(|x| {
                (0..HALF_DEGREE)
                    .map(|i| x[i] as i128 * x[i + HALF_DEGREE] as i128)
                    .sum::<i128>()
            })
            .sum();
        match RING_FAMILY {
            RingFamily::PowerOfTwo => squared_norm(w) as i128,
            RingFamily::Trinomial => squared_norm(w) as i128 + coupling,
        }
    }

    /// Whether `check` panics, which is how an enforced norm check refuses.
    fn refuses(check: impl FnOnce() + std::panic::UnwindSafe) -> bool {
        std::panic::catch_unwind(check).is_err()
    }

    /// Completeness of the exact norm check (proposal, section 2.3 item 3): a witness passes under
    /// a config bound equal to its coefficient norm, whether its halves are aligned
    /// (`w_hi = w_lo`, where the trace readout is `1.5 |w|^2` for the trinomial family),
    /// opposed (`w_hi = -w_lo`, `0.5 |w|^2`) or independent. The readout is the integer of the
    /// lemma in each case.
    #[test]
    fn an_honest_witness_passes_at_its_coefficient_norm_whatever_the_coupling_of_its_halves() {
        init_common();
        let mut values = Values(1);
        for sign in [1, -1, 0] {
            let w: Vec<Vec<i64>> = (0..5).map(|_| values.halves(1 << 15, sign)).collect();
            let trace = norm_claim_trace(&w);
            let norm = squared_norm(&w);
            assert_eq!(trace as i128, canonical_square(&w), "sign {sign}");
            match (RING_FAMILY, sign) {
                (RingFamily::PowerOfTwo, _) => assert_eq!(trace as u128, norm),
                (RingFamily::Trinomial, 1) => assert_eq!(2 * trace as u128, 3 * norm),
                (RingFamily::Trinomial, -1) => assert_eq!(2 * trace as u128, norm),
                (RingFamily::Trinomial, _) => {
                    assert!(norm < 2 * trace as u128 && 2 * (trace as u128) < 3 * norm)
                }
            }

            let bound = (norm as f64).sqrt();
            assert!(
                (trace as f64).sqrt() <= exact_norm_bound(bound) * (1.0 + 1e-12),
                "sign {sign}"
            );
            assert_exact_norm_bounded("an honest witness", trace, bound * (1.0 + 1e-12));
        }
    }

    /// The other side of the bound: the aligned witness with one more unit on a pair of its
    /// coefficients is past a config bound equal to the norm it had, and is refused. So is any
    /// claim whose trace is negative, which the verifier reads as a residue near `q`.
    #[test]
    fn a_witness_past_the_bound_is_refused() {
        init_common();
        let mut values = Values(2);
        let mut w: Vec<Vec<i64>> = (0..5).map(|_| values.halves(1 << 15, 1)).collect();
        w[0][0] = 1 << 14;
        w[0][HALF_DEGREE] = 1 << 14;
        let bound = (squared_norm(&w) as f64).sqrt() * (1.0 + 1e-12);
        assert_exact_norm_bounded("the witness at the bound", norm_claim_trace(&w), bound);

        w[0][0] += 1;
        w[0][HALF_DEGREE] += 1;
        let trace = norm_claim_trace(&w);
        assert_eq!(trace as i128, canonical_square(&w));
        assert!((trace as f64).sqrt() > exact_norm_bound(bound));
        assert_eq!(
            refuses(move || assert_exact_norm_bounded("a witness past the bound", trace, bound)),
            NORMS_ENFORCED
        );

        assert_eq!(
            refuses(|| assert_exact_norm_bounded("a negative trace", MOD_Q - 1, 1e6)),
            NORMS_ENFORCED
        );
    }

    /// The extraction slack (proposal, section 2.3 item 5): whatever witness the check accepts
    /// under a config bound has a coefficient norm within `extracted_norm_bound` of it, and the
    /// witness with opposed halves reaches that, `|w|^2 = 3 B^2` for the trinomial family.
    #[test]
    fn a_witness_the_check_accepts_is_within_the_extracted_bound_and_can_reach_it() {
        init_common();
        let mut values = Values(3);
        let mut reached: f64 = 0.0;
        for sign in [-1, 1, 0, 0, 0, 0] {
            let w: Vec<Vec<i64>> = (0..5).map(|_| values.halves(1 << 15, sign)).collect();
            let trace = norm_claim_trace(&w);
            // The smallest config bound the check accepts `w` under.
            let bound = (trace as f64 / FHAT_OVER_PHI).sqrt();
            assert_exact_norm_bounded("an accepted witness", trace, bound * (1.0 + 1e-12));
            assert!((trace as f64).sqrt() > exact_norm_bound(bound * (1.0 - 1e-9)));

            let norm = (squared_norm(&w) as f64).sqrt();
            assert!(norm <= extracted_norm_bound(bound) * (1.0 + 1e-12));
            assert!(norm <= FHAT_RAD_OVER_F.sqrt() * bound * (1.0 + 1e-12));
            reached = reached.max(norm / extracted_norm_bound(bound));
        }
        assert!((reached - 1.0).abs() < 1e-12, "{reached}");
    }

    /// The bound a norm claim over a committed fine projection image yields on the 256 rows of
    /// the projection does not depend on the padding. A block's image is three ring elements at
    /// height 256, position `p` of the block being coefficient `p mod 96` of element `p / 96`,
    /// and positions `256..288` are padding that a sumcheck round leaves to the prover. The
    /// padding that lowers the claim most is `-a / 2` against the row `a` half an element below
    /// it, which takes a quarter of `a^2` off. With that padding, with none and with any other,
    /// the squared norm of the rows is at most twice the trace, so the rows are within
    /// `extracted_norm_bound`; on an image whose coupled rows are opposed, they come close to it.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_extracted_bound_on_a_projection_image_holds_whatever_its_padding() {
        const ROWS: usize = 256;
        const BLOCK: usize = 3 * DEGREE;

        init_common();
        let mut values = Values(4);
        let trace_of = |image: &[i64]| {
            let elements: Vec<Vec<i64>> = image.chunks(DEGREE).map(<[i64]>::to_vec).collect();
            norm_claim_trace(&elements)
        };
        for opposed in [false, true] {
            // Even rows, so that half of one is an integer.
            let mut image: Vec<i64> = (0..BLOCK)
                .map(|p| {
                    if p < ROWS {
                        2 * values.next(1 << 13)
                    } else {
                        0
                    }
                })
                .collect();
            if opposed {
                for p in (0..ROWS).filter(|p| p % DEGREE < HALF_DEGREE && p + HALF_DEGREE < ROWS) {
                    image[p + HALF_DEGREE] = -image[p];
                }
            }
            let rows: u128 = image[..ROWS].iter().map(|&x| (x * x) as u128).sum();
            let zero_padded = trace_of(&image);

            let mut lowest = image.clone();
            for p in ROWS..BLOCK {
                lowest[p] = -image[p - HALF_DEGREE] / 2;
            }
            let lowered = trace_of(&lowest);
            let coupled_rows: u128 = image[ROWS - HALF_DEGREE..BLOCK - HALF_DEGREE]
                .iter()
                .map(|&x| (x * x) as u128)
                .sum();
            assert!(coupled_rows > 0);
            assert_eq!(4 * (zero_padded - lowered) as u128, coupled_rows);

            let mut filled = image.clone();
            for p in ROWS..BLOCK {
                filled[p] = values.next(1 << 14);
            }

            for trace in [zero_padded, lowered, trace_of(&filled)] {
                assert!(rows <= 2 * trace as u128);
                // The smallest config bound the claim passes under.
                let bound = (trace as f64 / 1.5).sqrt();
                assert_exact_norm_bounded("a padded image", trace, bound * (1.0 + 1e-12));
                assert!((rows as f64).sqrt() <= extracted_norm_bound(bound) * (1.0 + 1e-12));
            }
            if opposed {
                // Twice the trace on the 224 rows coupled with a row, 4/3 of it on the 32 coupled
                // with the padding.
                assert!(rows as f64 > 1.75 * lowered as f64);
            }
        }
    }

    /// The matrix of `x -> c x` on coefficient vectors, row-major, by schoolbook multiplication
    /// and the reduction rule of the ring: `X^N = -1`, or `X^N = X^{N/2} - 1` for the trinomial
    /// family.
    fn multiplication_matrix(c: &[f64; DEGREE]) -> Vec<f64> {
        let n = DEGREE;
        let mut matrix = vec![0.0; n * n];
        for j in 0..n {
            let mut product = vec![0.0; 2 * n];
            product[j..j + n].copy_from_slice(c);
            for t in (n..2 * n).rev() {
                let v = std::mem::take(&mut product[t]);
                match RING_FAMILY {
                    RingFamily::PowerOfTwo => product[t - n] -= v,
                    RingFamily::Trinomial => {
                        product[t - n / 2] += v;
                        product[t - n] -= v;
                    }
                }
            }
            for i in 0..n {
                matrix[i * n + j] = product[i];
            }
        }
        matrix
    }

    /// A lower and an upper bound on the largest singular value of the `DEGREE x DEGREE` matrix
    /// `m`. With `A = m^T m`, twelve squarings give `A^4096` up to scale. Its trace is at least
    /// `lambda_max^4096` and at most `DEGREE` times that, which is the upper bound; the Rayleigh
    /// quotient of one of its columns is the lower one.
    fn largest_singular_value(m: &[f64]) -> (f64, f64) {
        let n = DEGREE;
        let multiply = |a: &[f64], b: &[f64]| {
            let mut product = vec![0.0; n * n];
            for i in 0..n {
                for k in 0..n {
                    let a_ik = a[i * n + k];
                    for j in 0..n {
                        product[i * n + j] += a_ik * b[k * n + j];
                    }
                }
            }
            product
        };
        let trace = |a: &[f64]| (0..n).map(|i| a[i * n + i]).sum::<f64>();
        let transposed: Vec<f64> = (0..n * n).map(|t| m[(t % n) * n + t / n]).collect();
        let a = multiply(&transposed, m);

        // `A^(2^steps) = exp(log_scale) * power` throughout.
        let (mut power, mut log_scale) = (a.clone(), 0.0);
        let steps = 12;
        for _ in 0..steps {
            let t = trace(&power);
            power.iter_mut().for_each(|x| *x /= t);
            power = multiply(&power, &power);
            log_scale = 2.0 * (log_scale + t.ln());
        }
        let exponent = f64::from(1u32 << steps);
        let upper = ((log_scale + trace(&power).ln()) / exponent).exp();

        let column = (0..n)
            .max_by(|&i, &j| power[i * n + i].total_cmp(&power[j * n + j]))
            .unwrap();
        let u: Vec<f64> = (0..n).map(|i| power[i * n + column]).collect();
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        let a_u: Vec<f64> = (0..n).map(|i| dot(&a[i * n..(i + 1) * n], &u)).collect();
        let lower = dot(&u, &a_u) / dot(&u, &u);

        (lower.sqrt(), upper.sqrt())
    }

    /// The expansion factor (proposal, section 2.4) against the operator norm of multiplication
    /// by sampled fold challenges on coefficient vectors, computed from the multiplication
    /// matrix. It is `sqrt(fhat rad(f) / f)` times the bound of the ring spec; every challenge
    /// stays within it, and within that factor of its own canonical operator norm. For `X^N + 1`
    /// the two operator norms are equal. For the trinomial family the coefficient one exceeds
    /// the canonical bound of the sampler, so that bound alone is not an expansion factor.
    #[test]
    fn fold_challenges_stretch_coefficient_norms_by_at_most_the_expansion_factor() {
        let gamma = FHAT_RAD_OVER_F.sqrt() * T_OP_NORM_BOUND;
        assert!((expansion_factor() - gamma).abs() < 1e-12 * gamma);

        let mut hasher = HashWrapper::new();
        let mut largest: f64 = 0.0;
        for _ in 0..12 {
            let (c, _) = sample_short_challenge(&mut hasher);
            let canonical = op_norm_direct(&c);
            assert!(canonical <= T_OP_NORM_BOUND * (1.0 + 1e-9));
            let (lower, upper) = largest_singular_value(&multiplication_matrix(&c.map(f64::from)));
            assert!(lower <= upper * (1.0 + 1e-9) && upper <= lower * 1.002);

            assert!(lower <= expansion_factor() * (1.0 + 1e-9));
            assert!(lower <= FHAT_RAD_OVER_F.sqrt() * canonical * (1.0 + 1e-9));
            // The canonical operator norm is the spectral radius of the matrix.
            assert!(upper >= canonical * (1.0 - 1e-9));
            if RING_FAMILY == RingFamily::PowerOfTwo {
                assert!(lower >= canonical * 0.998);
            }
            largest = largest.max(lower);
        }
        if RING_FAMILY == RingFamily::Trinomial {
            assert!(largest > T_OP_NORM_BOUND, "{largest}");
        }
    }

    /// `X^{phi/2}` has canonical operator norm 1, being a root of unity, and stretches the
    /// coefficient norm by the golden ratio: it maps `(x_lo, x_hi)` to `(-x_hi, x_lo + x_hi)`.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn a_root_of_unity_stretches_the_coefficient_norm() {
        let mut c = [0i8; DEGREE];
        c[HALF_DEGREE] = 1;
        assert!((op_norm_direct(&c) - 1.0).abs() < 1e-9);
        let (lower, upper) = largest_singular_value(&multiplication_matrix(&c.map(f64::from)));
        let golden_ratio = (1.0 + 5f64.sqrt()) / 2.0;
        assert!((lower - golden_ratio).abs() < 1e-9, "{lower}");
        assert!(upper >= lower * (1.0 - 1e-9) && upper <= lower * 1.002);
        assert!(lower <= EXTRACTION_NORM_FACTOR.sqrt());
    }

    /// The no-wrap condition (proposal, section 2.3 item 4) is `(fhat / phi) r' beta'^2 <= q / 2`:
    /// it holds just below `q / 2` over `fhat / phi` and fails just above. A bound that is not a
    /// number does not meet it.
    #[test]
    fn the_no_wrap_condition_scales_with_the_trace_factor() {
        let half_q = MOD_Q as f64 / 2.0;
        assert!(exact_norm_does_not_wrap(0.0));
        assert!(exact_norm_does_not_wrap(0.99 * half_q / FHAT_OVER_PHI));
        assert!(!exact_norm_does_not_wrap(1.01 * half_q / FHAT_OVER_PHI));
        assert!(!exact_norm_does_not_wrap(f64::INFINITY));
        assert!(!exact_norm_does_not_wrap(f64::NAN));
    }

    /// The condition is exact on the witness that makes the trace largest, `w = a (1 + X^n)`,
    /// with `|w|^2 = 2 a^2` and `Tr(w conj(w)) / phi = 3 a^2`: it holds for the last `a` whose
    /// trace is at most `q / 2` and fails for the next, whose squared norm is still below `q / 2`.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_no_wrap_condition_follows_the_trace_of_the_witness_with_aligned_halves() {
        init_common();
        let half_q = (MOD_Q / 2) as u128;
        let mut a = ((MOD_Q / 6) as f64).sqrt() as u128;
        while 3 * (a + 1) * (a + 1) <= half_q {
            a += 1;
        }
        while 3 * a * a > half_q {
            a -= 1;
        }
        for (a, holds) in [(a, true), (a + 1, false)] {
            let mut x = vec![0i64; DEGREE];
            x[0] = a as i64;
            x[HALF_DEGREE] = a as i64;
            let w = [x];
            assert_eq!(squared_norm(&w), 2 * a * a);
            assert!(squared_norm(&w) < half_q);
            let trace = norm_claim_trace(&w) as u128;
            assert_eq!(trace, 3 * a * a);
            assert_eq!(trace <= half_q, holds);
            assert_eq!(exact_norm_does_not_wrap((2 * a * a) as f64), holds);
        }
    }

    /// A norm claim wraps once `Tr / phi` reaches `q`, the first value the readout, a residue in
    /// `[0, q)`, cannot hold. Over the Goldilocks prime `p = 2^64 - 2^32 + 1`, `w = 2^32 - X^n` has
    /// `|w|^2 = 2^64 + 1` and `w conj(w) = p`, so `Tr / phi = q` exactly: its norm claim is zero,
    /// and passes under any bound. The no-wrap condition (proposal, section 2.3 item 4) holds only
    /// up to `Tr / phi <= q / 2`, and this `w` is past it.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn a_witness_whose_trace_over_phi_is_q_has_a_zero_norm_claim() {
        init_common();
        let mut x = vec![0i64; DEGREE];
        x[0] = 1 << 32;
        x[HALF_DEGREE] = -1;
        let w = element(&x);
        let claim = inner_product(&vec![w.clone()], &vec![w.conjugate()]);
        assert!(claim.v.iter().all(|&c| c == 0));
        assert_eq!(claim.trace_over_degree(), 0);
        assert_exact_norm_bounded("a wrapped norm claim", claim.trace_over_degree(), 1.0);

        let norm = squared_norm(&[x]);
        assert_eq!(norm, (1u128 << 64) + 1);
        assert!(!exact_norm_does_not_wrap(norm as f64));
    }

    /// The readout of a claim is a residue in `[0, q)`, which over the Goldilocks prime reaches
    /// past `2^63`, out of the range of an `i64`, and the check holds it to its bound as an
    /// unsigned value there too. `w = 2^32 - 1` and `w = a (1 + X^n)`, with `a` the least integer
    /// such that `3 a^2 >= 2^63`, have readouts `(2^32 - 1)^2 = 2^64 - 2^33 + 1` and `3 a^2`, both
    /// from `2^63` up and below `p`. Every claim read there is past the no-wrap condition, and
    /// below `q` it still reads as the integer `Tr(w conj(w)) / phi`. Each passes under a config
    /// bound at the coefficient norm of `w`, and under the smallest bound that admits its readout,
    /// and is refused just below that.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn a_norm_claim_read_from_2_63_up_is_held_to_its_bound() {
        init_common();
        let mut a = ((1u64 << 63) as f64 / 3.0).sqrt() as i64;
        while 3 * (a as u128) * (a as u128) >= 1 << 63 {
            a -= 1;
        }
        while 3 * (a as u128) * (a as u128) < 1 << 63 {
            a += 1;
        }
        let mut constant = vec![0i64; DEGREE];
        constant[0] = (1 << 32) - 1;
        let mut aligned = vec![0i64; DEGREE];
        aligned[0] = a;
        aligned[HALF_DEGREE] = a;

        for x in [constant, aligned] {
            let w = [x];
            let trace = norm_claim_trace(&w);
            assert!(trace >= 1 << 63 && trace < MOD_Q, "{trace}");
            assert_eq!(trace as i128, canonical_square(&w));
            assert!(!exact_norm_does_not_wrap(squared_norm(&w) as f64));

            let norm = (squared_norm(&w) as f64).sqrt();
            assert_exact_norm_bounded("a readout from 2^63 up", trace, norm * (1.0 + 1e-12));
            let smallest = (trace as f64 / FHAT_OVER_PHI).sqrt();
            assert_exact_norm_bounded("a readout from 2^63 up", trace, smallest * (1.0 + 1e-12));
            assert_eq!(
                refuses(move || {
                    assert_exact_norm_bounded(
                        "a readout from 2^63 up",
                        trace,
                        smallest * (1.0 - 1e-9),
                    )
                }),
                NORMS_ENFORCED
            );
        }
    }

    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }

    fn totient(f: usize) -> usize {
        (1..=f).filter(|&k| gcd(k, f) == 1).count()
    }

    /// `Tr(x conj(x))` over `Q(zeta_f)` for `x = sum_i x_i zeta^i`: the sum of `|x(zeta^k)|^2`
    /// over the units `k` of `Z/f`.
    fn trace_of_x_conj_x(f: usize, x: &[i64]) -> f64 {
        (1..f)
            .filter(|&k| gcd(k, f) == 1)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (i, &x_i) in x.iter().enumerate() {
                    let angle = std::f64::consts::TAU * ((k * i) % f) as f64 / f as f64;
                    re += x_i as f64 * angle.cos();
                    im += x_i as f64 * angle.sin();
                }
                re * re + im * im
            })
            .sum()
    }

    /// The lemma of `exact_norm_does_not_wrap`, numerically and through the verifier's readout.
    ///
    /// Numerically, over the complex embeddings: for conductor `9 * 2^k` and integer `x_i`,
    /// `Tr(x conj(x)) = phi (sum_i x_i^2 + sum_{i < phi/2} x_i x_{i + phi/2})`, a multiple of `phi`
    /// (with the opposite sign on the second sum at `k = 0`). For conductor 15 it is not one:
    /// `x = 1 + zeta` has trace 18 and `phi = 8`.
    ///
    /// Through the crate, on the ring of the spec: the readout the verifier takes of the norm
    /// claim `<x, conj(x)>` (`norm_claim_trace`: the conjugation, the product and the trace of the
    /// ring arithmetic) is the integer `Tr(x conj(x)) / phi` of the lemma, which is `|x|^2` for
    /// `X^N + 1`. On `X^i + s X^j`, `i < j`, `s = +-1`, the readout is `2 + s` at
    /// `j - i = phi / 2` on the trinomial family and 2 everywhere else: `Tr(zeta^d) / phi` is
    /// `1/2` at `d = +-phi/2` on that family (the case `m = 6` of the proof) and 0 at every other
    /// `0 < |d| < phi`. On random `x` the readout is the integer of the lemma as well.
    #[test]
    fn the_lemma_on_the_trace_of_x_conj_x_holds_numerically_and_in_the_verifier_readout() {
        let mut values = Values(5);
        for k in 0..=6 {
            let f = 9 << k;
            let phi = totient(f);
            assert_eq!(phi, if k == 0 { 6 } else { 3 << k });
            let sign = if k == 0 { -1 } else { 1 };
            for _ in 0..6 {
                let x: Vec<i64> = (0..phi).map(|_| values.next(10)).collect();
                let squares: i64 = x.iter().map(|x_i| x_i * x_i).sum();
                let coupling: i64 = (0..phi / 2).map(|i| x[i] * x[i + phi / 2]).sum();
                let expected = phi as i64 * (squares + sign * coupling);
                let trace = trace_of_x_conj_x(f, &x);
                assert!(
                    (trace - expected as f64).abs() < 1e-6,
                    "f = {f}: {trace} != {expected}"
                );
            }
        }

        assert_eq!(totient(15), 8);
        let trace = trace_of_x_conj_x(15, &[1, 1, 0, 0, 0, 0, 0, 0]);
        assert!((trace - 18.0).abs() < 1e-9, "{trace}");
        // Nor is it one for most `x`: of these, some trace is off every multiple of 8.
        let off_a_multiple = (0..6).any(|_| {
            let x: Vec<i64> = (0..8).map(|_| values.next(10)).collect();
            let trace = trace_of_x_conj_x(15, &x).round() as i64;
            trace % 8 != 0
        });
        assert!(off_a_multiple);

        init_common();
        for i in 0..DEGREE {
            for j in i + 1..DEGREE {
                for s in [1i64, -1] {
                    let mut x = vec![0i64; DEGREE];
                    x[i] = 1;
                    x[j] = s;
                    let w = [x];
                    let coupled = RING_FAMILY == RingFamily::Trinomial && j - i == HALF_DEGREE;
                    let expected = if coupled { 2 + s } else { 2 };
                    assert_eq!(canonical_square(&w), expected as i128);
                    assert_eq!(norm_claim_trace(&w), expected as u64, "X^{i} + {s} X^{j}");
                }
            }
        }
        let mut values = Values(6);
        for sign in [0, 0, 0, 1, -1] {
            let w = [values.halves(1 << 20, sign)];
            assert_eq!(
                norm_claim_trace(&w) as i128,
                canonical_square(&w),
                "sign {sign}"
            );
        }
    }
}

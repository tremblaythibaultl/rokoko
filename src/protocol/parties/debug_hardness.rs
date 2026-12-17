//! Per-round norm tracking and RSIS hardness estimation (`debug-hardness`).
//!
//! Each check measures the norms of the honest run and hands them to `protocol::hardness`, which
//! holds the extraction model: the extracted witness norm is the worse of the rewinding bound and
//! the JL projection bound, as in the paper's extraction analysis. The estimates are those of the
//! model at the norms this run produces, not at the limits the verifier accepts
//! (`protocol::hardness` says where the two differ). What a run of the feature does:
//!
//! - Every round prints its report: the extracted and the argued witness bound, the two conditions
//!   the projection argument needs (the no-wrap condition of the exact norm check and the modular
//!   projection lemma, `theta <= q / 125`), and for every commitment its rank, length, bound and
//!   estimate, the cost as the estimator computes it and rounded up.
//! - The two conditions are asserted only on a round whose norm bounds are calibrated, that is
//!   finite. On a round with an infinite bound, which is every round of a chain that has no
//!   calibration table yet and of most test chains, they are printed and the run goes on. This
//!   holds for the no-wrap condition as for the modular one: neither is asserted on every round.
//! - An intermediate round is reported like the other rounds; its check does not end the process.
//! - A round with the exact projection claim prints the measured image, the claim and the claim
//!   times `sqrt(chunks)`, which is the bound the model uses. The bound of the containing
//!   aggregate, which the model uses only for a round without the claim, is not printed for it.
//! - The norms are coefficient norms of the prover's data. On the trinomial family a calibration
//!   table holds the readout `sqrt(Tr / phi)` of the same data instead, so the report of a run
//!   and `hardness::chain_from_table` on the table agree in the shape of every commitment and in
//!   what is sent in the clear, and differ in the bounds that come from a norm claim by as much as
//!   the readout differs from the coefficient norm (`norms::calibration`).

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{
    common::{
        config::MOD_Q,
        norms,
        ring_arithmetic::{Representation, RingElement},
    },
    protocol::{
        commitment::{RecursionConfig, RecursiveCommitmentWithAux},
        config::{IntermediateConfig, Projection, SimpleConfig, SumcheckConfig},
        hardness::{self, RoundReport, SumcheckNorms},
        sumchecks::helpers::plane_weight,
    },
};

/// The L_2 norm of the level's undecomposed input, recomposed out of its digit planes, over every
/// row of the level. This is what the recomposition factor bounds, so printing it shows how much of
/// that factor is slack. The level commits its rows one after the other, each as its digit planes
/// one after the other (`RecursionConfig::committed_len`); the rows past the placed ones are zero.
fn recomposed_input_l2(rc: &RecursiveCommitmentWithAux, config: &RecursionConfig) -> f64 {
    let row_len = config.row_len();
    let row_stride = row_len * config.padded_chunks();
    assert_eq!(rc.committed_data.len(), config.committed_len());
    let mut sum = 0f64;
    let mut term = RingElement::zero(Representation::IncompleteNTT);
    for row in 0..config.placements.len() {
        let mut recomposed = vec![RingElement::zero(Representation::IncompleteNTT); row_len];
        for plane in 0..config.decomposition_chunks {
            let weight = plane_weight(config.decomposition_base_log, plane);
            let start = row * row_stride + plane * row_len;
            for element in 0..row_len {
                term.set_from(&rc.committed_data[start + element]);
                term *= &weight;
                recomposed[element] += &term;
            }
        }
        for element in recomposed.iter_mut() {
            element.from_incomplete_ntt_to_strided_coefficients();
            for &x in element.v.iter() {
                let centered = if x < MOD_Q / 2 { x } else { MOD_Q - x } as f64;
                sum += centered * centered;
            }
        }
    }
    sum.sqrt()
}

/// What the projection norm claim measures: sqrt(SUM_j 2^{2 . base_log . j} . ||d_j||^2) over
/// the level's own digit planes, taken from the composed witness the round commits to, summed
/// over the rows the level places (one, or the three rows of the fine image of the trinomial
/// family).
fn weighted_plane_norm(composed_witness: &[RingElement], config: &RecursionConfig) -> f64 {
    let total_vars = composed_witness.len().ilog2() as usize;
    let mut sum = 0f64;
    for placement in &config.placements {
        for plane in 0..config.decomposition_chunks {
            let prefix = placement.slice(plane, config.decomposition_chunks);
            let length = 1 << (total_vars - prefix.length);
            let start = prefix.prefix << (total_vars - prefix.length);
            let weight = 2f64.powi((config.decomposition_base_log * plane) as i32);
            let plane_norm = norms::l2_norm(&composed_witness[start..start + length]);
            sum += weight * weight * plane_norm * plane_norm;
        }
    }
    sum.sqrt()
}

/// The data under every level of a recursion, as the prover holds it.
fn print_recursion_data(rc: &RecursiveCommitmentWithAux, config: &RecursionConfig, name: &str) {
    let mut level = Some((rc, config));
    let mut depth = 0;
    while let Some((rc, config)) = level {
        assert_eq!(rc.committed_data.len(), config.committed_len());
        println!(
            "{}{name} level {depth} data: L_2 = {}, bit_len = {}",
            "  ".repeat(depth + 1),
            norms::l2_norm(&rc.committed_data),
            norms::inf_norm(&rc.committed_data).max(1).ilog2(),
        );
        level = rc.next.as_deref().zip(config.next.as_deref());
        depth += 1;
    }
}

static ROUND_ID: AtomicUsize = AtomicUsize::new(0);

/// Prints the report and asserts the conditions of the projection argument: a run past either one
/// has a witness bound the extraction cannot use. A round whose norm bounds are not calibrated
/// (infinite, as in a chain without a calibration table yet or in a test chain) holds no norm, so
/// there is no extraction for the conditions to serve: they are printed and not asserted.
fn conclude(report: &RoundReport, calibrated: bool) {
    report.print();
    if !calibrated {
        println!(
            "Round {} has no calibrated norm bounds: the conditions are not asserted",
            report.round
        );
        return;
    }
    if let Some(weakest) = report.weakest() {
        println!(
            "Weakest commitment of round {}: {} with {} bits",
            report.round,
            weakest.name,
            weakest.bits.map_or("no".to_string(), |b| b.to_string())
        );
    }
    let argued = report.argued_witness_bound;
    assert!(
        report.no_wrap != Some(false),
        "Witness bound too large for inner-product norm extraction! ({} * {})^2 * {} = {} is past \
         {} / 2 = {}, ratio: {}",
        argued,
        crate::protocol::params::NORM_MARGIN,
        norms::TRACE_NORM_FACTOR,
        norms::TRACE_NORM_FACTOR * (argued * crate::protocol::params::NORM_MARGIN).powi(2),
        MOD_Q,
        MOD_Q as f64 / 2f64,
        norms::TRACE_NORM_FACTOR * (argued * crate::protocol::params::NORM_MARGIN).powi(2)
            / (MOD_Q as f64 / 2f64)
    );
    assert!(
        report.modular_projection != Some(false),
        "Witness bound past the modular projection lemma: theta = {argued} > q / b = {} / {} = {}",
        MOD_Q,
        hardness::JL_MODULAR_B,
        MOD_Q as f64 / hardness::JL_MODULAR_B
    );
}

/// The norms of a sumcheck round as the model takes them, from the data the prover holds: the
/// composed witness, the most inner data of every recursion together, and the round's projection
/// claim where it makes one.
fn measure_sumcheck_round(
    config: &SumcheckConfig,
    next_round_data: &[RingElement],
    rc_commitment: &RecursiveCommitmentWithAux,
    rc_opening: &RecursiveCommitmentWithAux,
    rc_coarse_projection: Option<&RecursiveCommitmentWithAux>,
    rc_fine_projection: Option<(&RecursiveCommitmentWithAux, &RecursiveCommitmentWithAux)>,
) -> SumcheckNorms {
    // The squares are accumulated in f64: a squared L_2 norm of this data does not fit a u64.
    let squared = |rc: &RecursiveCommitmentWithAux| {
        norms::l2_norm(&rc.most_inner_commitment_with_aux().committed_data).powi(2)
    };
    let mut most_inner_squared = squared(rc_commitment) + squared(rc_opening);
    match (rc_coarse_projection, rc_fine_projection) {
        (Some(rc_projection), _) => most_inner_squared += squared(rc_projection),
        (_, Some((rc_ct, rc_batched))) => {
            most_inner_squared += squared(rc_ct) + squared(rc_batched)
        }
        _ => {}
    }

    let projection = config.projection_norm_scope().map(|scope| {
        let rc_projection = match (rc_coarse_projection, rc_fine_projection) {
            (Some(rc_projection), _) => rc_projection,
            (_, Some((rc_ct, _))) => rc_ct,
            _ => unreachable!("a round with a projection claim has a projection"),
        };
        let claim = weighted_plane_norm(next_round_data, scope);
        println!(
            "Projection image L_2 {}: claimed (weighted planes) {claim}, times sqrt(chunks) {}",
            recomposed_input_l2(rc_projection, scope),
            claim * (scope.decomposition_chunks as f64).sqrt(),
        );
        claim
    });

    SumcheckNorms {
        total: norms::l2_norm(next_round_data),
        most_inner: most_inner_squared.sqrt(),
        projection,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn check_sumcheck_round(
    config: &SumcheckConfig,
    next_round_data: &[RingElement],
    rc_commitment: &RecursiveCommitmentWithAux,
    rc_opening: &RecursiveCommitmentWithAux,
    rc_coarse_projection: Option<&RecursiveCommitmentWithAux>,
    rc_fine_projection: Option<(&RecursiveCommitmentWithAux, &RecursiveCommitmentWithAux)>,
    _next_level_width: usize, // this seems not needed, but we keep it for now to avoid changing the function signature
) {
    let round = ROUND_ID.fetch_add(1, Ordering::Relaxed);
    println!("=== Debug Hardness Check (sumcheck round {round}) ===");

    let measured = measure_sumcheck_round(
        config,
        next_round_data,
        rc_commitment,
        rc_opening,
        rc_coarse_projection,
        rc_fine_projection,
    );
    let inf = norms::inf_norm(next_round_data);
    println!(
        "Next round data norms: L_inf = {inf}, bit_len = {}, L_2 = {}, most inner L_2 = {}, rest L_2 = {}, MOD_Q = {MOD_Q}",
        inf.max(1).ilog2(),
        measured.total,
        measured.most_inner,
        measured.rest(),
    );
    print_recursion_data(rc_commitment, &config.commitment_recursion, "commitment");
    print_recursion_data(rc_opening, &config.opening_recursion, "opening");
    match (
        &config.projection_recursion,
        rc_coarse_projection,
        rc_fine_projection,
    ) {
        (Projection::Coarse(recursion), Some(rc), _) => {
            print_recursion_data(rc, recursion, "projection image")
        }
        (Projection::Fine(fine), _, Some((rc_ct, rc_batched))) => {
            print_recursion_data(rc_ct, &fine.recursion_constant_term, "fine constant term");
            print_recursion_data(
                rc_batched,
                &fine.recursion_batched_projection,
                "fine batched",
            );
        }
        _ => {}
    }

    conclude(
        &hardness::sumcheck_round(round, config, &measured),
        config.norm_bound.is_finite() && config.most_inner_norm_bound.is_finite(),
    );
}

pub fn check_intermediate_round(
    config: &IntermediateConfig,
    next_round_witness_data: &[RingElement],
    folded_witness_data: &[RingElement],
    projection_image_ct_data: &[RingElement],
) {
    let round = ROUND_ID.fetch_add(1, Ordering::Relaxed);
    println!("=== Debug Hardness Check (intermediate round {round}) ===");

    let composed = norms::l2_norm(next_round_witness_data);
    let projection = norms::l2_norm_coeffs(projection_image_ct_data);
    println!(
        "Next round witness L_2 = {composed}, folded witness L_2 = {}, projection image L_2 = {projection}",
        norms::l2_norm(folded_witness_data),
    );
    conclude(
        &hardness::intermediate_round(round, config, composed, projection),
        config.norm_bound.is_finite() && config.projection_norm_bound.is_finite(),
    );
}

pub fn check_simple_round(
    config: &SimpleConfig,
    folded_witness_data: &[RingElement],
    projection_image_ct_data: &[RingElement],
) {
    let round = ROUND_ID.fetch_add(1, Ordering::Relaxed);
    println!("=== Debug Hardness Check for Simple Round ({round}) ===");

    let folded = norms::l2_norm(folded_witness_data);
    let projection = norms::l2_norm_coeffs(projection_image_ct_data);
    println!("Folded witness norm: {folded}, projection image norm: {projection}");
    conclude(
        &hardness::simple_round(round, config, folded, projection),
        config.witness_norm_bound.is_finite() && config.projection_norm_bound.is_finite(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        commitment::{Placement, Prefix},
        hardness::tests::{toy, toy_intermediate, toy_last},
    };

    /// An element with the given centred coefficients, in the representation the prover holds
    /// its data in.
    fn element(coefficients: &[i64]) -> RingElement {
        let mut element = coefficient_element(coefficients);
        element.to_representation(Representation::IncompleteNTT);
        element
    }

    /// An element with the given centred coefficients, as a round sends an image in the clear.
    fn coefficient_element(coefficients: &[i64]) -> RingElement {
        let mut element = RingElement::zero(Representation::Coefficients);
        for (slot, &c) in element.v.iter_mut().zip(coefficients) {
            *slot = if c < 0 {
                MOD_Q - c.unsigned_abs()
            } else {
                c as u64
            };
        }
        element
    }

    /// `len` elements, the first with the given coefficients and the others zero.
    fn data(len: usize, coefficients: &[i64]) -> Vec<RingElement> {
        let mut data = vec![RingElement::zero(Representation::IncompleteNTT); len];
        data[0] = element(coefficients);
        data
    }

    /// The data of a two-level recursion of the shape of `config`: one coefficient vector in
    /// its level 0 and one in its most inner level.
    fn committed(
        config: &RecursionConfig,
        outer: &[i64],
        inner: &[i64],
    ) -> RecursiveCommitmentWithAux {
        let next = config.next.as_deref().expect("a two-level recursion");
        assert!(next.next.is_none());
        let level = |config: &RecursionConfig, coefficients, next| RecursiveCommitmentWithAux {
            decomposition_base_log: config.decomposition_base_log,
            decomposition_chunks: config.decomposition_chunks,
            committed_data: data(config.committed_len(), coefficients),
            commitment: Vec::new(),
            next,
        };
        level(config, outer, Some(Box::new(level(next, inner, None))))
    }

    fn coarse(config: &SumcheckConfig) -> &RecursionConfig {
        match &config.projection_recursion {
            Projection::Coarse(recursion) => recursion,
            _ => unreachable!("the toy round has a coarse projection"),
        }
    }

    /// The norms a sumcheck round is reported at are those of the prover's data: the composed
    /// witness, here with coefficients 3000 and 4000, has norm 5000; the most inner data of the
    /// three recursions, with norms 2000, 2000 and 1000, has norm 3000 together, whatever their
    /// level 0 holds; and the rest is 4000. A fine projection adds the most inner data of its two
    /// recursions.
    #[test]
    fn a_sumcheck_round_is_measured_on_the_data_of_the_prover() {
        let config = toy();
        let composed = data(config.composed_witness_length, &[3000, -4000]);
        let commitment = committed(&config.commitment_recursion, &[7, 7], &[2000]);
        let opening = committed(&config.opening_recursion, &[9], &[1200, -1600]);
        let projection = committed(coarse(&config), &[11, 13], &[-1000]);
        let measured = measure_sumcheck_round(
            &config,
            &composed,
            &commitment,
            &opening,
            Some(&projection),
            None,
        );
        assert_eq!(
            (measured.total, measured.most_inner, measured.projection),
            (5000.0, 3000.0, None)
        );
        assert_eq!(measured.rest(), 4000.0);

        let fine = measure_sumcheck_round(
            &config,
            &composed,
            &commitment,
            &opening,
            None,
            Some((&projection, &commitment)),
        );
        // 2000^2 + 2000^2 + 1000^2 + 2000^2 = 13 * 10^6.
        assert_eq!((fine.total, fine.most_inner), (5000.0, 13e6f64.sqrt()));
        let none = measure_sumcheck_round(&config, &composed, &commitment, &opening, None, None);
        assert_eq!(none.most_inner, 8e6f64.sqrt());
    }

    /// The exact projection claim of a level placed in several rows, as the fine image of the
    /// trinomial family is (three rows), covers every row: `SUM_rows SUM_j 2^{2 b j} |d_j|^2`.
    /// Element `i` of the witness below is the constant `i + 1`. The level has digits of 2 bits
    /// in 2 planes and three rows of 4 elements at elements 4, 8 and 20, each row its plane 0
    /// then its plane 1:
    ///
    /// ```text
    /// planes 0: 5^2 + 6^2 + 9^2 + 10^2 + 21^2 + 22^2 = 1167
    /// planes 1: 7^2 + 8^2 + 11^2 + 12^2 + 23^2 + 24^2 = 1483,  1167 + 2^4 * 1483 = 24895
    /// ```
    ///
    /// The first row alone gives 1869, and the witness outside the rows does not count.
    #[test]
    fn the_weighted_plane_norm_covers_every_row_of_a_level() {
        let witness: Vec<RingElement> = (0..32).map(|i| element(&[i + 1])).collect();
        let row = |prefix| Placement::single(4, Prefix { prefix, length: 3 });
        let level = RecursionConfig {
            decomposition_base_log: 2,
            decomposition_chunks: 2,
            rank: 1,
            placements: vec![row(1), row(2), row(5)],
            next: None,
        };
        let close = |norm: f64, squared: f64| (norm * norm / squared - 1.0).abs() < 1e-12;
        assert!(close(weighted_plane_norm(&witness, &level), 24895.0));
        let first_row = RecursionConfig {
            placements: vec![row(1)],
            ..level
        };
        assert!(close(weighted_plane_norm(&witness, &first_row), 1869.0));
    }

    /// A round that makes the exact projection claim is measured with it: the weighted norm of
    /// the planes of its image in the composed witness, zero for a witness that is zero there.
    /// With every element of the composed witness the constant 1, the 3 planes of the toy
    /// round's image, 2048 elements each with weights 1, 2^7 and 2^14, give
    /// `sqrt(2048 (1 + 2^14 + 2^28))`.
    #[test]
    fn a_round_with_the_exact_projection_claim_is_measured_with_it() {
        let mut config = toy();
        config.exact_projection_norm = true;
        let commitment = committed(&config.commitment_recursion, &[1], &[1]);
        let projection = committed(coarse(&config), &[1], &[1]);
        let measure = |composed: &[RingElement]| {
            measure_sumcheck_round(
                &config,
                composed,
                &commitment,
                &commitment,
                Some(&projection),
                None,
            )
            .projection
        };
        let zeros =
            vec![RingElement::zero(Representation::IncompleteNTT); config.composed_witness_length];
        assert_eq!(measure(&zeros), Some(0.0));
        let ones = vec![element(&[1]); config.composed_witness_length];
        let expected = (2048.0 * (1.0 + 2f64.powi(14) + 2f64.powi(28))).sqrt();
        assert!((measure(&ones).unwrap() / expected - 1.0).abs() < 1e-12);
    }

    fn panic_message(outcome: std::thread::Result<()>) -> Option<String> {
        outcome.err().map(|payload| {
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        })
    }

    fn concluding(report: &RoundReport, calibrated: bool) -> Option<String> {
        panic_message(std::panic::catch_unwind(|| conclude(report, calibrated)))
    }

    /// On a calibrated round a condition that fails stops the run, each with its own message; a
    /// round whose conditions hold, or which has none (no projection), passes. On a round that
    /// is not calibrated nothing is asserted.
    #[test]
    fn a_failed_condition_panics_on_a_calibrated_round_only() {
        let report = |no_wrap, modular_projection| RoundReport {
            round: 0,
            commitments: Vec::new(),
            extracted_witness_bound: 1e6,
            argued_witness_bound: 1e9,
            no_wrap,
            modular_projection,
        };
        let wraps = concluding(&report(Some(false), Some(true)), true).expect("a panic");
        assert!(wraps.contains("inner-product norm extraction"), "{wraps}");
        let past = concluding(&report(Some(true), Some(false)), true).expect("a panic");
        assert!(past.contains("modular projection lemma"), "{past}");
        assert!(concluding(&report(Some(false), Some(false)), true).is_some());
        assert_eq!(concluding(&report(Some(true), Some(true)), true), None);
        assert_eq!(concluding(&report(None, None), true), None);
        for no_wrap in [Some(false), Some(true), None] {
            for modular in [Some(false), Some(true), None] {
                assert_eq!(concluding(&report(no_wrap, modular), false), None);
            }
        }
    }

    /// An image whose argued bound, a quarter of the modulus over `sqrt(30)`, is past both
    /// conditions on any ring.
    fn huge_image() -> Vec<RingElement> {
        vec![coefficient_element(&[(MOD_Q / 4) as i64])]
    }

    /// The last round asserts its conditions when both of its norm bounds are finite, and only
    /// prints them when either is not.
    #[test]
    fn the_last_round_asserts_its_conditions_when_its_bounds_are_calibrated() {
        let folded = data(4, &[100]);
        let small_image = vec![coefficient_element(&[100, -100])];
        let check = |witness_bound: f64, projection_bound: f64, image: &[RingElement]| {
            let config = SimpleConfig {
                witness_norm_bound: witness_bound,
                projection_norm_bound: projection_bound,
                ..toy_last()
            };
            panic_message(std::panic::catch_unwind(|| {
                check_simple_round(&config, &folded, image)
            }))
        };
        let message = check(1e3, 1e3, &huge_image()).expect("a panic");
        assert!(
            message.contains("inner-product norm extraction"),
            "{message}"
        );
        assert_eq!(check(1e3, 1e3, &small_image), None);
        assert_eq!(check(f64::INFINITY, f64::INFINITY, &huge_image()), None);
        assert_eq!(check(1e3, f64::INFINITY, &huge_image()), None);
        assert_eq!(check(f64::INFINITY, 1e3, &huge_image()), None);
    }

    /// An intermediate round is reported and returns; it asserts its conditions when both of its
    /// norm bounds are finite.
    #[test]
    fn an_intermediate_round_asserts_its_conditions_when_its_bounds_are_calibrated() {
        let composed = data(8, &[30, 40]);
        let folded = data(4, &[100]);
        let small_image = vec![coefficient_element(&[100, -100])];
        let check = |norm_bound: f64, projection_bound: f64, image: &[RingElement]| {
            let config = IntermediateConfig {
                norm_bound,
                projection_norm_bound: projection_bound,
                ..toy_intermediate()
            };
            panic_message(std::panic::catch_unwind(|| {
                check_intermediate_round(&config, &composed, &folded, image)
            }))
        };
        let message = check(1e3, 1e3, &huge_image()).expect("a panic");
        assert!(
            message.contains("inner-product norm extraction"),
            "{message}"
        );
        assert_eq!(check(1e3, 1e3, &small_image), None);
        assert_eq!(check(f64::INFINITY, f64::INFINITY, &huge_image()), None);
        assert_eq!(check(f64::INFINITY, f64::INFINITY, &small_image), None);
        assert_eq!(check(1e3, f64::INFINITY, &huge_image()), None);
        assert_eq!(check(f64::INFINITY, 1e3, &huge_image()), None);
    }

    /// A sumcheck round asserts its conditions when its norm bound and its most inner norm bound
    /// are finite. The composed witness here has norm `2^30`, and the bound argued from the
    /// aggregate that covers the image is past the no-wrap limit of any ring; a composed witness
    /// of norm 50 is within it.
    #[test]
    fn a_sumcheck_round_asserts_its_conditions_when_its_bounds_are_calibrated() {
        let check = |norm_bound: f64, most_inner_bound: f64, coefficient: i64| {
            let mut config = toy();
            config.norm_bound = norm_bound;
            config.most_inner_norm_bound = most_inner_bound;
            let composed = data(config.composed_witness_length, &[coefficient]);
            let commitment = committed(&config.commitment_recursion, &[3], &[4]);
            let opening = committed(&config.opening_recursion, &[3], &[4]);
            let projection = committed(coarse(&config), &[3], &[4]);
            panic_message(std::panic::catch_unwind(|| {
                check_sumcheck_round(
                    &config,
                    &composed,
                    &commitment,
                    &opening,
                    Some(&projection),
                    None,
                    4,
                )
            }))
        };
        let message = check(1e3, 1e3, 1 << 30).expect("a panic");
        assert!(
            message.contains("inner-product norm extraction"),
            "{message}"
        );
        assert_eq!(check(1e3, 1e3, 50), None);
        assert_eq!(check(f64::INFINITY, f64::INFINITY, 1 << 30), None);
        assert_eq!(check(1e3, f64::INFINITY, 1 << 30), None);
        assert_eq!(check(f64::INFINITY, 1e3, 1 << 30), None);
    }
}

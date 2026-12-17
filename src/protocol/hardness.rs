//! The extraction model of the `debug-hardness` feature, as functions of the norms of an honest
//! run: for every commitment of a round, the bound on the SIS solution that breaking it gives the
//! extractor and the bit security the crate's estimator (`common::estimator`) gives that instance;
//! and the two conditions the projection argument needs, that the exact norm check does not wrap
//! (proposal, section 2.3 item 4) and that the modular Johnson-Lindenstrauss lemma applies (paper,
//! Lemma 5 and Lemma 6, `theta <= q / b`).
//!
//! `parties::debug_hardness` measures the norms on a run and reports through these functions. A
//! calibration table (`NB_*`, the measurements `assign_norm_bounds` puts the margin on) holds the
//! norms of the same run as the verifier reads them, so [`chain_from_table`] gives the verdict of
//! a parameter set without a run. The two inputs are the same numbers for what a round sends in
//! the clear (the folded witness of the last round, the projection image of an intermediate or a
//! last round), and on the power-of-two rings for every norm. On the trinomial family an entry
//! for a norm claim is the readout `sqrt(Tr / phi)` of the claim, where `debug_hardness` takes
//! the coefficient norm of the same data, and the two differ where the halves of the data are
//! coupled (`norms::calibration` has the measurements).
//!
//! **What the estimates are.** They are those of this model at the norms of an honest run, the
//! convention of the feature on every ring. Three of the model's bounds carry the verifier's
//! margin `NORM_MARGIN`: the bound of a binding break of a recursion level, the extracted bound
//! of the last round and the no-wrap condition. The extracted bound of a sumcheck or an
//! intermediate round and every argued bound do not: they are taken at the measured norms.
//! And a sumcheck round's model bounds the decomposed folded witness and the outer recursion
//! levels by [`SumcheckNorms::rest`], the difference between the norm claim and the most inner
//! claim of an honest run. The verifier holds each of the two claims to `NORM_MARGIN` times its
//! calibrated value and does not bound their difference, so the figure the model gives the basic
//! commitment of a sumcheck round is an estimate at the norms of an honest run and not one at
//! the limits of what the verifier accepts. The two are furthest apart where the most inner data
//! carries almost all of the norm claim, which leaves a small difference of two large numbers.

use crate::common::{
    config::MOD_Q,
    estimator::{estimate_rsis_security, estimate_rsis_security_log2, RSISParameters},
    norms,
};
use crate::protocol::{
    commitment::RecursionConfig,
    config::{Config, IntermediateConfig, Projection, SimpleConfig, SumcheckConfig},
    params::NORM_MARGIN,
};

/// `alpha_rp = sqrt(30)`, the lower bound of the projection (paper, Lemma 5, `kappa = 2^-128`).
pub const JL_ALPHA_RP: f64 = 5.477225575051661;

/// `b = 125` of the modular part of the projection lemma (paper, Lemma 5, `kappa = 2^-128`): a
/// witness of norm at least `theta` keeps an image of norm above `alpha_rp theta` modulo `q` for
/// `theta <= q / b`.
pub const JL_MODULAR_B: f64 = 125.0;

/// The paper uses factor 8.0, but we use 6.0: the extractor does one more fork over the folding
/// challenge `c`. With `F w = F (v - v') = y (c - c') = y z` and, rewinding once more with `c`
/// fixed, `F w' = F (v - v'') = y (c - c'') = y z'`, a pair `(w, z) != (w', z')` gives
/// `F (w z' - w' z) = 0`, and `w z' - w' z = (v - v')(c - c'') - (v - v'')(c - c')`. The slack
/// counts single challenges, not differences: once the `v c` terms cancel, six products of one
/// opening and one challenge are left, each within the expansion factor times the bound on an
/// opening. Cf. <https://github.com/lattice-dogs/labrador/blob/8b6626b26afd4c0162ddd089759d21d3d51bfbdf/greyhound.c#L42>.
pub const EXTRACTION_SLACK: f64 = 6.0;

/// `sqrt(SUM_{j < chunks} 2^{2 base_log j})`, which bounds the norm of `SUM_j 2^{base_log j} d_j`
/// by that of the digits `d_j` together.
pub fn recomposition_factor(base_log: usize, chunks: usize) -> f64 {
    (0..chunks as i32)
        .map(|i| 2f64.powi(2 * i * base_log as i32))
        .sum::<f64>()
        .sqrt()
}

/// The bound on the SIS solution of a binding break of a recursion level whose data a norm claim
/// of the round covers with measured norm `norm`: the difference of two openings, each within
/// what the verifier accepts, `NORM_MARGIN` over the measurement, read through the trace
/// (`norms::extracted_norm_bound`).
pub fn commitment_break_bound(norm: f64) -> f64 {
    2.0 * NORM_MARGIN * norms::extracted_norm_bound(norm)
}

/// The extracted bound on the witness of a sumcheck or an intermediate round: the decomposed
/// folded witness, which a norm claim covers with measured norm `norm`, recomposed in base
/// `2^base_log` over `chunks` digits, read through the trace, times the expansion factor of a
/// challenge and the extraction slack.
pub fn extracted_witness_bound(norm: f64, base_log: usize, chunks: usize) -> f64 {
    norms::extracted_norm_bound(norm * recomposition_factor(base_log, chunks))
        * norms::expansion_factor()
        * EXTRACTION_SLACK
}

/// The extracted bound on the witness of the last round, whose folded witness the verifier
/// measures in the clear (measured norm `folded`), held to `NORM_MARGIN` over the measurement.
pub fn simple_extracted_witness_bound(folded: f64) -> f64 {
    folded * norms::expansion_factor() * EXTRACTION_SLACK * NORM_MARGIN
}

/// The bound the projection argues on the witness of a round from the recomposed norm of its
/// projection image, when a norm claim covers the image: the image is read through the trace and
/// the projection lemma is in the coefficient norm on both sides.
pub fn argued_witness_bound(recomposed_projection: f64) -> f64 {
    norms::extracted_norm_bound(recomposed_projection) / JL_ALPHA_RP
}

/// The bound the projection argues on the witness of a round whose image the verifier measures in
/// the clear (the intermediate and the last round).
pub fn argued_witness_bound_in_clear(projection: f64) -> f64 {
    projection / JL_ALPHA_RP
}

/// The no-wrap condition of the exact norm check (`norms::exact_norm_does_not_wrap`) for the norm
/// claims on a witness the projection argues within `argued`, with the verifier's margin:
/// `(fhat / phi) (NORM_MARGIN argued)^2 <= q / 2`.
pub fn argued_bound_does_not_wrap(argued: f64) -> bool {
    norms::exact_norm_does_not_wrap(argued * argued * NORM_MARGIN * NORM_MARGIN)
}

/// The condition of the modular projection lemma (paper, Lemma 5 and Lemma 6): the witness bound
/// `theta` the projection argues is at most `q / b`. The extraction of a projection round (paper,
/// Lemma 8, knowledge soundness, step 2) applies the lemma at `theta` the argued bound.
pub fn modular_projection_holds(theta: f64) -> bool {
    theta <= MOD_Q as f64 / JL_MODULAR_B
}

/// The length bound an estimate is asked for, as the estimator takes it. `as u64` turns a NaN into
/// zero, which the estimator reads as a bound nothing can meet and answers with security the data
/// does not have, so every bound crosses into it through here.
pub fn length_bound(norm: f64) -> u64 {
    assert!(
        norm.is_finite() && norm >= 0.0,
        "{norm} is not a length bound the estimator can be given"
    );
    norm.ceil() as u64
}

/// One commitment's SIS instance: `rank` rows over `m` ring elements, solutions up to `bound`.
#[derive(Clone, Debug)]
pub struct Commitment {
    pub name: String,
    pub rank: usize,
    pub m: usize,
    pub bound: f64,
    /// The estimate as the estimator computes it, `log2` of the cost of the instance; `None`
    /// where the bound is past `(q - 1) / 2`.
    pub log2_cost: Option<f64>,
    /// The estimate as the estimator reports it and as it is printed: `log2_cost` rounded up.
    pub bits: Option<f64>,
}

impl Commitment {
    fn new(name: String, rank: usize, m: usize, bound: f64) -> Self {
        let instance = RSISParameters {
            n: rank as u64,
            m: m as u64,
            length_bound: length_bound(bound),
        };
        Commitment {
            name,
            rank,
            m,
            bound,
            log2_cost: estimate_rsis_security_log2(&instance).ok(),
            bits: estimate_rsis_security(&instance)
                .ok()
                .map(|estimate| estimate.secpar),
        }
    }

    /// Whether the estimate is at least `bits` before it is rounded up.
    pub fn is_at_least(&self, bits: f64) -> bool {
        self.log2_cost.is_some_and(|cost| cost >= bits)
    }
}

/// The verdict on one round of a chain.
#[derive(Clone, Debug)]
pub struct RoundReport {
    pub round: usize,
    /// The basic commitment first, then the levels of each recursion.
    pub commitments: Vec<Commitment>,
    pub extracted_witness_bound: f64,
    /// Zero for a round without a projection.
    pub argued_witness_bound: f64,
    /// `None` for a round without a projection, which makes no projection argument.
    pub no_wrap: Option<bool>,
    pub modular_projection: Option<bool>,
}

impl RoundReport {
    pub fn weakest(&self) -> Option<&Commitment> {
        self.commitments.iter().min_by(|a, b| {
            a.log2_cost
                .unwrap_or(0.0)
                .total_cmp(&b.log2_cost.unwrap_or(0.0))
        })
    }

    pub fn print(&self) {
        println!(
            "round {}: extracted witness bound 2^{:.2}, argued 2^{:.2}, no-wrap {}, modular projection {}",
            self.round,
            self.extracted_witness_bound.log2(),
            self.argued_witness_bound.max(1.0).log2(),
            verdict(self.no_wrap),
            verdict(self.modular_projection),
        );
        for c in &self.commitments {
            println!(
                "  {:<34} rank {:>2}  m {:>6}  bound 2^{:.2}  cost 2^{}  {} bits",
                c.name,
                c.rank,
                c.m,
                c.bound.log2(),
                c.log2_cost
                    .map_or("-".to_string(), |cost| format!("{cost:.2}")),
                c.bits.map_or("trivial".to_string(), |b| format!("{b}")),
            );
        }
    }
}

fn verdict(condition: Option<bool>) -> &'static str {
    match condition {
        None => "n/a",
        Some(true) => "holds",
        Some(false) => "FAILS",
    }
}

/// The norms a sumcheck round's claims cover, measured on an honest run: `total` that of the
/// whole composed witness (the norm claim), `most_inner` that of the most inner commitment data
/// (the most inner claim), and `projection` the recomposed norm of the projection image where the
/// round makes the exact projection claim.
#[derive(Clone, Copy, Debug)]
pub struct SumcheckNorms {
    pub total: f64,
    pub most_inner: f64,
    pub projection: Option<f64>,
}

impl SumcheckNorms {
    /// The norm of the composed witness of an honest run less its most inner commitment data:
    /// `sqrt(total^2 - most_inner^2)`, the norm of the outer recursion levels and the decomposed
    /// folded witness together, at which the model takes each of them. It is a measurement of the
    /// honest run and not a bound the verifier enforces: the verifier holds the norm claim and
    /// the most inner claim each to `NORM_MARGIN` times its calibrated value, and nothing holds
    /// their difference (see the module documentation). Float slack alone may take the
    /// difference below zero.
    pub fn rest(&self) -> f64 {
        let squared = self.total.powi(2) - self.most_inner.powi(2);
        assert!(
            squared.is_finite(),
            "norm accounting is not finite: composed witness {}, most inner data {}",
            self.total,
            self.most_inner
        );
        squared.max(0.0).sqrt()
    }
}

fn recursion_commitments(
    out: &mut Vec<Commitment>,
    name: &str,
    config: &RecursionConfig,
    rest: f64,
    most_inner: f64,
) {
    let mut level = Some(config);
    let mut depth = 0;
    while let Some(current) = level {
        let norm = match current.next {
            Some(_) => rest,
            None => most_inner,
        };
        out.push(Commitment::new(
            format!("{name} level {depth}"),
            current.rank,
            current.committed_len(),
            commitment_break_bound(norm),
        ));
        level = current.next.as_deref();
        depth += 1;
    }
}

/// The verdict on a sumcheck round from the norms of the claims it makes on the composed witness,
/// which is the next round's witness.
pub fn sumcheck_round(round: usize, config: &SumcheckConfig, norms: &SumcheckNorms) -> RoundReport {
    let rest = norms.rest();
    let mut commitments = Vec::new();
    let extracted = extracted_witness_bound(
        rest,
        config.witness_decomposition_base_log,
        config.witness_decomposition_chunks,
    );

    // The recomposed projection image. With the round's own projection claim the claim carries
    // SUM_j 2^{2 base_log j} |d_j|^2 over the image's planes, and Cauchy-Schwarz over the
    // `chunks` planes bounds the recomposed image. Without it the image is only covered by a
    // containing aggregate: the decomposed image is the outermost block of its own recursion and
    // so sits in the rest, unless a single-level recursion puts it among the most inner data, and
    // the aggregate pays the full recomposition factor.
    let block = |recursion: &RecursionConfig| match recursion.next {
        Some(_) => rest,
        None => norms.most_inner,
    };
    let recomposed_projection = match (config.projection_norm_scope(), norms.projection) {
        (Some(scope), Some(claim)) => Some(claim * (scope.decomposition_chunks as f64).sqrt()),
        (Some(_), None) => panic!("a round with the exact projection claim needs its norm"),
        (None, _) => match &config.projection_recursion {
            Projection::Coarse(recursion) => Some(
                block(recursion)
                    * recomposition_factor(
                        recursion.decomposition_base_log,
                        recursion.decomposition_chunks,
                    ),
            ),
            Projection::Fine(fine) => {
                let constant_term = &fine.recursion_constant_term;
                Some(
                    block(constant_term)
                        * recomposition_factor(
                            constant_term.decomposition_base_log,
                            constant_term.decomposition_chunks,
                        ),
                )
            }
            Projection::Skip => None,
        },
    };
    let argued = recomposed_projection.map_or(0.0, argued_witness_bound);

    commitments.push(Commitment::new(
        "basic commitment".to_string(),
        config.basic_commitment_rank,
        config.witness_height,
        extracted.max(argued),
    ));
    recursion_commitments(
        &mut commitments,
        "commitment recursion",
        &config.commitment_recursion,
        rest,
        norms.most_inner,
    );
    recursion_commitments(
        &mut commitments,
        "opening recursion",
        &config.opening_recursion,
        rest,
        norms.most_inner,
    );
    match &config.projection_recursion {
        Projection::Coarse(recursion) => recursion_commitments(
            &mut commitments,
            "projection image",
            recursion,
            rest,
            norms.most_inner,
        ),
        Projection::Fine(fine) => {
            recursion_commitments(
                &mut commitments,
                "fine projection constant term",
                &fine.recursion_constant_term,
                rest,
                norms.most_inner,
            );
            recursion_commitments(
                &mut commitments,
                "fine projection batched",
                &fine.recursion_batched_projection,
                rest,
                norms.most_inner,
            );
        }
        Projection::Skip => {}
    }

    RoundReport {
        round,
        commitments,
        extracted_witness_bound: extracted,
        argued_witness_bound: argued,
        no_wrap: recomposed_projection.map(|_| argued_bound_does_not_wrap(argued)),
        modular_projection: recomposed_projection.map(|_| modular_projection_holds(argued)),
    }
}

/// The verdict on an intermediate round from the norm of its composed witness (the decomposed
/// folded witness, under its norm claim) and of the projection image it sends.
pub fn intermediate_round(
    round: usize,
    config: &IntermediateConfig,
    composed: f64,
    projection: f64,
) -> RoundReport {
    let extracted = extracted_witness_bound(
        composed,
        config.witness_decomposition_base_log,
        config.witness_decomposition_chunks,
    );
    let argued = argued_witness_bound_in_clear(projection);
    RoundReport {
        round,
        commitments: vec![Commitment::new(
            "basic commitment".to_string(),
            config.basic_commitment_rank,
            config.witness_height,
            extracted.max(argued),
        )],
        extracted_witness_bound: extracted,
        argued_witness_bound: argued,
        no_wrap: Some(argued_bound_does_not_wrap(argued)),
        modular_projection: Some(modular_projection_holds(argued)),
    }
}

/// The verdict on the last round from the norms of the folded witness and of the projection image
/// it sends. Its projection argues the bound on its witness, which is the composed witness of the
/// round before: the no-wrap condition here is the one of that round's norm claims.
pub fn simple_round(
    round: usize,
    config: &SimpleConfig,
    folded: f64,
    projection: f64,
) -> RoundReport {
    let extracted = simple_extracted_witness_bound(folded);
    let argued = argued_witness_bound_in_clear(projection);
    RoundReport {
        round,
        commitments: vec![Commitment::new(
            "basic commitment".to_string(),
            config.basic_commitment_rank,
            config.witness_height,
            extracted.max(argued),
        )],
        extracted_witness_bound: extracted,
        argued_witness_bound: argued,
        no_wrap: Some(argued_bound_does_not_wrap(argued)),
        modular_projection: Some(modular_projection_holds(argued)),
    }
}

/// The verdict on every round of `config` from a calibration table, one row per round in the
/// layout `assign_norm_bounds` takes: `[norm claim, most inner claim, projection claim]` for a
/// sumcheck round, `[norm claim, projection image]` for an intermediate one and `[folded witness,
/// projection image]` for the last one. The rows are measurements, without `NORM_MARGIN`.
pub fn chain_from_table(config: &Config, rows: &[[f64; 3]]) -> Vec<RoundReport> {
    let mut reports = Vec::new();
    let mut current = Some(config);
    while let Some(config) = current {
        let round = reports.len();
        let row = rows[round];
        match config {
            Config::Sumcheck(c) => {
                let norms = SumcheckNorms {
                    total: row[0],
                    most_inner: row[1],
                    projection: c.projection_norm_scope().map(|_| row[2]),
                };
                reports.push(sumcheck_round(round, c, &norms));
                current = c.next.as_deref();
            }
            Config::Intermediate(c) => {
                reports.push(intermediate_round(round, c, row[0], row[1]));
                current = c.next.as_deref();
            }
            Config::Simple(c) => {
                reports.push(simple_round(round, c, row[0], row[1]));
                current = None;
            }
        }
    }
    assert_eq!(reports.len(), rows.len(), "one table row per round");
    reports
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::protocol::config_generator::{
        AuxConfig, AuxProjection, AuxRecursionConfig, AuxSumcheckConfig,
    };

    /// What the model gives on the ring of the spec, computed outside this crate in 50-digit
    /// decimal arithmetic from the constants of the proposal and of the paper:
    ///
    /// - the slack of a norm read through the trace, `sqrt(fhat rad(f) / f)`: `sqrt(3)` for
    ///   conductor 288 (`fhat = 144`, `rad(f) = 6`; proposal, section 2.3 item 5) and 1 for
    ///   `X^N + 1`;
    /// - the expansion factor of a challenge, `gamma = sqrt(3) * 12.4` for the Goldilocks ring
    ///   (section 2.4), and the operator-norm bound itself on the power-of-two rings, 9.8 for
    ///   `rings/default.toml` and 11.3 for `rings/n128_d4.toml`;
    /// - the verifier's margin 1.85, the six products of an opening and a challenge of the
    ///   extraction, `alpha_rp = sqrt(30)` and `b = 125` (paper, Lemma 5 at `kappa = 2^-128`);
    /// - the trace factor `fhat / phi`, `144 / 96` for conductor 288 and 1 for `X^N + 1`, and the
    ///   modulus `q` of the spec (section 2.3 items 3 and 4).
    struct Vectors {
        /// A binding break of a level whose data has measured norm 1000:
        /// `2 * 1.85 * slack * 1000`.
        break_bound: f64,
        /// The extracted bound from a decomposed folded witness of norm 1000 in 2 digits of 8
        /// bits: `slack * 1000 * sqrt(1 + 2^16) * gamma * 6`.
        extracted: f64,
        /// The extracted bound of the last round from a folded witness of norm 1000:
        /// `1000 * gamma * 6 * 1.85`.
        last_extracted: f64,
        /// The argued bound from a recomposed image of norm 1000 under a norm claim:
        /// `slack * 1000 / sqrt(30)`.
        argued: f64,
        /// The largest argued bound `beta` with `(fhat / phi) (1.85 beta)^2 <= q / 2`.
        no_wrap_limit: f64,
        /// `q / 125`.
        modular_limit: f64,
        /// The sumcheck round of [`toy`] at a rest of 4000 and most inner data of 3000: the
        /// extracted bound `slack * 4000 * sqrt(1 + 2^16) * gamma * 6`, the bound argued from the
        /// aggregate `slack * 4000 * sqrt(1 + 2^14 + 2^28) / sqrt(30)`, and the binding breaks
        /// of a level 0 and of a most inner level, `3.7 * slack` times 4000 and 3000.
        toy_extracted: f64,
        toy_argued: f64,
        toy_level_0: f64,
        toy_level_1: f64,
        /// The bound argued from an exact projection claim `c` over 3 planes,
        /// `slack * c * sqrt(3) / sqrt(30)`, at `c = 10^6` and `c = 10^10`.
        toy_argued_exact_1e6: f64,
        toy_argued_exact_1e10: f64,
        /// The extracted bound of [`toy_intermediate`] at a composed witness of norm 2000, in 3
        /// digits of 6 bits: `slack * 2000 * sqrt(1 + 2^12 + 2^24) * gamma * 6`.
        intermediate_extracted: f64,
        /// The extracted bound of the last round at a folded witness of norm 10^5.
        toy_last_extracted: f64,
        /// `log2` of the cost the lattice estimator (commit 66771ec, `SIS.lattice`, MATZOV)
        /// gives rank 1 over 2^8 elements of the ring at length bound 2^20: the instance of
        /// `common::estimator`'s reference tables.
        reference_log2_cost: f64,
    }

    /// The vectors of the ring specs they were computed for; `None` on any other spec, where
    /// only the tests that hold on every ring run.
    fn vectors() -> Option<Vectors> {
        if cfg!(rokoko_ring = "goldilocks_k5") {
            Some(Vectors {
                break_bound: 6408.587988004846,
                extracted: 57139635.935837045,
                last_extracted: 238399.47315378027,
                argued: 316.22776601683796,
                no_wrap_limit: 1340378661.7392237,
                modular_limit: 1.4757395255531667e+17,
                toy_extracted: 228558543.74334818,
                toy_argued: 20724935.358162157,
                toy_level_0: 25634.351952019384,
                toy_level_1: 19225.76396401454,
                toy_argued_exact_1e6: 547722.5575051662,
                toy_argued_exact_1e10: 5477225575.0516615,
                intermediate_extracted: 1828677640.864152,
                toy_last_extracted: 23839947.31537803,
                reference_log2_cost: 48.61983850247317,
            })
        } else if cfg!(rokoko_ring = "default") {
            Some(Vectors {
                break_bound: 3700.0,
                extracted: 15052914.84331191,
                last_extracted: 108780.0,
                argued: 182.57418583505537,
                no_wrap_limit: 12825171.03028896,
                modular_limit: 9007199254719.496,
                toy_extracted: 60211659.37324764,
                toy_argued: 11965547.007972514,
                toy_level_0: 14800.0,
                toy_level_1: 11100.0,
                toy_argued_exact_1e6: 316227.7660168379,
                toy_argued_exact_1e10: 3162277660.1683793,
                intermediate_extracted: 481748410.76528734,
                toy_last_extracted: 10878000.0,
                reference_log2_cost: 50.62584609985534,
            })
        } else if cfg!(rokoko_ring = "n128_d4") {
            Some(Vectors {
                break_bound: 3700.0,
                extracted: 17356932.421369854,
                last_extracted: 125430.0,
                argued: 182.57418583505537,
                no_wrap_limit: 12825171.030301718,
                modular_limit: 9007199254737.416,
                toy_extracted: 69427729.68547942,
                toy_argued: 11965547.007972514,
                toy_level_0: 14800.0,
                toy_level_1: 11100.0,
                toy_argued_exact_1e6: 316227.7660168379,
                toy_argued_exact_1e10: 3162277660.1683793,
                intermediate_extracted: 555485412.4130354,
                toy_last_extracted: 12543000.0,
                reference_log2_cost: 50.62584609985534,
            })
        } else {
            None
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
    }

    /// The recomposition factor bounds the norm of a vector by that of its digits, and the bound
    /// is met: digits `d_j = 2^{b j} v` recompose to `(SUM_j 2^{2 b j}) v`, whose norm is the
    /// factor times that of the digits together. Balanced digits of a vector recompose to it
    /// within the bound. `sqrt(1 + 2^18 + 2^36) = 262144.5000014305`.
    #[test]
    fn a_recomposed_vector_is_within_the_recomposition_factor_of_its_digits() {
        let norm = |v: &[i128]| (v.iter().map(|x| x * x).sum::<i128>() as f64).sqrt();
        let v: [i128; 4] = [3, -1, 4, 1];
        for (base_log, chunks) in [(7, 1), (8, 2), (9, 3), (3, 5)] {
            let weight = |j: usize| 1i128 << (base_log * j);
            // Digits proportional to the weights: the equality case of Cauchy-Schwarz.
            let digits: Vec<i128> = (0..chunks)
                .flat_map(|j| v.iter().map(move |x| weight(j) * x))
                .collect();
            let recomposed: Vec<i128> = (0..v.len())
                .map(|i| {
                    (0..chunks)
                        .map(|j| weight(j) * digits[j * v.len() + i])
                        .sum()
                })
                .collect();
            assert!(close(
                norm(&recomposed),
                recomposition_factor(base_log, chunks) * norm(&digits)
            ));
            // The digits 1, -2, 3, ... of one coefficient: within the bound, and short of it.
            let digits: Vec<i128> = (0..chunks as i128)
                .map(|j| (j + 1) * if j % 2 == 0 { 1 } else { -1 })
                .collect();
            let recomposed: i128 = (0..chunks).map(|j| weight(j) * digits[j]).sum();
            let bound = recomposition_factor(base_log, chunks) * norm(&digits);
            assert!(recomposed.abs() as f64 <= bound * (1.0 + 1e-12));
            assert!(chunks == 1 || (recomposed.abs() as f64) < 0.999 * bound);
        }
        assert_eq!(recomposition_factor(7, 1), 1.0);
        assert!(close(recomposition_factor(9, 3), 262144.5000014305));
    }

    /// The five bounds of the extraction model at a norm of 1000, against [`Vectors`]. The bound
    /// argued from an image the verifier measures in the clear has no ring factor:
    /// `1000 / sqrt(30) = 182.57418583505537`.
    #[test]
    fn the_extraction_bounds_match_the_vectors_of_the_ring() {
        assert!(close(
            argued_witness_bound_in_clear(1000.0),
            182.57418583505537
        ));
        let Some(v) = vectors() else { return };
        assert!(close(commitment_break_bound(1000.0), v.break_bound));
        assert!(close(extracted_witness_bound(1000.0, 8, 2), v.extracted));
        assert!(close(
            simple_extracted_witness_bound(1000.0),
            v.last_extracted
        ));
        assert!(close(argued_witness_bound(1000.0), v.argued));
    }

    /// Each bound is linear in the norm it is taken from, on every ring.
    #[test]
    fn the_extraction_bounds_are_linear_in_the_norm() {
        let bounds: [fn(f64) -> f64; 5] = [
            commitment_break_bound,
            |norm| extracted_witness_bound(norm, 8, 2),
            simple_extracted_witness_bound,
            argued_witness_bound,
            argued_witness_bound_in_clear,
        ];
        for bound in bounds {
            assert_eq!(bound(0.0), 0.0);
            assert!(bound(1.0) > 0.0);
            assert!(close(bound(12345.0), 12345.0 * bound(1.0)));
        }
    }

    /// Where a predicate that holds at `low` and fails at `high` switches, by bisection.
    fn switch_point(holds: fn(f64) -> bool, low: f64, high: f64) -> f64 {
        let (mut low, mut high) = (low, high);
        assert!(holds(low) && !holds(high));
        for _ in 0..200 {
            let middle = (low + high) / 2.0;
            if holds(middle) {
                low = middle;
            } else {
                high = middle;
            }
        }
        low
    }

    /// The no-wrap condition on an argued bound `beta` is `(fhat / phi) (1.85 beta)^2 <= q / 2`
    /// (proposal, section 2.3 item 4): it holds up to the limit of [`Vectors`] and fails past it,
    /// and fails for a bound that is not a number.
    #[test]
    fn the_no_wrap_condition_of_an_argued_bound_switches_at_its_limit() {
        assert!(argued_bound_does_not_wrap(0.0));
        assert!(!argued_bound_does_not_wrap(f64::INFINITY));
        assert!(!argued_bound_does_not_wrap(f64::NAN));
        // Any ring: a witness within `sqrt(q) / 4` of margin and trace factor is safe, one at
        // `sqrt(q)` is not (`1.85^2 > 2` already takes it past `q / 2`).
        let root = (MOD_Q as f64).sqrt();
        assert!(argued_bound_does_not_wrap(root / 4.0));
        assert!(!argued_bound_does_not_wrap(root));
        let Some(v) = vectors() else { return };
        let limit = switch_point(argued_bound_does_not_wrap, 0.0, root);
        assert!((limit / v.no_wrap_limit - 1.0).abs() < 1e-9, "{limit}");
    }

    /// The modular projection lemma needs `theta <= q / b` with `b = 125` (paper, Lemma 5 at
    /// `kappa = 2^-128`), that is `125 theta <= q`.
    #[test]
    fn the_modular_projection_condition_is_theta_at_most_q_over_125() {
        let limit = (MOD_Q / 125) as f64;
        assert!(modular_projection_holds(0.0));
        assert!(modular_projection_holds(limit * (1.0 - 1e-9)));
        assert!(!modular_projection_holds(limit * (1.0 + 1e-9)));
        assert!(!modular_projection_holds(f64::INFINITY));
        assert!(!modular_projection_holds(f64::NAN));
        let Some(v) = vectors() else { return };
        let switch = switch_point(modular_projection_holds, 0.0, MOD_Q as f64);
        assert!((switch / v.modular_limit - 1.0).abs() < 1e-9, "{switch}");
    }

    #[test]
    fn a_length_bound_that_is_not_a_number_is_refused() {
        assert_eq!(length_bound(2.5), 3);
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(std::panic::catch_unwind(|| length_bound(bad)).is_err());
        }
    }

    /// The rest of a round is the other side of a right triangle: 4000 for a norm claim of 5000
    /// over most inner data of 3000. Rounding alone may leave the most inner data above the
    /// claim, which gives zero; norms that are not finite are refused.
    #[test]
    fn the_rest_is_the_norm_claim_less_the_most_inner_data() {
        let norms = |total, most_inner| SumcheckNorms {
            total,
            most_inner,
            projection: None,
        };
        assert_eq!(norms(5000.0, 3000.0).rest(), 4000.0);
        assert_eq!(norms(65.0, 16.0).rest(), 63.0);
        assert_eq!(norms(7.0, 0.0).rest(), 7.0);
        assert_eq!(norms(7.0, 7.0 + 1e-12).rest(), 0.0);
        for (total, most_inner) in [(f64::INFINITY, 1.0), (f64::NAN, 1.0), (1.0, f64::NAN)] {
            assert!(std::panic::catch_unwind(|| norms(total, most_inner).rest()).is_err());
        }
    }

    fn level(
        base_log: usize,
        chunks: usize,
        rank: usize,
        next: Option<AuxRecursionConfig>,
    ) -> AuxRecursionConfig {
        AuxRecursionConfig {
            decomposition_base_log: base_log,
            decomposition_chunks: chunks,
            rank,
            next: next.map(Box::new),
        }
    }

    /// The last round of the toy chains: `2^10 x 2^2` under a commitment of rank 4.
    pub(crate) fn toy_last() -> SimpleConfig {
        SimpleConfig {
            witness_height: 1024,
            witness_width: 4,
            projection_ratio: crate::common::config::DEGREE,
            projection_height: 256,
            basic_commitment_rank: 4,
            witness_norm_bound: f64::INFINITY,
            projection_norm_bound: f64::INFINITY,
        }
    }

    /// A sumcheck round with a coarse projection whose recursions have a most inner level, then
    /// the last round. Its norm bounds are not calibrated.
    pub(crate) fn toy() -> SumcheckConfig {
        let inner = || Some(level(4, 16, 1, None));
        let config = AuxSumcheckConfig {
            exact_projection_norm: false,
            witness_height: 512,
            witness_width: 8,
            projection_ratio: 2,
            projection_height: 256,
            basic_commitment_rank: 3,
            nof_openings: 2,
            commitment_recursion: level(8, 8, 2, inner()),
            opening_recursion: level(8, 8, 2, inner()),
            projection_recursion: AuxProjection::Coarse(level(7, 3, 2, inner())),
            witness_decomposition_base_log: 8,
            witness_decomposition_chunks: 2,
            next: Some(Box::new(AuxConfig::Simple(toy_last()))),
        }
        .generate_config();
        match config {
            Config::Sumcheck(config) => config,
            _ => unreachable!(),
        }
    }

    /// An intermediate round, `2^8 x 2^4` under a commitment of rank 2, whose fold is decomposed
    /// into 3 digits of 6 bits; then the last round. Its norm bounds are not calibrated.
    pub(crate) fn toy_intermediate() -> IntermediateConfig {
        IntermediateConfig {
            witness_height: 256,
            witness_width: 16,
            projection_ratio: crate::common::config::DEGREE,
            projection_height: 256,
            nof_openings: 2,
            basic_commitment_rank: 2,
            witness_decomposition_base_log: 6,
            witness_decomposition_chunks: 3,
            norm_bound: f64::INFINITY,
            projection_norm_bound: f64::INFINITY,
            next: Some(Box::new(Config::Simple(toy_last()))),
        }
    }

    const TOY_NORMS: SumcheckNorms = SumcheckNorms {
        total: 5000.0,
        most_inner: 3000.0,
        projection: None,
    };

    /// The report of the sumcheck round of [`toy`] at a norm claim of 5000 over most inner data
    /// of 3000, a rest of 4000. Each commitment is the SIS instance of its own rank over its own
    /// committed length: the basic commitment over the 512 rows of the witness, at the worse of
    /// the extracted and the argued bound; level 0 of a recursion at the binding break of the
    /// rest and its most inner level at that of the most inner data.
    #[test]
    fn a_sumcheck_round_report_matches_the_vectors_of_the_ring() {
        let report = sumcheck_round(1, &toy(), &TOY_NORMS);
        assert_eq!(report.round, 1);
        let shape: Vec<(&str, usize, usize)> = report
            .commitments
            .iter()
            .map(|c| (c.name.as_str(), c.rank, c.m))
            .collect();
        assert_eq!(
            shape,
            [
                ("basic commitment", 3, 512),
                // The 3 rows of the basic commitment padded to 4, of 8 elements in 8 planes.
                ("commitment recursion level 0", 2, 4 * 8 * 8),
                // The 2 outputs of level 0 in 16 planes.
                ("commitment recursion level 1", 1, 2 * 16),
                // The 2 openings of 8 elements in 8 planes.
                ("opening recursion level 0", 2, 2 * 8 * 8),
                ("opening recursion level 1", 1, 2 * 16),
                // The image, 512 * 8 / 2 elements, in 3 planes padded to 4.
                ("projection image level 0", 2, 2048 * 4),
                ("projection image level 1", 1, 2 * 16),
            ]
        );
        assert_eq!(report.no_wrap, Some(true));
        assert_eq!(report.modular_projection, Some(true));
        let Some(v) = vectors() else { return };
        assert!(close(report.extracted_witness_bound, v.toy_extracted));
        assert!(close(report.argued_witness_bound, v.toy_argued));
        assert!(v.toy_extracted > v.toy_argued);
        for (commitment, bound) in report.commitments.iter().zip([
            v.toy_extracted,
            v.toy_level_0,
            v.toy_level_1,
            v.toy_level_0,
            v.toy_level_1,
            v.toy_level_0,
            v.toy_level_1,
        ]) {
            assert!(
                close(commitment.bound, bound),
                "{}: {} instead of {bound}",
                commitment.name,
                commitment.bound
            );
        }
    }

    /// A round whose recursions have a single level commits its decomposed image among the most
    /// inner data, so the aggregate that covers the image is the most inner claim: with most
    /// inner data three quarters of the rest, the argued bound is three quarters of the toy's.
    #[test]
    fn a_single_level_projection_is_argued_from_the_most_inner_claim() {
        let mut config = toy();
        match &mut config.projection_recursion {
            Projection::Coarse(recursion) => recursion.next = None,
            _ => unreachable!(),
        }
        let report = sumcheck_round(0, &config, &TOY_NORMS);
        let two_levels = sumcheck_round(0, &toy(), &TOY_NORMS);
        assert!(close(
            report.argued_witness_bound,
            0.75 * two_levels.argued_witness_bound
        ));
        let image = report.commitments.last().unwrap();
        assert_eq!(image.name, "projection image level 0");
        assert!(close(image.bound, 0.75 * two_levels.commitments[5].bound));
    }

    /// With the round's own projection claim the argued bound comes from the claim, times
    /// `sqrt(3)` for the 3 planes it weighs. At a claim of 10^6 the extracted bound stays the
    /// worse of the two; at 10^10 the argued bound is, it is the bound of the basic commitment
    /// and it is past the no-wrap limit; at a claim of `q` it is past the modular lemma too. The
    /// claim is needed: a round that makes it cannot be reported without its norm.
    #[test]
    fn an_exact_projection_claim_argues_the_bound_and_can_break_its_conditions() {
        let mut config = toy();
        config.exact_projection_norm = true;
        let at = |claim| {
            sumcheck_round(
                1,
                &config,
                &SumcheckNorms {
                    projection: claim,
                    ..TOY_NORMS
                },
            )
        };
        let huge = at(Some(MOD_Q as f64));
        assert_eq!(huge.modular_projection, Some(false));
        assert_eq!(huge.no_wrap, Some(false));
        assert!(std::panic::catch_unwind(|| at(None)).is_err());

        let small = at(Some(1e6));
        let large = at(Some(1e10));
        assert_eq!(
            (small.no_wrap, small.modular_projection),
            (Some(true), Some(true))
        );
        assert_eq!(
            (large.no_wrap, large.modular_projection),
            (Some(false), Some(true))
        );
        assert!(close(
            large.argued_witness_bound,
            1e4 * small.argued_witness_bound
        ));
        assert!(close(
            small.commitments[0].bound,
            small.extracted_witness_bound
        ));
        assert!(close(
            large.commitments[0].bound,
            large.argued_witness_bound
        ));
        assert!(large.argued_witness_bound > large.extracted_witness_bound);
        let Some(v) = vectors() else { return };
        assert!(close(small.argued_witness_bound, v.toy_argued_exact_1e6));
        assert!(close(large.argued_witness_bound, v.toy_argued_exact_1e10));
        assert!(close(small.extracted_witness_bound, v.toy_extracted));
    }

    /// The report of an intermediate round: one commitment, the basic one, of the round's rank
    /// over its witness rows. The extracted bound comes from the composed witness, recomposed in
    /// the round's own digits (3 of 6 bits); the argued bound from the image sent in the clear,
    /// `6 * 10^6 / sqrt(30) = 1095445.1150103323`, without the slack of a norm claim. An image of
    /// `10^11` argues `18257418583.50554`, past the extracted bound and past the no-wrap limit,
    /// and within the modular lemma.
    #[test]
    fn an_intermediate_round_report_matches_the_vectors_of_the_ring() {
        let config = toy_intermediate();
        let report = intermediate_round(4, &config, 2000.0, 6e6);
        assert_eq!(report.round, 4);
        assert_eq!(report.commitments.len(), 1);
        let basic = &report.commitments[0];
        assert_eq!(
            (basic.name.as_str(), basic.rank, basic.m),
            ("basic commitment", 2, 256)
        );
        assert!(close(report.argued_witness_bound, 1095445.1150103323));
        assert!(report.extracted_witness_bound > report.argued_witness_bound);
        assert!(close(basic.bound, report.extracted_witness_bound));
        assert_eq!(
            (report.no_wrap, report.modular_projection),
            (Some(true), Some(true))
        );
        // The extracted bound follows the composed witness and the digits of the round.
        assert!(close(
            intermediate_round(4, &config, 4000.0, 6e6).extracted_witness_bound,
            2.0 * report.extracted_witness_bound
        ));
        let mut wider = config.clone();
        wider.witness_decomposition_chunks = 4;
        assert!(
            intermediate_round(4, &wider, 2000.0, 6e6).extracted_witness_bound
                > 60.0 * report.extracted_witness_bound
        );

        let argued_wins = intermediate_round(4, &config, 2000.0, 1e11);
        assert!(close(argued_wins.argued_witness_bound, 18257418583.50554));
        assert!(close(argued_wins.commitments[0].bound, 18257418583.50554));
        assert!(close(
            argued_wins.extracted_witness_bound,
            report.extracted_witness_bound
        ));
        assert_eq!(
            (argued_wins.no_wrap, argued_wins.modular_projection),
            (Some(false), Some(true))
        );
        let past_the_lemma = intermediate_round(4, &config, 2000.0, MOD_Q as f64);
        assert_eq!(past_the_lemma.modular_projection, Some(false));

        let Some(v) = vectors() else { return };
        assert!(close(
            report.extracted_witness_bound,
            v.intermediate_extracted
        ));
    }

    /// The last round's report: the basic commitment of the round's rank over its witness rows,
    /// at the worse of the bound extracted from the folded witness and the bound argued from the
    /// image, `4 * 10^5 / sqrt(30) = 73029.67433402214`; and the two conditions of its
    /// projection, which bounds the witness the round before made its claims on. An image whose
    /// argued bound is just past the no-wrap limit fails the condition; one just within holds.
    #[test]
    fn a_last_round_report_matches_the_vectors_of_the_ring() {
        let config = toy_last();
        let report = simple_round(2, &config, 1e5, 4e5);
        assert_eq!(report.round, 2);
        assert_eq!(report.commitments.len(), 1);
        let basic = &report.commitments[0];
        assert_eq!(
            (basic.name.as_str(), basic.rank, basic.m),
            ("basic commitment", 4, 1024)
        );
        assert!(close(report.argued_witness_bound, 73029.67433402214));
        assert!(close(basic.bound, report.extracted_witness_bound));
        assert_eq!(
            (report.no_wrap, report.modular_projection),
            (Some(true), Some(true))
        );
        let argued_wins = simple_round(2, &config, 1.0, 4e5);
        assert!(close(argued_wins.commitments[0].bound, 73029.67433402214));
        let past_the_lemma = simple_round(2, &config, 1e5, MOD_Q as f64);
        assert_eq!(past_the_lemma.modular_projection, Some(false));

        let Some(v) = vectors() else { return };
        assert!(close(report.extracted_witness_bound, v.toy_last_extracted));
        let image_at = |argued: f64| argued * 30f64.sqrt();
        let within = simple_round(2, &config, 1e5, image_at(v.no_wrap_limit * (1.0 - 1e-6)));
        let past = simple_round(2, &config, 1e5, image_at(v.no_wrap_limit * (1.0 + 1e-6)));
        assert_eq!((within.no_wrap, past.no_wrap), (Some(true), Some(false)));
    }

    /// A commitment is estimated as the SIS instance of its rank, its length and its bound
    /// rounded up to an integer: rank 1 over 2^8 elements at a bound of 2^20 is the instance the
    /// lattice estimator costs at [`Vectors::reference_log2_cost`]. The bound is argued from an
    /// image of norm `(2^20 - 1/2) sqrt(30) = 5743284.545972583`.
    #[test]
    fn a_commitment_is_estimated_as_the_instance_of_its_rank_length_and_bound() {
        let Some(v) = vectors() else { return };
        let config = SimpleConfig {
            witness_height: 256,
            basic_commitment_rank: 1,
            ..toy_last()
        };
        let report = simple_round(0, &config, 1.0, 5743284.545972583);
        let basic = &report.commitments[0];
        assert_eq!((basic.rank, basic.m), (1, 256));
        assert_eq!(length_bound(basic.bound), 1 << 20);
        let cost = basic.log2_cost.expect("the instance is not trivial");
        assert!((cost - v.reference_log2_cost).abs() < 1e-6, "{cost}");
        assert_eq!(basic.bits, Some(v.reference_log2_cost.ceil()));
        assert!(basic.is_at_least(v.reference_log2_cost - 1e-3));
        // The verdict is on the estimate before it is rounded up.
        assert!(!basic.is_at_least(v.reference_log2_cost.ceil()));
        assert!(std::ptr::eq(report.weakest().unwrap(), basic));

        // A bound from half the modulus on has no estimate, and is no security.
        let trivial = simple_round(0, &config, 1.0, 3.0 * MOD_Q as f64);
        assert_eq!(trivial.commitments[0].log2_cost, None);
        assert_eq!(trivial.commitments[0].bits, None);
        assert!(!trivial.commitments[0].is_at_least(0.0));
    }

    /// The weakest commitment of a report is one with the lowest estimate, and the estimate
    /// that is printed is that estimate rounded up.
    #[test]
    fn the_weakest_commitment_has_the_lowest_estimate() {
        let report = sumcheck_round(0, &toy(), &TOY_NORMS);
        let weakest = report.weakest().unwrap();
        for commitment in &report.commitments {
            assert!(commitment.log2_cost.unwrap() >= weakest.log2_cost.unwrap());
            assert_eq!(
                commitment.bits.unwrap(),
                commitment.log2_cost.unwrap().ceil()
            );
        }
        assert!(report
            .commitments
            .iter()
            .any(|c| c.log2_cost.unwrap() > weakest.log2_cost.unwrap() + 1.0));
    }

    /// A table gives one report per round, in order: a sumcheck row is `[norm claim, most inner
    /// claim, projection claim]`, an intermediate row `[norm claim, projection image]` and the
    /// last row `[folded witness, projection image]`. The rows here are the inputs of the three
    /// tests above, which give each bound a different value.
    #[test]
    fn a_table_gives_one_report_per_round() {
        let mut first = toy();
        first.exact_projection_norm = true;
        first.next = Some(Box::new(Config::Intermediate(toy_intermediate())));
        let config = Config::Sumcheck(first.clone());
        let table = [
            [5000.0, 3000.0, 1e6],
            [2000.0, 6e6, f64::INFINITY],
            [1e5, 4e5, f64::INFINITY],
        ];
        let reports = chain_from_table(&config, &table);
        assert_eq!(reports.len(), 3);
        for (round, report) in reports.iter().enumerate() {
            assert_eq!(report.round, round);
        }
        assert_eq!(reports[0].commitments.len(), 7);
        assert_eq!(reports[1].commitments.len(), 1);
        assert_eq!(reports[1].commitments[0].rank, 2);
        assert_eq!(reports[2].commitments[0].rank, 4);
        assert!(close(reports[1].argued_witness_bound, 1095445.1150103323));
        assert!(close(reports[2].argued_witness_bound, 73029.67433402214));
        assert!(std::panic::catch_unwind(|| chain_from_table(&config, &table[..2])).is_err());

        // Without the round's own claim the third entry of a sumcheck row is not read.
        first.exact_projection_norm = false;
        let aggregate = chain_from_table(
            &Config::Sumcheck(first),
            &[[5000.0, 3000.0, f64::INFINITY], table[1], table[2]],
        );
        assert!(aggregate[0].argued_witness_bound > reports[0].argued_witness_bound);

        let Some(v) = vectors() else { return };
        assert!(close(reports[0].extracted_witness_bound, v.toy_extracted));
        assert!(close(
            reports[0].argued_witness_bound,
            v.toy_argued_exact_1e6
        ));
        assert!(close(reports[0].commitments[1].bound, v.toy_level_0));
        assert!(close(reports[0].commitments[2].bound, v.toy_level_1));
        assert!(close(
            reports[1].extracted_witness_bound,
            v.intermediate_extracted
        ));
        assert!(close(
            reports[2].extracted_witness_bound,
            v.toy_last_extracted
        ));
        assert!(close(aggregate[0].argued_witness_bound, v.toy_argued));
    }
}

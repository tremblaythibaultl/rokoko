use crate::{
    common::{
        config::DEGREE,
        decomposition::decompose,
        matrix::VerticallyAlignedMatrix,
        ring_arithmetic::{Representation, RingElement},
        sampling::sample_random_short_vector,
    },
    protocol::config::{Config, SumcheckConfig},
};

pub const NORM_MARGIN: f64 = 1.85; // verifier accepts norms up to this factor times the expected bound

pub struct Instantiation {
    pub config: Config,
    pub witness: InitialWitnessParams,
}

impl Instantiation {
    pub fn root(&self) -> &SumcheckConfig {
        match &self.config {
            Config::Sumcheck(config) => config,
            _ => panic!("Expected sumcheck config at the top level."),
        }
    }
}

/// Sets the norm bounds of a chain from one row per round, each entry times `NORM_MARGIN`.
///
/// Each bound `B` set here is a bound on a coefficient norm. Where it bounds a norm claim, the
/// verifier holds the trace readout of the claim to `Tr / phi <= (fhat / phi) B^2`: `B^2` for
/// `X^N + 1` and `1.5 B^2` for the trinomial family (proposal, section 2.3 item 3;
/// `norms::exact_norm_bound`). The folded witness and the projection images sent in the clear are
/// held to `B` as they are. The rows come from the `calibration` feature, which records the
/// readout `sqrt(Tr / phi)` of a claim: the coefficient norm on the power-of-two rings, and on
/// the trinomial family the canonical norm over `sqrt(phi)`, which is the coefficient norm of
/// data whose halves are uncoupled (`norms::calibration` has the measurements). The check then
/// leaves an honest claim the margin `NORM_MARGIN` and the factor `1.5` that completeness needs
/// whatever the coupling (proposal, section 2.3 item 3).
pub fn assign_norm_bounds(config: &mut Config, bounds: &[[f64; 3]]) {
    fn rec(config: &mut Config, bounds: &[[f64; 3]], i: &mut usize) {
        match config {
            Config::Sumcheck(c) => {
                c.norm_bound = bounds[*i][0] * NORM_MARGIN;
                c.most_inner_norm_bound = bounds[*i][1] * NORM_MARGIN;
                c.projection_norm_bound = bounds[*i][2] * NORM_MARGIN;
                *i += 1;
                if let Some(next) = c.next.as_deref_mut() {
                    rec(next, bounds, i);
                }
            }
            Config::Intermediate(c) => {
                c.norm_bound = bounds[*i][0] * NORM_MARGIN;
                c.projection_norm_bound = bounds[*i][1] * NORM_MARGIN;
                *i += 1;
                if let Some(next) = c.next.as_deref_mut() {
                    rec(next, bounds, i);
                }
            }
            Config::Simple(c) => {
                c.witness_norm_bound = bounds[*i][0] * NORM_MARGIN;
                c.projection_norm_bound = bounds[*i][1] * NORM_MARGIN;
                *i += 1;
            }
        }
    }
    let mut i = 0;
    rec(config, bounds, &mut i);
    assert!(
        i <= bounds.len(),
        "norm-bound array length be at least the number of configs in the chain"
    );
}

pub struct InitialWitnessParams {
    pub height: usize,
    pub width: usize,
    pub decomposition_base_log: usize,
    pub decomposition_chunks: usize,
    pub initial_norm_log: usize,
    /// How many coefficients of each ring element of the initial witness carry a value: the
    /// coefficients `0..filled_coefficients` are sampled and the others are zero. `DEGREE` fills
    /// every coefficient. The trinomial family packs 64 field values into the 96 coefficients of
    /// an element (proposal, section 3), so that a power-of-two number of values fills a
    /// power-of-two number of elements.
    pub filled_coefficients: usize,
}

pub fn witness_sampler(params: &InitialWitnessParams) -> VerticallyAlignedMatrix<RingElement> {
    let mut data = sample_random_short_vector(
        params.height * params.width,
        2u64.pow(params.initial_norm_log as u32 - 1),
        Representation::IncompleteNTT,
    );
    assert!(
        0 < params.filled_coefficients && params.filled_coefficients <= DEGREE,
        "an initial witness element fills between 1 and {DEGREE} coefficients, not {}",
        params.filled_coefficients
    );
    // The coefficients are drawn as they are for a full element and the tail is cleared, so a
    // full witness is the same stream of values whatever `filled_coefficients` is.
    if params.filled_coefficients < DEGREE {
        for element in data.iter_mut() {
            element.to_representation(Representation::Coefficients);
            element.v[params.filled_coefficients..].fill(0);
            element.to_representation(Representation::IncompleteNTT);
        }
    }
    VerticallyAlignedMatrix {
        height: params.height,
        width: params.width,
        data,
        used_cols: params.width,
    }
}

#[tracing::instrument(skip_all, name = "commit::decompose_witness")]
pub fn decompose_witness(
    witness: &VerticallyAlignedMatrix<RingElement>,
    params: &InitialWitnessParams,
) -> VerticallyAlignedMatrix<RingElement> {
    let decomposed_data = decompose(
        &witness.data,
        params.decomposition_base_log as u64,
        params.decomposition_chunks,
    );
    VerticallyAlignedMatrix {
        height: witness.height * params.decomposition_chunks,
        width: witness.width,
        data: decomposed_data,
        used_cols: witness.width,
    }
}

/// Sizing rule for targets between parameter sets: keep the set's height and drop column bits
/// (p27 = p28 with one column-bit fewer). Returns the number of witness columns to use;
/// remaining columns stay zero (`used_cols` on the witness matrix).
///
/// The capacity is `log2` of `witness_height * witness_width * DEGREE` rounded down. For the
/// trinomial family that count has the factor `96 = 1.5 * 64`, and rounding down takes it to
/// `64` values per element: the capacity is that of the packing of section 3 of the proposal,
/// 64 field values in the 96 coefficients of an element (`InitialWitnessParams::
/// filled_coefficients`), and it is exact for it. Filled to all 96 coefficients the same witness
/// holds 1.5 times the capacity this returns.
pub fn witness_cols_for_target(
    witness_height: usize,
    witness_width: usize,
    target_log2_zq_coeffs: usize,
) -> usize {
    use crate::common::config::DEGREE;
    let full_log2 = (witness_height * witness_width * DEGREE).ilog2() as usize;
    assert!(
        target_log2_zq_coeffs <= full_log2,
        "target 2^{} exceeds the parameter set's capacity 2^{}",
        target_log2_zq_coeffs,
        full_log2
    );
    let drop = full_log2 - target_log2_zq_coeffs;
    assert!(
        drop < witness_width.ilog2() as usize,
        "target 2^{} too small for this parameter set; pick a smaller one",
        target_log2_zq_coeffs
    );
    witness_width >> drop
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_witness_cols_for_target() {
        // p-28-shaped set: 2^13 x 2^8 ring elements = 2^28 Zq coefficients at degree 128
        let full = 13 + 8 + crate::common::config::DEGREE.ilog2() as usize;
        let cols = |target| super::witness_cols_for_target(1 << 13, 1 << 8, target);
        assert_eq!(cols(full), 1 << 8);
        // p27 rule: one column-bit fewer
        assert_eq!(cols(full - 1), 1 << 7);
        assert_eq!(cols(full - 3), 1 << 5);
    }

    /// For the trinomial family the capacity counts 64 values per ring element, the packing of
    /// the proposal (section 3): `2^13 x 2^8` elements hold `2^27` packed values, and `2^27`
    /// fills every column although the elements have `1.5 * 2^27` coefficients.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_trinomial_capacity_is_that_of_64_values_per_element() {
        let cols = |target| super::witness_cols_for_target(1 << 13, 1 << 8, target);
        assert_eq!(((1usize << 21) * crate::common::config::DEGREE).ilog2(), 27);
        assert_eq!(cols(27), 1 << 8);
        assert_eq!(cols(26), 1 << 7);
        assert!(std::panic::catch_unwind(|| cols(28)).is_err());
    }

    /// A witness that fills part of each element has zeros in the other coefficients, and the
    /// values in the filled ones are those of the full witness drawn from the same stream.
    #[test]
    fn a_partly_filled_initial_witness_is_the_full_one_with_its_tail_cleared() {
        use crate::common::{config::DEGREE, ring_arithmetic::Representation};
        let params = |filled| super::InitialWitnessParams {
            height: 4,
            width: 2,
            decomposition_base_log: 16,
            decomposition_chunks: 2,
            initial_norm_log: 31,
            filled_coefficients: filled,
        };
        let draw = |filled| {
            crate::common::ring_arithmetic::seed_rng("a partly filled initial witness");
            super::witness_sampler(&params(filled))
        };
        let full = draw(DEGREE);
        let part = draw(2 * DEGREE / 3);
        for (f, p) in full.data.iter().zip(part.data.iter()) {
            let (mut f, mut p) = (f.clone(), p.clone());
            f.to_representation(Representation::Coefficients);
            p.to_representation(Representation::Coefficients);
            assert_eq!(f.v[..2 * DEGREE / 3], p.v[..2 * DEGREE / 3]);
            assert!(p.v[2 * DEGREE / 3..].iter().all(|&x| x == 0));
            assert!(f.v[2 * DEGREE / 3..].iter().any(|&x| x != 0));
        }
    }
}

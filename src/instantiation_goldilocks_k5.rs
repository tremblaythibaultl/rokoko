//! The parameter sets of `rings/goldilocks_k5.toml`: `Z_p[X]/(X^96 - X^48 + 1)` over the
//! Goldilocks prime `p = 2^64 - 2^32 + 1`, with p-26 and p-28 (proposal, sections 3 and 5).
//!
//! **Witness layout.** A parameter set p-k commits the payload of p-k on the degree-128 rings,
//! `2^k` values of 32 bits, as `2^(k-1)` Goldilocks values of 64 bits. Each value becomes 4
//! balanced digits of 16 bits, so a set has `2^(k+1)` digits as on those rings, where a 32-bit
//! value becomes 2 (proposal, section 3). The values are packed 64 to a ring element, in
//! coefficients 0 to 63, the other 32 coefficients being zero, so that the number of elements
//! stays a power of two (proposal, section 3, last item): the initial witness has `2^(k-7)`
//! elements and the root `2^(k-5)` digit elements, twice as many as on the degree-128 rings,
//! with the same number of nonzero digits. The proofs open ring elements at ring-level points,
//! as on the other rings.
//!
//! **Chain.** Seven rounds, the last a simple round, close to the shapes of the degree-128 chains:
//!
//! | round | witness (p-28 / p-26)  | rank | projection         | fold digits |
//! |-------|------------------------|------|--------------------|-------------|
//! | 0     | 2^14 x 2^9 / 2^13 x 2^8 | 13   | none               | 3 x 9 bits  |
//! | 1     | 2^13 x 2^4 / 2^13 x 2^3 | 7    | coarse, ratio 32   | 2 x 8 bits  |
//! | 2     | 2^10 x 2^5             | 7    | fine, ratio 48     | 2 x 8 bits  |
//! | 3     | 2^9 x 2^4              | 7    | fine, ratio 48     | 2 x 8 bits  |
//! | 4     | 2^9 x 2^3              | 7    | fine, ratio 96     | 2 x 8 bits  |
//! | 5     | 2^8 x 2^3              | 5    | fine, ratio 96     | 2 x 7 bits  |
//! | 6     | 2^8 x 2^2 (last)       | 6    | fine, ratio 96     |             |
//!
//! - The commitments of rounds 0 to 4 are decomposed into 8 digits of 8 bits, which cover the 64
//!   bits of `p` exactly, under level-0 commitments of rank 4 (2 in round 4), and a most inner
//!   level of rank 1 over 22 digits of 3 bits (16 of 4 bits in round 4), whose small digits keep
//!   the most inner norm within reach of rank 1. Round 5 has single levels of rank 3 over 5 or 6
//!   digits, the fewest that cover 64 bits and fit the 1024 elements of the last round.
//! - The fine projection ratios are multiples of 3, so that a block's columns fill whole ring
//!   elements at projection height 256 (`project_fine::fine_block_len`); a block's image takes
//!   three ring elements and is committed as three rows.
//! - Three projection batches (`rings/goldilocks_k5.toml`), committed as three rows.
//!
//! **Security figures.** The estimates of this module are those of the extraction model of the
//! `debug-hardness` feature (`protocol::hardness`) at the calibrated norms of an honest run, the
//! rows of `NB_P_26` and `NB_P_28`. That is the convention the crate uses on every ring. Under it
//! the crate's estimator gives every commitment of the two chains at least 128 bits before it
//! rounds up, which the test below checks. The weakest are the level-0 commitments of round 4,
//! at 132.7 bits for p-26 and 132.4 for p-28 (both printed as 133), then the commitments of
//! round 5, the basic one at 134.6 and the single levels at 135.3 (p-26) and 135.0 (p-28), and
//! the root of p-28 at 135.7; the root of p-26 is at 139.0.
//!
//! What the figures leave open: the verifier enforces two claims on the composed witness of a
//! sumcheck round, the norm claim on the whole of it and the most inner claim on the most inner
//! commitment data, each at its calibrated value times the safety margin `NORM_MARGIN`. It does
//! not bound their difference. The model takes the decomposed folded witness, from which the
//! bound of the round's basic commitment is extracted, at that difference as an honest run has
//! it (`SumcheckNorms::rest`), and without the margin. So the model's figure for the basic
//! commitment of a sumcheck round is not an estimate at the limits the verifier accepts. The two
//! are furthest apart in round 5, whose single-level recursions put every commitment digit among
//! the most inner data: there the most inner claim carries almost all of the norm claim (352277
//! of 352328 for p-26), the difference is 5948, 1.7% of the norm claim, and the model gives the
//! basic commitment 134.6 bits. With the whole norm claim at the verifier's limit, 1.85 times
//! its row, taken for the decomposed folded witness, the same functions give that commitment a
//! bound of 2^34.1 in place of 2^27.3, and the estimator 84.1 bits, for either set. In rounds 0
//! to 4 the most inner data is under 2% of the norm claim, the same substitution moves the bound
//! by the margin alone (0.89 bits), and the lowest estimate it gives is 129.8 bits, for the root
//! of p-28.
//!
//! The root rank is 13, against the 11 of the proposal's estimate (section 3), which keeps
//! `rank * N * log q` of the degree-128 root and so assumes the same SIS length bound. The
//! extraction bound of the root is 2^44.1 for p-28, against 2^40.1 for the p-28 root of the
//! default ring: the slack `sqrt(3)` of a norm read through the trace (0.79 bits), the expansion
//! factor `sqrt(3) * 12.4` against 9.8 (1.13 bits), and a composed witness 4.2 times larger in
//! norm (2.06 bits): the fold of 512 columns by challenges of weight 40 is decomposed into 3
//! digits of 9 bits (a 27-bit window, where 4 digits of 6 bits do at degree 128), and the
//! commitments into digits of 8 bits where they have 7.

use std::sync::LazyLock;

use rokoko::common::config::{DEGREE, MOD_Q, NOF_BATCHES, RING_FAMILY, SLOT_DEGREE};
use rokoko::common::short_challenge::{TAU, T_OP_NORM_BOUND};
use rokoko::protocol::{
    config::{Config, SimpleConfig},
    config_generator::{AuxConfig, AuxProjection, AuxRecursionConfig, AuxSumcheckConfig},
    params::{assign_norm_bounds, InitialWitnessParams, Instantiation},
};

use crate::instantiation::ParamSet;

const _: () = assert!(
    matches!(RING_FAMILY, rokoko::common::config::RingFamily::Trinomial)
        && DEGREE == 96
        && SLOT_DEGREE == 3
        && MOD_Q == 0xffff_ffff_0000_0001
        && NOF_BATCHES == 3
        && TAU == 40
        && T_OP_NORM_BOUND == 12.4,
    "src/instantiation_goldilocks_k5.rs is tuned for the ring of rings/goldilocks_k5.toml"
);

/// The Goldilocks values a ring element of the initial witness holds (proposal, section 3).
pub const VALUES_PER_ELEMENT: usize = 64;

/// The balanced digits of 16 bits a 64-bit value becomes (proposal, section 3).
const VALUE_DIGITS: usize = 4;
const DIGIT_BITS: usize = 16;

pub fn instantiation(set: ParamSet) -> Option<Instantiation> {
    Some(Instantiation {
        config: chain(set)?,
        witness: initial_witness(set),
    })
}

pub fn snark_instantiation(_: ParamSet) -> Option<Instantiation> {
    None
}

/// The initial witness of p-k: `2^(k-1)` values of 64 bits, 64 to each of `2^(k-7)` elements, in
/// the root's columns (a quarter of the root's height, each element becoming 4 digit elements).
pub fn initial_witness(set: ParamSet) -> InitialWitnessParams {
    let root = root(set);
    InitialWitnessParams {
        height: root.witness_height / VALUE_DIGITS,
        width: root.witness_width,
        decomposition_base_log: DIGIT_BITS,
        decomposition_chunks: VALUE_DIGITS,
        // Values in (-2^63, 2^63), every residue of p.
        initial_norm_log: 64,
        filled_coefficients: VALUES_PER_ELEMENT,
    }
}

/// The sets this ring has. The others are not tuned for it.
fn tuned(set: ParamSet) -> bool {
    matches!(set, ParamSet::P26 | ParamSet::P28)
}

pub fn chain(set: ParamSet) -> Option<Config> {
    let bounds: &[[f64; 3]] = match set {
        ParamSet::P26 => &NB_P_26,
        ParamSet::P28 => &NB_P_28,
        _ => return None,
    };
    let mut c = root(set).generate_config();
    assign_norm_bounds(&mut c, bounds);
    Some(c)
}

/// The most inner level of the recursions of rounds 0 to 3: 22 digits of 3 bits cover the 64 bits
/// of a residue, and rank 1.
fn inner_3() -> Option<Box<AuxRecursionConfig>> {
    Some(Box::new(AuxRecursionConfig {
        decomposition_base_log: 3,
        decomposition_chunks: 22,
        rank: 1,
        next: None,
    }))
}

/// The most inner level of round 4: 16 digits of 4 bits, under level-0 commitments of rank 2.
fn inner_4() -> Option<Box<AuxRecursionConfig>> {
    Some(Box::new(AuxRecursionConfig {
        decomposition_base_log: 4,
        decomposition_chunks: 16,
        rank: 1,
        next: None,
    }))
}

/// A recursion level over 8 digits of 8 bits, the 64 bits of a residue.
fn bytes(rank: usize, next: Option<Box<AuxRecursionConfig>>) -> AuxRecursionConfig {
    AuxRecursionConfig {
        decomposition_base_log: 8,
        decomposition_chunks: 8,
        rank,
        next,
    }
}

fn digits(base_log: usize, chunks: usize, rank: usize) -> AuxRecursionConfig {
    AuxRecursionConfig {
        decomposition_base_log: base_log,
        decomposition_chunks: chunks,
        rank,
        next: None,
    }
}

/// Round 0: the root, `2^14 x 2^9` digit elements for p-28 and `2^13 x 2^8` for p-26. No
/// projection; the fold is decomposed into 3 digits of 9 bits.
pub fn root(set: ParamSet) -> AuxSumcheckConfig {
    assert!(tuned(set), "{} is not a set of this ring", set.name());
    let large = set == ParamSet::P28;
    AuxSumcheckConfig {
        exact_projection_norm: false,
        witness_height: if large { 1 << 14 } else { 1 << 13 },
        witness_width: if large { 1 << 9 } else { 1 << 8 },
        projection_ratio: 1,       // no-op
        projection_height: 1 << 8, // no-op
        basic_commitment_rank: 13,
        nof_openings: 1,
        commitment_recursion: bytes(4, inner_3()),
        opening_recursion: bytes(4, inner_3()),
        projection_recursion: AuxProjection::Skip,
        witness_decomposition_base_log: 9,
        witness_decomposition_chunks: 3,
        next: Some(Box::new(AuxConfig::Sumcheck(round_1(large)))),
    }
}

/// Round 1: coarse projection at ratio 32, `2^13 x 2^4` (p-28) or `2^13 x 2^3` (p-26).
fn round_1(large: bool) -> AuxSumcheckConfig {
    AuxSumcheckConfig {
        exact_projection_norm: false,
        witness_height: 1 << 13,
        witness_width: if large { 1 << 4 } else { 1 << 3 },
        projection_ratio: 1 << 5,
        projection_height: 1 << 8,
        basic_commitment_rank: 7,
        nof_openings: 2,
        commitment_recursion: bytes(4, inner_3()),
        opening_recursion: bytes(4, inner_3()),
        projection_recursion: AuxProjection::Coarse(AuxRecursionConfig {
            decomposition_base_log: 7,
            decomposition_chunks: 3,
            rank: 4,
            next: inner_3(),
        }),
        witness_decomposition_base_log: 8,
        witness_decomposition_chunks: 2,
        next: Some(Box::new(AuxConfig::Sumcheck(ROUND_2.clone()))),
    }
}

/// A round with a fine projection whose levels are 8-bit digits over a most inner level.
fn fine_round(
    height: usize,
    width: usize,
    ratio: usize,
    level_0_rank: usize,
    inner: fn() -> Option<Box<AuxRecursionConfig>>,
    next: AuxConfig,
) -> AuxSumcheckConfig {
    AuxSumcheckConfig {
        exact_projection_norm: false,
        witness_height: height,
        witness_width: width,
        projection_ratio: ratio,
        projection_height: 1 << 8,
        basic_commitment_rank: 7,
        nof_openings: 2,
        commitment_recursion: bytes(level_0_rank, inner()),
        opening_recursion: bytes(level_0_rank, inner()),
        projection_recursion: AuxProjection::Fine {
            recursion_constant_term: AuxRecursionConfig {
                decomposition_base_log: 9,
                decomposition_chunks: 2,
                rank: level_0_rank,
                next: inner(),
            },
            recursion_batched_projection: bytes(level_0_rank, inner()),
        },
        witness_decomposition_base_log: 8,
        witness_decomposition_chunks: 2,
        next: Some(Box::new(next)),
    }
}

/// Round 2: `2^10 x 2^5`, fine projection at ratio 48 (blocks of 128 elements).
static ROUND_2: LazyLock<AuxSumcheckConfig> = LazyLock::new(|| {
    fine_round(
        1 << 10,
        1 << 5,
        48,
        4,
        inner_3,
        AuxConfig::Sumcheck(ROUND_3.clone()),
    )
});

/// Round 3: `2^9 x 2^4`, ratio 48.
static ROUND_3: LazyLock<AuxSumcheckConfig> = LazyLock::new(|| {
    fine_round(
        1 << 9,
        1 << 4,
        48,
        4,
        inner_3,
        AuxConfig::Sumcheck(ROUND_4.clone()),
    )
});

/// Round 4: `2^9 x 2^3`, ratio 96 (blocks of 256 elements). Its rest is small enough for level-0
/// commitments of rank 2, which leave room for the 2048 elements of round 5.
static ROUND_4: LazyLock<AuxSumcheckConfig> = LazyLock::new(|| {
    fine_round(
        1 << 9,
        1 << 3,
        96,
        2,
        inner_4,
        AuxConfig::Sumcheck(ROUND_5.clone()),
    )
});

/// Round 5, the last sumcheck round: `2^8 x 2^3`, ratio 96, and single-level recursions, whose
/// digits cover 64 bits in 6 or 5 chunks so that the 1024 elements of the last round hold them.
static ROUND_5: LazyLock<AuxSumcheckConfig> = LazyLock::new(|| AuxSumcheckConfig {
    exact_projection_norm: false,
    witness_height: 1 << 8,
    witness_width: 1 << 3,
    projection_ratio: 96,
    projection_height: 1 << 8,
    basic_commitment_rank: 5,
    nof_openings: 2,
    commitment_recursion: digits(11, 6, 3),
    opening_recursion: digits(13, 5, 3),
    projection_recursion: AuxProjection::Fine {
        recursion_constant_term: digits(9, 2, 3),
        recursion_batched_projection: digits(13, 5, 3),
    },
    witness_decomposition_base_log: 7,
    witness_decomposition_chunks: 2,
    next: Some(Box::new(AuxConfig::Simple(LAST.clone()))),
});

/// The last round: `2^8 x 2^2`, one block (ratio 96 at height 256).
static LAST: LazyLock<SimpleConfig> = LazyLock::new(|| SimpleConfig {
    witness_height: 1 << 8,
    witness_width: 1 << 2,
    projection_ratio: 96,
    projection_height: 1 << 8,
    basic_commitment_rank: 6,
    witness_norm_bound: f64::INFINITY,
    projection_norm_bound: f64::INFINITY,
});

// Measured by the `calibration` feature (`cargo run --release --features calibration -- p-26`
// under rings/goldilocks_k5.toml): per round, the readouts `sqrt(Tr / phi)` of the norm claim and
// of the most inner claim, then for the last round the folded witness and the projection image.
const NB_P_26: [[f64; 3]; 7] = [
    [222302.5586717346, 323.8610813296343, f64::INFINITY],
    [70615.45432835506, 396.20196869778425, f64::INFINITY],
    [51090.0868368806, 457.6341333423459, f64::INFINITY],
    [35772.86637942227, 459.94564896300517, f64::INFINITY],
    [26330.731550794408, 512.0595668474518, f64::INFINITY],
    [352327.5093559968, 352277.30195401463, f64::INFINITY],
    [2473377.2933392106, 3696766.8752612737, f64::INFINITY],
];

const NB_P_28: [[f64; 3]; 7] = [
    [314437.92353658617, 323.7406369302439, f64::INFINITY],
    [75104.17885177895, 397.34619665978937, f64::INFINITY],
    [55948.92337659412, 458.5248084891373, f64::INFINITY],
    [35872.87094727714, 459.46599438913864, f64::INFINITY],
    [26414.115525604866, 510.6750434473962, f64::INFINITY],
    [356265.7456885239, 356216.1385872347, f64::INFINITY],
    [2848418.1424353765, 3973776.85501929, f64::INFINITY],
];

#[cfg(test)]
mod tests {
    use super::*;
    use rokoko::protocol::hardness::chain_from_table;

    fn assert_chain_dims(mut config: &Config) {
        while let Config::Sumcheck(sc) = config {
            let Some(next) = sc.next.as_deref() else {
                break;
            };
            let (h, w) = match next {
                Config::Sumcheck(n) => (n.witness_height, n.witness_width),
                Config::Intermediate(n) => (n.witness_height, n.witness_width),
                Config::Simple(n) => (n.witness_height, n.witness_width),
            };
            assert_eq!(sc.composed_witness_length, h * w);
            config = next;
        }
    }

    #[test]
    fn only_p26_and_p28_have_chains() {
        for set in ParamSet::ALL {
            assert_eq!(instantiation(set).is_some(), tuned(set), "{}", set.name());
            assert!(snark_instantiation(set).is_none());
        }
    }

    #[test]
    fn the_chains_compose_into_the_next_round() {
        for set in [ParamSet::P26, ParamSet::P28] {
            assert_chain_dims(&chain(set).unwrap());
        }
    }

    /// p-k holds `2^(k-1)` values of 64 bits, `2^(k+1)` digits of 16 bits: the payload and the
    /// digit count of p-k on the degree-128 rings, `2^k` values of 32 bits in two digits each.
    #[test]
    fn p_k_commits_the_payload_of_p_k_on_the_degree_128_rings() {
        for (set, k) in [(ParamSet::P26, 26), (ParamSet::P28, 28)] {
            let witness = initial_witness(set);
            let elements = witness.height * witness.width;
            let values = elements * witness.filled_coefficients;
            assert_eq!(values, 1 << (k - 1), "{}", set.name());
            assert_eq!(values * witness.decomposition_chunks, 1 << (k + 1));
            assert_eq!(
                witness.decomposition_base_log * witness.decomposition_chunks,
                64
            );
            assert_eq!(witness.initial_norm_log, 64);
            let root = root(set);
            assert_eq!(
                elements * witness.decomposition_chunks,
                root.witness_height * root.witness_width
            );
        }
    }

    /// What the extraction model of `debug-hardness` (`protocol::hardness`) gives p-26 and p-28 at
    /// the calibrated norms of an honest run, the rows of `NB_P_26` and `NB_P_28`: an estimate of
    /// at least 128 bits for every commitment, before the estimator rounds it up, and for the
    /// projection of every round the no-wrap condition and the modular projection lemma. The
    /// figures are those of the model's convention (see the module documentation): they are not
    /// estimates at the limits of what the verifier accepts.
    #[test]
    fn the_extraction_model_gives_every_commitment_128_bits_at_the_calibrated_norms() {
        for (set, table) in [(ParamSet::P26, &NB_P_26), (ParamSet::P28, &NB_P_28)] {
            let config = root(set).generate_config();
            for report in chain_from_table(&config, table) {
                for commitment in &report.commitments {
                    assert!(
                        commitment.is_at_least(128.0),
                        "{} round {} {}: {:?} bits (rank {}, m {}, bound 2^{:.2})",
                        set.name(),
                        report.round,
                        commitment.name,
                        commitment.log2_cost,
                        commitment.rank,
                        commitment.m,
                        commitment.bound.log2()
                    );
                }
                assert_ne!(
                    report.no_wrap,
                    Some(false),
                    "{} round {}",
                    set.name(),
                    report.round
                );
                assert_ne!(
                    report.modular_projection,
                    Some(false),
                    "{} round {}",
                    set.name(),
                    report.round
                );
            }
        }
    }
}

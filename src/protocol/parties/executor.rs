use std::num::NonZeroUsize;

use crate::{
    common::{matrix::VerticallyAlignedMatrix, ring_arithmetic::RingElement},
    protocol::{
        boundary::{BoundaryCapture, ProverBoundary, VerifierBoundary},
        config::{to_kb, SizeableProof},
        crs::{VerifierCRS, CRS},
        evaluation_point_sampler::{sample_initial_evaluation_points, InitialEvaluationPoints},
        open::claim,
        params::{decompose_witness, witness_sampler, Instantiation},
        parties::{commiter::commit, prover::prover_round, verifier::verifier_round},
        sumcheck::init_sumcheck,
        sumchecks::builder_verifier::init_verifier,
        wire,
    },
};

pub struct BoundaryRun {
    pub prover: ProverBoundary,
    pub verifier: VerifierBoundary,
    pub crs: CRS,
    pub verifier_crs: VerifierCRS,
    pub proof_size_bits: usize,
}

fn run(
    inst: &Instantiation,
    cut: Option<NonZeroUsize>,
) -> (
    usize,
    Option<ProverBoundary>,
    Option<VerifierBoundary>,
    CRS,
    VerifierCRS,
) {
    let config = inst.root();
    let witness_config = &inst.witness;

    let evaluation_points = sample_initial_evaluation_points(
        witness_config.height,
        witness_config.width,
        witness_config.decomposition_base_log,
        witness_config.decomposition_chunks,
    );

    tracing::debug!("Generating CRS...");

    let crs_start = std::time::Instant::now();
    let crs = CRS::gen_prover_crs(&config);
    let verifier_crs = CRS::gen_verifier_crs(&config);
    let crs_duration = crs_start.elapsed().as_nanos();
    println!("TOTAL CRS gen time: {:?} ns", crs_duration);

    let mut sumcheck_context = init_sumcheck(&crs, &config);
    let mut sumcheck_context_verifier = init_verifier(&verifier_crs, &config);
    let witness = witness_sampler(witness_config);

    let start = std::time::Instant::now();

    let commit_span = tracing::info_span!("commit").entered();
    let witness_decomposed = decompose_witness(&witness, witness_config);
    let (commitment_with_aux, rc_commitment) = commit(&crs, &config, &witness_decomposed);
    drop(commit_span);

    let commit_duration = start.elapsed().as_nanos();
    println!("TOTAL Commit time: {:?} ns", commit_duration);

    let boundary_note = if cut.is_some() { " (to boundary)" } else { "" };

    let start = std::time::Instant::now();

    let mut prover_boundary = None;
    let prover_span = tracing::info_span!("prover").entered();
    let (proof, claims) = prover_round(
        &crs,
        &config,
        &commitment_with_aux,
        &witness_decomposed,
        &evaluation_points.inner,
        &evaluation_points.outer,
        &mut sumcheck_context,
        true,
        None,
        cut.map(|cut| BoundaryCapture {
            cut,
            slot: &mut prover_boundary,
        }),
    );
    drop(prover_span);
    let claims = claims.expect("Prover round must return claims when with_claims is true.");
    {
        let _s = tracing::info_span!("verify_claims").entered();
        check_prover_claims_match_witness(&witness, &evaluation_points, &claims);
    }

    let prover_duration = start.elapsed().as_nanos();
    println!(
        "TOTAL Prover time{}: {:?} ns",
        boundary_note, prover_duration
    );

    let proof_size_bits = proof.size_in_bits();
    println!(
        "Total proof size{}: {} KB",
        boundary_note,
        to_kb(proof_size_bits)
    );

    let start = std::time::Instant::now();
    let bytes = wire::to_bytes(&proof);
    let serialise = start.elapsed();
    let start = std::time::Instant::now();
    let proof = wire::from_bytes_for(&config, &bytes).expect("the proof must deserialise");
    let deserialise = start.elapsed();
    println!(
        "Wire proof size: {} KB (serialise {:.3} ms, deserialise {:.3} ms)",
        bytes.len() as f64 / 1024.0,
        serialise.as_secs_f64() * 1e3,
        deserialise.as_secs_f64() * 1e3
    );
    // The wire bytes, for scripts/proof-hash.sh; the proof is complete by now. Empty is unset.
    if let Some(path) = std::env::var_os("ROKOKO_PROOF_OUT").filter(|path| !path.is_empty()) {
        std::fs::write(&path, &bytes).expect("ROKOKO_PROOF_OUT must be a writable path");
    }

    let start = std::time::Instant::now();
    let mut verifier_boundary = None;
    let verifier_span = tracing::info_span!("verifier").entered();
    verifier_round(
        &verifier_crs,
        &config,
        &rc_commitment,
        &proof,
        &evaluation_points.inner,
        &evaluation_points.outer,
        &claims,
        &mut sumcheck_context_verifier,
        None,
        cut.map(|cut| BoundaryCapture {
            cut,
            slot: &mut verifier_boundary,
        }),
    );
    drop(verifier_span);

    let verifier_duration = start.elapsed().as_nanos();
    println!(
        "TOTAL Verifier time{}: {:?} ns",
        boundary_note, verifier_duration
    );

    (
        proof_size_bits,
        prover_boundary,
        verifier_boundary,
        crs,
        verifier_crs,
    )
}

pub fn execute(inst: &Instantiation) {
    run(inst, None);
}

pub fn execute_to_boundary(inst: &Instantiation, cut: NonZeroUsize) -> BoundaryRun {
    let (proof_size_bits, prover_boundary, verifier_boundary, crs, verifier_crs) =
        run(inst, Some(cut));
    BoundaryRun {
        prover: prover_boundary.expect("execute_to_boundary must populate the prover boundary"),
        verifier: verifier_boundary
            .expect("execute_to_boundary must populate the verifier boundary"),
        crs,
        verifier_crs,
        proof_size_bits,
    }
}

fn check_prover_claims_match_witness(
    witness: &VerticallyAlignedMatrix<RingElement>,
    evaluation_points: &InitialEvaluationPoints,
    prover_claims: &[RingElement],
) {
    assert_eq!(
        prover_claims.len(),
        evaluation_points.witness_inner.len(),
        "Prover returned a different number of claims than sampled witness points."
    );

    for (i, ((inner, outer), prover_claim)) in evaluation_points
        .witness_inner
        .iter()
        .zip(evaluation_points.outer.iter())
        .zip(prover_claims.iter())
        .enumerate()
    {
        let mut expected_claim = claim(witness, inner, outer);
        expected_claim *= &evaluation_points.witness_claim_scale;
        assert_eq!(
            &expected_claim, prover_claim,
            "Prover claim {i} does not match the direct witness claim."
        );
    }
}

/// SNARK mode: prove user-supplied sumcheck claims about a committed witness,
/// then run the PCS chain on the resulting evaluation claims. Power-of-two family only.
#[cfg(not(rokoko_family = "trinomial"))]
pub fn execute_snark(inst: &Instantiation) {
    use crate::common::{
        hash::HashWrapper,
        ring_arithmetic::{Representation, RingElement},
        sampling::sample_random_short_vector,
    };
    use crate::protocol::snark::{eq, prove_claims, verify_claims, witness_in, Claim, Region};

    let config = inst.root();

    tracing::debug!("Generating CRS...");
    let crs = CRS::gen_prover_crs(&config);
    let verifier_crs = CRS::gen_verifier_crs(&config);

    let mut sumcheck_context = init_sumcheck(&crs, &config);
    let mut sumcheck_context_verifier = init_verifier(&verifier_crs, &config);

    let witness = VerticallyAlignedMatrix {
        height: config.witness_height,
        width: config.witness_width,
        used_cols: config.witness_width,
        data: sample_random_short_vector(
            config.witness_height * config.witness_width,
            2u64.pow(7),
            crate::common::ring_arithmetic::Representation::IncompleteNTT,
        ),
    };

    let start = std::time::Instant::now();
    let _commit_span = tracing::info_span!("commit").entered();
    let (commitment_with_aux, rc_commitment) = commit(&crs, &config, &witness);
    drop(_commit_span);
    println!("TOTAL Commit time: {:?} ns", start.elapsed().as_nanos());

    let total_vars = (config.witness_height * config.witness_width).ilog2() as usize;
    let n = config.witness_height * config.witness_width;
    let everything = Region::whole(n);

    let structured_point: Vec<RingElement> = (0..total_vars)
        .map(|_| RingElement::random_bounded(Representation::IncompleteNTT, 1 << 10))
        .collect();
    let t1 = {
        use crate::common::structured_row::PreprocessedRow;
        let expanded = PreprocessedRow::from_layers(&structured_point).preprocessed_row;
        let mut acc = RingElement::zero(Representation::IncompleteNTT);
        let mut temp = RingElement::zero(Representation::IncompleteNTT);
        for (a, w) in expanded.iter().zip(witness.data.iter()) {
            temp *= (a, w);
            acc += &temp;
        }
        acc
    };
    let claim_linear = Claim::sums_to(eq(structured_point) * witness_in(everything), t1);

    let segment = Region::new(n / 4, n / 4, n);
    let mut t2 = RingElement::zero(Representation::IncompleteNTT);
    {
        let mut temp = RingElement::zero(Representation::IncompleteNTT);
        for w in &witness.data[segment.range()] {
            temp *= (w, w);
            t2 += &temp;
        }
    }
    let claim_square = Claim::sums_to(witness_in(segment) * witness_in(segment), t2);

    // the exact-norm chain has two openings, so the statement must use
    // the conjugate; the norm claim is the natural way.
    let mut t3 = RingElement::zero(Representation::IncompleteNTT);
    {
        let mut temp = RingElement::zero(Representation::IncompleteNTT);
        for w in &witness.data {
            temp *= (w, &w.conjugate());
            t3 += &temp;
        }
    }
    let claim_norm = Claim::sums_to(
        witness_in(everything) * witness_in(everything).conjugate(),
        t3,
    );

    let claims = vec![claim_linear, claim_square, claim_norm];

    let start = std::time::Instant::now();
    let _prover_span = tracing::info_span!("prover").entered();

    let mut hash_wrapper = HashWrapper::new();
    hash_wrapper.update_with_ring_element_slice(
        &commitment_with_aux
            .rc_commitment_with_aux
            .most_inner_commitment(),
    );

    let (initial_proof, chain_inputs) = {
        let _s = tracing::info_span!("prover::claims").entered();
        prove_claims(&witness, &claims, &mut hash_wrapper)
    };

    println!(
        "Initial claims sumcheck done: {} ms",
        start.elapsed().as_millis()
    );

    let (proof, _) = prover_round(
        &crs,
        &config,
        &commitment_with_aux,
        &witness,
        &chain_inputs.evaluation_points_inner,
        &chain_inputs.evaluation_points_outer,
        &mut sumcheck_context,
        false,
        Some(hash_wrapper),
        None,
    );
    drop(_prover_span);
    println!("TOTAL Prover time: {:?} ns", start.elapsed().as_nanos());

    let proof_size_bits = proof.size_in_bits() + initial_proof.size_in_bits();
    println!("Total proof size: {} KB", to_kb(proof_size_bits));

    let start = std::time::Instant::now();
    let bytes = wire::to_bytes(&proof);
    let initial_bytes = wire::initial_to_bytes(&initial_proof);
    let serialise = start.elapsed();
    let start = std::time::Instant::now();
    let proof = wire::from_bytes_for(&config, &bytes).expect("the proof must deserialise");
    let initial_proof = wire::initial_from_bytes_for(
        (config.witness_height, config.witness_width),
        &initial_bytes,
    )
    .expect("the initial proof must deserialise");
    let deserialise = start.elapsed();
    println!(
        "Wire proof size: {} KB (serialise {:.3} ms, deserialise {:.3} ms)",
        (bytes.len() + initial_bytes.len()) as f64 / 1024.0,
        serialise.as_secs_f64() * 1e3,
        deserialise.as_secs_f64() * 1e3
    );

    let start = std::time::Instant::now();
    let _verifier_span = tracing::info_span!("verifier").entered();

    let mut hash_wrapper_verifier = HashWrapper::new();
    hash_wrapper_verifier.update_with_ring_element_slice(&rc_commitment);

    let chain_inputs_verifier = {
        let _s = tracing::info_span!("verifier::claims").entered();
        verify_claims(
            (config.witness_height, config.witness_width),
            &claims,
            &initial_proof,
            &mut hash_wrapper_verifier,
        )
    };

    verifier_round(
        &verifier_crs,
        &config,
        &rc_commitment,
        &proof,
        &chain_inputs_verifier.evaluation_points_inner,
        &chain_inputs_verifier.evaluation_points_outer,
        &chain_inputs_verifier.claims,
        &mut sumcheck_context_verifier,
        Some(hash_wrapper_verifier),
        None,
    );
    drop(_verifier_span);
    println!("TOTAL Verifier time: {:?} ns", start.elapsed().as_nanos());
}

#[cfg(test)]
mod tests {
    use crate::common::init_common;

    use crate::common::ring_arithmetic::RingElement;
    use crate::common::structured_row::StructuredRow;
    use crate::protocol::config::{
        Config, IntermediateRoundProof, RoundProof, SimpleRoundProof, SumcheckConfig,
        SumcheckRoundProof,
    };
    use crate::protocol::crs::{VerifierCRS, CRS};
    use crate::protocol::parties::prover::image_hook;
    use crate::protocol::sumcheck::{init_sumcheck, SumcheckContext};
    use crate::protocol::sumchecks::{
        builder_verifier::init_verifier, context_verifier::VerifierSumcheckContext,
    };
    use crate::protocol::wire;

    /// The ratio of the fine projection in the sumcheck rounds below, at projection height 256.
    /// The columns of the projection matrix fill whole ring elements, so for the trinomial
    /// family's degree 96 a ratio is a multiple of 3, and a block's image is three ring elements
    /// where `X^128 + 1` has two: at ratio 48 the round's output still fits the 4096 elements of
    /// the next round's witness, which it would not at 24.
    const FINE_RATIO: usize = match crate::common::config::RING_FAMILY {
        crate::common::config::RingFamily::PowerOfTwo => 32,
        crate::common::config::RingFamily::Trinomial => 48,
    };

    /// An honest proof of one round of `config`, with the statement a verifier checks it against.
    /// The input witness is decomposed into two element-major chunks, which is the top-level
    /// hypercube and independent of the round's own `witness_decomposition_chunks`.
    struct Honest {
        config: SumcheckConfig,
        crs: VerifierCRS,
        rc_commitment: Vec<RingElement>,
        inner: Vec<StructuredRow>,
        outer: Vec<StructuredRow>,
        claims: Vec<RingElement>,
        proof: SumcheckRoundProof,
    }

    impl Honest {
        fn prove(config: &SumcheckConfig) -> Honest {
            Honest::prove_witness(config, short_witness)
        }

        /// A proof whose input witness, before its decomposition, is `raw(len)`.
        fn prove_witness(
            config: &SumcheckConfig,
            raw: impl FnOnce(usize) -> Vec<RingElement>,
        ) -> Honest {
            let crs = CRS::gen_prover_crs(config);
            Honest::prove_in(config, &crs, &mut init_sumcheck(&crs, config), raw)
        }

        fn prove_in(
            config: &SumcheckConfig,
            crs: &CRS,
            sumcheck_context: &mut SumcheckContext,
            raw: impl FnOnce(usize) -> Vec<RingElement>,
        ) -> Honest {
            use crate::common::{decomposition::decompose, matrix::VerticallyAlignedMatrix};
            use crate::protocol::{
                evaluation_point_sampler::sample_initial_evaluation_points,
                parties::{commiter::commit, prover::prover_round},
            };

            let input_chunks = 2;
            let base_log = 15;
            let height = config.witness_height / input_chunks;
            let width = config.witness_width;

            let sampled = (0..config.nof_openings)
                .map(|_| sample_initial_evaluation_points(height, width, base_log, input_chunks))
                .collect::<Vec<_>>();
            let inner = sampled
                .iter()
                .flat_map(|points| points.inner.iter().cloned())
                .collect::<Vec<_>>();
            let outer = sampled
                .iter()
                .flat_map(|points| points.outer.iter().cloned())
                .collect::<Vec<_>>();

            let raw = raw(height * width);
            let witness = VerticallyAlignedMatrix {
                height: config.witness_height,
                width,
                used_cols: width,
                data: decompose(&raw, base_log as u64, input_chunks),
            };

            let (commitment_with_aux, rc_commitment) = commit(crs, config, &witness);

            let (proof, claims) = prover_round(
                crs,
                config,
                &commitment_with_aux,
                &witness,
                &inner,
                &outer,
                sumcheck_context,
                true,
                None,
                None,
            );
            let claims = claims.expect("prover must return claims");
            assert_eq!(claims.len(), config.nof_openings);

            Honest {
                config: config.clone(),
                crs: CRS::gen_verifier_crs(config),
                rc_commitment,
                inner,
                outer,
                claims,
                proof,
            }
        }

        /// A copy of the proof, through the wire.
        fn copy(&self) -> SumcheckRoundProof {
            let bytes = wire::to_bytes(&self.proof);
            let copy = wire::from_bytes_for(&self.config, &bytes).expect("an honest proof decodes");
            assert_eq!(wire::to_bytes(&copy), bytes);
            copy
        }

        fn verify(&self, proof: &SumcheckRoundProof) {
            self.verify_in(
                &mut init_verifier(&self.crs, &self.config),
                &self.rc_commitment,
                &self.claims,
                proof,
            );
        }

        fn verify_in(
            &self,
            sumcheck_context: &mut VerifierSumcheckContext,
            rc_commitment: &[RingElement],
            claims: &[RingElement],
            proof: &SumcheckRoundProof,
        ) {
            use crate::protocol::parties::verifier::verifier_round;

            verifier_round(
                &self.crs,
                &self.config,
                rc_commitment,
                proof,
                &self.inner,
                &self.outer,
                claims,
                sumcheck_context,
                None,
                None,
            );
        }
    }

    fn short_witness(len: usize) -> Vec<RingElement> {
        use crate::common::{
            ring_arithmetic::Representation, sampling::sample_random_short_vector,
        };

        sample_random_short_vector(len, 1u64 << 12, Representation::IncompleteNTT)
    }

    /// Prove and verify one round of `config` end to end.
    fn round_trip(config: &SumcheckConfig) {
        round_trip_with(config, |_| {});
    }

    fn round_trip_with(config: &SumcheckConfig, tamper: impl FnOnce(&mut SumcheckRoundProof)) {
        let mut honest = Honest::prove(config);
        tamper(&mut honest.proof);
        honest.verify(&honest.proof);
    }

    /// The message a verification panics with, or a panic of its own when it accepts.
    fn refusal(verify: impl FnOnce()) -> String {
        let payload = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(verify)) {
            Ok(()) => panic!("the verifier accepted"),
            Err(payload) => payload,
        };
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    }

    fn sumcheck_config(
        aux: crate::protocol::config_generator::AuxSumcheckConfig,
    ) -> SumcheckConfig {
        match aux.generate_config() {
            Config::Sumcheck(config) => config,
            _ => panic!("expected a sumcheck config"),
        }
    }

    /// The first round below `proof` that is not a sumcheck round.
    fn below(proof: &mut SumcheckRoundProof) -> &mut RoundProof {
        match proof.next.as_deref_mut() {
            Some(RoundProof::Sumcheck(next)) => below(next),
            Some(round) => round,
            None => panic!("the chain ends in a sumcheck round"),
        }
    }

    fn simple(proof: &mut SumcheckRoundProof) -> &mut SimpleRoundProof {
        match below(proof) {
            RoundProof::Simple(simple) => simple,
            RoundProof::Intermediate(intermediate) => match intermediate.next.as_deref_mut() {
                Some(RoundProof::Simple(simple)) => simple,
                _ => panic!("expected a simple round after the intermediate one"),
            },
            RoundProof::Sumcheck(_) => unreachable!(),
        }
    }

    fn intermediate(proof: &mut SumcheckRoundProof) -> &mut IntermediateRoundProof {
        match below(proof) {
            RoundProof::Intermediate(intermediate) => intermediate,
            _ => panic!("expected an intermediate round"),
        }
    }

    /// A round with a non-power-of-two number of openings: the opening commitment is padded to
    /// four rows, three of which are placed, one placement each.
    #[test]
    fn three_openings_round_trip() {
        init_common();

        let generated = three_openings_aux().generate_config();
        let config = match &generated {
            crate::protocol::config::Config::Sumcheck(config) => config,
            _ => panic!("expected a sumcheck config"),
        };

        assert_eq!(config.opening_recursion.placements.len(), 3);
        assert_eq!(config.opening_recursion.segments(), 4);

        round_trip(config);
    }

    #[test]
    #[should_panic(expected = "proof ends before the configured round chain")]
    fn a_proof_cut_before_the_last_round_is_rejected() {
        init_common();

        let generated = three_openings_aux().generate_config();
        let config = match &generated {
            crate::protocol::config::Config::Sumcheck(config) => config,
            _ => panic!("expected a sumcheck config"),
        };

        round_trip_with(config, |proof| proof.next = None);
    }

    /// The verifier takes every size from the config and none from the proof: a proof whose
    /// shapes disagree with the config is refused before any of its entries is used, at every
    /// round kind, including shapes that would otherwise only skip a check.
    #[test]
    fn proof_shapes_follow_the_config() {
        use crate::common::ring_arithmetic::Representation;
        use crate::protocol::config::NextRoundCommitment;

        type Tamper = fn(&mut SumcheckRoundProof);
        fn one() -> RingElement {
            RingElement::constant(1, Representation::IncompleteNTT)
        }
        /// One ring element less in every column.
        fn drop_last_row(image: &mut crate::common::matrix::VerticallyAlignedMatrix<RingElement>) {
            let height = image.height;
            let mut index = 0;
            image.data.retain(|_| {
                index += 1;
                index % height != 0
            });
            image.height -= 1;
        }
        fn simple_commitment(
            commitment: &mut Option<NextRoundCommitment>,
        ) -> &mut crate::common::matrix::HorizontallyAlignedMatrix<RingElement> {
            match commitment {
                Some(NextRoundCommitment::Simple(commitment)) => commitment,
                _ => panic!("expected a basic next-round commitment"),
            }
        }

        let sumcheck_then_simple: &[(&str, Tamper)] = &[
            ("one round polynomial too few", |p| drop(p.polys.pop())),
            ("a quartic round polynomial", |p| {
                p.polys[0].num_coefficients = 5
            }),
            ("a round polynomial with a non-zero tail", |p| {
                p.polys[0].num_coefficients = 1
            }),
            ("an extra opening root entry", |p| {
                p.rc_opening_inner.push(one())
            }),
            ("no opening root", |p| p.rc_opening_inner.clear()),
            ("no constant-term claims", |p| p.constant_term_claims = None),
            ("one constant-term claim too few", |p| {
                drop(p.constant_term_claims.as_mut().unwrap().pop())
            }),
            ("no fine projection roots", |p| {
                p.rc_fine_projection_inner = None
            }),
            ("a coarse projection root under a fine projection", |p| {
                p.rc_coarse_projection_inner = Some(vec![])
            }),
            ("a projection norm claim the config does not ask for", |p| {
                p.projection_norm_claim = Some(one())
            }),
            ("no next-round commitment", |p| {
                p.next_round_commitment = None
            }),
            (
                "a recursive next-round commitment before a simple round",
                |p| p.next_round_commitment = Some(NextRoundCommitment::Recursive(vec![one()])),
            ),
            ("a narrower next-round commitment", |p| {
                let commitment = simple_commitment(&mut p.next_round_commitment);
                commitment.width -= 1;
                commitment
                    .data
                    .truncate(commitment.height * commitment.width);
            }),
            ("a batched projection image of height zero", |p| {
                simple(p).batched_projection_image.height = 0
            }),
            ("a projection image with no used columns", |p| {
                simple(p).projection_image_ct.used_cols = 0
            }),
            ("a projection image one ring element short", |p| {
                drop_last_row(&mut simple(p).projection_image_ct)
            }),
            (
                "a folded witness with more used columns than columns",
                |p| simple(p).folded_witness.used_cols = 77,
            ),
            ("a folded witness one row short", |p| {
                let folded = &mut simple(p).folded_witness;
                folded.height -= 1;
                folded.data.pop();
            }),
            ("an extra opening row", |p| {
                let opening = &mut simple(p).opening_rhs;
                opening.height += 1;
                opening.data.extend((0..opening.width).map(|_| one()));
            }),
            ("a non-zero last opening column", |p| {
                let opening = &mut simple(p).opening_rhs;
                let last = opening.width - 1;
                opening[(0, last)] = one();
            }),
        ];
        let through_an_intermediate_round: &[(&str, Tamper)] = &[
            ("one intermediate round polynomial too few", |p| {
                drop(intermediate(p).polys.pop())
            }),
            ("one intermediate opening row too few", |p| {
                let opening = &mut intermediate(p).opening_rhs;
                opening.height -= 1;
                opening.data.truncate(opening.height * opening.width);
            }),
            (
                "an intermediate batched projection image of height zero",
                |p| intermediate(p).batched_projection_image.height = 0,
            ),
            (
                "an intermediate projection image with no used columns",
                |p| intermediate(p).projection_image_ct.used_cols = 0,
            ),
            (
                "an intermediate projection image one ring element short",
                |p| drop_last_row(&mut intermediate(p).projection_image_ct),
            ),
            ("a recursive commitment out of an intermediate round", |p| {
                intermediate(p).next_round_commitment =
                    Some(NextRoundCommitment::Recursive(vec![one()]))
            }),
            ("a non-zero commitment padding row", |p| {
                let commitment = simple_commitment(&mut intermediate(p).next_round_commitment);
                *commitment.data.last_mut().unwrap() = one();
            }),
            (
                "a batched projection image of height zero after an intermediate round",
                |p| simple(p).batched_projection_image.height = 0,
            ),
        ];

        for (aux, cases) in [
            (three_openings_aux(), sumcheck_then_simple),
            (intermediate_aux(), through_an_intermediate_round),
        ] {
            init_common();
            let honest = Honest::prove(&sumcheck_config(aux));
            honest.verify(&honest.copy());
            for (case, tamper) in cases {
                let mut proof = honest.copy();
                tamper(&mut proof);
                let refusal = refusal(|| honest.verify(&proof));
                assert!(refusal.starts_with("proof shape"), "{case}: {refusal}");
            }
        }
    }

    /// The statement a round is checked against is sized by the config too: below the root it is
    /// the previous round's output.
    #[test]
    fn statement_shapes_follow_the_config() {
        init_common();
        let honest = Honest::prove(&sumcheck_config(three_openings_aux()));
        let proof = honest.copy();
        for (case, rc_commitment, claims) in [
            (
                "one claim too few",
                &honest.rc_commitment[..],
                &honest.claims[1..],
            ),
            ("no commitment root", &[][..], &honest.claims[..]),
        ] {
            let refusal = refusal(|| {
                honest.verify_in(
                    &mut init_verifier(&honest.crs, &honest.config),
                    rc_commitment,
                    claims,
                    &proof,
                )
            });
            assert!(refusal.starts_with("proof shape"), "{case}: {refusal}");
        }
    }

    fn three_openings_aux() -> crate::protocol::config_generator::AuxSumcheckConfig {
        use crate::protocol::config::SimpleConfig;
        use crate::protocol::config_generator::{
            AuxConfig, AuxProjection, AuxRecursionConfig, AuxSumcheckConfig,
        };

        AuxSumcheckConfig {
            exact_projection_norm: false,
            witness_height: 1024,
            witness_width: 16,
            projection_ratio: FINE_RATIO,
            projection_height: 256,
            basic_commitment_rank: 3,
            nof_openings: 3,
            commitment_recursion: AuxRecursionConfig {
                decomposition_base_log: 15,
                decomposition_chunks: 4,
                rank: 1,
                next: Some(Box::new(AuxRecursionConfig {
                    decomposition_base_log: 7,
                    decomposition_chunks: 8,
                    rank: 1,
                    next: None,
                })),
            },
            opening_recursion: AuxRecursionConfig {
                decomposition_base_log: 15,
                decomposition_chunks: 4,
                rank: 1,
                next: None,
            },
            projection_recursion: AuxProjection::Fine {
                recursion_constant_term: AuxRecursionConfig {
                    decomposition_base_log: 15,
                    decomposition_chunks: 2,
                    rank: 1,
                    next: None,
                },
                recursion_batched_projection: AuxRecursionConfig {
                    decomposition_base_log: 15,
                    decomposition_chunks: 4,
                    rank: 1,
                    next: None,
                },
            },
            witness_decomposition_chunks: 2,
            witness_decomposition_base_log: 15,
            next: Some(Box::new(AuxConfig::Simple(SimpleConfig {
                witness_height: 256,
                witness_width: 16,
                projection_ratio: crate::common::config::DEGREE,
                projection_height: 256,
                basic_commitment_rank: 2,
                witness_norm_bound: f64::INFINITY,
                projection_norm_bound: f64::INFINITY,
            }))),
        }
    }

    /// An honest proof decodes and verifies whatever the witness, including one that is all
    /// zero or zero but for one entry, whose proofs carry roles of a single octave.
    #[test]
    fn honest_proofs_of_sparse_witnesses_decode_and_verify() {
        use crate::common::ring_arithmetic::Representation;

        fn zero(len: usize) -> Vec<RingElement> {
            vec![RingElement::zero(Representation::IncompleteNTT); len]
        }
        fn one_entry(len: usize) -> Vec<RingElement> {
            let mut witness = zero(len);
            witness[len / 3] = RingElement::constant(5, Representation::IncompleteNTT);
            witness
        }

        for aux in [three_openings_aux(), intermediate_aux()] {
            let config = sumcheck_config(aux);
            for witness in [zero, one_entry] {
                init_common();
                let honest = Honest::prove_witness(&config, witness);
                honest.verify(&honest.copy());
            }
        }
    }

    /// The decoder allows exactly what an honest proof of the config declares: one coefficient or
    /// one round less refuses it, and a proof declaring more is refused before it is allocated,
    /// however few bytes its zeros take.
    #[test]
    fn a_proof_decodes_within_what_its_config_allows() {
        use crate::common::ring_arithmetic::Representation;
        use crate::protocol::wire::{from_bytes_within, Allowance, WireError};

        for aux in [three_openings_aux(), intermediate_aux()] {
            init_common();
            let honest = Honest::prove(&sumcheck_config(aux));
            let bytes = wire::to_bytes(&honest.proof);
            let allowance = Allowance::of(&honest.config);
            assert!(from_bytes_within(&bytes, allowance).is_ok());
            for short in [
                Allowance {
                    cells: allowance.cells - 1,
                    ..allowance
                },
                Allowance {
                    rounds: allowance.rounds - 1,
                    ..allowance
                },
            ] {
                assert_eq!(
                    from_bytes_within(&bytes, short).err(),
                    Some(WireError::Malformed)
                );
            }

            let mut flooded = honest.copy();
            flooded.rc_opening_inner.extend(
                std::iter::repeat_with(|| RingElement::zero(Representation::IncompleteNTT))
                    .take(1 << 14),
            );
            assert_eq!(
                wire::from_bytes_for(&honest.config, &wire::to_bytes(&flooded)).err(),
                Some(WireError::Malformed)
            );
        }
    }

    #[test]
    fn a_proof_decodes_only_from_its_own_encoding() {
        for (seed, aux) in [three_openings_aux(), intermediate_aux()]
            .into_iter()
            .enumerate()
        {
            init_common();
            let honest = Honest::prove(&sumcheck_config(aux));
            let bytes = wire::to_bytes(&honest.proof);
            let mut accepted = 0;
            for mutated in wire::tests::mutations(&bytes, 8000, seed as u64) {
                if let Ok(decoded) = wire::from_bytes_for(&honest.config, &mutated) {
                    assert_eq!(wire::to_bytes(&decoded), mutated);
                    accepted += 1;
                }
            }
            assert!(accepted > 0);
        }
    }

    /// A context serves one proof: its tables fold and its evaluations cache in place, so a
    /// second proof through the same context is refused outright rather than run against what the
    /// first one left behind.
    #[test]
    fn a_context_serves_one_proof() {
        init_common();
        let config = sumcheck_config(three_openings_aux());
        let crs = CRS::gen_prover_crs(&config);
        let mut prover_context = init_sumcheck(&crs, &config);
        let first = Honest::prove_in(&config, &crs, &mut prover_context, short_witness);
        let refusal_to_prove = refusal(|| {
            drop(Honest::prove_in(
                &config,
                &crs,
                &mut prover_context,
                short_witness,
            ))
        });
        assert!(
            refusal_to_prove.starts_with("a sumcheck context serves one proof"),
            "{refusal_to_prove}"
        );

        let second = Honest::prove(&config);
        let mut verifier_context = init_verifier(&first.crs, &config);
        first.verify_in(
            &mut verifier_context,
            &first.rc_commitment,
            &first.claims,
            &first.proof,
        );
        let refusal_to_verify = refusal(|| {
            second.verify_in(
                &mut verifier_context,
                &second.rc_commitment,
                &second.claims,
                &second.proof,
            )
        });
        assert!(
            refusal_to_verify.starts_with("a sumcheck context serves one proof"),
            "{refusal_to_verify}"
        );
        second.verify(&second.proof);
    }

    /// `three_openings_aux` with an intermediate round before the last one, whose basic
    /// commitment has a rank that is not a power of two and so a zero padding row.
    fn intermediate_aux() -> crate::protocol::config_generator::AuxSumcheckConfig {
        use crate::common::config::DEGREE;
        use crate::protocol::config::{IntermediateConfig, SimpleConfig};
        use crate::protocol::config_generator::AuxConfig;

        let mut aux = three_openings_aux();
        aux.next = Some(Box::new(AuxConfig::Intermediate(IntermediateConfig {
            witness_height: 256,
            witness_width: 16,
            projection_ratio: DEGREE,
            projection_height: 256,
            nof_openings: 2,
            basic_commitment_rank: 2,
            witness_decomposition_base_log: 15,
            witness_decomposition_chunks: 2,
            norm_bound: f64::INFINITY,
            projection_norm_bound: f64::INFINITY,
            next: Some(Box::new(Config::Simple(SimpleConfig {
                witness_height: 256,
                witness_width: 2,
                projection_ratio: DEGREE,
                projection_height: 256,
                basic_commitment_rank: 3,
                witness_norm_bound: f64::INFINITY,
                projection_norm_bound: f64::INFINITY,
            }))),
        })));
        aux
    }

    #[test]
    fn intermediate_round_trip() {
        init_common();
        round_trip(&sumcheck_config(intermediate_aux()));
    }

    /// `intermediate_aux` with four blocks in the fine projection of its intermediate round,
    /// where the fixture above has one: a block is `DEGREE / 4 * 256 / DEGREE = 64` of the 256
    /// witness rows on every ring. The verifier of the round weighs the image of block `b` by
    /// `c_0[b]`, which one block does not tell apart from weighing every block by `c_0[0]`.
    fn intermediate_blocks_aux() -> crate::protocol::config_generator::AuxSumcheckConfig {
        use crate::common::config::DEGREE;
        use crate::protocol::config_generator::AuxConfig;

        let mut aux = intermediate_aux();
        match aux.next.as_deref_mut() {
            Some(AuxConfig::Intermediate(intermediate)) => {
                assert_eq!(
                    (intermediate.witness_height, intermediate.projection_height),
                    (256, 256)
                );
                intermediate.projection_ratio = DEGREE / 4;
            }
            _ => panic!("expected an intermediate round"),
        }
        aux
    }

    #[test]
    fn intermediate_round_with_several_blocks_round_trip() {
        init_common();
        let honest = Honest::prove(&sumcheck_config(intermediate_blocks_aux()));
        let mut proof = honest.copy();
        // Four blocks of two ring elements each on `X^128 + 1`, of three on the trinomial ring.
        let image = &intermediate(&mut proof).projection_image_ct;
        let image_len = match crate::common::config::RING_FAMILY {
            crate::common::config::RingFamily::PowerOfTwo => 2,
            crate::common::config::RingFamily::Trinomial => 3,
        };
        assert_eq!((image.height, image.width), (4 * image_len, 16));
        // None of the four blocks has a zero image, which any weight would do for.
        for block in 0..4 {
            assert!(
                (0..image_len).any(|t| image[(block * image_len + t, 0)].v.iter().any(|&x| x != 0))
            );
        }
        honest.verify(&proof);
    }

    /// `Tr(x conj(x)) / N` of an element given by its centred coefficients, its squared canonical
    /// norm over the degree: `Σ x_i^2`, plus `Σ_{i < N/2} x_i x_{i + N/2}` for the trinomial
    /// family, where the two halves of an element are coupled.
    fn canonical_square(x: &[i128]) -> i128 {
        use crate::common::config::{RingFamily, RING_FAMILY};

        let mut square: i128 = x.iter().map(|v| v * v).sum();
        if RING_FAMILY == RingFamily::Trinomial {
            let half = x.len() / 2;
            square += (0..half).map(|i| x[i] * x[i + half]).sum::<i128>();
        }
        square
    }

    /// The balanced digits of `x` in base `2^base_log`: `x = Σ_j 2^{base_log j} d_j` with every
    /// digit but the last in `[-2^{base_log - 1}, 2^{base_log - 1})`, the last taking the rest.
    fn balanced_digits(mut x: i128, base_log: usize, chunks: usize) -> Vec<i128> {
        let base = 1i128 << base_log;
        let mut digits = Vec::with_capacity(chunks);
        for _ in 1..chunks {
            let digit = (x + base / 2).rem_euclid(base) - base / 2;
            digits.push(digit);
            x = (x - digit) / base;
        }
        digits.push(x);
        digits
    }

    /// What the exact projection-norm claim of a round with a fine projection is defined to be,
    /// from the image the round commits, split by committed row: for each row,
    /// `Σ_j 4^{base_log j} Tr(d_j conj(d_j)) / N` over the digit planes `d_j` of its ring
    /// elements. The image is one row for `X^N + 1`; for the trinomial family the element at
    /// `(r, col)` is in row `r mod 3`, element `r mod 3` of its block.
    fn projection_norm_by_row(
        image: &image_hook::Image,
        rows: usize,
        base_log: usize,
        chunks: usize,
    ) -> Vec<i128> {
        use crate::common::config::MOD_Q;
        use crate::common::ring_arithmetic::Representation;

        let mut by_row = vec![0i128; rows];
        for col in 0..image.width {
            for r in 0..image.height {
                let element = &image[(r, col)];
                assert_eq!(element.representation, Representation::Coefficients);
                let digits: Vec<Vec<i128>> = element
                    .v
                    .iter()
                    .map(|&v| {
                        let centred = if v > MOD_Q / 2 {
                            v as i128 - MOD_Q as i128
                        } else {
                            v as i128
                        };
                        balanced_digits(centred, base_log, chunks)
                    })
                    .collect();
                for plane in 0..chunks {
                    let d: Vec<i128> = digits.iter().map(|digits| digits[plane]).collect();
                    by_row[r % rows] += canonical_square(&d) << (2 * base_log * plane);
                }
            }
        }
        by_row
    }

    /// The rows a sumcheck round commits its fine projection image in at projection height 256:
    /// one for `X^N + 1`, and one per ring element of a block's image, `ceil(256 / 96) = 3`, for
    /// the trinomial family.
    const IMAGE_ROWS: usize = match crate::common::config::RING_FAMILY {
        crate::common::config::RingFamily::PowerOfTwo => 1,
        crate::common::config::RingFamily::Trinomial => 3,
    };

    /// An honest proof of `config`, with the fine projection image its first round committed.
    fn prove_recording_the_image(config: &SumcheckConfig) -> (Honest, image_hook::Image) {
        let recorded = std::rc::Rc::new(std::cell::RefCell::new(None));
        let sink = recorded.clone();
        let honest = image_hook::with(
            move |round, image| {
                if round == image_hook::Round::Sumcheck {
                    assert!(sink.borrow_mut().replace(image.clone()).is_none());
                }
            },
            || Honest::prove(config),
        );
        let image = recorded.borrow_mut().take().expect("a fine projection");
        (honest, image)
    }

    /// The exact projection-norm claim of a round with a fine projection is the sum over every
    /// row the image is committed in, recomputed here from the image and the definition of its
    /// digits. Each row has a share in it, so a claim over fewer rows is another value.
    #[test]
    fn the_exact_projection_norm_claim_covers_every_image_row() {
        use crate::common::config::MOD_Q;
        use crate::protocol::config::Projection;

        init_common();
        let mut aux = three_openings_aux();
        aux.exact_projection_norm = true;
        let config = sumcheck_config(aux);
        let recursion = match &config.projection_recursion {
            Projection::Fine(fine) => &fine.recursion_constant_term,
            _ => panic!("expected a fine projection"),
        };
        assert_eq!(recursion.placements.len(), IMAGE_ROWS);
        assert!(std::ptr::eq(
            config.projection_norm_scope().expect("the claim is on"),
            recursion
        ));

        let (honest, image) = prove_recording_the_image(&config);
        honest.verify(&honest.copy());

        let by_row = projection_norm_by_row(
            &image,
            IMAGE_ROWS,
            recursion.decomposition_base_log,
            recursion.decomposition_chunks,
        );
        assert!(by_row.iter().all(|&share| share > 0), "{by_row:?}");
        let claim = honest
            .proof
            .projection_norm_claim
            .as_ref()
            .expect("the round carries the claim")
            .trace_over_degree();
        assert_eq!(
            claim as i128,
            by_row.iter().sum::<i128>().rem_euclid(MOD_Q as i128),
            "{by_row:?}"
        );
    }

    /// The round trips of this module with the exact projection-norm claim on.
    #[test]
    fn exact_projection_norm_round_trips() {
        for mut aux in [three_openings_aux(), intermediate_aux()] {
            init_common();
            aux.exact_projection_norm = true;
            let config = sumcheck_config(aux);
            assert!(config.projection_norm_scope().is_some());
            let honest = Honest::prove(&config);
            assert!(honest.proof.projection_norm_claim.is_some());
            honest.verify(&honest.copy());
        }
    }

    fn intermediate_config(
        config: &mut SumcheckConfig,
    ) -> &mut crate::protocol::config::IntermediateConfig {
        match config.next.as_deref_mut() {
            Some(Config::Intermediate(intermediate)) => intermediate,
            _ => panic!("expected an intermediate round"),
        }
    }

    fn simple_config(config: &mut SumcheckConfig) -> &mut crate::protocol::config::SimpleConfig {
        match intermediate_config(config).next.as_deref_mut() {
            Some(Config::Simple(simple)) => simple,
            _ => panic!("expected a simple round after the intermediate one"),
        }
    }

    /// Every norm check of the verifier against the value it reads, over a chain of a sumcheck, an
    /// intermediate and a simple round.
    ///
    /// A norm claim `<w, conj(w)>` is held to `Tr / phi <= (fhat / phi) B^2` for its config bound
    /// `B`, where `fhat / phi` is 1 for `X^N + 1` and `144 / 96` for conductor 288 (proposal,
    /// section 2.3 item 3). So with `Tr / phi = t` in an honest proof, the round verifies under a
    /// `B` just above `sqrt(t / (fhat / phi))` and is refused under one just below. This holds for
    /// the three claims of a sumcheck round and for the claim of an intermediate round.
    ///
    /// The folded witness and the projection images that the last two rounds send are measured
    /// in the coefficient norm and held to their config bounds as they are, on every ring
    /// (section 2.3 item 1): the round verifies under a bound just above the norm of what was
    /// sent, and is refused just below.
    #[test]
    fn each_norm_check_is_held_to_its_config_bound() {
        use crate::common::config::{RingFamily, MOD_Q, RING_FAMILY};
        use crate::common::norms::NORMS_ENFORCED;

        let fhat_over_phi = match RING_FAMILY {
            RingFamily::PowerOfTwo => 1.0,
            RingFamily::Trinomial => 144.0 / 96.0,
        };
        /// The Euclidean norm of the centred coefficients of `elements`.
        fn coefficient_norm(elements: &[RingElement]) -> f64 {
            let squares: u128 = elements
                .iter()
                .flat_map(|element| element.v.iter())
                .map(|&v| {
                    let centred = if v > MOD_Q / 2 { MOD_Q - v } else { v } as u128;
                    centred * centred
                })
                .sum();
            (squares as f64).sqrt()
        }
        let trace_bound =
            |claim: &RingElement| (claim.trace_over_degree() as f64 / fhat_over_phi).sqrt();

        init_common();
        let mut aux = intermediate_aux();
        aux.exact_projection_norm = true;
        let mut honest = Honest::prove(&sumcheck_config(aux));
        let mut proof = honest.copy();

        let mut folded_witness = simple(&mut proof).folded_witness.data.clone();
        for element in folded_witness.iter_mut() {
            element.from_incomplete_ntt_to_strided_coefficients();
        }
        let checks: [(&str, f64, fn(&mut SumcheckConfig, f64)); 7] = [
            (
                "norm claim via inner-product",
                trace_bound(&proof.norm_claim),
                |config, bound| config.norm_bound = bound,
            ),
            (
                "most inner norm claim via inner-product",
                trace_bound(&proof.most_inner_norm_claim),
                |config, bound| config.most_inner_norm_bound = bound,
            ),
            (
                "projection image norm claim via inner-product",
                trace_bound(
                    proof
                        .projection_norm_claim
                        .as_ref()
                        .expect("the claim is on"),
                ),
                |config, bound| config.projection_norm_bound = bound,
            ),
            (
                "norm claim via inner-product (intermediate)",
                trace_bound(&intermediate(&mut proof).norm_claim),
                |config, bound| intermediate_config(config).norm_bound = bound,
            ),
            (
                "projection image in intermediate verifier",
                coefficient_norm(&intermediate(&mut proof).projection_image_ct.data),
                |config, bound| intermediate_config(config).projection_norm_bound = bound,
            ),
            (
                "folded witness in simple verifier",
                coefficient_norm(&folded_witness),
                |config, bound| simple_config(config).witness_norm_bound = bound,
            ),
            (
                "projection image in simple verifier",
                coefficient_norm(&simple(&mut proof).projection_image_ct.data),
                |config, bound| simple_config(config).projection_norm_bound = bound,
            ),
        ];
        for (label, tight, set) in checks {
            assert!(tight > 0.0 && tight.is_finite(), "{label}: {tight}");
            set(&mut honest.config, tight * (1.0 + 1e-9));
            honest.verify(&proof);

            set(&mut honest.config, tight * (1.0 - 1e-9));
            if NORMS_ENFORCED {
                let refusal = refusal(|| honest.verify(&proof));
                assert!(
                    refusal.starts_with(&format!("L2 norm of {label} = ")),
                    "{label}: {refusal}"
                );
            }
            set(&mut honest.config, f64::INFINITY);
        }
    }

    /// The padding of the image of block `block` of column `col` at projection height 256: the
    /// positions `256..288` of the block's three ring elements, the last 32 coefficients of the
    /// third.
    #[cfg(rokoko_family = "trinomial")]
    fn image_padding(image: &mut image_hook::Image, block: usize, col: usize) -> &mut [u64] {
        &mut image[(3 * block + 2, col)].v[256 - 2 * 96..]
    }

    /// The rounds that send the projection image in the clear refuse one whose padding is not
    /// zero. The prover here is honest but for the padding, so nothing else in its proof fails:
    /// the batching weights are zero on the padding, and the transcript absorbs what was sent.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn a_projection_image_sent_with_non_zero_padding_is_refused() {
        use image_hook::Round;

        /// 3 in every padding coefficient of every block.
        fn fill(image: &mut image_hook::Image) {
            for col in 0..image.width {
                for block in 0..image.height / 3 {
                    image_padding(image, block, col).fill(3);
                }
            }
        }
        /// A single coefficient: the last one of the last block of the last column.
        fn last(image: &mut image_hook::Image) {
            let (block, col) = (image.height / 3 - 1, image.width - 1);
            *image_padding(image, block, col).last_mut().unwrap() = 1;
        }
        /// The first padding coefficient of the first block of the first column.
        fn first(image: &mut image_hook::Image) {
            image_padding(image, 0, 0)[0] = crate::common::config::MOD_Q - 1;
        }

        let cases: [(_, Round, &str, fn(&mut image_hook::Image)); 6] = [
            (three_openings_aux(), Round::Simple, "simple", fill),
            (three_openings_aux(), Round::Simple, "simple", last),
            (intermediate_aux(), Round::Simple, "simple", first),
            (
                intermediate_aux(),
                Round::Intermediate,
                "intermediate",
                fill,
            ),
            (
                intermediate_blocks_aux(),
                Round::Intermediate,
                "intermediate",
                last,
            ),
            (
                intermediate_blocks_aux(),
                Round::Intermediate,
                "intermediate",
                first,
            ),
        ];
        for (aux, round, name, write) in cases {
            init_common();
            let config = sumcheck_config(aux);
            let dishonest = image_hook::with(
                move |at, image| {
                    if at == round {
                        write(image)
                    }
                },
                || Honest::prove(&config),
            );
            let refusal = refusal(|| dishonest.verify(&dishonest.copy()));
            assert_eq!(
                refusal,
                format!(
                    "proof shape: {name} round projection_image_ct has non-zero padding coefficients"
                )
            );
        }
    }

    /// A sumcheck round commits the projection image and does not send it, and nothing in the
    /// round constrains the padding of the committed image: a prover that fills it is accepted,
    /// with or without the exact projection-norm claim. The claim, when on, sums what was
    /// committed, the padding included.
    ///
    /// The prover here writes `-2^14` into the padding, the lowest digit in base `2^15`, so that
    /// the padding's share of the claim is positive whatever the block holds: `32 * 2^28` per
    /// block, of which the coupling with the 32 coefficients half an element below, whose digits
    /// are at most `2^14 - 1`, takes away at most `2^14 * 32 * (2^14 - 1)`.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn a_sumcheck_round_accepts_any_padding_in_the_image_it_commits() {
        use crate::common::config::MOD_Q;
        use crate::protocol::config::Projection;
        use image_hook::Round;

        for exact_projection_norm in [false, true] {
            init_common();
            let mut aux = three_openings_aux();
            aux.exact_projection_norm = exact_projection_norm;
            let config = sumcheck_config(aux);

            let committed = std::rc::Rc::new(std::cell::RefCell::new(None));
            let sink = committed.clone();
            let dishonest = image_hook::with(
                move |round, image| {
                    if round == Round::Sumcheck {
                        for col in 0..image.width {
                            for block in 0..image.height / 3 {
                                image_padding(image, block, col).fill(MOD_Q - (1 << 14));
                            }
                        }
                        assert!(sink.borrow_mut().replace(image.clone()).is_none());
                    }
                },
                || Honest::prove(&config),
            );
            let mut image = committed.borrow_mut().take().expect("a fine projection");
            dishonest.verify(&dishonest.copy());

            let Some(claim) = dishonest.proof.projection_norm_claim.as_ref() else {
                assert!(!exact_projection_norm);
                continue;
            };
            let recursion = match &config.projection_recursion {
                Projection::Fine(fine) => &fine.recursion_constant_term,
                _ => panic!("expected a fine projection"),
            };
            let (base_log, chunks) = (
                recursion.decomposition_base_log,
                recursion.decomposition_chunks,
            );
            assert_eq!(base_log, 15);
            let with_padding: i128 = projection_norm_by_row(&image, 3, base_log, chunks)
                .iter()
                .sum();
            assert_eq!(
                claim.trace_over_degree() as i128,
                with_padding.rem_euclid(MOD_Q as i128)
            );
            for col in 0..image.width {
                for block in 0..image.height / 3 {
                    image_padding(&mut image, block, col).fill(0);
                }
            }
            let zero_padded: i128 = projection_norm_by_row(&image, 3, base_log, chunks)
                .iter()
                .sum();
            assert!(with_padding > zero_padded);
        }
    }

    /// The columns of a fine projection's matrix fill whole ring elements. At height 256 and
    /// degree 96 that takes a ratio that is a multiple of 3: a config with the ratio 32 of the
    /// power-of-two rings is refused when it is generated.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn a_fine_projection_ratio_off_a_multiple_of_3_is_refused() {
        for ratio in [32, 47, 49] {
            let mut aux = three_openings_aux();
            aux.projection_ratio = ratio;
            let refusal = refusal(|| drop(aux.generate_config()));
            assert!(
                refusal.starts_with("the columns of the projection matrix must fill whole"),
                "ratio {ratio}: {refusal}"
            );
        }
        let mut aux = three_openings_aux();
        aux.projection_ratio = 48;
        drop(aux.generate_config());
    }

    /// A round whose folded witness is decomposed into three digit planes: the component is two
    /// dyadic blocks and the recomposition is a weighted sum over the planes.
    #[test]
    fn three_decomposition_chunks_round_trip() {
        use crate::protocol::config::SimpleConfig;
        use crate::protocol::config_generator::{
            AuxConfig, AuxProjection, AuxRecursionConfig, AuxSumcheckConfig,
        };

        init_common();

        let aux = AuxSumcheckConfig {
            exact_projection_norm: false,
            witness_height: 512,
            witness_width: 16,
            projection_ratio: FINE_RATIO,
            projection_height: 256,
            basic_commitment_rank: 3,
            nof_openings: 1,
            commitment_recursion: AuxRecursionConfig {
                decomposition_base_log: 15,
                decomposition_chunks: 4,
                rank: 1,
                next: Some(Box::new(AuxRecursionConfig {
                    decomposition_base_log: 7,
                    decomposition_chunks: 8,
                    rank: 1,
                    next: None,
                })),
            },
            opening_recursion: AuxRecursionConfig {
                decomposition_base_log: 15,
                decomposition_chunks: 4,
                rank: 1,
                next: None,
            },
            projection_recursion: AuxProjection::Fine {
                recursion_constant_term: AuxRecursionConfig {
                    decomposition_base_log: 15,
                    decomposition_chunks: 2,
                    rank: 1,
                    next: None,
                },
                recursion_batched_projection: AuxRecursionConfig {
                    decomposition_base_log: 15,
                    decomposition_chunks: 4,
                    rank: 1,
                    next: None,
                },
            },
            witness_decomposition_chunks: 3,
            witness_decomposition_base_log: 15,
            next: Some(Box::new(AuxConfig::Simple(SimpleConfig {
                witness_height: 256,
                witness_width: 16,
                projection_ratio: crate::common::config::DEGREE,
                projection_height: 256,
                basic_commitment_rank: 2,
                witness_norm_bound: f64::INFINITY,
                projection_norm_bound: f64::INFINITY,
            }))),
        };

        let generated = aux.generate_config();
        let config = match &generated {
            crate::protocol::config::Config::Sumcheck(config) => config,
            _ => panic!("expected a sumcheck config"),
        };

        // 512 * 3 is not a power of two, so the folded witness is two dyadic blocks.
        assert_eq!(config.folded_witness_placement.size, 1536);
        assert_eq!(config.folded_witness_placement.blocks.len(), 2);
        assert_eq!(
            config.folded_witness_placement.blocks[1].length,
            config.folded_witness_placement.blocks[0].length + 1
        );

        round_trip(config);
    }

    /// A coarse-projection round whose image leaves both i16 and the window of its two base-2^8
    /// digits, as the height-8192 level of a two-opening chain does in a few proofs out of a
    /// hundred: the round verifies only if the projection and the decomposition of the image both
    /// stay exact.
    #[test]
    fn coarse_projection_past_i16_round_trip() {
        use crate::protocol::config_generator::{
            AuxProjection, AuxRecursionConfig, AuxSumcheckConfig,
        };

        init_common();

        // The height-8192 level's recursions: base-2^7 commitments and base-2^8 projection
        // digits, each ending in one base-2^5 tail.
        let recursion = |decomposition_base_log, decomposition_chunks| AuxRecursionConfig {
            decomposition_base_log,
            decomposition_chunks,
            rank: 2,
            next: Some(Box::new(AuxRecursionConfig {
                decomposition_base_log: 5,
                decomposition_chunks: 11,
                rank: 1,
                next: None,
            })),
        };
        let aux = AuxSumcheckConfig {
            exact_projection_norm: false,
            witness_height: 1024,
            witness_width: 16,
            projection_ratio: 4,
            projection_height: 256,
            basic_commitment_rank: 2,
            nof_openings: 2,
            commitment_recursion: recursion(7, 8),
            opening_recursion: recursion(7, 8),
            projection_recursion: AuxProjection::Coarse(recursion(8, 2)),
            witness_decomposition_chunks: 2,
            witness_decomposition_base_log: 15,
            next: None,
        };

        let generated = aux.generate_config();
        let config = match &generated {
            crate::protocol::config::Config::Sumcheck(config) => config,
            _ => panic!("expected a sumcheck config"),
        };

        round_trip(config);
    }

    /// A component whose size is not a power of two occupies the blocks of its binary
    /// decomposition rather than one block of the next size up: three openings cost three
    /// opening rows, not four.
    #[test]
    fn non_power_of_two_component_does_not_round_up() {
        use crate::protocol::config_generator::{
            AuxProjection, AuxRecursionConfig, AuxSumcheckConfig,
        };

        init_common();

        let layout = |nof_openings: usize| AuxSumcheckConfig {
            exact_projection_norm: false,
            witness_height: 256,
            witness_width: 256,
            projection_ratio: 32,
            projection_height: 8,
            basic_commitment_rank: 1,
            nof_openings,
            commitment_recursion: AuxRecursionConfig {
                decomposition_base_log: 15,
                decomposition_chunks: 2,
                rank: 1,
                next: None,
            },
            opening_recursion: AuxRecursionConfig {
                decomposition_base_log: 15,
                decomposition_chunks: 4,
                rank: 1,
                next: None,
            },
            projection_recursion: AuxProjection::Skip,
            witness_decomposition_chunks: 2,
            witness_decomposition_base_log: 15,
            next: None,
        };

        let composed = |nof_openings: usize| match layout(nof_openings).generate_config() {
            crate::protocol::config::Config::Sumcheck(config) => config.composed_witness_length,
            _ => panic!("expected a sumcheck config"),
        };

        // folded witness 256*2, one commitment row 256*2, and `nof_openings` opening rows 256*4.
        let demanded = |nof_openings: usize| 512 + 512 + nof_openings * 1024;

        assert_eq!(demanded(3), 4096);
        assert_eq!(composed(3), 4096);

        assert_eq!(demanded(4), 5120);
        assert_eq!(composed(4), 8192);
    }
}

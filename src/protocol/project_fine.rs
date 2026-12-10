use std::any::Any;

use crate::{
    common::{
        arithmetic::{precompute_structured_values_fast, HALF_WAY_MOD_Q_RING_CF, LAZY_REDUCTION},
        config::{RingFamily, DEGREE, MOD_Q, NOF_BATCHES, RING_FAMILY},
        hash::HashWrapper,
        matrix::{HorizontallyAlignedMatrix, VerticallyAlignedMatrix},
        projection_matrix::ProjectionMatrix,
        ring_arithmetic::{Representation, RingElement},
    },
    hexl::bindings::{add_mod, eltwise_reduce_mod, multiply_mod},
    protocol::config::{ConfigBase, SimpleConfig},
};

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
use crate::{
    common::arithmetic::project_lanes_grouped, protocol::project_coarse::ternary_group_offsets,
};

// Shapes of the fine projection.
//
// `J` has `projection_height` rows and `projection_ratio * projection_height` columns, and acts
// on coefficients. One application reads a block of the witness, the ring elements whose
// coefficients are its columns, and writes `projection_height` coefficients, the image of the
// block, into whole ring elements.
//
// For `X^N + 1` the degree divides the projection height (256), and the image fills its
// elements. For the trinomial family (degree 96) it does not: the image of a block takes
// `ceil(256 / 96) = 3` ring elements and the last 32 coefficients of the third are zero. Nothing
// else is padded: the columns of `J` must fill whole ring elements, so `projection_ratio *
// projection_height` is a multiple of the degree.

/// Ring elements in one block of the witness: the columns of `J` over the degree.
pub const fn fine_block_len(projection_ratio: usize, projection_height: usize) -> usize {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => projection_ratio * (projection_height / DEGREE),
        RingFamily::Trinomial => {
            assert!(
                (projection_ratio * projection_height) % DEGREE == 0,
                "the columns of the projection matrix must fill whole ring elements: \
                 projection_ratio * projection_height must be a multiple of the degree"
            );
            projection_ratio * projection_height / DEGREE
        }
    }
}

/// Ring elements holding the image of one block: its `projection_height` coefficients, rounded
/// up to whole elements for the trinomial family.
pub const fn fine_image_len(projection_height: usize) -> usize {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => projection_height / DEGREE,
        RingFamily::Trinomial => projection_height.div_ceil(DEGREE),
    }
}

/// Blocks in a witness column of `witness_height` ring elements.
pub const fn fine_blocks(
    witness_height: usize,
    projection_ratio: usize,
    projection_height: usize,
) -> usize {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => (witness_height / projection_ratio) * DEGREE / projection_height,
        RingFamily::Trinomial => {
            let block_len = fine_block_len(projection_ratio, projection_height);
            assert!(
                witness_height % block_len == 0,
                "the witness height must be a multiple of the fine projection's block"
            );
            witness_height / block_len
        }
    }
}

/// Ring elements in the image of a witness column of `witness_height` ring elements:
/// [`fine_image_len`] per block.
pub const fn fine_image_height(
    witness_height: usize,
    projection_ratio: usize,
    projection_height: usize,
) -> usize {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => witness_height / projection_ratio,
        RingFamily::Trinomial => {
            fine_blocks(witness_height, projection_ratio, projection_height)
                * fine_image_len(projection_height)
        }
    }
}

/// How many rows a sumcheck round commits the image as. For `X^N + 1` it is one row, block after
/// block: the elements of a block are the low bits of the row index, and the batching tensor
/// `c_1` splits into a tensor over those elements times one over the coefficients of an element.
/// For the trinomial family `c_1` does not split along the elements, so the image is one row per
/// element of a block: row `t` holds element `t` of every block, and has its own weights
/// ([`image_element_weights`]).
pub const fn fine_image_rows(projection_height: usize) -> usize {
    match RING_FAMILY {
        RingFamily::PowerOfTwo => 1,
        RingFamily::Trinomial => fine_image_len(projection_height),
    }
}

/// The weights `c_1` puts on the coefficients of element `t` of a block's image. `c_1` has one
/// entry per row of `J`, and the image coefficients fill the block's elements in order, so
/// coefficient `i` of element `t` is position `t DEGREE + i` and weighs `c_1[t DEGREE + i]`. The
/// positions past the projection height are the zero padding of the last element, and weigh
/// zero: the batched image does not depend on what they hold.
#[cfg(rokoko_family = "trinomial")]
pub fn image_element_weights(c_1_values: &[u64], t: usize) -> [u64; DEGREE] {
    let mut weights = [0; DEGREE];
    let start = (t * DEGREE).min(c_1_values.len());
    let end = ((t + 1) * DEGREE).min(c_1_values.len());
    weights[..end - start].copy_from_slice(&c_1_values[start..end]);
    weights
}

/// Whether the padding of an image is zero: the coefficients past the projection height in the
/// last ring element of every block's image, the 32 positions `256..288` of a block's three
/// elements at height 256. An honest prover leaves them at zero, and `c_1` weighs them by zero,
/// so the batched image cannot tell: a verifier that holds the image looks at them. `image` is in
/// coefficient form with [`fine_image_len`] elements per block down each column, which its
/// caller has checked.
#[cfg(rokoko_family = "trinomial")]
pub fn fine_image_padding_is_zero(
    image: &VerticallyAlignedMatrix<RingElement>,
    projection_height: usize,
) -> bool {
    let image_len = fine_image_len(projection_height);
    // The coefficients of a block's last element that the rows of `J` fill.
    let filled = projection_height - (image_len - 1) * DEGREE;
    image.data.chunks_exact(image.height).all(|column| {
        column
            .chunks_exact(image_len)
            .all(|block| block[image_len - 1].v[filled..].iter().all(|&x| x == 0))
    })
}

/// The image of a sumcheck round as the rows it is committed in, each `witness.width * blocks`
/// long: element `t` of block `b` of column `col`, at `(b image_len + t, col)` of `image`, goes
/// to entry `col * blocks + b` of row `t`.
///
/// A commitment's input is cut into a power of two of rows, `segments`, so the three rows of a
/// height-256 image are followed by a fourth, zero row, as the rows of the openings are when
/// their number is not a power of two. Nothing reads the fourth row: `recursive_commit`
/// decomposes the rows that have a placement and commits zeros in place of the others, the next
/// round's witness has no placement for it, and neither the consistency relation nor a norm
/// claim has a term for it.
#[cfg(rokoko_family = "trinomial")]
pub fn fine_image_as_rows(
    image: &VerticallyAlignedMatrix<RingElement>,
    image_len: usize,
    segments: usize,
) -> Vec<RingElement> {
    assert!(image.height % image_len == 0 && image_len <= segments);
    let blocks = image.height / image_len;
    let row_len = image.width * blocks;
    let mut rows = vec![RingElement::zero(Representation::IncompleteNTT); segments * row_len];
    for col in 0..image.width {
        for block in 0..blocks {
            for t in 0..image_len {
                rows[t * row_len + col * blocks + block]
                    .clone_from(&image[(block * image_len + t, col)]);
            }
        }
    }
    rows
}

/// Computes J_batched = c'_1^T * J_embedded
///
/// J_embedded applies dual embedding: each coefficient j ∈ {-1,0,1} becomes a polynomial
/// where the constant term is j and non-constant terms are -j (to maintain inner product).
///
/// # Arguments
/// * `projection_matrix` - The projection matrix
/// * `c_1_values` - Precomputed c'_1 values (length = PROJECTION_HEIGHT)
///
/// # Returns
/// Vector of inner_width_ring ring elements representing the batched projection matrix
pub fn compute_j_batched(
    projection_matrix: &ProjectionMatrix,
    c_1_values: &[u64],
) -> Vec<RingElement> {
    // The output has inner_width_ring = projection_ratio × PROJECTION_HEIGHT / DEGREE
    // ring elements, one block of the witness.  Each ring element j_batched[i] accumulates:
    //   j_batched[i][d] = Σ_k  c_1[k] · J_embedded[k, i·DEGREE + d]
    // where J_embedded is the dual-embedded projection matrix.
    if !LAZY_REDUCTION {
        return compute_j_batched_exact(projection_matrix, c_1_values);
    }
    let inner_width_ring = fine_block_len(
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );
    let mut j_batched = vec![RingElement::zero(Representation::IncompleteNTT); inner_width_ring];

    // Initialise every coefficient to a large multiple of Q (a "halfway" value) so
    // that intermediate subtractions never underflow in unsigned arithmetic.
    // The final eltwise_reduce_mod at the bottom will fold this away.
    for el in j_batched.iter_mut() {
        el.set_from(&HALF_WAY_MOD_Q_RING_CF);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use std::arch::x86_64::*;

        let degree_blocks = DEGREE / 8;

        // Outer loop: iterate over the output ring elements.
        for i in 0..inner_width_ring {
            // `base_index` is the flat column offset into the projection matrix
            // that corresponds to the start of ring element `i`.
            let base_index = i * DEGREE;
            let row_ptr = j_batched[i].v.as_mut_ptr() as *mut i64;

            // Inner loop: for every row `k` of the projection matrix, scatter
            // c_1[k] (the batching weight for that row) into the ring element
            // according to J[k, base_index .. base_index + DEGREE].
            for k in 0..projection_matrix.projection_height {
                // Broadcast the k-th challenge weight into all 8 lanes of a zmm.
                let coeff_vec = unsafe { _mm512_set1_epi64(c_1_values[k] as i64) };
                unsafe {
                    // Raw pointers into the packed bitmask arrays for row k.
                    // `pos_masks`:      bit=1 ⇒ entry is +1;  bit=0 ⇒ entry is −1 (when non-zero).
                    // `non_zero_masks`: bit=1 ⇒ entry is ±1;  bit=0 ⇒ entry is 0.
                    let row_base = k * projection_matrix.width;
                    let kpos_row = projection_matrix.pos_masks().data.as_ptr().add(row_base);
                    let kinc_row = projection_matrix
                        .non_zero_masks()
                        .data
                        .as_ptr()
                        .add(row_base);

                    // Each bitmask byte covers 8 columns.  `base_chunk` is the byte
                    // index of the first column for ring element `i`.
                    let base_chunk = base_index >> 3;

                    for j_ in 0..degree_blocks {
                        let chunk = base_chunk + j_;
                        let k_pos = *kpos_row.add(chunk);
                        let k_inc = *kinc_row.add(chunk);

                        let add: __mmask8 = (k_inc & k_pos) as __mmask8;
                        let sub: __mmask8 = (k_inc & !k_pos) as __mmask8;

                        let base_ptr = row_ptr.add(j_ * 8);
                        let cur = _mm512_load_epi64(base_ptr);

                        let res = _mm512_mask_add_epi64(cur, add, cur, coeff_vec);
                        let res = _mm512_mask_sub_epi64(res, sub, res, coeff_vec);

                        _mm512_store_epi64(base_ptr, res);
                    }
                }
            }
        }
    }

    // --- Scalar fallback (non-AVX-512 platforms) -----------------------------------
    // Same logic, just indexes the projection matrix element-by-element through its
    // Index<(row, col)> impl and manually 4× unrolls for moderate throughput.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        tracing::debug!("Using scalar code for compute_j_batched");
        for i in 0..inner_width_ring {
            let row = &mut j_batched[i].v;
            let base_index = i * DEGREE;
            for k in 0..projection_matrix.projection_height {
                let coeff = c_1_values[k];
                let mut j = 0;

                // Scalar tail for remaining columns (DEGREE not divisible by 4).
                while j < DEGREE {
                    let col_index = base_index + j;
                    let (is_positive, is_non_zero) = &projection_matrix[(k, col_index)];
                    if *is_non_zero {
                        if *is_positive {
                            row[j] += coeff;
                        } else {
                            row[j] -= coeff;
                        }
                    }
                    j += 1;
                }
            }
        }
    }

    // Post-processing: reduce mod Q, convert to incomplete-NTT representation,
    // and conjugate so that j_batched is ready for inner-product multiplication
    // against the witness (which is also in incomplete-NTT form).
    for bp in j_batched.iter_mut() {
        unsafe {
            // Fold the HALF_WAY_MOD_Q bias back into [0, Q).
            eltwise_reduce_mod(bp.v.as_mut_ptr(), bp.v.as_mut_ptr(), DEGREE as u64, MOD_Q);
        }
        // Coefficients → incomplete-NTT for ring-element multiplication.
        bp.to_representation(Representation::IncompleteNTT);
        // Conjugation accounts for the dual embedding sign flip on non-constant terms.
        bp.conjugate_in_place();
    }

    j_batched
}

/// [`compute_j_batched`] for moduli past `LAZY_REDUCTION`, an exact reference path: the column
/// sums `s = c_1^T J` in `i128`, then their lift through the trace-dual basis in incomplete-NTT
/// form, so that `Tr(j_batched[i] x) / DEGREE = <s[i DEGREE..], cf(x)>`. The lift is the
/// conjugation for `X^N + 1`, and [`trace_dual_coefficients`] before it for the trinomial family.
///
/// [`trace_dual_coefficients`]: crate::common::ring_arithmetic::trace_dual_coefficients
fn compute_j_batched_exact(
    projection_matrix: &ProjectionMatrix,
    c_1_values: &[u64],
) -> Vec<RingElement> {
    let inner_width_ring = fine_block_len(
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );
    let sums = projection_matrix.signed_column_sums_mod(c_1_values, MOD_Q);
    sums.chunks_exact(DEGREE)
        .take(inner_width_ring)
        .map(|sums| {
            let mut el = RingElement::zero(Representation::Coefficients);
            el.v.copy_from_slice(sums);
            #[cfg(rokoko_family = "trinomial")]
            crate::common::ring_arithmetic::trace_dual_coefficients(&mut el.v);
            el.to_representation(Representation::IncompleteNTT);
            el.conjugate_in_place();
            el
        })
        .collect()
}

pub fn compute_j_batched_collectively(
    projection_matrix: &ProjectionMatrix,
    c_1_values: &[Vec<u64>; NOF_BATCHES],
) -> [Vec<RingElement>; NOF_BATCHES] {
    if !LAZY_REDUCTION {
        return std::array::from_fn(|b| compute_j_batched_exact(projection_matrix, &c_1_values[b]));
    }
    let inner_width_ring = fine_block_len(
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );
    let mut j_batched: [Vec<RingElement>; NOF_BATCHES] = std::array::from_fn(|_| {
        vec![RingElement::zero(Representation::IncompleteNTT); inner_width_ring]
    });

    for batch in j_batched.iter_mut() {
        for el in batch.iter_mut() {
            el.set_from(&HALF_WAY_MOD_Q_RING_CF);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni",
        target_feature = "aes",
        target_feature = "vaes"
    ))]
    let accumulated = unsafe {
        const CHUNKS: usize = DEGREE / 8;
        let rings: [*mut RingElement; NOF_BATCHES] =
            std::array::from_fn(|b| j_batched[b].as_mut_ptr());
        projection_matrix.accumulate_signed_sums::<NOF_BATCHES>(
            std::array::from_fn(|b| &c_1_values[b][..]),
            inner_width_ring * CHUNKS,
            |b, chunk| {
                (*rings[b].add(chunk / CHUNKS))
                    .v
                    .as_mut_ptr()
                    .add(8 * (chunk % CHUNKS)) as _
            },
        )
    };
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni",
        target_feature = "aes",
        target_feature = "vaes"
    )))]
    let accumulated = false;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if !accumulated {
        use std::arch::x86_64::*;

        const DEGREE_BLOCKS: usize = DEGREE / 8;

        for i in 0..inner_width_ring {
            let base_index = i * DEGREE;
            let row_ptrs: [*mut i64; NOF_BATCHES] =
                std::array::from_fn(|b| j_batched[b][i].v.as_mut_ptr() as *mut i64);
            let mut loaded_rows: [[__m512i; DEGREE_BLOCKS]; NOF_BATCHES] =
                std::array::from_fn(|b| {
                    std::array::from_fn(|j_| unsafe { _mm512_load_epi64(row_ptrs[b].add(j_ * 8)) })
                });
            for k in 0..projection_matrix.projection_height {
                unsafe {
                    let row_base = k * projection_matrix.width;
                    let kpos_row = projection_matrix.pos_masks().data.as_ptr().add(row_base);
                    let kinc_row = projection_matrix
                        .non_zero_masks()
                        .data
                        .as_ptr()
                        .add(row_base);
                    let base_chunk = base_index >> 3;

                    let coeff_vecs: [__m512i; NOF_BATCHES] =
                        std::array::from_fn(|b| _mm512_set1_epi64(c_1_values[b][k] as i64));

                    for j_ in 0..DEGREE_BLOCKS {
                        let chunk = base_chunk + j_;
                        let k_pos = *kpos_row.add(chunk);
                        let k_inc = *kinc_row.add(chunk);
                        let add: __mmask8 = (k_inc & k_pos) as __mmask8;
                        let sub: __mmask8 = (k_inc & !k_pos) as __mmask8;
                        for b in 0..NOF_BATCHES {
                            let coeff_vec = coeff_vecs[b];
                            loaded_rows[b][j_] = _mm512_mask_add_epi64(
                                loaded_rows[b][j_],
                                add,
                                loaded_rows[b][j_],
                                coeff_vec,
                            );
                            loaded_rows[b][j_] = _mm512_mask_sub_epi64(
                                loaded_rows[b][j_],
                                sub,
                                loaded_rows[b][j_],
                                coeff_vec,
                            );
                        }
                    }
                }
            }
            for (b, row) in loaded_rows.iter().enumerate() {
                for (j_, res) in row.iter().enumerate() {
                    unsafe {
                        _mm512_store_epi64(row_ptrs[b].add(j_ * 8), *res);
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    if !accumulated {
        use std::arch::aarch64::*;

        for i in 0..inner_width_ring {
            for block in 0..DEGREE / 8 {
                let chunk = i * DEGREE / 8 + block;
                unsafe {
                    let mut acc: [[uint64x2_t; 4]; NOF_BATCHES] = std::array::from_fn(|b| {
                        std::array::from_fn(|v| {
                            vld1q_u64(j_batched[b][i].v.as_ptr().add(8 * block + 2 * v))
                        })
                    });
                    for k in 0..projection_matrix.projection_height {
                        let (add, sub) = projection_matrix.neon_masks(k, chunk);
                        for b in 0..NOF_BATCHES {
                            let c = vdupq_n_u64(*c_1_values[b].get_unchecked(k));
                            for v in 0..4 {
                                acc[b][v] = vsubq_u64(
                                    vaddq_u64(acc[b][v], vandq_u64(c, add[v])),
                                    vandq_u64(c, sub[v]),
                                );
                            }
                        }
                    }
                    for b in 0..NOF_BATCHES {
                        for v in 0..4 {
                            vst1q_u64(
                                j_batched[b][i].v.as_mut_ptr().add(8 * block + 2 * v),
                                acc[b][v],
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx512f"),
        target_arch = "aarch64"
    )))]
    if !accumulated {
        for i in 0..inner_width_ring {
            let base_index = i * DEGREE;
            for k in 0..projection_matrix.projection_height {
                let mut j = 0;
                while j < DEGREE {
                    let col_index = base_index + j;
                    let (is_positive, is_non_zero) = &projection_matrix[(k, col_index)];
                    if *is_non_zero {
                        for b in 0..NOF_BATCHES {
                            let coeff = c_1_values[b][k];
                            if *is_positive {
                                j_batched[b][i].v[j] += coeff;
                            } else {
                                j_batched[b][i].v[j] -= coeff;
                            }
                        }
                    }
                    j += 1;
                }
            }
        }
    }
    for bp in j_batched.iter_mut() {
        for el in bp.iter_mut() {
            reduce_conjugate_to_incomplete_ntt(el);
        }
    }

    j_batched
}

// `reduce_conjugate_to_incomplete_ntt` and the lazy `compute_j_batched*` kernels assume `X^N + 1`
// (negacyclic reversal, `SLOT_DEGREE.ilog2()` de-interleaving); the trinomial family is past
// `LAZY_REDUCTION` and takes `compute_j_batched_exact`.
const _: () = assert!(!LAZY_REDUCTION || matches!(RING_FAMILY, RingFamily::PowerOfTwo));

/// The conjugate of `el mod q` in incomplete-NTT form, for `el` biased by `HALF_WAY_MOD_Q`.
///
/// Lazy kernels only: the AVX-512 path reverses `X^N + 1` coefficients and de-interleaves them by
/// `SLOT_DEGREE.ilog2()` steps, which is wrong for the degree-3 slots of the trinomial family, whose
/// modulus takes the exact path.
fn reduce_conjugate_to_incomplete_ntt(el: &mut RingElement) {
    assert!(
        LAZY_REDUCTION && RING_FAMILY == RingFamily::PowerOfTwo,
        "the lazy fine-projection kernels assume q < 2^50 and X^N + 1"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if el.representation == Representation::Coefficients {
        unsafe {
            use crate::common::{arithmetic::HALF_WAY_MOD_Q, config::SLOT_DEGREE};
            use std::arch::x86_64::*;
            const Z: usize = DEGREE / 8;
            let v = el.v.as_mut_ptr() as *mut __m512i;
            let x: [__m512i; Z] = std::array::from_fn(|z| _mm512_load_si512(v.add(z)));
            let bias = _mm512_set1_epi64((2 * *HALF_WAY_MOD_Q) as i64);
            let reversed = _mm512_setr_epi64(8, 7, 6, 5, 4, 3, 2, 1);
            let mut y: [__m512i; Z] = std::array::from_fn(|z| {
                let pair = _mm512_permutex2var_epi64(x[Z - 1 - z], reversed, x[(Z - z) % Z]);
                _mm512_sub_epi64(bias, pair)
            });
            y[0] = _mm512_mask_blend_epi64(1, y[0], x[0]);
            let evens = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let odds = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            for _ in 0..SLOT_DEGREE.ilog2() {
                let interleaved = y;
                for z in 0..Z / 2 {
                    let (a, b) = (interleaved[2 * z], interleaved[2 * z + 1]);
                    y[z] = _mm512_permutex2var_epi64(a, evens, b);
                    y[Z / 2 + z] = _mm512_permutex2var_epi64(a, odds, b);
                }
            }
            for z in 0..Z {
                _mm512_store_si512(v.add(z), y[z]);
            }
            eltwise_reduce_mod(el.v.as_mut_ptr(), el.v.as_mut_ptr(), DEGREE as u64, MOD_Q);
            el.representation = Representation::StridedCoefficients;
            el.from_strided_coefficients_to_incomplete_ntt_representation();
        }
        return;
    }
    unsafe {
        eltwise_reduce_mod(el.v.as_mut_ptr(), el.v.as_mut_ptr(), DEGREE as u64, MOD_Q);
    }
    el.to_representation(Representation::IncompleteNTT);
    el.conjugate_in_place();
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
const LANES: usize = 32;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
fn project_chunks_grouped(
    inputs: &[RingElement],
    in_len: usize,
    offsets: &[u64],
    projection_matrix: &ProjectionMatrix,
    outputs: &mut [RingElement],
) -> bool {
    use std::arch::x86_64::_mm512_setzero_si512;
    assert!(inputs.len() <= LANES * in_len);
    let mut lanes = vec![unsafe { _mm512_setzero_si512() }; in_len * DEGREE];
    let entries = lanes.as_mut_ptr() as *mut i16;
    for (c, chunk) in inputs.chunks(in_len).enumerate() {
        for (e, element) in chunk.iter().enumerate() {
            for (t, &x) in element.v.iter().enumerate() {
                let centered = if x > MOD_Q / 2 {
                    x as i64 - MOD_Q as i64
                } else {
                    x as i64
                };
                if centered.unsigned_abs() > i16::MAX as u64 {
                    return false;
                }
                unsafe { *entries.add((e * DEGREE + t) * LANES + c) = centered as i16 };
            }
        }
    }
    let h = projection_matrix.projection_height;
    let Some(sums) = project_lanes_grouped(&lanes, offsets, h) else {
        return false;
    };
    let sums = unsafe { std::slice::from_raw_parts(sums.as_ptr() as *const i32, h * LANES) };
    for (c, out) in outputs.chunks_mut(h / DEGREE).enumerate() {
        let rows = sums.chunks_exact(LANES).map(|row| row[c] as i64);
        for (x, sum) in out.iter_mut().flat_map(|out| out.v.iter_mut()).zip(rows) {
            *x = x.wrapping_add_signed(sum);
        }
    }
    true
}

/// Computes the coefficient-wise projection: `V = (I_d ⊗ J) · coeff(W)`.
///
/// This function projects the witness `W` through a structured projection matrix `J`.
///
/// # Mathematical structure
///
/// - `W ∈ R_q^{m × r}` is the witness matrix (input in NTT representation).
/// - `J ∈ {-1,0,1}^{n_rp × m_rp}` is the projection matrix (with `n_rp = PROJECTION_HEIGHT`).
/// - `coeff(W) ∈ Z_q^{m·DEGREE × r}` is the witness converted to coefficient representation.
/// - `V = (I_d ⊗ J) · coeff(W) ∈ Z_q^{d·n_rp × r}` is the projected result,
///   where `d = m / projection_ratio` and `I_d` is the `d×d` identity matrix.
///
/// The tensor product `(I_d ⊗ J)` means `J` is applied independently to each of
/// `d` blocks of the coefficient-represented witness. Each block has
/// `m_rp · DEGREE` coefficients.
///
/// # Output representation
///
/// `V` lives in `Z_q` (coefficient space) but is represented as ring elements for
/// efficiency: `V' = embed_coefficients(V) ∈ R_q^{d·n_rp / DEGREE × r}`.
/// This packs `DEGREE` consecutive coefficients of `V` into each ring element.
///
/// # AVX-512 acceleration
///
/// The inner-product loop (one output coefficient = one row of `J` dotted with a
/// sub-witness) is vectorised: each `u8` bitmask from [`ProjectionMatrix`] covers
/// 8 columns (= 8 witness `u64` coefficients = one `__m512i`).  The loop reads
/// the `pos` and `non_zero` masks, forms masked-add / masked-sub operations on
/// the accumulator, and 2× unrolls with a scalar tail.  The horizontal sum of
/// the accumulator is added to the output coefficient.
pub fn project_coefficients(
    witness: &VerticallyAlignedMatrix<RingElement>,
    projection_matrix: &ProjectionMatrix,
) -> VerticallyAlignedMatrix<RingElement> {
    project_coefficients_with::<{ !LAZY_REDUCTION }>(witness, projection_matrix)
}

/// [`project_coefficients`], with `EXACT` summing each row in `i128` instead of the biased
/// accumulators (any `q < 2^64`): an exact reference path.
fn project_coefficients_with<const EXACT: bool>(
    witness: &VerticallyAlignedMatrix<RingElement>,
    projection_matrix: &ProjectionMatrix,
) -> VerticallyAlignedMatrix<RingElement> {
    let mut witness_coeff = VerticallyAlignedMatrix {
        data: vec![
            RingElement::zero(Representation::IncompleteNTT);
            witness.height * witness.width
        ],
        width: witness.width,
        height: witness.height,
        used_cols: witness.width,
    };

    witness_coeff.data.clone_from_slice(&witness.data);

    for i in 0..witness_coeff.data.len() {
        witness_coeff.data[i].from_incomplete_ntt_to_strided_coefficients();
        // this is possible to operate on strided representation directly, but coeeficent rep is better for locality.
        witness_coeff.data[i].from_strided_coefficients_to_coefficients();
    }

    #[cfg(feature = "debug-hardness")]
    {
        use crate::common::norms::l2_norm_coeffs;
        tracing::debug!("Projecting coefficients with projection matrix:");
        let norm = l2_norm_coeffs(&witness_coeff.data);
        tracing::debug!("L2 norm of witness coefficients: {}", norm);
    }

    // Allocate the output matrix for the projected result
    // The projection reduces witness.height by projection_ratio (for the trinomial family, each
    // block of the witness to the `fine_image_len` ring elements of its image).
    // Result is in coefficient representation (will be packed into ring elements)
    let image_height = fine_image_height(
        witness.height,
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );
    let mut image_ct = VerticallyAlignedMatrix {
        data: vec![RingElement::zero(Representation::IncompleteNTT); image_height * witness.width],
        width: witness.width,
        height: image_height,
        used_cols: witness.width,
    };

    for el in image_ct.data.iter_mut() {
        el.set_from(&HALF_WAY_MOD_Q_RING_CF);
    }

    // Verify dimensions: each ring element in image corresponds to projection_ratio
    // ring elements in the witness (after applying the projection matrix J)
    debug_assert_eq!(image_ct.width, witness.width);
    #[cfg(not(rokoko_family = "trinomial"))]
    debug_assert_eq!(
        image_ct.height * projection_matrix.projection_ratio,
        witness.height
    );

    // A block of `in_len` witness elements projects to `out_len` image elements. The rows of `J`
    // fill them in order, which leaves the coefficients past the projection height in the last
    // one at zero.
    let out_len = fine_image_len(projection_matrix.projection_height);
    let in_len = fine_block_len(
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );
    assert!(image_ct.height.is_multiple_of(out_len));
    let chunks = witness.used_cols * (image_ct.height / out_len);
    let masked = |inputs: &[RingElement], outputs: &mut [RingElement]| {
        for (subwitness, projection_subimage) in
            inputs.chunks(in_len).zip(outputs.chunks_mut(out_len))
        {
            // Apply projection matrix J to this chunk
            // J has PROJECTION_HEIGHT rows (output coefficients)
            for inner_row in 0..projection_matrix.projection_height {
                // Map this output coefficient to its position in a ring element
                let current_projection_row = inner_row / DEGREE; // Which ring element
                let current_projection_coeff_index = inner_row % DEGREE; // Which coeff in that element

                let target = &mut projection_subimage[current_projection_row].v
                    [current_projection_coeff_index];
                // Compute the inner product: projection_subimage[inner_row] = J[inner_row, :] · subwitness
                // J has (projection_ratio * PROJECTION_HEIGHT) columns

                if EXACT {
                    // Replaces the bias: the sum is exact and already reduced.
                    *target = projection_matrix.signed_row_sum_mod(
                        inner_row,
                        |i| subwitness[i / DEGREE].v[i % DEGREE],
                        MOD_Q,
                    );
                    continue;
                }

                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                {
                    use std::arch::x86_64::*;

                    let total_cols = projection_matrix.projection_width;
                    debug_assert!(total_cols % 8 == 0);
                    let width = projection_matrix.width;
                    let blocks_per_ring = DEGREE / 8;

                    unsafe {
                        let row_base = inner_row * width;
                        let kpos_row = projection_matrix.pos_masks().data.as_ptr().add(row_base);
                        let kinc_row = projection_matrix
                            .non_zero_masks()
                            .data
                            .as_ptr()
                            .add(row_base);

                        // Two independent accumulators for ILP (instruction-level parallelism).
                        // Each holds a running sum of ±witness coefficients for this output coeff.
                        let mut acc0 = _mm512_setzero_si512();
                        let mut acc1 = _mm512_setzero_si512();

                        let mut chunk_idx = 0usize;

                        // 2× unrolled: each chunk covers 8 u64 witness coefficients (one __m512i).
                        while chunk_idx + 1 < width {
                            // Load the bitmask byte: bit k is set iff column (chunk*8+k) is non-zero / positive.
                            let k_pos0 = *kpos_row.add(chunk_idx);
                            let k_inc0 = *kinc_row.add(chunk_idx);

                            // Split into positive-add and negative-subtract masks.
                            let add0: __mmask8 = (k_inc0 & k_pos0) as __mmask8;
                            let sub0: __mmask8 = (k_inc0 & !k_pos0) as __mmask8;

                            // Map flat column index → (ring element index, offset within ring).
                            let ring0 = chunk_idx / blocks_per_ring;
                            let off0 = (chunk_idx - ring0 * blocks_per_ring) * 8;

                            let coeff0 = _mm512_load_epi64(
                                subwitness.get_unchecked(ring0).v.as_ptr().add(off0) as *const i64,
                            );

                            acc0 = _mm512_mask_add_epi64(acc0, add0, acc0, coeff0);
                            acc0 = _mm512_mask_sub_epi64(acc0, sub0, acc0, coeff0);

                            let k_pos1 = *kpos_row.add(chunk_idx + 1);
                            let k_inc1 = *kinc_row.add(chunk_idx + 1);

                            let add1: __mmask8 = (k_inc1 & k_pos1) as __mmask8;
                            let sub1: __mmask8 = (k_inc1 & !k_pos1) as __mmask8;

                            let ring1 = (chunk_idx + 1) / blocks_per_ring;
                            let off1 = ((chunk_idx + 1) - ring1 * blocks_per_ring) * 8;

                            let coeff1 = _mm512_load_epi64(
                                subwitness.get_unchecked(ring1).v.as_ptr().add(off1) as *const i64,
                            );

                            acc1 = _mm512_mask_add_epi64(acc1, add1, acc1, coeff1);
                            acc1 = _mm512_mask_sub_epi64(acc1, sub1, acc1, coeff1);

                            chunk_idx += 2;
                        }

                        // Scalar tail: handle the last chunk when width is odd.
                        if chunk_idx < width {
                            let k_pos = *kpos_row.add(chunk_idx);
                            let k_inc = *kinc_row.add(chunk_idx);

                            let add: __mmask8 = (k_inc & k_pos) as __mmask8;
                            let sub: __mmask8 = (k_inc & !k_pos) as __mmask8;

                            let ring = chunk_idx / blocks_per_ring;
                            let off = (chunk_idx - ring * blocks_per_ring) * 8;

                            let coeff = _mm512_load_epi64(
                                subwitness.get_unchecked(ring).v.as_ptr().add(off) as *const i64,
                            );

                            acc0 = _mm512_mask_add_epi64(acc0, add, acc0, coeff);
                            acc0 = _mm512_mask_sub_epi64(acc0, sub, acc0, coeff);
                        }

                        // Merge the two accumulators and horizontal-sum all 8 lanes
                        // into a single u64 that gets added to the output coefficient.
                        let acc = _mm512_add_epi64(acc0, acc1);
                        let sum = _mm512_reduce_add_epi64(acc) as u64;
                        *target = target.wrapping_add(sum);
                    }
                }

                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;

                    // NEON has no masked add/sub; AND coefficients against these lane masks.
                    static MASK_LUT: [[i64; 2]; 4] = [[0, 0], [-1, 0], [0, -1], [-1, -1]];

                    let width = projection_matrix.width;
                    let blocks_per_ring = DEGREE / 8;
                    debug_assert!(projection_matrix.projection_width % 8 == 0);

                    unsafe {
                        let row_base = inner_row * width;
                        let kpos_row = projection_matrix.pos_masks().data.as_ptr().add(row_base);
                        let knz_row = projection_matrix
                            .non_zero_masks()
                            .data
                            .as_ptr()
                            .add(row_base);

                        // Four 2-lane accumulators for ILP, mirroring the AVX-512 path's two.
                        let mut acc0 = vdupq_n_s64(0);
                        let mut acc1 = vdupq_n_s64(0);
                        let mut acc2 = vdupq_n_s64(0);
                        let mut acc3 = vdupq_n_s64(0);

                        for chunk_idx in 0..width {
                            let nz_byte = *knz_row.add(chunk_idx);
                            let pos_byte = *kpos_row.add(chunk_idx);
                            // Split into positive-add and negative-subtract masks.
                            let add_byte = nz_byte & pos_byte;
                            let sub_byte = nz_byte & !pos_byte;

                            let ring_idx = chunk_idx / blocks_per_ring;
                            let lane_offset = (chunk_idx - ring_idx * blocks_per_ring) * 8;
                            let coeffs_ptr = subwitness
                                .get_unchecked(ring_idx)
                                .v
                                .as_ptr()
                                .add(lane_offset)
                                as *const i64;

                            macro_rules! step {
                                ($acc:ident, $lane_off:expr, $bit_shift:expr) => {{
                                    let coeff = vld1q_s64(coeffs_ptr.add($lane_off));
                                    let add_mask = vld1q_s64(
                                        MASK_LUT[((add_byte >> $bit_shift) & 0b11) as usize]
                                            .as_ptr(),
                                    );
                                    let sub_mask = vld1q_s64(
                                        MASK_LUT[((sub_byte >> $bit_shift) & 0b11) as usize]
                                            .as_ptr(),
                                    );
                                    let to_add = vandq_s64(coeff, add_mask);
                                    let to_sub = vandq_s64(coeff, sub_mask);
                                    $acc = vaddq_s64($acc, vsubq_s64(to_add, to_sub));
                                }};
                            }

                            step!(acc0, 0, 0);
                            step!(acc1, 2, 2);
                            step!(acc2, 4, 4);
                            step!(acc3, 6, 6);
                        }

                        let acc01 = vaddq_s64(acc0, acc1);
                        let acc23 = vaddq_s64(acc2, acc3);
                        let total = vaddq_s64(acc01, acc23);
                        let sum = vaddvq_s64(total) as u64;
                        *target = target.wrapping_add(sum);
                    }
                }

                #[cfg(not(any(
                    all(target_arch = "x86_64", target_feature = "avx512f"),
                    target_arch = "aarch64",
                )))]
                {
                    let total_cols =
                        projection_matrix.projection_ratio * projection_matrix.projection_height;
                    for i in 0..total_cols {
                        let (is_positive, is_non_zero) = &projection_matrix[(inner_row, i)];
                        if !*is_non_zero {
                            continue;
                        }

                        // Add or subtract the witness coefficient depending on J's sign
                        if *is_positive {
                            *target += subwitness[i / DEGREE].v[i % DEGREE];
                        } else {
                            *target -= subwitness[i / DEGREE].v[i % DEGREE];
                        }
                    }
                }
            }
        }
    };
    let inputs = &witness_coeff.data[..chunks * in_len];
    let outputs = &mut image_ct.data[..chunks * out_len];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    if EXACT {
        // The grouped kernel adds its sums onto the bias, which the exact path does not set: it
        // and its offsets are for the lazy path alone.
        masked(inputs, outputs);
    } else {
        let offsets = ternary_group_offsets(projection_matrix);
        for (outputs, inputs) in outputs
            .chunks_mut(LANES * out_len)
            .zip(inputs.chunks(LANES * in_len))
        {
            if !project_chunks_grouped(inputs, in_len, &offsets, projection_matrix, outputs) {
                masked(inputs, outputs);
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512bw")))]
    masked(inputs, outputs);
    for el in image_ct.data.iter_mut() {
        unsafe {
            eltwise_reduce_mod(el.v.as_mut_ptr(), el.v.as_mut_ptr(), DEGREE as u64, MOD_Q);
        }
    }

    #[cfg(feature = "debug-hardness")]
    {
        use crate::common::norms::l2_norm_coeffs;
        let norm = l2_norm_coeffs(&image_ct.data);
        tracing::debug!("L2 norm of projected witness coefficients: {}", norm);
    }
    image_ct
}

/// Computes batched projection: `c'^T V` where `V = (I_d ⊗ embed_dual(J)) · W`.
///
/// Instead of computing the full projection `V` and then batching, we perform the
/// batching during the projection computation using a tensor product decomposition.
///
/// # Mathematical structure
///
/// - `W ∈ R_q^{m × r}` is the witness matrix.
/// - `J ∈ {-1,0,1}^{n_rp × m_rp}` is the projection matrix (`n_rp = PROJECTION_HEIGHT`).
/// - `V = (I_d ⊗ embed_dual(J)) · W ∈ R^{d·n_rp × r}` is the projected result.
/// - `c'` is the batching challenge, decomposed as `c' = c'_0 ⊗ c'_1` where:
///   * `c'_0 ∈ Z^d` batches over coefficient blocks in the image.
///   * `c'_1 ∈ Z^{n_rp}` batches over `PROJECTION_HEIGHT` coefficients.
///   * `d = witness.height / (projection_ratio * PROJECTION_HEIGHT / DEGREE)`, the number of
///     blocks ([`fine_blocks`]): a block is the `projection_ratio * PROJECTION_HEIGHT / DEGREE`
///     ring elements whose coefficients are the columns of `J`.
///
/// # Algorithm
///
/// 1. `J_batched = c'_1^T · J_embedded` (batch projection matrix rows with dual embedding).
/// 2. `result = c'_0^T ⊗ J_batched · W` (tensor and vector-matrix product).
///
/// Each `c'_i` is structured as a tensor product: `c'_i = ⊗ (1 - l_j, l_j)`.
/// This allows sampling only `log(|c'_i|)` random values (the layers `l_j`)
/// and computing any `c'_i[k]` on-the-fly from the binary representation of `k`.

pub struct BatchedProjectionChallenges {
    pub c_0_values: Vec<u64>,
    pub c_1_values: Vec<u64>,
    pub c_1_layers: Vec<u64>,
    pub c_2_values: Vec<u64>, // column challenges, consumed in the sumcheck loader
    pub j_batched: Vec<RingElement>, // this is technically not needed, but since it's computed anyway, we return it for reuse
}

pub struct BatchedProjectionChallengesSuccinct {
    pub c_0_layers: Vec<u64>,
    pub c_1_layers: Vec<u64>,
    pub c_2_layers: Vec<u64>, // for columns, not used here but for consistency
    pub j_batched: Vec<RingElement>, // this is technically not needed, but since it's computed anyway, we return it for reuse
}

pub struct BatchedProjectionChallengesSuccinctWithoutJBatched {
    pub c_0_layers: Vec<u64>,
    pub c_1_layers: Vec<u64>,
    pub c_2_layers: Vec<u64>, // for columns, not used here but for consistency
}

pub fn sample_layers(
    projection_matrix: &ProjectionMatrix,
    witness_width: usize,
    witness_height: usize,
    hash_wrapper: &mut HashWrapper,
) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    // Sample structured challenge layers
    let d = fine_blocks(
        witness_height,
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );

    let c_0_layers: Vec<u64> = (0..d.ilog2())
        .map(|_| hash_wrapper.sample_u64_mod_q())
        .collect();

    let c_1_layers: Vec<u64> = (0..projection_matrix.projection_height.ilog2())
        .map(|_| hash_wrapper.sample_u64_mod_q())
        .collect();

    let c_2_layers: Vec<u64> = (0..witness_width.ilog2())
        .map(|_| hash_wrapper.sample_u64_mod_q())
        .collect();

    (c_0_layers, c_1_layers, c_2_layers)
}

fn batch_projection_into(
    result: &mut [RingElement],
    witness: &VerticallyAlignedMatrix<RingElement>,
    projection_matrix: &ProjectionMatrix,
    hash_wrapper: &mut HashWrapper,
    is_simple_config: bool,
) -> BatchedProjectionChallenges {
    //     .map(|_| hash_wrapper.sample_u64_mod_q())
    //     .collect();

    // let c_1_layers: Vec<u64> = (0..PROJECTION_HEIGHT.ilog2())
    //     .map(|_| hash_wrapper.sample_u64_mod_q())
    //     .collect();
    let (c_0_layers, c_1_layers, c_2_layers) = sample_layers(
        projection_matrix,
        if is_simple_config { 1 } else { witness.width },
        witness.height,
        hash_wrapper,
    );
    // Precompute all structured row values for c_0 and c_1
    // For k layers, we compute all 2^k values in O(2^k) time

    let c_0_values = precompute_structured_values_fast(&c_0_layers);
    let c_1_values = precompute_structured_values_fast(&c_1_layers);
    let c_2_values = precompute_structured_values_fast(&c_2_layers);

    // ===== Step 1: Batch projection matrix with dual embedding =====
    let j_batched = compute_j_batched(projection_matrix, &c_1_values);
    let inner_width_ring = fine_block_len(
        projection_matrix.projection_ratio,
        projection_matrix.projection_height,
    );

    // ===== Step 2: Apply c'_0 batching and compute final inner product =====
    // Process each column independently (no batching across columns)
    // For each column, split witness into num_chunks chunks where each chunk
    // corresponds to one application of the projection matrix.
    // We compute for each column: result[col] = Σ_chunk c'_0[chunk] * <J_batched, W[chunk, col]>
    let num_chunks = witness.height / inner_width_ring;

    for col in 0..witness.used_cols {
        let mut col_result = RingElement::zero(Representation::IncompleteNTT);

        for chunk in 0..num_chunks {
            let c_0_coeff = c_0_values[chunk];
            let mut chunk_result = RingElement::zero(Representation::IncompleteNTT);

            // Inner product of j_batched with the corresponding chunk of witness column
            for i in 0..inner_width_ring {
                let mut temp = RingElement::zero(Representation::IncompleteNTT);
                temp *= (&witness[(chunk * inner_width_ring + i, col)], &j_batched[i]);
                chunk_result += &temp;
            }

            // Multiply by c_0 coefficient and accumulate
            for deg in 0..DEGREE {
                unsafe {
                    let temp = multiply_mod(chunk_result.v[deg], c_0_coeff, MOD_Q);
                    col_result.v[deg] = add_mod(col_result.v[deg], temp, MOD_Q);
                }
            }
        }

        result[col] = col_result;
    }

    //////

    BatchedProjectionChallenges {
        c_0_values,
        c_1_values,
        c_1_layers,
        c_2_values,
        j_batched,
    }
}

pub fn batch_projection_n_times(
    witness: &VerticallyAlignedMatrix<RingElement>,
    projection_matrix: &ProjectionMatrix,
    hash_wrapper: &mut HashWrapper,
    is_simple_config: bool,
) -> (
    HorizontallyAlignedMatrix<RingElement>,
    [BatchedProjectionChallenges; NOF_BATCHES],
) {
    let mut result = HorizontallyAlignedMatrix {
        data: vec![RingElement::zero(Representation::IncompleteNTT); NOF_BATCHES * witness.width],
        width: witness.width,
        height: NOF_BATCHES,
    };
    let challenges = std::array::from_fn(|b| {
        batch_projection_into(
            &mut result.row_slice_mut(b),
            witness,
            projection_matrix,
            hash_wrapper,
            is_simple_config,
        )
    });

    // let expanded_c_0 = challenges[0]
    //     .c_0_values
    //     .iter()
    //     .map(|&x| RingElement::constant(x, Representation::IncompleteNTT))
    //     .collect::<Vec<RingElement>>();

    // let j_folded_expanded = tensor_product(&expanded_c_0, &challenges[0].j_batched);

    // // let ip = inner_product(
    // //     &j_folded_expanded,
    // //     witness.col(0)
    // // );

    // let mut ip = RingElement::zero(Representation::IncompleteNTT);
    // for i in 0..j_folded_expanded.len() {
    //     let mut temp = RingElement::zero(Representation::IncompleteNTT);
    //     temp *= (&witness[(i, 0)], &j_folded_expanded[i]);
    //     ip += &temp;
    // }

    // debug_assert_eq!(
    //     ip,
    //     result[(1, 0)],
    //     "Tensor product folding should match batched projection"
    // );
    // let mut challenges = Vec::with_capacity(n);
    // for i in 0..n {
    //     challenges.push(batch_projection_into(
    //         &mut result.row_slice_mut(i),
    //         witness,
    //         projection_matrix,
    //         hash_wrapper,
    //     ));
    // }
    (result, challenges)
}

pub fn verifier_sample_projection_challenges(
    projection_matrix: &ProjectionMatrix,
    // config: &Config,
    config: &dyn ConfigBase,
    hash_wrapper: &mut HashWrapper,
) -> BatchedProjectionChallengesSuccinctWithoutJBatched {
    let is_simple_config = (config as &dyn Any).is::<SimpleConfig>(); // we don't batch over columns in simple config

    let (c_0_layers, c_1_layers, c_2_layers) = sample_layers(
        projection_matrix,
        if is_simple_config {
            1
        } else {
            config.witness_width()
        },
        config.witness_height(),
        hash_wrapper,
    );

    // let c_1_values = precompute_structured_values_fast(&c_1_layers);
    // let j_batched = compute_j_batched(projection_matrix, &c_1_values);

    BatchedProjectionChallengesSuccinctWithoutJBatched {
        c_0_layers,
        c_1_layers,
        c_2_layers,
        // j_batched,
    }
}

pub fn verifier_sample_projection_challenges_collectively(
    projection_matrix: &ProjectionMatrix,
    config: &dyn ConfigBase,
    hash_wrapper: &mut HashWrapper,
) -> [BatchedProjectionChallengesSuccinct; NOF_BATCHES] {
    let challenges: [BatchedProjectionChallengesSuccinctWithoutJBatched; NOF_BATCHES] = {
        //let _s = tracing::info_span!("sample_projection_challenges::layers").entered();
        std::array::from_fn(|_| {
            verifier_sample_projection_challenges(projection_matrix, config, hash_wrapper)
        })
    };

    let js_batched = {
        //let _s = tracing::info_span!("sample_projection_challenges::j_batched").entered();
        let c_1_values_batches: [Vec<u64>; NOF_BATCHES] = {
            //let _s = tracing::info_span!("j_batched::c_1_values").entered();
            std::array::from_fn(|i| precompute_structured_values_fast(&challenges[i].c_1_layers))
        };
        compute_j_batched_collectively(projection_matrix, &c_1_values_batches)
    };

    js_batched
        .into_iter()
        .zip(challenges.into_iter())
        .map(
            |(j_batched, challenge)| BatchedProjectionChallengesSuccinct {
                c_0_layers: challenge.c_0_layers,
                c_1_layers: challenge.c_1_layers,
                c_2_layers: challenge.c_2_layers,
                j_batched: j_batched,
            },
        )
        .collect::<Vec<BatchedProjectionChallengesSuccinct>>()
        .try_into()
        .unwrap_or_else(|_| panic!("Expected NOF_BATCHES challenges"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{hexl::bindings::sub_mod, protocol::sumchecks::helpers::tensor_product_u64};

    #[test]
    fn test_batch_projection() {
        // Test that batch_projection correctly computes c'^t * vec(V)
        // where V = project_coefficients(witness), checked separately for each column
        //
        // This verifies the correctness of the batched projection algorithm by:
        // 1. Computing V explicitly via project_coefficients
        // 2. Computing the same result efficiently via batch_projection
        // 3. Sampling the same random challenges for both
        // 4. For each column: manually computing c'^t * vec(V[:, col])
        // 5. Comparing all results to ensure consistency

        // Two blocks per column. The columns of `J` fill whole ring elements, so a ratio is a
        // multiple of 3 at degree 96 and height 256: ratio 3 is a block of 8 elements.
        let (ratio, height) = match RING_FAMILY {
            RingFamily::PowerOfTwo => (2, 8),
            RingFamily::Trinomial => (3, 16),
        };
        let witness = VerticallyAlignedMatrix {
            data: vec![RingElement::random(Representation::IncompleteNTT); 2 * height],
            width: 2,
            height,
            used_cols: 2,
        };

        let mut projection_matrix = ProjectionMatrix::new(ratio, 256);
        let mut hash_wrapper = HashWrapper::new();
        projection_matrix.sample(&mut hash_wrapper);

        // Compute the full projection V = (I_d ⊗ J) * coeff(W) explicitly
        let image_ct = project_coefficients(&witness, &projection_matrix);

        let (c_0_layers, c_1_layers, _c_2_layers) = sample_layers(
            &projection_matrix,
            witness.width,
            witness.height,
            &mut hash_wrapper,
        );

        let c_0_values = precompute_structured_values_fast(&c_0_layers);
        let c_1_values = precompute_structured_values_fast(&c_1_layers);

        // Ring elements per block of the image; the last one is zero-padded when the degree
        // does not divide the projection height.
        let image_len = fine_image_len(projection_matrix.projection_height);
        let num_chunks_in_image = image_ct.height / image_len;
        if RING_FAMILY == RingFamily::Trinomial {
            assert_eq!((image_len, num_chunks_in_image), (3, 2));
        }

        // Compute expected results for each column separately
        let mut expected_cts = vec![0u64; witness.width];

        for col in 0..image_ct.width {
            let mut expected_ct = 0u64;

            for chunk_idx in 0..num_chunks_in_image {
                let c_0_coeff = c_0_values[chunk_idx];
                // Each chunk contains projection_matrix.projection_height coefficients
                for coeff_idx in 0..projection_matrix.projection_height {
                    let c_1_coeff = c_1_values[coeff_idx];
                    // Map flat coefficient index to (row, degree) in the ring element matrix
                    let row_in_chunk = coeff_idx / DEGREE; // Which ring element in this chunk
                    let deg = coeff_idx % DEGREE; // Which coefficient in that ring element
                    let row = chunk_idx * image_len + row_in_chunk;
                    unsafe {
                        // The challenge at this position is c'_0[chunk] * c'_1[coeff]
                        let c_combined = multiply_mod(c_0_coeff, c_1_coeff, MOD_Q);

                        let temp = multiply_mod(image_ct[(row, col)].v[deg], c_combined, MOD_Q);
                        expected_ct = add_mod(expected_ct, temp, MOD_Q);
                    }
                }
            }

            expected_cts[col] = expected_ct;
        }

        // Now compute using the optimized batch_projection which does both operations in one pass
        // Create a fresh hash_wrapper to sample the same challenges
        let mut hash_wrapper2 = HashWrapper::new();
        projection_matrix.sample(&mut hash_wrapper2); // Consume same randomness to sync state

        let mut result = vec![RingElement::zero(Representation::IncompleteNTT); witness.width];
        batch_projection_into(
            &mut result,
            &witness,
            &projection_matrix,
            &mut hash_wrapper2,
            false,
        );

        // Check each column separately: `Tr/phi` of the batched image, its constant term for
        // `X^N + 1`.
        for col in 0..witness.width {
            debug_assert_eq!(
                result[col].trace_over_degree(), expected_cts[col],
                "batch_projection column {} should produce the same result as computing project_coefficients followed by batching",
                col
            );
        }
    }

    #[test]
    fn coefficients_project_as_defined_in_batches_and_alone() {
        crate::common::init_common();
        // Blocks of 64 ring elements on the default ring and on the trinomial one, where a
        // ratio is a multiple of 3.
        let (ratio, rows) = match RING_FAMILY {
            RingFamily::PowerOfTwo => (32, 256),
            RingFamily::Trinomial => (24, 256),
        };
        let mut projection_matrix = ProjectionMatrix::new(ratio, rows);
        projection_matrix.sample(&mut HashWrapper::new());
        let out_len = fine_image_len(rows);
        let in_len = fine_block_len(ratio, rows);
        let (height, width, used_cols) = (in_len * 40, 3, 2);
        for bound in [Some(2048), None] {
            let mut data: Vec<RingElement> = (0..height * width)
                .map(|_| match bound {
                    Some(bound) => {
                        RingElement::random_bounded(Representation::IncompleteNTT, bound)
                    }
                    None => RingElement::random(Representation::IncompleteNTT),
                })
                .collect();
            for x in data[used_cols * height..].iter_mut() {
                *x = RingElement::zero(Representation::IncompleteNTT);
            }
            let witness = VerticallyAlignedMatrix {
                data,
                width,
                height,
                used_cols,
            };
            let image = project_coefficients(&witness, &projection_matrix);
            for col in 0..width {
                for chunk in 0..height / in_len {
                    let coefficients: Vec<i128> = witness
                        .col_slice(col, in_len * chunk, in_len * (chunk + 1))
                        .iter()
                        .flat_map(|x| {
                            let mut x = x.clone();
                            x.from_incomplete_ntt_to_strided_coefficients();
                            x.from_strided_coefficients_to_coefficients();
                            x.v.map(|c| c as i128)
                        })
                        .collect();
                    let projected: Vec<u64> = image
                        .col_slice(col, out_len * chunk, out_len * (chunk + 1))
                        .iter()
                        .flat_map(|x| x.v)
                        .collect();
                    for row in 0..rows {
                        let sum: i128 = (0..ratio * rows)
                            .map(|i| match projection_matrix[(row, i)] {
                                (_, false) => 0,
                                (true, true) => coefficients[i],
                                (false, true) => -coefficients[i],
                            })
                            .sum();
                        assert_eq!(
                            projected[row] as i128,
                            sum.rem_euclid(MOD_Q as i128),
                            "{bound:?}, column {col}, chunk {chunk}, row {row}"
                        );
                    }
                    // The coefficients past the rows of `J` are zero padding.
                    assert!(projected[rows..].iter().all(|&x| x == 0));
                }
            }
        }
    }

    /// `J[row, col] value` added to `acc`, one entry of `J` at a time.
    fn add_signed(acc: u64, entry: (bool, bool), value: u64) -> u64 {
        match entry {
            (true, true) => unsafe { add_mod(acc, value, MOD_Q) },
            (false, true) => unsafe { sub_mod(acc, value, MOD_Q) },
            _ => acc,
        }
    }

    /// The exact paths against the definition, entry by entry of `J` with modular additions: the
    /// row sums of `project_coefficients`, and the rows of `compute_j_batched_exact` read back
    /// through the trace, `Tr(j_batched[i] X^d) / DEGREE = Σ_k c_1[k] J[k, i DEGREE + d]`. The
    /// projection heights are multiples of the degree and, for the trinomial family, also 256
    /// and 160, whose images end in 32 coefficients of zero padding.
    #[test]
    fn exact_projection_paths_match_the_definition() {
        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        let mut shapes = vec![(1, DEGREE), (2, DEGREE), (4, 2 * DEGREE)];
        if RING_FAMILY == RingFamily::Trinomial {
            shapes.extend([(3, 256), (6, 160)]);
        }
        for (ratio, height) in shapes {
            let out_len = height.div_ceil(DEGREE);
            let in_len = ratio * height / DEGREE;
            assert_eq!(ratio * height, in_len * DEGREE);
            assert_eq!(fine_image_len(height), out_len);
            assert_eq!(fine_block_len(ratio, height), in_len);
            let mut projection_matrix = ProjectionMatrix::new(ratio, height);
            projection_matrix.sample(&mut hash_wrapper);

            let (chunks, width) = (2, 2);
            let mut data: Vec<RingElement> = (0..chunks * in_len * width)
                .map(|_| RingElement::random(Representation::IncompleteNTT))
                .collect();
            data[0] = RingElement::all(MOD_Q - 1, Representation::Coefficients);
            data[0].to_representation(Representation::IncompleteNTT);
            let witness = VerticallyAlignedMatrix {
                data,
                width,
                height: chunks * in_len,
                used_cols: width,
            };
            let image = project_coefficients_with::<true>(&witness, &projection_matrix);
            for col in 0..width {
                for chunk in 0..chunks {
                    let coefficients: Vec<u64> = witness
                        .col_slice(col, in_len * chunk, in_len * (chunk + 1))
                        .iter()
                        .flat_map(|x| {
                            let mut x = x.clone();
                            x.to_representation(Representation::Coefficients);
                            x.v
                        })
                        .collect();
                    let projected: Vec<u64> = image
                        .col_slice(col, out_len * chunk, out_len * (chunk + 1))
                        .iter()
                        .flat_map(|x| x.v)
                        .collect();
                    for row in 0..height {
                        let expected = (0..ratio * height).fold(0, |acc, i| {
                            add_signed(acc, projection_matrix[(row, i)], coefficients[i])
                        });
                        assert_eq!(
                            projected[row], expected,
                            "ratio {ratio}, height {height}, column {col}, chunk {chunk}, row {row}"
                        );
                    }
                    assert_eq!(projected.len(), out_len * DEGREE);
                    assert!(
                        projected[height..].iter().all(|&x| x == 0),
                        "ratio {ratio}, height {height}: the image is zero past row {height}"
                    );
                }
            }
            assert_eq!(image.height, chunks * out_len);

            for top in [false, true] {
                let c_1_values: Vec<u64> = (0..height)
                    .map(|_| match top {
                        false => hash_wrapper.sample_u64_mod_q(),
                        true => MOD_Q - 1,
                    })
                    .collect();
                let j_batched = compute_j_batched_exact(&projection_matrix, &c_1_values);
                assert_eq!(j_batched.len(), in_len);
                for (i, row) in j_batched.iter().enumerate() {
                    for d in 0..DEGREE {
                        let mut monomial = RingElement::zero(Representation::Coefficients);
                        monomial.v[d] = 1;
                        monomial.to_representation(Representation::IncompleteNTT);
                        let expected = (0..height).fold(0, |acc, k| {
                            add_signed(acc, projection_matrix[(k, i * DEGREE + d)], c_1_values[k])
                        });
                        assert_eq!(
                            (row * &monomial).trace_over_degree(),
                            expected,
                            "ratio {ratio}, height {height}, top {top}, element {i}, coefficient {d}"
                        );
                    }
                }
            }
        }
    }

    /// What the verifier's fine-projection checks rely on, with a projection height equal to the
    /// degree so that the image is one ring element: `Tr(<j_batched, W>) / DEGREE` is
    /// `<c_1, J cf(W)>`, and so is `Tr(e V) / DEGREE` for the image `V` and the lift `e` of `c_1`.
    #[test]
    fn the_trace_of_the_batched_projection_is_the_batched_image() {
        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        let ratio = 4;
        let mut projection_matrix = ProjectionMatrix::new(ratio, DEGREE);
        projection_matrix.sample(&mut hash_wrapper);
        let witness = VerticallyAlignedMatrix {
            data: (0..ratio)
                .map(|_| RingElement::random(Representation::IncompleteNTT))
                .collect(),
            width: 1,
            height: ratio,
            used_cols: 1,
        };
        let image = project_coefficients(&witness, &projection_matrix);
        assert_eq!(image.data.len(), 1);
        let c_1_values: Vec<u64> = (0..DEGREE)
            .map(|_| hash_wrapper.sample_u64_mod_q())
            .collect();
        let expected = (0..DEGREE).fold(0, |acc, l| unsafe {
            let term = multiply_mod(c_1_values[l], image.data[0].v[l], MOD_Q);
            add_mod(acc, term, MOD_Q)
        });

        let j_batched = compute_j_batched(&projection_matrix, &c_1_values);
        assert_eq!(j_batched.len(), ratio);
        let mut batched = RingElement::zero(Representation::IncompleteNTT);
        for (row, w) in j_batched.iter().zip(witness.data.iter()) {
            batched += &(row * w);
        }
        assert_eq!(batched.trace_over_degree(), expected);

        let mut e = RingElement::zero(Representation::Coefficients);
        e.v.copy_from_slice(&c_1_values);
        #[cfg(rokoko_family = "trinomial")]
        crate::common::ring_arithmetic::trace_dual_coefficients(&mut e.v);
        e.to_representation(Representation::IncompleteNTT);
        e.conjugate_in_place();
        let mut image = image.data[0].clone();
        image.to_representation(Representation::IncompleteNTT);
        assert_eq!((&image * &e).trace_over_degree(), expected);
    }

    /// Height 256 at degree 96: the image of a block is three ring elements, 256 coefficients
    /// then 32 of zero padding, and `c_1` weighs position `p = 96 t + i` of them by `c_1[p]`.
    /// What the verifiers rely on: `Tr(<j_batched, W>) / DEGREE` is `Σ_{p < 256} c_1[p] V[p]`, and
    /// so is `Σ_t Tr(e_t V_t) / DEGREE` for the lifts `e_t` of [`image_element_weights`], whatever
    /// the padding of `V` holds.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_batching_tensor_covers_the_256_positions_of_the_padded_image() {
        use crate::common::ring_arithmetic::trace_dual_coefficients;

        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        let (ratio, height) = (3, 256);
        let mut projection_matrix = ProjectionMatrix::new(ratio, height);
        projection_matrix.sample(&mut hash_wrapper);
        // 3 * 256 columns are 8 ring elements.
        let block_len = 8;
        let witness = VerticallyAlignedMatrix {
            data: (0..block_len)
                .map(|_| RingElement::random(Representation::IncompleteNTT))
                .collect(),
            width: 1,
            height: block_len,
            used_cols: 1,
        };
        let image = project_coefficients(&witness, &projection_matrix);
        assert_eq!(image.data.len(), 3);
        let padding = height - 2 * DEGREE..DEGREE;
        assert_eq!(padding.len(), 32);
        assert!(image
            .data
            .iter()
            .all(|x| x.representation == Representation::Coefficients));
        assert!(image.data[2].v[padding.clone()].iter().all(|&x| x == 0));

        let c_1_values: Vec<u64> = (0..height)
            .map(|_| hash_wrapper.sample_u64_mod_q())
            .collect();
        // The definition, over the positions 0..256 of the image coefficients in order.
        let positions: Vec<u64> = image.data.iter().flat_map(|x| x.v).collect();
        let expected = (0..height).fold(0, |acc, p| unsafe {
            add_mod(acc, multiply_mod(c_1_values[p], positions[p], MOD_Q), MOD_Q)
        });

        for t in 0..3 {
            let weights = image_element_weights(&c_1_values, t);
            for i in 0..DEGREE {
                let p = t * DEGREE + i;
                let weight = if p < height { c_1_values[p] } else { 0 };
                assert_eq!(weights[i], weight, "element {t}, coefficient {i}");
            }
        }

        let j_batched = compute_j_batched(&projection_matrix, &c_1_values);
        assert_eq!(j_batched.len(), block_len);
        let mut batched = RingElement::zero(Representation::IncompleteNTT);
        for (row, w) in j_batched.iter().zip(witness.data.iter()) {
            batched += &(row * w);
        }
        assert_eq!(batched.trace_over_degree(), expected);

        let through_the_lifts = |image: &[RingElement]| {
            let mut sum = RingElement::zero(Representation::IncompleteNTT);
            for (t, v) in image.iter().enumerate() {
                let mut e = RingElement::zero(Representation::Coefficients);
                e.v = image_element_weights(&c_1_values, t);
                trace_dual_coefficients(&mut e.v);
                e.to_representation(Representation::IncompleteNTT);
                e.conjugate_in_place();
                let mut v = v.clone();
                v.to_representation(Representation::IncompleteNTT);
                sum += &(&v * &e);
            }
            sum.trace_over_degree()
        };
        assert_eq!(through_the_lifts(&image.data), expected);

        // The padding carries no weight: any values there leave the batched image as it is.
        let mut filled = image.data.clone();
        for x in filled[2].v[padding].iter_mut() {
            *x = hash_wrapper.sample_u64_mod_q();
        }
        assert_ne!(filled[2], image.data[2]);
        assert_eq!(through_the_lifts(&filled), expected);
    }

    /// The consistency relation of a sumcheck round for the trinomial family, as its loaders set
    /// it up. The image is committed as one row per ring element of a block
    /// ([`fine_image_as_rows`]): row `t` holds element `t` of every block of every column, and
    /// `e_t` lifts the weights `c_1` puts on that element. With `B` the batched projection and
    /// `V_t` the rows,
    ///
    /// ```text
    /// Tr(<B, c_2>) = Σ_t Tr(e_t <c_2 ⊗ c_0, V_t>),
    /// ```
    ///
    /// and both sides are `Σ c_2[col] c_0[block] c_1[p] V[col, block, p]` over the columns, the
    /// blocks and the 256 positions of a block's image.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_consistency_relation_holds_over_the_image_rows() {
        use crate::common::ring_arithmetic::trace_dual_coefficients;

        crate::common::init_common();
        // Ratio 3 at height 256: blocks of 8 ring elements, 8 of them per column.
        let (ratio, block_len, blocks, width) = (3, 8, 8, 4);
        let witness = VerticallyAlignedMatrix {
            data: (0..width * blocks * block_len)
                .map(|_| RingElement::random(Representation::IncompleteNTT))
                .collect(),
            width,
            height: blocks * block_len,
            used_cols: width,
        };
        let mut projection_matrix = ProjectionMatrix::new(ratio, 256);
        let mut hash_wrapper = HashWrapper::new();
        projection_matrix.sample(&mut hash_wrapper);

        let image_ct = project_coefficients(&witness, &projection_matrix);
        let image_len = fine_image_len(256);
        assert_eq!(image_len, 3);
        assert_eq!(fine_image_rows(256), 3);
        assert_eq!(image_ct.height, blocks * image_len);

        let mut batched = vec![RingElement::zero(Representation::IncompleteNTT); width];
        let challenges = batch_projection_into(
            &mut batched,
            &witness,
            &projection_matrix,
            &mut hash_wrapper,
            false,
        );
        let (c_0, c_1, c_2) = (
            &challenges.c_0_values,
            &challenges.c_1_values,
            &challenges.c_2_values,
        );
        assert_eq!((c_0.len(), c_1.len(), c_2.len()), (blocks, 256, width));

        // The definition.
        let mut expected = 0;
        for col in 0..width {
            for block in 0..blocks {
                let positions: Vec<u64> = (0..image_len)
                    .flat_map(|t| image_ct[(block * image_len + t, col)].v)
                    .collect();
                for p in 0..256 {
                    unsafe {
                        let weight = multiply_mod(c_2[col], c_0[block], MOD_Q);
                        let weight = multiply_mod(weight, c_1[p], MOD_Q);
                        let term = multiply_mod(weight, positions[p], MOD_Q);
                        expected = add_mod(expected, term, MOD_Q);
                    }
                }
            }
        }

        let mut lhs = RingElement::zero(Representation::IncompleteNTT);
        for col in 0..width {
            lhs +=
                &(&batched[col] * &RingElement::constant(c_2[col], Representation::IncompleteNTT));
        }
        assert_eq!(lhs.trace_over_degree(), expected);

        let segments = 4;
        let row_len = width * blocks;
        let rows = fine_image_as_rows(&image_ct, image_len, segments);
        assert_eq!(rows.len(), segments * row_len);
        assert!(rows[image_len * row_len..]
            .iter()
            .all(|x| x.v.iter().all(|&c| c == 0)));
        let flatter = tensor_product_u64(c_2, c_0);
        let mut rhs = RingElement::zero(Representation::IncompleteNTT);
        for t in 0..image_len {
            let mut row = RingElement::zero(Representation::IncompleteNTT);
            for (v, &weight) in rows[t * row_len..(t + 1) * row_len].iter().zip(&flatter) {
                let mut v = v.clone();
                v.to_representation(Representation::IncompleteNTT);
                row += &(&v * &RingElement::constant(weight, Representation::IncompleteNTT));
            }
            let mut e = RingElement::zero(Representation::Coefficients);
            e.v = image_element_weights(c_1, t);
            trace_dual_coefficients(&mut e.v);
            e.to_representation(Representation::IncompleteNTT);
            e.conjugate_in_place();
            rhs += &(&row * &e);
        }
        assert_eq!(rhs.trace_over_degree(), expected);
    }

    /// The padding of an image is the positions `projection_height..` of each block's ring
    /// elements taken in order, 256..288 at height 256: a single non-zero coefficient makes
    /// [`fine_image_padding_is_zero`] false exactly there, in whichever block and column, and an
    /// image filled everywhere else passes.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_padding_of_an_image_is_what_lies_past_the_projection_height() {
        let mut hash_wrapper = HashWrapper::new();
        for (height, image_len) in [(256, 3), (160, 2), (200, 3)] {
            let (blocks, width) = (3, 2);
            let mut image = VerticallyAlignedMatrix {
                data: vec![
                    RingElement::zero(Representation::Coefficients);
                    blocks * image_len * width
                ],
                width,
                height: blocks * image_len,
                used_cols: width,
            };
            assert!(fine_image_padding_is_zero(&image, height));
            for col in 0..width {
                for block in 0..blocks {
                    for p in 0..image_len * DEGREE {
                        let at = (block * image_len + p / DEGREE, col);
                        image[at].v[p % DEGREE] = if p % 2 == 0 { 1 } else { MOD_Q - 1 };
                        assert_eq!(
                            fine_image_padding_is_zero(&image, height),
                            p < height,
                            "height {height}, column {col}, block {block}, position {p}"
                        );
                        image[at].v[p % DEGREE] = 0;
                    }
                }
            }
            for col in 0..width {
                for block in 0..blocks {
                    for p in 0..height {
                        image[(block * image_len + p / DEGREE, col)].v[p % DEGREE] =
                            1 + hash_wrapper.sample_u64_mod_q() % (MOD_Q - 1);
                    }
                }
            }
            assert!(fine_image_padding_is_zero(&image, height));
        }
    }

    /// The columns of `J` fill whole ring elements, and a matrix that would leave one partly
    /// filled is refused. At height 256 and degree 96 a ratio `r` gives `256 r` columns, a
    /// multiple of 96 exactly when 3 divides `r`, and then a block of `8 r / 3` ring elements.
    #[cfg(rokoko_family = "trinomial")]
    #[test]
    fn the_projection_ratio_is_a_multiple_of_3_at_height_256() {
        for ratio in 1..=96 {
            let block_len = std::panic::catch_unwind(|| fine_block_len(ratio, 256));
            if ratio % 3 == 0 {
                assert_eq!(block_len.ok(), Some(8 * ratio / 3), "ratio {ratio}");
            } else {
                let payload = block_len.expect_err("a ratio off a multiple of 3 is refused");
                let message = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                assert!(
                    message.starts_with("the columns of the projection matrix must fill whole"),
                    "ratio {ratio}: {message}"
                );
            }
        }
        // Other heights: 8 rows fill an element at ratio 12, 160 rows fill 5 at ratio 3.
        assert_eq!(fine_block_len(12, 8), 1);
        assert_eq!(fine_block_len(3, 160), 5);
        assert!(std::panic::catch_unwind(|| fine_block_len(11, 8)).is_err());
    }

    /// The exact paths taken past `LAZY_REDUCTION` reproduce the biased kernels. Not for the
    /// trinomial family, which has no biased kernels: there
    /// `exact_projection_paths_match_the_definition` pins the exact paths.
    #[cfg(not(rokoko_family = "trinomial"))]
    #[test]
    fn exact_projection_paths_match_the_lazy_kernels() {
        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        for (ratio, height, witness_height) in [(2, 256, 8), (4, 128, 8), (1, 256, 4)] {
            let mut projection_matrix = ProjectionMatrix::new(ratio, height);
            projection_matrix.sample(&mut hash_wrapper);
            let mut data =
                vec![RingElement::random(Representation::IncompleteNTT); 2 * witness_height];
            data[0] = RingElement::all(MOD_Q - 1, Representation::Coefficients);
            data[0].to_representation(Representation::IncompleteNTT);
            let witness = VerticallyAlignedMatrix {
                data,
                width: 2,
                height: witness_height,
                used_cols: 2,
            };
            assert_eq!(
                project_coefficients_with::<true>(&witness, &projection_matrix).data,
                project_coefficients_with::<false>(&witness, &projection_matrix).data,
                "ratio {ratio}, height {height}"
            );
        }
        for (ratio, height) in [(2, 256), (32, 256), (8, 144)] {
            let mut projection_matrix = ProjectionMatrix::new(ratio, height);
            projection_matrix.sample(&mut hash_wrapper);
            for top in [false, true] {
                let c_1_values: Vec<u64> = (0..height)
                    .map(|_| match top {
                        false => hash_wrapper.sample_u64_mod_q(),
                        true => MOD_Q - 1,
                    })
                    .collect();
                assert_eq!(
                    compute_j_batched_exact(&projection_matrix, &c_1_values),
                    compute_j_batched(&projection_matrix, &c_1_values),
                    "ratio {ratio}, height {height}, top {top}"
                );
            }
        }
    }

    // The next two tests compare two lazy kernels. The trinomial family is past `LAZY_REDUCTION`,
    // where both sides are `compute_j_batched_exact`.
    #[cfg(not(rokoko_family = "trinomial"))]
    #[test]
    fn j_batched_collectively_matches_the_single_batch_kernel() {
        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        for (ratio, top) in [(1, false), (2, false), (4, true), (32, false), (32, true)] {
            let mut projection_matrix = ProjectionMatrix::new(ratio, 256);
            projection_matrix.sample(&mut hash_wrapper);
            let c_1_values: [Vec<u64>; NOF_BATCHES] = std::array::from_fn(|_| {
                (0..256)
                    .map(|_| match top {
                        false => hash_wrapper.sample_u64_mod_q(),
                        true => MOD_Q - 1,
                    })
                    .collect()
            });
            let j_batched = compute_j_batched_collectively(&projection_matrix, &c_1_values);
            for b in 0..NOF_BATCHES {
                assert_eq!(
                    j_batched[b],
                    compute_j_batched(&projection_matrix, &c_1_values[b]),
                    "ratio {ratio}, top {top}, batch {b}"
                );
            }
        }
    }

    #[cfg(not(rokoko_family = "trinomial"))]
    #[test]
    fn j_batched_collectively_matches_on_heights_off_the_ring_degree() {
        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        for (ratio, height) in [(16, 16), (8, 16), (8, 144), (2, 192), (4, 128 + 32)] {
            let mut projection_matrix = ProjectionMatrix::new(ratio, height);
            projection_matrix.sample(&mut hash_wrapper);
            let c_1_values: [Vec<u64>; NOF_BATCHES] = std::array::from_fn(|_| {
                (0..height)
                    .map(|_| hash_wrapper.sample_u64_mod_q())
                    .collect()
            });
            let j_batched = compute_j_batched_collectively(&projection_matrix, &c_1_values);
            for b in 0..NOF_BATCHES {
                assert_eq!(
                    j_batched[b],
                    compute_j_batched(&projection_matrix, &c_1_values[b]),
                    "ratio {ratio}, height {height}, batch {b}"
                );
            }
        }
    }

    // A lazy-only kernel, which the trinomial family never calls: its inputs are biased by
    // `HALF_WAY_MOD_Q`, zero past `LAZY_REDUCTION`.
    #[cfg(not(rokoko_family = "trinomial"))]
    #[test]
    fn reduce_conjugate_matches_ntt_then_conjugate() {
        use crate::common::arithmetic::HALF_WAY_MOD_Q;
        crate::common::init_common();
        let mut hash_wrapper = HashWrapper::new();
        let spread = 1u64 << 58;
        for case in 0..64 {
            let mut el = RingElement::zero(Representation::Coefficients);
            for (j, x) in el.v.iter_mut().enumerate() {
                *x = match (case + j) % 5 {
                    0 => *HALF_WAY_MOD_Q,
                    1 => *HALF_WAY_MOD_Q - spread,
                    2 => *HALF_WAY_MOD_Q + spread,
                    _ => *HALF_WAY_MOD_Q - spread + hash_wrapper.sample_u64() % (2 * spread),
                };
            }
            let mut expected = el.clone();
            unsafe {
                eltwise_reduce_mod(
                    expected.v.as_mut_ptr(),
                    expected.v.as_ptr(),
                    DEGREE as u64,
                    MOD_Q,
                );
            }
            expected.to_representation(Representation::IncompleteNTT);
            expected.conjugate_in_place();
            reduce_conjugate_to_incomplete_ntt(&mut el);
            assert_eq!(el, expected, "case {case}");
        }
    }

    // For `X^N + 1`, where `c_1` splits along the ring elements of a block's image into
    // `e_0 ⊗ e_1`. It does not for the trinomial family, whose relation is checked in
    // `the_consistency_relation_holds_over_the_image_rows`.
    #[cfg(not(rokoko_family = "trinomial"))]
    #[test]
    fn test_const_term_relation_to_prove() {
        let witness = VerticallyAlignedMatrix {
            data: vec![RingElement::random(Representation::IncompleteNTT); 8 * 64],
            width: 8,
            height: 64,
            used_cols: 8,
        };
        let mut projection_matrix = ProjectionMatrix::new(4, 256);

        let mut hash_wrapper = HashWrapper::new();
        projection_matrix.sample(&mut hash_wrapper);

        // Compute the full projection V = (I_d ⊗ J) * coeff(W) explicitly
        let mut image_ct = project_coefficients(&witness, &projection_matrix);
        for el in image_ct.data.iter_mut() {
            el.to_representation(Representation::IncompleteNTT);
        }
        debug_assert_eq!(image_ct.height, 16);

        debug_assert_eq!(image_ct.width, 8);

        let mut batched_projected_witness = HorizontallyAlignedMatrix {
            data: vec![RingElement::zero(Representation::IncompleteNTT); 1 * witness.width],
            width: witness.width,
            height: 1,
        };

        let challenges = batch_projection_into(
            &mut batched_projected_witness.row_slice_mut(0),
            &witness,
            &projection_matrix,
            &mut hash_wrapper,
            false,
        );

        // Now, we want to check if
        // let B = batched_projected_witness
        // let V = image_ct
        // let V' = coefficients of V
        // assume that challenges are "expanded" into vectors c_0 c_1 c_2
        // We need to check if
        // constant_term( c_0^T B c_2) = (c_0^T \otimes c_1^T ) V' c_2
        // Let c_1 de split into (e_0 \otimes e_1) where e_1 has length DEGREE and e_0 has length PROJECTION_HEIGHT / DEGREE
        // Let e = embed_dual(J) c_1
        // Then, we need to check if
        // constant_term( B c_2) = constant_term((c_0^T \otimes e_0^T) e V c_2)
        // due to memory alignment:
        // constant_term(<B, c_2>) = e <c_2 \otimes c_0 \otimes e_0, V>
        let c_2_values = challenges.c_2_values;
        let c_1_values = challenges.c_1_values;
        let c_0_values = challenges.c_0_values;
        let c1_layers = challenges.c_1_layers;
        let (e_0_values, e_1_values) = {
            let mut e_0_layers = Vec::new();
            let mut e_1_layers = Vec::new();
            for (i, &layer) in c1_layers.iter().enumerate() {
                if i < c1_layers.len() - DEGREE.ilog2() as usize {
                    e_0_layers.push(layer);
                } else {
                    e_1_layers.push(layer);
                }
            }
            (
                precompute_structured_values_fast(&e_0_layers),
                precompute_structured_values_fast(&e_1_layers),
            )
        };

        let _tensor_product = tensor_product_u64(&e_0_values, &e_1_values);
        debug_assert_eq!(_tensor_product, c_1_values);
        let lhs_multipier_ring = c_2_values
            .iter()
            .map(|&x| RingElement::constant(x, Representation::IncompleteNTT))
            .collect::<Vec<RingElement>>();

        let rhs_multipier_ring = {
            // c_2 \otimes c_0 \otimes e_0
            // first over u64
            let values_0 = tensor_product_u64(&c_2_values, &c_0_values);
            let values_1 = tensor_product_u64(&values_0, &e_0_values);
            let vals_over_ring = values_1
                .iter()
                .map(|&x| RingElement::constant(x, Representation::IncompleteNTT))
                .collect::<Vec<RingElement>>();
            vals_over_ring
        };

        let e = {
            let mut e = RingElement::zero(Representation::Coefficients);
            for (i, &val) in e_1_values.iter().enumerate() {
                e.v[i as usize] = val;
            }
            e.from_coefficients_to_strided_coefficients();
            e.from_strided_coefficients_to_incomplete_ntt_representation();
            e.conjugate_in_place();
            e
        };

        let lhs = {
            let mut acc = RingElement::zero(Representation::IncompleteNTT);
            for col in 0..batched_projected_witness.data.len() {
                let mut temp = RingElement::zero(Representation::IncompleteNTT);
                temp *= (
                    &batched_projected_witness.data[col],
                    &lhs_multipier_ring[col],
                );
                acc += &temp;
            }
            acc
        };

        let rhs = {
            let mut acc = RingElement::zero(Representation::IncompleteNTT);
            for i in 0..image_ct.data.len() {
                let mut temp = RingElement::zero(Representation::IncompleteNTT);
                temp *= (&image_ct.data[i], &rhs_multipier_ring[i]);
                acc += &temp;
            }
            acc *= &e;
            acc
        };
        // `Tr/phi`, the constant term for `X^N + 1`.
        debug_assert_eq!(
            lhs.trace_over_degree(),
            rhs.trace_over_degree(),
            "Constant terms of LHS and RHS should match"
        );
    }
}

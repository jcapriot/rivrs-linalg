//! Ordering algorithms for symmetric sparse matrices.
//!
//! This module provides fill-reducing permutations for symmetric sparse matrices:
//!
//! - [`metis_ordering()`] — METIS nested dissection on the raw sparsity pattern
//! - [`match_order_metis()`] — Combined MC64 matching + METIS ordering with cycle
//!   condensation, guaranteeing matched 2-cycle pairs are adjacent in the
//!   elimination order (matching+METIS mode)
//!
//! The resulting permutations integrate with
//! [`AptpSymbolic::analyze()`](crate::symmetric::AptpSymbolic::analyze) via
//! [`SymmetricOrdering::Custom`](faer::sparse::linalg::cholesky::SymmetricOrdering::Custom).
//!
//! # Algorithm References
//!
//! - Karypis & Kumar (1998), "A Fast and High Quality Multilevel Scheme for
//!   Partitioning Irregular Graphs", SIAM J. Sci. Comput. 20(1)
//! - George (1973), "Nested Dissection of a Regular Finite Element Mesh",
//!   SIAM J. Numer. Anal. 10(2)
//! - Hogg & Scott (2013), HSL_MC80 — cycle condensation approach
//! - Duff & Koster (2001), Algorithm MPD — MC64 matching
//! - Duff & Pralet (2005) — MC64SYM symmetric scaling
//! - SPRAL `match_order.f90` (BSD-3) — reference implementation
//!
//! # Implementation Notes
//!
//! Uses `metis-sys` for raw FFI bindings to METIS 5.x (vendored C source,
//! compiled via `cc`). The `METIS_NodeND` function computes nested dissection
//! orderings on undirected graphs extracted from the matrix sparsity pattern.

use faer::perm::Perm;
use faer::sparse::{SparseColMat, SymbolicSparseColMatRef};

use super::matching::{Mc64Job, mc64_matching};
use crate::error::SparseError;

/// Tuning options for the METIS nested dissection call.
///
/// The defaults match METIS's own (`METIS_SetDefaultOptions`).
///
/// # Example
///
/// ```
/// use rivrs_sparse::ordering::{MetisOptions, metis_ordering_with};
/// use faer::sparse::{SparseColMat, Triplet};
///
/// let triplets = vec![
///     Triplet::new(0, 0, 4.0),
///     Triplet::new(0, 1, 1.0),
///     Triplet::new(1, 0, 1.0),
///     Triplet::new(1, 1, 4.0),
/// ];
/// let matrix = SparseColMat::try_new_from_triplets(2, 2, &triplets).unwrap();
/// let perm = metis_ordering_with(matrix.symbolic(), &MetisOptions { nseps: 3 }).unwrap();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetisOptions {
    /// Number of separators METIS computes at each level of the nested
    /// dissection, keeping the best one (`METIS_OPTION_NSEPS`). Default: 1.
    ///
    /// Larger values usually give orderings with less fill and fewer
    /// factorization flops, at the cost of a slower ordering: each level does
    /// roughly `nseps` times the separator work. On a 3D complex-symmetric
    /// FDEM problem (n = 1M), `nseps = 3` cut the factorization flops by
    /// about 5% and the 8-thread factor time by about 4%, while analysis went
    /// from 9 s to 17 s. It pays off when one analysis is reused for many
    /// factorizations (several frequencies, time steps or Newton iterations
    /// on a fixed pattern). Values below 1 are treated as 1.
    pub nseps: usize,
}

impl Default for MetisOptions {
    fn default() -> Self {
        Self { nseps: 1 }
    }
}

/// Result of the combined matching-ordering pipeline.
///
/// Contains both the fill-reducing ordering (for symbolic analysis) and
/// the MC64 scaling factors (for numeric factorization), plus diagnostics
/// about the condensation process.
///
/// # Usage
///
/// ```
/// use rivrs_sparse::ordering::match_order_metis;
/// use faer::sparse::{SparseColMat, Triplet};
///
/// let triplets = vec![
///     Triplet::new(0, 0, 4.0),
///     Triplet::new(0, 1, 1.0),
///     Triplet::new(1, 0, 1.0),
///     Triplet::new(1, 1, 3.0),
/// ];
/// let matrix = SparseColMat::try_new_from_triplets(2, 2, &triplets).unwrap();
///
/// let result = match_order_metis(&matrix).unwrap();
/// assert_eq!(result.scaling.len(), 2);
/// // Use ordering for symbolic analysis:
/// // SymmetricOrdering::Custom(result.ordering.as_ref())
/// ```
pub struct MatchOrderResult {
    /// Fill-reducing permutation with matched pair adjacency guarantee.
    /// Use with `SymmetricOrdering::Custom(result.ordering.as_ref())`.
    pub ordering: Perm<usize>,

    /// MC64 symmetric scaling factors (linear domain).
    /// Apply as `A_scaled[i,j] = scaling[i] * A[i,j] * scaling[j]`.
    pub scaling: Vec<f64>,

    /// Number of matched entries from MC64.
    /// Equals n for structurally nonsingular matrices.
    pub matched: usize,

    /// Dimension of the condensed graph passed to METIS.
    /// Strictly less than n when 2-cycles exist.
    pub condensed_dim: usize,

    /// Number of singleton nodes (self-matched).
    pub singletons: usize,

    /// Number of 2-cycle pairs in the decomposed matching.
    pub two_cycles: usize,
}

/// Compute a combined MC64 matching + METIS ordering with cycle condensation.
///
/// Combined matching and ordering pipeline:
/// 1. MC64 matching → scaling + matching permutation
/// 2. Cycle splitting → decompose matching into singletons and 2-cycles
/// 3. Condensed graph → fuse 2-cycle pairs into single super-nodes
/// 4. METIS ordering → fill-reducing ordering on condensed graph
/// 5. Expansion → map back to original indices with pair adjacency
///
/// Matched 2-cycle pairs are guaranteed to occupy consecutive positions
/// in the output ordering, making them natural candidates for 2x2 pivots
/// in APTP factorization.
///
/// # Arguments
///
/// * `matrix` — Sparse symmetric matrix in upper-triangular CSC format.
///   Must be square. Numeric values required (used by MC64).
///
/// # Returns
///
/// * `Ok(MatchOrderResult)` — Ordering, scaling, and diagnostics.
/// * `Err(SparseError::NotSquare)` — Matrix is not square.
/// * `Err(SparseError::InvalidInput)` — Zero dimension or non-finite entries.
/// * `Err(SparseError::AnalysisFailure)` — METIS or MC64 internal failure.
///
/// # Algorithm References
///
/// - Hogg & Scott (2013), HSL_MC80 — cycle condensation approach
/// - Duff & Koster (2001), Algorithm MPD — MC64 matching
/// - Duff & Pralet (2005) — MC64SYM symmetric scaling
/// - SPRAL `match_order.f90` (BSD-3) — reference implementation
// SPRAL Equivalent: `spral_match_order::match_order_metis` with `options%ordering = 2` in SSIDS.
pub fn match_order_metis(
    matrix: &SparseColMat<usize, f64>,
) -> Result<MatchOrderResult, SparseError> {
    match_order_metis_with(matrix, &MetisOptions::default())
}

/// [`match_order_metis`] with explicit METIS options.
///
/// The MC64 matching and scaling don't depend on `options`; only the METIS
/// call on the condensed graph does.
///
/// # Errors
///
/// Same as [`match_order_metis`].
pub fn match_order_metis_with(
    matrix: &SparseColMat<usize, f64>,
    options: &MetisOptions,
) -> Result<MatchOrderResult, SparseError> {
    let n = matrix.nrows();

    // Trivial case: dim 0 or 1 — return identity ordering with empty matching info
    if n <= 1 {
        let scaling = if n == 1 { vec![1.0] } else { vec![] };
        return Ok(MatchOrderResult {
            ordering: identity_perm(n),
            scaling,
            matched: n,
            condensed_dim: n,
            singletons: n,
            two_cycles: 0,
        });
    }

    // Step 1: MC64 matching
    let mc64_result = mc64_matching(matrix, Mc64Job::MaximumProduct)?;

    // Step 2: Cycle decomposition
    let matching_fwd = mc64_result.matching.as_ref().arrays().0;
    let decomp = split_matching_cycles(matching_fwd, &mc64_result.is_matched, n);

    // Step 3: Build condensed adjacency graph
    let (mut xadj, mut adjncy) = build_condensed_adjacency(matrix.symbolic(), &decomp)?;

    // Step 4: METIS on condensed graph
    let cdim = decomp.condensed_dim;
    let condensed_order = if cdim <= 1 || adjncy.is_empty() {
        // Trivial condensed graph — identity ordering
        (0..cdim as i32).collect::<Vec<_>>()
    } else {
        if cdim > i32::MAX as usize {
            return Err(SparseError::InvalidInput {
                reason: format!(
                    "Condensed dimension {} exceeds i32::MAX; METIS requires 32-bit indices",
                    cdim
                ),
            });
        }

        // METIS iperm: iperm[old_idx] = new_pos (this is the "order" we need)
        let (_perm, iperm) = call_metis_node_nd(cdim, &mut xadj, &mut adjncy, options)?;
        iperm
    };

    // Step 5: Expand ordering
    let ordering = expand_ordering(&condensed_order, &decomp, n);

    Ok(MatchOrderResult {
        ordering,
        scaling: mc64_result.scaling,
        matched: mc64_result.matched,
        condensed_dim: decomp.condensed_dim,
        singletons: decomp.singletons,
        two_cycles: decomp.two_cycles,
    })
}

/// Compute a METIS nested dissection fill-reducing ordering for a symmetric sparse matrix.
///
/// Extracts the adjacency graph from the matrix's sparsity pattern and calls METIS
/// to compute a fill-reducing permutation via multilevel nested dissection.
///
/// The returned permutation is suitable for use with
/// [`AptpSymbolic::analyze()`](crate::symmetric::AptpSymbolic::analyze) via
/// [`SymmetricOrdering::Custom`](faer::sparse::linalg::cholesky::SymmetricOrdering::Custom).
///
/// # Arguments
///
/// * `matrix` — Symbolic sparsity pattern of a symmetric sparse matrix.
///   Only the structural pattern is used; numerical values are ignored.
///   May contain upper triangle, lower triangle, or full symmetric structure.
///
/// # Returns
///
/// A fill-reducing permutation as `Perm<usize>`.
///
/// # Errors
///
/// Returns [`SparseError::InvalidInput`] if the matrix dimension exceeds `i32::MAX`.
/// Returns [`SparseError::AnalysisFailure`] if METIS reports an internal error.
///
/// # Algorithm References
///
/// - Karypis & Kumar (1998), "A Fast and High Quality Multilevel Scheme for
///   Partitioning Irregular Graphs", SIAM J. Sci. Comput.
/// - George (1973), "Nested Dissection of a Regular Finite Element Mesh"
///
/// # Examples
///
/// ```
/// use rivrs_sparse::ordering::metis_ordering;
/// use rivrs_sparse::symmetric::AptpSymbolic;
/// use faer::sparse::linalg::cholesky::SymmetricOrdering;
/// use faer::sparse::{SparseColMat, Triplet};
///
/// let triplets = vec![
///     Triplet::new(0, 0, 4.0),
///     Triplet::new(0, 1, 1.0),
///     Triplet::new(1, 0, 1.0),
///     Triplet::new(1, 1, 4.0),
/// ];
/// let matrix = SparseColMat::try_new_from_triplets(2, 2, &triplets).unwrap();
///
/// let perm = metis_ordering(matrix.symbolic()).expect("METIS ordering failed");
/// let symbolic = AptpSymbolic::analyze(
///     matrix.symbolic(),
///     SymmetricOrdering::Custom(perm.as_ref()),
/// ).expect("symbolic analysis failed");
/// ```
pub fn metis_ordering(
    matrix: SymbolicSparseColMatRef<'_, usize>,
) -> Result<Perm<usize>, SparseError> {
    metis_ordering_with(matrix, &MetisOptions::default())
}

/// [`metis_ordering`] with explicit METIS options, for example several
/// separators per level (see [`MetisOptions::nseps`]).
///
/// # Errors
///
/// Same as [`metis_ordering`].
pub fn metis_ordering_with(
    matrix: SymbolicSparseColMatRef<'_, usize>,
    options: &MetisOptions,
) -> Result<Perm<usize>, SparseError> {
    let n = matrix.nrows();

    // Validate dimension fits in i32 (METIS uses idx_t = i32).
    if n > i32::MAX as usize {
        return Err(SparseError::InvalidInput {
            reason: format!(
                "Matrix dimension {} exceeds i32::MAX ({}); METIS requires 32-bit indices",
                n,
                i32::MAX
            ),
        });
    }

    // Trivial cases: dim 0 or 1 — return identity permutation without calling METIS.
    if n <= 1 {
        return Ok(identity_perm(n));
    }

    // Extract adjacency structure.
    let (mut xadj, mut adjncy) = extract_adjacency(matrix)?;

    // If no edges (diagonal matrix), return identity permutation.
    if adjncy.is_empty() {
        return Ok(identity_perm(n));
    }

    // Call METIS_NodeND via shared helper.
    // METIS perm[new_pos] = old_idx  → faer forward array
    // METIS iperm[old_idx] = new_pos → faer inverse array
    let (perm_i32, iperm_i32) = call_metis_node_nd(n, &mut xadj, &mut adjncy, options)?;

    let fwd: Box<[usize]> = perm_i32.iter().map(|&v| v as usize).collect();
    let inv: Box<[usize]> = iperm_i32.iter().map(|&v| v as usize).collect();

    Ok(Perm::new_checked(fwd, inv, n))
}

/// Result of decomposing an MC64 matching permutation into singletons and 2-cycles.
///
/// Longer cycles in the matching are split into 2-cycles plus at most one singleton
/// (for odd-length cycles) by pairing consecutive cycle members.
///
/// Each matched index is mapped to a condensed super-node index, where 2-cycle pairs
/// share the same super-node. Unmatched indices are excluded from the condensed graph.
struct CycleDecomposition {
    /// Per-node classification:
    /// - `-2`: unmatched by MC64
    /// - `-1`: singleton (matched to self)
    /// - `>= 0`: partner index (forms a 2-cycle pair)
    partner: Vec<isize>,

    /// Original index → condensed super-node index.
    /// Both members of a 2-cycle pair map to the same condensed index.
    /// Unmatched indices have undefined values (not used).
    old_to_new: Vec<usize>,

    /// Condensed super-node index → first original index.
    /// For singletons, this is the singleton index.
    /// For 2-cycle pairs, this is one member (the other is found via `partner`).
    new_to_old: Vec<usize>,

    /// Number of condensed super-nodes (singletons + 2-cycle pairs, matched only).
    condensed_dim: usize,

    /// Count of singleton nodes (matched to self).
    singletons: usize,

    /// Count of 2-cycle pairs.
    two_cycles: usize,
}

/// Decompose an MC64 matching into singletons, 2-cycles, and unmatched indices.
///
/// Walk each cycle in the matching permutation, pairing consecutive members into
/// 2-cycles. Odd-length cycles produce one extra
/// singleton. The `is_matched` slice distinguishes true singletons (matched, `fwd[i]==i`)
/// from unmatched indices (assigned to arbitrary free columns by `build_singular_permutation`).
///
/// # Arguments
///
/// * `matching_fwd` — Forward permutation from MC64 matching (`Mc64Result.matching`)
/// * `is_matched` — Per-index matched status from `Mc64Result.is_matched`
/// * `n` — Matrix dimension
fn split_matching_cycles(
    matching_fwd: &[usize],
    is_matched: &[bool],
    n: usize,
) -> CycleDecomposition {
    let mut partner = vec![isize::MIN; n];
    let mut old_to_new = vec![0usize; n];
    let mut new_to_old = Vec::new();
    let mut visited = vec![false; n];
    let mut singletons = 0usize;
    let mut two_cycles = 0usize;

    // First pass: mark unmatched indices (visited, so cycle walker skips them)
    for i in 0..n {
        if !is_matched[i] {
            partner[i] = -2;
            visited[i] = true;
        }
    }

    // Second pass: walk cycles, split into singletons + 2-cycles.
    // All nodes get condensed indices (including unmatched, which become
    // singleton condensed nodes for METIS).
    let mut condensed_idx = 0usize;
    for i in 0..n {
        if visited[i] && partner[i] != -2 {
            // Already processed as part of a matched cycle
            continue;
        }

        // Unmatched node: assign singleton condensed index
        if partner[i] == -2 {
            old_to_new[i] = condensed_idx;
            new_to_old.push(i);
            condensed_idx += 1;
            singletons += 1;
            continue;
        }

        // Check for singleton (self-matched)
        if matching_fwd[i] == i {
            partner[i] = -1;
            old_to_new[i] = condensed_idx;
            new_to_old.push(i);
            condensed_idx += 1;
            singletons += 1;
            visited[i] = true;
            continue;
        }

        // Walk the cycle starting at i, pairing consecutive members
        let mut j = i;
        loop {
            let k = matching_fwd[j];
            if visited[k] || k == i {
                // Odd cycle: j is the leftover — becomes singleton
                if !visited[j] {
                    partner[j] = -1;
                    old_to_new[j] = condensed_idx;
                    new_to_old.push(j);
                    condensed_idx += 1;
                    singletons += 1;
                    visited[j] = true;
                }
                break;
            }

            // Pair j and k as a 2-cycle
            partner[j] = k as isize;
            partner[k] = j as isize;
            old_to_new[j] = condensed_idx;
            old_to_new[k] = condensed_idx;
            new_to_old.push(j);
            condensed_idx += 1;
            two_cycles += 1;
            visited[j] = true;
            visited[k] = true;

            // Advance past k
            let next = matching_fwd[k];
            if next == i {
                break;
            }
            j = next;
            // If j was already visited (e.g. an unmatched node from the first pass),
            // the permutation cycle passes through a "hole" — stop walking here.
            // The remaining matched indices beyond the hole will be picked up when
            // the outer loop reaches them.
            if visited[j] {
                break;
            }
        }
    }

    CycleDecomposition {
        partner,
        old_to_new,
        new_to_old,
        condensed_dim: condensed_idx,
        singletons,
        two_cycles,
    }
}

/// Build condensed CSR adjacency arrays (xadj, adjncy) for METIS from the
/// original matrix sparsity pattern and cycle decomposition.
///
/// Each condensed super-node absorbs all edges from its constituent original
/// indices. Duplicate edges and self-loops are removed, and each neighbor list
/// is sorted. The output is a full symmetric graph in METIS CSR format. With
/// no 2-cycles this is the plain graph from [`extract_adjacency`].
///
/// # Arguments
///
/// * `matrix` — Symbolic sparsity pattern of the original matrix
/// * `decomp` — Cycle decomposition from `split_matching_cycles`
fn build_condensed_adjacency(
    matrix: SymbolicSparseColMatRef<'_, usize>,
    decomp: &CycleDecomposition,
) -> Result<(Vec<i32>, Vec<i32>), SparseError> {
    if decomp.two_cycles == 0 {
        // Every node is its own super-node, numbered in order (the cycle walk
        // assigns indices as it reaches each node), so this is the plain graph.
        debug_assert!(decomp.old_to_new.iter().enumerate().all(|(i, &c)| i == c));
        return extract_adjacency(matrix);
    }
    let old_to_new = &decomp.old_to_new;
    mapped_adjacency(matrix, decomp.condensed_dim, |i| old_to_new[i])
}

/// Expand a condensed METIS ordering back to full-size permutation.
///
/// Maps each condensed super-node position to its original index(es).
/// 2-cycle pairs get consecutive positions, preserving pair adjacency.
/// Unmatched indices are appended at the end.
///
/// # Arguments
///
/// * `condensed_order` — METIS output: `condensed_order[i]` = position of condensed node `i`
/// * `decomp` — Cycle decomposition from `split_matching_cycles`
/// * `n` — Original matrix dimension
fn expand_ordering(condensed_order: &[i32], decomp: &CycleDecomposition, n: usize) -> Perm<usize> {
    let cdim = decomp.condensed_dim;

    // Build inverse of METIS output: inv_order[position] = condensed_node
    let mut inv_order = vec![0usize; cdim];
    for (cnode, &pos) in condensed_order.iter().enumerate() {
        inv_order[pos as usize] = cnode;
    }

    // Walk positions in order, emitting original indices
    let mut fwd = Vec::with_capacity(n); // fwd[new_pos] = old_idx
    for &cnode in &inv_order {
        let orig = decomp.new_to_old[cnode];
        fwd.push(orig);

        // If this condensed node is a 2-cycle pair, emit partner next
        if decomp.partner[orig] >= 0 {
            fwd.push(decomp.partner[orig] as usize);
        }
    }

    // All nodes (matched + unmatched) have condensed indices and are emitted
    // by the loop above. Unmatched nodes are singleton condensed nodes placed
    // at METIS-chosen positions, not appended at the end.
    debug_assert_eq!(fwd.len(), n);

    // Build inverse: inv[old_idx] = new_pos
    let mut inv = vec![0usize; n];
    for (new_pos, &old_idx) in fwd.iter().enumerate() {
        inv[old_idx] = new_pos;
    }

    Perm::new_checked(fwd.into_boxed_slice(), inv.into_boxed_slice(), n)
}

/// Construct an identity permutation of dimension `n`.
fn identity_perm(n: usize) -> Perm<usize> {
    let id: Vec<usize> = (0..n).collect();
    Perm::new_checked(id.clone().into_boxed_slice(), id.into_boxed_slice(), n)
}

/// `rust-ordering` build: the same contract as the C METIS path, computed by
/// feral-metis (pure Rust, nested dissection on rayon) on the same adjacency.
/// feral-metis has no global state, so no lock is needed.
#[cfg(feature = "rust-ordering")]
fn call_metis_node_nd(
    n: usize,
    xadj: &mut [i32],
    adjncy: &mut [i32],
    metis_options: &MetisOptions,
) -> Result<(Vec<i32>, Vec<i32>), SparseError> {
    let fail = |reason: String| SparseError::AnalysisFailure { reason };
    let pattern = feral_metis::CscPattern::new(n, xadj, adjncy)
        .ok_or_else(|| fail(format!("feral-metis: invalid adjacency (dim: {n})")))?;
    let opts = feral_metis::MetisOptions {
        nseps: metis_options.nseps.clamp(1, u32::MAX as usize) as u32,
        ..Default::default()
    };
    let (perm, _, _) = feral_metis::metis_order_full(&pattern, &opts)
        .map_err(|e| fail(format!("feral-metis: {e} (dim: {n})")))?;
    let mut iperm = vec![0i32; n];
    for (new, &old) in perm.iter().enumerate() {
        iperm[old as usize] = new as i32;
    }
    Ok((perm, iperm))
}

/// Call METIS_NodeND on a CSR adjacency graph and return (perm, iperm) as i32 vectors.
///
/// Handles options setup, FFI call, and error mapping. The caller is responsible
/// for validating that `n > 1`, `adjncy` is non-empty, and `n <= i32::MAX`.
///
/// Returns `(perm, iperm)` where:
/// - `perm[new_pos] = old_idx` (forward permutation)
/// - `iperm[old_idx] = new_pos` (inverse permutation)
#[cfg(not(feature = "rust-ordering"))]
fn call_metis_node_nd(
    n: usize,
    xadj: &mut [i32],
    adjncy: &mut [i32],
    metis_options: &MetisOptions,
) -> Result<(Vec<i32>, Vec<i32>), SparseError> {
    // METIS keeps process-global state (its random number generator), so
    // concurrent calls race: orderings differ from run to run and the C code
    // has a data race. Serialize all calls. A poisoned lock only means another
    // caller panicked; METIS state is reinitialised on every call, so continue.
    static METIS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = METIS_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let mut options = [0i32; metis_sys::METIS_NOPTIONS as usize];
    unsafe {
        metis_sys::METIS_SetDefaultOptions(options.as_mut_ptr());
    }
    options[metis_sys::moptions_et_METIS_OPTION_NUMBERING as usize] = 0;
    let nseps = metis_options.nseps.clamp(1, i32::MAX as usize) as i32;
    options[metis_sys::moptions_et_METIS_OPTION_NSEPS as usize] = nseps;

    let mut nvtxs = n as i32;
    let mut perm_i32 = vec![0i32; n];
    let mut iperm_i32 = vec![0i32; n];

    let ret = unsafe {
        metis_sys::METIS_NodeND(
            &mut nvtxs,
            xadj.as_mut_ptr(),
            adjncy.as_mut_ptr(),
            std::ptr::null_mut(),
            options.as_mut_ptr(),
            perm_i32.as_mut_ptr(),
            iperm_i32.as_mut_ptr(),
        )
    };

    if ret != metis_sys::rstatus_et_METIS_OK {
        let msg = match ret {
            x if x == metis_sys::rstatus_et_METIS_ERROR_INPUT => "METIS_ERROR_INPUT: invalid input",
            x if x == metis_sys::rstatus_et_METIS_ERROR_MEMORY => {
                "METIS_ERROR_MEMORY: allocation failure"
            }
            x if x == metis_sys::rstatus_et_METIS_ERROR => "METIS_ERROR: general error",
            _ => "METIS: unknown error code",
        };
        return Err(SparseError::AnalysisFailure {
            reason: format!("{} (return code: {}, dim: {})", msg, ret, n),
        });
    }

    Ok((perm_i32, iperm_i32))
}

/// Extract CSR adjacency arrays (xadj, adjncy) from a symmetric sparse matrix.
///
/// Converts the CSC symbolic sparsity pattern into METIS's CSR graph format.
/// Diagonal entries are excluded (no self-loops). The structural pattern is
/// symmetrized: if entry (i, j) exists, entry (j, i) is also included.
///
/// # Arguments
///
/// * `matrix` — Symbolic CSC sparsity pattern of a symmetric sparse matrix.
///
/// # Returns
///
/// A tuple `(xadj, adjncy)` where:
/// - `xadj` has length `n + 1` (row pointers)
/// - `adjncy` has length `xadj[n]` (column indices of neighbors)
///
/// Both arrays use `i32` indices as required by METIS (`idx_t`).
///
/// # Errors
///
/// Returns [`SparseError::InvalidInput`] if the total number of adjacency entries
/// exceeds `i32::MAX`.
fn extract_adjacency(
    matrix: SymbolicSparseColMatRef<'_, usize>,
) -> Result<(Vec<i32>, Vec<i32>), SparseError> {
    mapped_adjacency(matrix, matrix.nrows(), |i| i)
}

/// CSR adjacency of the graph whose vertex `map(i)` (in `0..dim`) stands for
/// matrix index `i`. Edges inside one vertex are dropped, and each neighbor
/// list is sorted and deduplicated (METIS's result depends on neighbor order).
/// `extract_adjacency` uses the identity map, and `build_condensed_adjacency`
/// maps both members of a 2-cycle to one vertex.
fn mapped_adjacency(
    matrix: SymbolicSparseColMatRef<'_, usize>,
    dim: usize,
    map: impl Fn(usize) -> usize,
) -> Result<(Vec<i32>, Vec<i32>), SparseError> {
    // Callers check dim <= i32::MAX, so every vertex index fits in i32.
    let n = matrix.ncols();

    // Pass 1: an upper bound on each vertex's degree. Every entry joining two
    // different vertices adds one neighbor to both; with full symmetric
    // storage (or merged 2-cycles) an edge is seen more than once and the
    // duplicates are removed below.
    let mut start = vec![0usize; dim + 1];
    for j in 0..n {
        let cj = map(j);
        for &i in matrix.row_idx_of_col_raw(j) {
            let ci = map(i);
            if ci != cj {
                start[ci + 1] += 1;
                start[cj + 1] += 1;
            }
        }
    }
    for v in 0..dim {
        start[v + 1] += start[v];
    }

    // Pass 2: scatter both directions of every edge into one buffer.
    let mut next = start[..dim].to_vec();
    let mut buf = vec![0i32; start[dim]];
    for j in 0..n {
        let cj = map(j);
        for &i in matrix.row_idx_of_col_raw(j) {
            let ci = map(i);
            if ci != cj {
                buf[next[cj]] = ci as i32;
                next[cj] += 1;
                buf[next[ci]] = cj as i32;
                next[ci] += 1;
            }
        }
    }
    drop(next);

    // Sort and deduplicate each list, compacting in place. The write cursor
    // never passes the read cursor, so the unread part of a list is intact.
    let mut xadj = Vec::with_capacity(dim + 1);
    xadj.push(0i32);
    let mut w = 0usize;
    for v in 0..dim {
        let (lo, hi) = (start[v], start[v + 1]);
        buf[lo..hi].sort_unstable();
        let mut last = -1i32;
        for k in lo..hi {
            let x = buf[k];
            if x != last {
                buf[w] = x;
                w += 1;
                last = x;
            }
        }
        if w > i32::MAX as usize {
            return Err(SparseError::InvalidInput {
                reason: format!(
                    "Total adjacency entries exceed i32::MAX ({}); METIS requires 32-bit indices",
                    i32::MAX
                ),
            });
        }
        xadj.push(w as i32);
    }
    buf.truncate(w);
    buf.shrink_to_fit();

    Ok((xadj, buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    use faer::sparse::{SparseColMat, Triplet};

    /// Helper: create an n×n symmetric tridiagonal sparse matrix.
    fn make_tridiagonal(n: usize) -> SparseColMat<usize, f64> {
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push(Triplet::new(i, i, 4.0));
        }
        for i in 0..n - 1 {
            triplets.push(Triplet::new(i, i + 1, 1.0));
            triplets.push(Triplet::new(i + 1, i, 1.0));
        }
        SparseColMat::try_new_from_triplets(n, n, &triplets).unwrap()
    }

    /// Helper: create an n×n diagonal-only sparse matrix.
    fn make_diagonal(n: usize) -> SparseColMat<usize, f64> {
        let triplets: Vec<_> = (0..n).map(|i| Triplet::new(i, i, (i + 1) as f64)).collect();
        SparseColMat::try_new_from_triplets(n, n, &triplets).unwrap()
    }

    /// Helper: create an n×n arrow matrix (dense first row/column + diagonal).
    fn make_arrow(n: usize) -> SparseColMat<usize, f64> {
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push(Triplet::new(i, i, 10.0));
        }
        for i in 1..n {
            triplets.push(Triplet::new(0, i, 1.0));
            triplets.push(Triplet::new(i, 0, 1.0));
        }
        SparseColMat::try_new_from_triplets(n, n, &triplets).unwrap()
    }

    /// Helper: create a matrix stored as upper triangle only.
    fn make_upper_triangle_only(n: usize) -> SparseColMat<usize, f64> {
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push(Triplet::new(i, i, 4.0));
        }
        for i in 0..n - 1 {
            // Only upper triangle: row < col
            triplets.push(Triplet::new(i, i + 1, 1.0));
        }
        SparseColMat::try_new_from_triplets(n, n, &triplets).unwrap()
    }

    // ---- metis_ordering unit tests ----

    #[test]
    fn test_metis_ordering_tridiagonal_5() {
        let matrix = make_tridiagonal(5);
        let perm = metis_ordering(matrix.symbolic()).expect("METIS ordering should succeed");

        // Verify valid permutation: every index 0..4 appears exactly once
        let (fwd, inv) = perm.as_ref().arrays();
        assert_eq!(fwd.len(), 5);
        assert_eq!(inv.len(), 5);

        let mut seen_fwd = [false; 5];
        let mut seen_inv = [false; 5];
        for i in 0..5 {
            assert!(fwd[i] < 5, "fwd[{}] = {} out of range", i, fwd[i]);
            assert!(inv[i] < 5, "inv[{}] = {} out of range", i, inv[i]);
            seen_fwd[fwd[i]] = true;
            seen_inv[inv[i]] = true;
        }
        assert!(
            seen_fwd.iter().all(|&s| s),
            "fwd is not a valid permutation"
        );
        assert!(
            seen_inv.iter().all(|&s| s),
            "inv is not a valid permutation"
        );
    }

    #[test]
    fn test_metis_ordering_fwd_inv_consistency() {
        let matrix = make_tridiagonal(10);
        let perm = metis_ordering(matrix.symbolic()).expect("METIS ordering should succeed");

        let (fwd, inv) = perm.as_ref().arrays();
        for i in 0..10 {
            assert_eq!(fwd[inv[i]], i, "fwd[inv[{}]] = {} != {}", i, fwd[inv[i]], i);
            assert_eq!(inv[fwd[i]], i, "inv[fwd[{}]] = {} != {}", i, inv[fwd[i]], i);
        }
    }

    #[test]
    fn test_metis_ordering_dim_0() {
        let triplets: Vec<Triplet<usize, usize, f64>> = Vec::new();
        let matrix = SparseColMat::try_new_from_triplets(0, 0, &triplets).unwrap();
        let perm = metis_ordering(matrix.symbolic()).expect("dim-0 should succeed");
        let (fwd, inv) = perm.as_ref().arrays();
        assert_eq!(fwd.len(), 0);
        assert_eq!(inv.len(), 0);
    }

    #[test]
    fn test_metis_ordering_dim_1() {
        let matrix = make_diagonal(1);
        let perm = metis_ordering(matrix.symbolic()).expect("dim-1 should succeed");
        let (fwd, inv) = perm.as_ref().arrays();
        assert_eq!(fwd, &[0]);
        assert_eq!(inv, &[0]);
    }

    #[test]
    fn test_metis_ordering_diagonal_identity() {
        // Diagonal matrix has no off-diagonal entries — should return identity perm
        let matrix = make_diagonal(5);
        let perm = metis_ordering(matrix.symbolic()).expect("diagonal should succeed");
        let (fwd, inv) = perm.as_ref().arrays();
        for i in 0..5 {
            assert_eq!(
                fwd[i], i,
                "diagonal perm should be identity: fwd[{}] = {}",
                i, fwd[i]
            );
            assert_eq!(
                inv[i], i,
                "diagonal perm should be identity: inv[{}] = {}",
                i, inv[i]
            );
        }
    }

    // ---- extract_adjacency tests ----

    #[test]
    fn test_adjacency_tridiagonal_3x3() {
        // 3x3 tridiagonal: edges 0-1, 1-2
        let matrix = make_tridiagonal(3);
        let (xadj, adjncy) = extract_adjacency(matrix.symbolic()).unwrap();

        // Expected CSR adjacency (no diagonal):
        // vertex 0: neighbors [1]
        // vertex 1: neighbors [0, 2]
        // vertex 2: neighbors [1]
        assert_eq!(xadj, vec![0, 1, 3, 4]);
        assert_eq!(adjncy.len(), 4);

        // Check neighbors for each vertex
        let n0: Vec<i32> = adjncy[xadj[0] as usize..xadj[1] as usize].to_vec();
        let n1: Vec<i32> = adjncy[xadj[1] as usize..xadj[2] as usize].to_vec();
        let n2: Vec<i32> = adjncy[xadj[2] as usize..xadj[3] as usize].to_vec();
        assert_eq!(n0, vec![1]);
        assert_eq!(n1, vec![0, 2]);
        assert_eq!(n2, vec![1]);
    }

    #[test]
    fn test_adjacency_arrow_5x5() {
        // 5x5 arrow: vertex 0 connected to all others (star graph)
        let matrix = make_arrow(5);
        let (xadj, adjncy) = extract_adjacency(matrix.symbolic()).unwrap();

        // vertex 0: neighbors [1, 2, 3, 4]
        // vertex 1: neighbors [0]
        // vertex 2: neighbors [0]
        // vertex 3: neighbors [0]
        // vertex 4: neighbors [0]
        assert_eq!(xadj, vec![0, 4, 5, 6, 7, 8]);
        assert_eq!(adjncy.len(), 8);

        let n0: Vec<i32> = adjncy[xadj[0] as usize..xadj[1] as usize].to_vec();
        assert_eq!(n0, vec![1, 2, 3, 4]);
        for v in 1..5i32 {
            let start = xadj[v as usize] as usize;
            let end = xadj[v as usize + 1] as usize;
            assert_eq!(
                &adjncy[start..end],
                &[0],
                "vertex {} should only neighbor 0",
                v
            );
        }
    }

    #[test]
    fn test_adjacency_diagonal_only() {
        // Diagonal matrix: no off-diagonal entries, empty adjacency
        let matrix = make_diagonal(4);
        let (xadj, adjncy) = extract_adjacency(matrix.symbolic()).unwrap();

        assert_eq!(xadj, vec![0, 0, 0, 0, 0]);
        assert!(adjncy.is_empty());
    }

    #[test]
    fn test_adjacency_upper_triangle_only() {
        // Upper-triangle-only input should produce symmetric adjacency output
        let matrix = make_upper_triangle_only(4);
        let (xadj, adjncy) = extract_adjacency(matrix.symbolic()).unwrap();

        // Tridiag structure (edges 0-1, 1-2, 2-3) stored as upper-only
        // Result should still be symmetric:
        // vertex 0: [1]
        // vertex 1: [0, 2]
        // vertex 2: [1, 3]
        // vertex 3: [2]
        assert_eq!(xadj, vec![0, 1, 3, 5, 6]);
        assert_eq!(adjncy.len(), 6);

        // Verify symmetry: for each (i, j) in adjncy, also (j, i)
        let n = 4;
        for i in 0..n {
            let start = xadj[i] as usize;
            let end = xadj[i + 1] as usize;
            for &j in &adjncy[start..end] {
                let j_start = xadj[j as usize] as usize;
                let j_end = xadj[j as usize + 1] as usize;
                assert!(
                    adjncy[j_start..j_end].contains(&(i as i32)),
                    "symmetry violated: ({}, {}) exists but ({}, {}) does not",
                    i,
                    j,
                    j,
                    i
                );
            }
        }
    }

    #[test]
    fn test_adjacency_invariants() {
        // Test structural invariants on various matrices
        for (name, matrix) in [
            ("tridiag3", make_tridiagonal(3)),
            ("arrow5", make_arrow(5)),
            ("diag4", make_diagonal(4)),
            ("upper4", make_upper_triangle_only(4)),
        ] {
            let n = matrix.nrows();
            let (xadj, adjncy) = extract_adjacency(matrix.symbolic()).unwrap();

            // xadj[0] == 0
            assert_eq!(xadj[0], 0, "{}: xadj[0] should be 0", name);

            // xadj has length n+1
            assert_eq!(xadj.len(), n + 1, "{}: xadj length should be n+1", name);

            // xadj is monotonically non-decreasing
            for i in 0..n {
                assert!(
                    xadj[i + 1] >= xadj[i],
                    "{}: xadj not monotonic at {}: {} > {}",
                    name,
                    i,
                    xadj[i],
                    xadj[i + 1]
                );
            }

            // No self-loops
            for i in 0..n {
                let start = xadj[i] as usize;
                let end = xadj[i + 1] as usize;
                for &j in &adjncy[start..end] {
                    assert_ne!(j, i as i32, "{}: self-loop at vertex {}", name, i);
                }
            }

            // All indices in [0, n)
            for &j in &adjncy {
                assert!(
                    j >= 0 && (j as usize) < n,
                    "{}: adjncy index {} out of range [0, {})",
                    name,
                    j,
                    n
                );
            }

            // Symmetry
            for i in 0..n {
                let start = xadj[i] as usize;
                let end = xadj[i + 1] as usize;
                for &j in &adjncy[start..end] {
                    let j_start = xadj[j as usize] as usize;
                    let j_end = xadj[j as usize + 1] as usize;
                    assert!(
                        adjncy[j_start..j_end].contains(&(i as i32)),
                        "{}: symmetry violated: ({}, {}) without ({}, {})",
                        name,
                        i,
                        j,
                        j,
                        i
                    );
                }
            }
        }
    }

    // ---- split_matching_cycles unit tests ----

    #[test]
    fn test_split_all_singletons() {
        // Identity matching: fwd[i] = i, all matched
        let fwd = vec![0, 1, 2, 3];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        assert_eq!(decomp.singletons, 4);
        assert_eq!(decomp.two_cycles, 0);
        assert_eq!(decomp.condensed_dim, 4);
        for i in 0..4 {
            assert_eq!(decomp.partner[i], -1, "index {} should be singleton", i);
        }
    }

    #[test]
    fn test_split_pure_2_cycles() {
        // Two 2-cycles: 0↔1, 2↔3
        let fwd = vec![1, 0, 3, 2];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        assert_eq!(decomp.singletons, 0);
        assert_eq!(decomp.two_cycles, 2);
        assert_eq!(decomp.condensed_dim, 2);
        assert_eq!(decomp.partner[0], 1);
        assert_eq!(decomp.partner[1], 0);
        assert_eq!(decomp.partner[2], 3);
        assert_eq!(decomp.partner[3], 2);
        // Partners share condensed index
        assert_eq!(decomp.old_to_new[0], decomp.old_to_new[1]);
        assert_eq!(decomp.old_to_new[2], decomp.old_to_new[3]);
        assert_ne!(decomp.old_to_new[0], decomp.old_to_new[2]);
    }

    #[test]
    fn test_split_3_cycle() {
        // 3-cycle: 0→1→2→0
        let fwd = vec![1, 2, 0];
        let is_matched = vec![true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 3);

        // Should split into 1 two-cycle + 1 singleton
        assert_eq!(decomp.two_cycles, 1);
        assert_eq!(decomp.singletons, 1);
        assert_eq!(decomp.condensed_dim, 2);

        // Count partner types
        let pairs: Vec<_> = (0..3).filter(|&i| decomp.partner[i] >= 0).collect();
        let sings: Vec<_> = (0..3).filter(|&i| decomp.partner[i] == -1).collect();
        assert_eq!(pairs.len(), 2);
        assert_eq!(sings.len(), 1);
    }

    #[test]
    fn test_split_4_cycle() {
        // 4-cycle: 0→1→2→3→0
        let fwd = vec![1, 2, 3, 0];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        // Should split into 2 two-cycles
        assert_eq!(decomp.two_cycles, 2);
        assert_eq!(decomp.singletons, 0);
        assert_eq!(decomp.condensed_dim, 2);
    }

    #[test]
    fn test_split_5_cycle() {
        // 5-cycle: 0→1→2→3→4→0
        let fwd = vec![1, 2, 3, 4, 0];
        let is_matched = vec![true, true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 5);

        // Should split into 2 two-cycles + 1 singleton
        assert_eq!(decomp.two_cycles, 2);
        assert_eq!(decomp.singletons, 1);
        assert_eq!(decomp.condensed_dim, 3);
    }

    #[test]
    fn test_split_mixed_with_unmatched() {
        // 6 nodes: 0↔1 (2-cycle), 2 singleton, 3↔4 (2-cycle), 5 unmatched
        let fwd = vec![1, 0, 2, 4, 3, 5]; // 5 maps to self but unmatched
        let is_matched = vec![true, true, true, true, true, false];
        let decomp = split_matching_cycles(&fwd, &is_matched, 6);

        assert_eq!(decomp.two_cycles, 2);
        // Singletons include both matched singletons and unmatched-as-singletons
        assert_eq!(decomp.singletons, 2); // {2} matched singleton + {5} unmatched singleton
        assert_eq!(decomp.condensed_dim, 4); // All nodes: 2 pairs + 2 singletons
        assert_eq!(decomp.partner[5], -2); // Still tagged as unmatched
        assert_eq!(decomp.partner[2], -1); // Matched singleton
        // Unmatched node 5 has a condensed index
        assert!(
            decomp.old_to_new[5] < decomp.condensed_dim,
            "unmatched node should have valid condensed index"
        );
    }

    #[test]
    fn test_split_trivial_n0() {
        let decomp = split_matching_cycles(&[], &[], 0);
        assert_eq!(decomp.condensed_dim, 0);
        assert_eq!(decomp.singletons, 0);
        assert_eq!(decomp.two_cycles, 0);
    }

    #[test]
    fn test_split_trivial_n1() {
        let decomp = split_matching_cycles(&[0], &[true], 1);
        assert_eq!(decomp.condensed_dim, 1);
        assert_eq!(decomp.singletons, 1);
        assert_eq!(decomp.two_cycles, 0);
        assert_eq!(decomp.partner[0], -1);
    }

    // ---- build_condensed_adjacency unit tests ----

    /// Helper: create a symmetric matrix from upper-triangular entries.
    fn make_upper_tri(n: usize, entries: &[(usize, usize, f64)]) -> SparseColMat<usize, f64> {
        let triplets: Vec<_> = entries
            .iter()
            .map(|&(i, j, v)| Triplet::new(i, j, v))
            .collect();
        SparseColMat::try_new_from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn test_condensed_adjacency_arrow_with_2cycle() {
        // 4x4 arrow: 0 connected to all, plus 2-cycle {0,1}
        // After condensation with pair {0,1}: condensed has 3 nodes
        //   cnode 0 = {0,1} (pair), cnode 1 = {2}, cnode 2 = {3}
        // Edges: {0,1} connects to {2}, {3}; {2} connects to {0,1}; {3} connects to {0,1}
        let matrix = make_arrow(4);

        // Simulate matching: 0↔1, 2=singleton, 3=singleton
        let fwd = vec![1, 0, 2, 3];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        assert_eq!(decomp.condensed_dim, 3);

        let (xadj, adjncy) = build_condensed_adjacency(matrix.symbolic(), &decomp).unwrap();

        // Condensed should have 3 nodes
        assert_eq!(xadj.len(), 4); // 3+1

        // No self-loops
        for i in 0..3 {
            let start = xadj[i] as usize;
            let end = xadj[i + 1] as usize;
            for &j in &adjncy[start..end] {
                assert_ne!(j, i as i32, "self-loop at condensed vertex {}", i);
            }
        }

        // Total edges should be deduplicated
        // The pair node {0,1} absorbs edges from both 0 and 1
        // No duplicates should remain
        let total = adjncy.len();
        assert!(total > 0, "condensed graph should have edges");
    }

    #[test]
    fn test_condensed_adjacency_diagonal() {
        // Diagonal matrix: no off-diagonal edges
        let matrix = make_diagonal(4);
        let fwd = vec![0, 1, 2, 3];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        let (xadj, adjncy) = build_condensed_adjacency(matrix.symbolic(), &decomp).unwrap();
        assert!(
            adjncy.is_empty(),
            "diagonal should have zero condensed edges"
        );
        assert_eq!(xadj, vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_condensed_adjacency_full_4x4_two_pairs() {
        // 4x4 fully connected (upper tri), 2 pairs: {0,1}, {2,3}
        let matrix = make_upper_tri(
            4,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (0, 3, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
                (1, 3, 1.0),
                (2, 2, 1.0),
                (2, 3, 1.0),
                (3, 3, 1.0),
            ],
        );
        let fwd = vec![1, 0, 3, 2];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        assert_eq!(decomp.condensed_dim, 2);

        let (xadj, adjncy) = build_condensed_adjacency(matrix.symbolic(), &decomp).unwrap();

        // 2 condensed nodes, connected to each other
        assert_eq!(xadj.len(), 3);
        // Each should neighbor the other (symmetric)
        assert_eq!(adjncy.len(), 2);

        // Verify symmetry
        let n0_start = xadj[0] as usize;
        let n0_end = xadj[1] as usize;
        let n1_start = xadj[1] as usize;
        let n1_end = xadj[2] as usize;
        assert!(adjncy[n0_start..n0_end].contains(&1));
        assert!(adjncy[n1_start..n1_end].contains(&0));
    }

    // ---- expand_ordering unit tests ----

    #[test]
    fn test_expand_ordering_with_pairs() {
        // 4 nodes, 2 pairs: {0,1} and {2,3}
        // condensed_dim = 2, condensed_order = [1, 0] (swap order)
        let fwd = vec![1, 0, 3, 2];
        let is_matched = vec![true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        // condensed_order[cnode] = position
        // If cnode 0 ({0,1}) gets position 1 and cnode 1 ({2,3}) gets position 0:
        let condensed_order = vec![1i32, 0i32];
        let perm = expand_ordering(&condensed_order, &decomp, 4);

        let (expanded_fwd, expanded_inv) = perm.as_ref().arrays();
        assert_eq!(expanded_fwd.len(), 4);

        // Verify valid permutation
        let mut seen = [false; 4];
        for &v in expanded_fwd {
            assert!(v < 4);
            seen[v] = true;
        }
        assert!(seen.iter().all(|&s| s), "not a valid permutation");

        // Verify pair adjacency: partners must be consecutive
        let pos_0 = expanded_inv[0];
        let pos_1 = expanded_inv[1];
        assert_eq!(pos_0.abs_diff(pos_1), 1, "pair (0,1) not consecutive");

        let pos_2 = expanded_inv[2];
        let pos_3 = expanded_inv[3];
        assert_eq!(pos_2.abs_diff(pos_3), 1, "pair (2,3) not consecutive");
    }

    #[test]
    fn test_expand_ordering_mixed_singletons_pairs() {
        // 5 nodes: pair {0,1}, singleton {2}, pair {3,4}
        let fwd = vec![1, 0, 2, 4, 3];
        let is_matched = vec![true, true, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 5);

        assert_eq!(decomp.condensed_dim, 3);

        // Identity condensed ordering
        let condensed_order = vec![0i32, 1i32, 2i32];
        let perm = expand_ordering(&condensed_order, &decomp, 5);

        let (expanded_fwd, expanded_inv) = perm.as_ref().arrays();
        assert_eq!(expanded_fwd.len(), 5);

        // Valid permutation
        let mut seen = [false; 5];
        for &v in expanded_fwd {
            seen[v] = true;
        }
        assert!(seen.iter().all(|&s| s));

        // Pair {0,1} consecutive
        let diff = (expanded_inv[0] as isize - expanded_inv[1] as isize).unsigned_abs();
        assert_eq!(diff, 1, "pair (0,1) not consecutive");

        // Pair {3,4} consecutive
        let diff = (expanded_inv[3] as isize - expanded_inv[4] as isize).unsigned_abs();
        assert_eq!(diff, 1, "pair (3,4) not consecutive");
    }

    #[test]
    fn test_expand_ordering_with_unmatched() {
        // 5 nodes: pair {0,1}, singleton {2}, unmatched {3}, unmatched {4}
        let fwd = vec![1, 0, 2, 3, 4];
        let is_matched = vec![true, true, true, false, false];
        let decomp = split_matching_cycles(&fwd, &is_matched, 5);

        // Now includes unmatched as singleton condensed nodes
        assert_eq!(decomp.condensed_dim, 4); // pair + singleton + 2 unmatched

        let condensed_order = vec![0i32, 1i32, 2i32, 3i32];
        let perm = expand_ordering(&condensed_order, &decomp, 5);

        let (expanded_fwd, expanded_inv) = perm.as_ref().arrays();
        assert_eq!(expanded_fwd.len(), 5);

        // All nodes should have valid positions
        let mut seen = [false; 5];
        for &v in expanded_fwd {
            assert!(v < 5);
            seen[v] = true;
        }
        assert!(seen.iter().all(|&s| s), "not a valid permutation");

        // Pair {0,1} still consecutive
        let diff = (expanded_inv[0] as isize - expanded_inv[1] as isize).unsigned_abs();
        assert_eq!(diff, 1, "pair (0,1) not consecutive");

        // Unmatched nodes are now at METIS-determined positions (not forced to end)
        // With identity condensed ordering, they get positions based on their
        // condensed index, not appended
    }

    // ---- Unmatched node condensation fix tests ----

    #[test]
    fn test_split_unmatched_get_condensed_indices() {
        // 4 nodes: pair {0,1}, unmatched {2}, unmatched {3}
        let fwd = vec![1, 0, 2, 3]; // 2,3 map to self but unmatched
        let is_matched = vec![true, true, false, false];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        // Both unmatched nodes should have condensed indices
        assert_eq!(decomp.condensed_dim, 3); // 1 pair + 2 unmatched singletons
        assert!(decomp.old_to_new[2] < decomp.condensed_dim);
        assert!(decomp.old_to_new[3] < decomp.condensed_dim);

        // Unmatched nodes have distinct condensed indices
        assert_ne!(decomp.old_to_new[2], decomp.old_to_new[3]);

        // Pair members share condensed index
        assert_eq!(decomp.old_to_new[0], decomp.old_to_new[1]);
    }

    #[test]
    fn test_condensed_adjacency_includes_unmatched_edges() {
        // 4x4: pair {0,1} connected to unmatched {2}. {3} isolated unmatched.
        // [1  1  1  0]
        // [1  1  0  0]
        // [1  0  1  0]
        // [0  0  0  1]
        let matrix = make_upper_tri(
            4,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 1, 1.0),
                (2, 2, 1.0),
                (3, 3, 1.0),
            ],
        );

        let fwd = vec![1, 0, 2, 3];
        let is_matched = vec![true, true, false, false];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        let (xadj, adjncy) = build_condensed_adjacency(matrix.symbolic(), &decomp).unwrap();

        // Should have 3 condensed nodes: pair{0,1}, singleton{2}, singleton{3}
        assert_eq!(xadj.len(), 4); // 3 + 1

        // The pair {0,1} should have edge to unmatched singleton {2}
        // (since original node 0 connects to node 2)
        let c_pair = decomp.old_to_new[0];
        let c_unmatched_2 = decomp.old_to_new[2];

        let pair_start = xadj[c_pair] as usize;
        let pair_end = xadj[c_pair + 1] as usize;
        let pair_neighbors: Vec<i32> = adjncy[pair_start..pair_end].to_vec();
        assert!(
            pair_neighbors.contains(&(c_unmatched_2 as i32)),
            "pair should neighbor unmatched node 2; neighbors = {:?}",
            pair_neighbors
        );

        // The unmatched singleton {3} should be isolated (no edges except diagonal)
        let c_unmatched_3 = decomp.old_to_new[3];
        let n3_start = xadj[c_unmatched_3] as usize;
        let n3_end = xadj[c_unmatched_3 + 1] as usize;
        assert_eq!(
            n3_end - n3_start,
            0,
            "isolated unmatched node 3 should have no neighbors"
        );
    }

    #[test]
    fn test_expand_unmatched_not_at_end() {
        // 6 nodes: pair {0,1}, unmatched {2}, singleton {3}, pair {4,5}
        // With condensed_order that places unmatched first, it should appear first
        let fwd = vec![1, 0, 2, 3, 5, 4];
        let is_matched = vec![true, true, false, true, true, true];
        let decomp = split_matching_cycles(&fwd, &is_matched, 6);

        // condensed_dim should include unmatched
        let cdim = decomp.condensed_dim;

        // Create a condensed ordering that puts the unmatched node first
        let c_unmatched = decomp.old_to_new[2];
        let mut condensed_order = vec![0i32; cdim];
        // Put unmatched at position 0
        condensed_order[c_unmatched] = 0;
        // Fill remaining positions
        let mut pos = 1i32;
        for (cnode, order) in condensed_order.iter_mut().enumerate().take(cdim) {
            if cnode == c_unmatched {
                continue;
            }
            *order = pos;
            pos += 1;
        }

        let perm = expand_ordering(&condensed_order, &decomp, 6);
        let (expanded_fwd, expanded_inv) = perm.as_ref().arrays();

        // Unmatched node 2 should be at position 0 (not at the end)
        assert_eq!(
            expanded_inv[2], 0,
            "unmatched node should be at position 0, got {}",
            expanded_inv[2]
        );

        // Valid permutation
        let mut seen = [false; 6];
        for &v in expanded_fwd {
            assert!(v < 6);
            seen[v] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn test_all_unmatched_gets_ordering() {
        // Edge case: all nodes unmatched (empty matching)
        let fwd = vec![0, 1, 2, 3];
        let is_matched = vec![false, false, false, false];
        let decomp = split_matching_cycles(&fwd, &is_matched, 4);

        // All should be singleton condensed nodes
        assert_eq!(decomp.condensed_dim, 4);
        assert_eq!(decomp.singletons, 4);
        assert_eq!(decomp.two_cycles, 0);

        // All have valid condensed indices
        for i in 0..4 {
            assert!(decomp.old_to_new[i] < 4);
        }

        // Identity condensed ordering should produce valid expansion
        let condensed_order = vec![0i32, 1, 2, 3];
        let perm = expand_ordering(&condensed_order, &decomp, 4);
        let (fwd_expanded, _) = perm.as_ref().arrays();
        assert_eq!(fwd_expanded.len(), 4);

        let mut seen = [false; 4];
        for &v in fwd_expanded {
            seen[v] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// `extract_adjacency` must give exactly the sorted, deduplicated
    /// neighbor lists, since METIS's result depends on neighbor order.
    #[test]
    fn test_adjacency_matches_reference() {
        use std::collections::BTreeSet;
        let n = 300;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut pairs = Vec::new();
        for _ in 0..2000 {
            let i = (next() % n as u64) as usize;
            let j = (next() % n as u64) as usize;
            pairs.push((i, j));
        }
        for storage in ["full", "upper", "lower"] {
            let mut trip = Vec::new();
            for i in 0..n {
                if i % 7 != 0 {
                    trip.push(Triplet::new(i, i, 1.0));
                }
            }
            for &(i, j) in &pairs {
                if i == j {
                    continue;
                }
                let (lo, hi) = (i.min(j), i.max(j));
                match storage {
                    "full" => {
                        trip.push(Triplet::new(lo, hi, 1.0));
                        trip.push(Triplet::new(hi, lo, 1.0));
                    }
                    "upper" => trip.push(Triplet::new(lo, hi, 1.0)),
                    _ => trip.push(Triplet::new(hi, lo, 1.0)),
                }
            }
            let a = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trip).unwrap();
            let mut want = vec![BTreeSet::new(); n];
            for &(i, j) in &pairs {
                if i != j {
                    want[i].insert(j as i32);
                    want[j].insert(i as i32);
                }
            }
            let (xadj, adjncy) = extract_adjacency(a.symbolic()).unwrap();
            assert_eq!(xadj.len(), n + 1);
            for v in 0..n {
                let got = &adjncy[xadj[v] as usize..xadj[v + 1] as usize];
                let exp: Vec<i32> = want[v].iter().copied().collect();
                assert_eq!(got, exp.as_slice(), "{storage}: vertex {v}");
            }
        }
    }

    /// `build_condensed_adjacency` must give the sorted, deduplicated
    /// neighbor lists of the condensed graph, with and without 2-cycles and
    /// with unmatched nodes.
    #[test]
    fn test_condensed_adjacency_matches_reference() {
        use std::collections::BTreeSet;
        let n = 300;
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut trip = Vec::new();
        for i in 0..n {
            trip.push(Triplet::new(i, i, 1.0));
        }
        for _ in 0..2000 {
            let i = (next() % n as u64) as usize;
            let j = (next() % n as u64) as usize;
            if i != j {
                trip.push(Triplet::new(i.min(j), i.max(j), 1.0));
            }
        }
        let a = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trip).unwrap();
        for case in ["singletons", "pairs", "pairs-unmatched", "cycles"] {
            let mut fwd: Vec<usize> = (0..n).collect();
            let mut is_matched = vec![true; n];
            match case {
                "singletons" => {
                    for i in (0..n).step_by(11) {
                        is_matched[i] = false;
                    }
                }
                "pairs" | "pairs-unmatched" => {
                    for p in 0..n / 5 {
                        let (i, j) = (p * 5 + 1, (p * 37 + 3) % n);
                        if fwd[i] == i && fwd[j] == j && i != j {
                            fwd.swap(i, j);
                        }
                    }
                    if case == "pairs-unmatched" {
                        for i in (0..n).step_by(13) {
                            if fwd[i] == i {
                                is_matched[i] = false;
                            }
                        }
                    }
                }
                _ => {
                    // one long cycle through every third index
                    let idx: Vec<usize> = (0..n).step_by(3).collect();
                    for w in 0..idx.len() {
                        fwd[idx[w]] = idx[(w + 1) % idx.len()];
                    }
                }
            }
            let decomp = split_matching_cycles(&fwd, &is_matched, n);
            assert_eq!(decomp.two_cycles == 0, case == "singletons", "{case}");
            let cdim = decomp.condensed_dim;
            let mut want = vec![BTreeSet::new(); cdim];
            for j in 0..n {
                for &i in a.symbolic().row_idx_of_col_raw(j) {
                    let (ci, cj) = (decomp.old_to_new[i], decomp.old_to_new[j]);
                    if ci != cj {
                        want[ci].insert(cj as i32);
                        want[cj].insert(ci as i32);
                    }
                }
            }
            let (xadj, adjncy) = build_condensed_adjacency(a.symbolic(), &decomp).unwrap();
            assert_eq!(xadj.len(), cdim + 1, "{case}");
            for v in 0..cdim {
                let got = &adjncy[xadj[v] as usize..xadj[v + 1] as usize];
                let exp: Vec<i32> = want[v].iter().copied().collect();
                assert_eq!(got, exp.as_slice(), "{case}: vertex {v}");
            }
        }
    }

    // ---- MetisOptions ----

    /// Helper: k×k 5-point grid Laplacian, full symmetric storage.
    fn make_grid(k: usize) -> SparseColMat<usize, f64> {
        let n = k * k;
        let mut triplets = Vec::new();
        for r in 0..k {
            for c in 0..k {
                let i = r * k + c;
                triplets.push(Triplet::new(i, i, 4.0));
                if c + 1 < k {
                    triplets.push(Triplet::new(i, i + 1, -1.0));
                    triplets.push(Triplet::new(i + 1, i, -1.0));
                }
                if r + 1 < k {
                    triplets.push(Triplet::new(i, i + k, -1.0));
                    triplets.push(Triplet::new(i + k, i, -1.0));
                }
            }
        }
        SparseColMat::try_new_from_triplets(n, n, &triplets).unwrap()
    }

    fn fwd(perm: &Perm<usize>) -> Vec<usize> {
        perm.as_ref().arrays().0.to_vec()
    }

    fn assert_valid_perm(fwd: &[usize]) {
        let mut seen = vec![false; fwd.len()];
        for &v in fwd {
            assert!(!seen[v], "index {v} appears twice");
            seen[v] = true;
        }
    }

    #[test]
    fn test_metis_options_default_is_one_separator() {
        assert_eq!(MetisOptions::default().nseps, 1);
    }

    #[test]
    fn test_metis_nseps_one_and_zero_match_default() {
        let a = make_grid(30);
        let base = fwd(&metis_ordering(a.symbolic()).unwrap());
        for nseps in [0, 1] {
            let p = metis_ordering_with(a.symbolic(), &MetisOptions { nseps }).unwrap();
            assert_eq!(fwd(&p), base, "nseps = {nseps}");
        }
    }

    #[cfg(feature = "rust-ordering")]
    #[test]
    fn rust_ordering_is_used() {
        // With the feature on, `Metis` must be feral-metis on the same
        // adjacency, not C METIS.
        let a = make_grid(40);
        let p = fwd(&metis_ordering_with(a.symbolic(), &MetisOptions { nseps: 1 }).unwrap());
        let (xadj, adjncy) = extract_adjacency(a.symbolic()).unwrap();
        let pat = feral_metis::CscPattern::new(a.nrows(), &xadj, &adjncy).unwrap();
        let opts = feral_metis::MetisOptions {
            nseps: 1,
            ..Default::default()
        };
        let (direct, _, _) = feral_metis::metis_order_full(&pat, &opts).unwrap();
        let direct: Vec<usize> = direct.iter().map(|&v| v as usize).collect();
        assert_eq!(p, direct);
    }

    #[test]
    fn test_metis_nseps_reaches_metis() {
        // METIS is deterministic for a fixed seed, so a different ordering
        // here means the option was passed through. The grid has to be big
        // enough (a few thousand vertices) for METIS to try more than one
        // separator.
        let a = make_grid(80);
        let base = fwd(&metis_ordering(a.symbolic()).unwrap());
        let p = fwd(&metis_ordering_with(a.symbolic(), &MetisOptions { nseps: 3 }).unwrap());
        assert_valid_perm(&p);
        assert_ne!(p, base);
    }

    #[test]
    fn test_match_order_metis_nseps() {
        let a = make_grid(80);
        let base = match_order_metis(&a).unwrap();
        let one = match_order_metis_with(&a, &MetisOptions { nseps: 1 }).unwrap();
        assert_eq!(fwd(&one.ordering), fwd(&base.ordering));
        assert_eq!(one.scaling, base.scaling);
        let three = match_order_metis_with(&a, &MetisOptions { nseps: 3 }).unwrap();
        let p = fwd(&three.ordering);
        assert_valid_perm(&p);
        assert_ne!(p, fwd(&base.ordering));
        // The matching and scaling don't depend on the METIS options.
        assert_eq!(three.scaling, base.scaling);
    }
}

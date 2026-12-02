//! User-facing sparse symmetric indefinite solver API.
//!
//! Provides [`SparseLDLT`], the high-level solver struct wrapping the
//! three-phase analyze → factor → solve pipeline. The symbolic analysis
//! is reusable across factorizations with the same sparsity pattern.
//!
//! # References
//!
//! - Duff, Hogg & Lopez (2020), "A New Sparse LDL^T Solver Using A Posteriori
//!   Threshold Pivoting", SIAM J. Sci. Comput. 42(4)
//! - Liu (1992), "The Multifrontal Method for Sparse Matrix Solution"

// SPRAL Equivalent: `ssids_akeep` (symbolic) + `ssids_fkeep` (numeric)
// and the `ssids_analyse`, `ssids_factor`, `ssids_solve` subroutines.

use faer::Par;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::perm::Perm;
use faer::sparse::linalg::cholesky::SymmetricOrdering;
use faer::sparse::{SparseColMat, SymbolicSparseColMatRef};
use faer::{Col, Mat, MatMut, MatRef};

use super::factor::{AptpFallback, AptpOptions};
use super::inertia::Inertia;
use super::numeric::{AptpNumeric, FactorizationStats};
use super::solve::{aptp_solve_mat, aptp_solve_scratch};
use super::symbolic::AptpSymbolic;
use crate::error::SparseError;
use crate::ordering::{MetisOptions, match_order_metis_with, metis_ordering_with};
use crate::scalar::{Scalar, to_f64};

/// Fill-reducing ordering strategy.
///
/// The ordering is a user-configurable option rather than an automatic
/// heuristic. Guidance from Duff, Hogg & Lopez (2020):
///
/// - **Easy indefinite** (structural FEM, thermal, acoustic, model reduction,
///   quantum chemistry): use [`Metis`](Self::Metis) (the default).
/// - **Hard indefinite** (KKT/saddle-point, optimal control, power networks,
///   mixed FEM / Stokes): use [`MatchOrderMetis`](Self::MatchOrderMetis).
// SPRAL Equivalent: `options%ordering` (1=METIS default, 2=matching+METIS).
#[derive(Debug, Clone)]
pub enum OrderingStrategy {
    /// AMD ordering (faer built-in).
    Amd,
    /// METIS ordering (via metis-sys). Default.
    /// Best for easy-indefinite problems with naturally dominant diagonal.
    Metis,
    /// MC64 matching + METIS ordering. Produces scaling factors.
    /// Best for hard-indefinite problems (KKT, saddle-point, zero diagonal blocks).
    MatchOrderMetis,
    /// User-supplied ordering permutation.
    UserSupplied(Perm<usize>),
}

/// Configuration for the symbolic analysis phase.
#[derive(Debug, Clone)]
pub struct AnalyzeOptions {
    /// Fill-reducing ordering strategy.
    pub ordering: OrderingStrategy,
    /// Options for the METIS call made by [`OrderingStrategy::Metis`] and
    /// [`OrderingStrategy::MatchOrderMetis`]; ignored by the other orderings.
    /// Default: METIS's own defaults. See [`MetisOptions::nseps`] for trading
    /// analysis time for a cheaper factorization.
    pub metis: MetisOptions,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self {
            ordering: OrderingStrategy::MatchOrderMetis,
            metis: MetisOptions::default(),
        }
    }
}

/// Configuration for the numeric factorization phase.
#[derive(Debug, Clone)]
pub struct FactorOptions {
    /// APTP pivot threshold (u parameter). Default: 0.01.
    pub threshold: f64,
    /// Fallback strategy for failed 1x1 pivots. Default: BunchKaufman.
    pub fallback: AptpFallback,
    /// Outer block size (nb) for two-level APTP. Default: 256.
    pub outer_block_size: usize,
    /// Inner block size (ib) for two-level APTP. Default: 32.
    pub inner_block_size: usize,
    /// Parallelism control for dense BLAS operations within supernodes
    /// and tree-level scheduling. Default: `Par::Seq`.
    pub par: Par,
    /// Minimum supernode size for amalgamation. Default: 32.
    /// Setting `nemin = 1` disables amalgamation.
    pub nemin: usize,
    /// Front-size threshold for small-leaf subtree fast path. Supernodes with
    /// front size strictly less than this value may be grouped into small-leaf
    /// subtrees and processed via a streamlined code path that reuses a single
    /// small workspace, avoiding per-supernode dispatch overhead.
    ///
    /// Default: 256. Set to 0 to disable the fast path entirely.
    ///
    /// # Relationship to `INTRA_NODE_THRESHOLD`
    ///
    /// This threshold determines which subtrees use the fast path (workspace
    /// reuse, sequential processing). `INTRA_NODE_THRESHOLD` (also 256) controls
    /// whether intra-node BLAS uses parallel or sequential execution. They are
    /// independent but share the same default because fronts below 256 benefit
    /// from neither parallel BLAS nor the general-path overhead.
    pub small_leaf_threshold: usize,
    /// Largest front size allowed inside a parallel subtree. Default: 4096.
    ///
    /// With `par` set to more than one thread, independent subtrees whose
    /// fronts are all smaller than this are factored concurrently, each by one
    /// worker with its own frontal buffer (about `l0_max_front²` entries at
    /// most; delayed pivots can grow a front past its symbolic size, and
    /// small-leaf subtrees are never split). Larger fronts, near the root, are factored one at a time using all
    /// threads inside the front. Raising it trades memory for tree-level
    /// parallelism. Ignored for `Par::Seq`.
    pub l0_max_front: usize,
    /// Pivot during factorization. Default: `true`.
    ///
    /// With `false`, each front's fully-summed block is factored as L·D·Lᵀ
    /// with 1×1 pivots in the given order: no pivot search, stability checks
    /// or delays. A pivot with modulus at or below `small`, or not finite,
    /// stops factorization with [`SparseError::NumericalSingularity`]. Works
    /// for every scalar type (complex symmetric included).
    ///
    /// Unpivoted LDLᵀ is stable for symmetric positive definite matrices
    /// (Higham 2002, §10.1), symmetric quasi-definite matrices and diagonally
    /// dominant ones. For other indefinite matrices a small but nonzero pivot
    /// can make the factors grow without bound: check
    /// `FactorizationStats::max_l_entry` and the solution's backward error,
    /// or keep the default APTP pivoting.
    ///
    /// [`SparseError::NumericalSingularity`]: crate::error::SparseError::NumericalSingularity
    pub pivoting: bool,
}

impl Default for FactorOptions {
    fn default() -> Self {
        Self {
            threshold: 0.01,
            fallback: AptpFallback::BunchKaufman,
            outer_block_size: 256,
            inner_block_size: 32,
            par: Par::Seq,
            nemin: 32,
            small_leaf_threshold: 256,
            l0_max_front: 4096,
            pivoting: true,
        }
    }
}

/// Configuration for the one-shot solve.
#[derive(Debug, Clone)]
pub struct SolverOptions {
    /// Fill-reducing ordering strategy.
    pub ordering: OrderingStrategy,
    /// METIS options. See [`AnalyzeOptions::metis`].
    pub metis: MetisOptions,
    /// APTP pivot threshold. Default: 0.01.
    pub threshold: f64,
    /// Fallback strategy. Default: BunchKaufman.
    pub fallback: AptpFallback,
    /// Parallelism control for factorization and solve. Default: `Par::Seq`.
    pub par: Par,
    /// Minimum supernode size for amalgamation. Default: 32.
    /// Setting `nemin = 1` disables amalgamation.
    pub nemin: usize,
    /// Front-size threshold for small-leaf subtree fast path.
    /// Default: 256. Set to 0 to disable. See [`FactorOptions::small_leaf_threshold`].
    pub small_leaf_threshold: usize,
    /// Largest front inside a parallel subtree. Default: 4096.
    /// See [`FactorOptions::l0_max_front`].
    pub l0_max_front: usize,
    /// Pivot during factorization. Default: `true`.
    /// See [`FactorOptions::pivoting`].
    pub pivoting: bool,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            ordering: OrderingStrategy::MatchOrderMetis,
            metis: MetisOptions::default(),
            threshold: 0.01,
            fallback: AptpFallback::BunchKaufman,
            par: Par::Seq,
            nemin: 32,
            small_leaf_threshold: 256,
            l0_max_front: 4096,
            pivoting: true,
        }
    }
}

/// High-level sparse symmetric indefinite solver.
///
/// Wraps the APTP multifrontal factorization with a
/// three-stage API: analyze → factor → solve. The symbolic analysis
/// is reusable across factorizations with the same sparsity pattern.
///
// SPRAL Equivalent: `ssids_akeep` (symbolic) + `ssids_fkeep` (numeric)
// and `ssids_analyse`, `ssids_factor`, `ssids_solve` subroutines.
/// # Examples
///
/// ```
/// use faer::sparse::{SparseColMat, Triplet};
/// use faer::Col;
/// use rivrs_sparse::symmetric::{SparseLDLT, SolverOptions};
///
/// let triplets = vec![
///     Triplet::new(0, 0, 4.0),
///     Triplet::new(0, 1, 1.0),
///     Triplet::new(1, 0, 1.0),
///     Triplet::new(1, 1, 3.0),
/// ];
/// let a: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(2, 2, &triplets).unwrap();
/// let b = Col::from_fn(2, |i| [5.0, 4.0][i]);
/// let x = SparseLDLT::solve_full(&a, &b, &SolverOptions::default()).unwrap();
/// // A = [[4, 1], [1, 3]], b = [5, 4] => x = [1, 1]
/// assert!((x[0] - 1.0).abs() < 1e-12);
/// assert!((x[1] - 1.0).abs() < 1e-12);
/// ```
pub struct SparseLDLT<T: Scalar = f64> {
    symbolic: AptpSymbolic,
    numeric: Option<AptpNumeric<T>>,
    scaling: Option<Vec<f64>>,
    /// Cached forward permutation (perm_fwd[new] = old). Computed once during analyze.
    perm_fwd: Vec<usize>,
    /// Cached inverse permutation (perm_inv[old] = new).
    perm_inv: Vec<usize>,
}

impl<T: Scalar> SparseLDLT<T> {
    /// Build a `SparseLDLT` with cached permutation vectors from symbolic analysis.
    fn new_with_cached_perm(symbolic: AptpSymbolic, scaling: Option<Vec<f64>>) -> Self {
        let (perm_fwd, perm_inv) = symbolic.perm_vecs();
        SparseLDLT {
            symbolic,
            numeric: None,
            scaling,
            perm_fwd,
            perm_inv,
        }
    }

    /// Symbolic analysis phase.
    ///
    /// Computes the fill-reducing ordering, elimination tree, and
    /// supernode structure. Optionally computes MC64 scaling factors
    /// when `MatchOrderMetis` ordering is requested.
    ///
    /// Note: `MatchOrderMetis` ordering requires numeric matrix values;
    /// use [`analyze_with_matrix`](Self::analyze_with_matrix) instead.
    ///
    /// # Errors
    ///
    /// - `SparseError::AnalysisFailure` if ordering or symbolic analysis fails
    pub fn analyze(
        matrix: SymbolicSparseColMatRef<'_, usize>,
        options: &AnalyzeOptions,
    ) -> Result<Self, SparseError> {
        let n = matrix.nrows();

        match &options.ordering {
            OrderingStrategy::Amd => {
                let symbolic = AptpSymbolic::analyze(matrix, SymmetricOrdering::Amd)?;
                Ok(Self::new_with_cached_perm(symbolic, None))
            }
            OrderingStrategy::Metis => {
                // Build a dummy matrix for METIS (needs SymbolicSparseColMatRef)
                let col_ptrs = matrix.col_ptr();
                let row_indices = matrix.row_idx();
                let mut triplets = Vec::new();
                for j in 0..n {
                    for &i in &row_indices[col_ptrs[j]..col_ptrs[j + 1]] {
                        triplets.push(faer::sparse::Triplet::new(i, j, 1.0f64));
                    }
                }
                let dummy_matrix =
                    SparseColMat::try_new_from_triplets(n, n, &triplets).map_err(|e| {
                        SparseError::AnalysisFailure {
                            reason: format!("Failed to construct matrix for METIS ordering: {}", e),
                        }
                    })?;

                let perm = metis_ordering_with(dummy_matrix.symbolic(), &options.metis)?;
                let symbolic =
                    AptpSymbolic::analyze(matrix, SymmetricOrdering::Custom(perm.as_ref()))?;
                Ok(Self::new_with_cached_perm(symbolic, None))
            }
            OrderingStrategy::MatchOrderMetis => {
                Err(SparseError::AnalysisFailure {
                    reason: "MatchOrderMetis requires numeric matrix values; use analyze_with_matrix() instead".to_string(),
                })
            }
            OrderingStrategy::UserSupplied(perm) => {
                let symbolic =
                    AptpSymbolic::analyze(matrix, SymmetricOrdering::Custom(perm.as_ref()))?;
                Ok(Self::new_with_cached_perm(symbolic, None))
            }
        }
    }

    /// Symbolic analysis with full matrix (required for MatchOrderMetis).
    ///
    /// When `MatchOrderMetis` is requested, this method performs MC64
    /// matching on the numeric matrix to compute scaling factors and
    /// a fill-reducing ordering. Other orderings delegate to [`analyze`](Self::analyze).
    pub fn analyze_with_matrix(
        matrix: &SparseColMat<usize, T>,
        options: &AnalyzeOptions,
    ) -> Result<Self, SparseError> {
        let n = matrix.nrows();

        match &options.ordering {
            OrderingStrategy::MatchOrderMetis => {
                // MC64 takes logarithms of |a_ij|, so it always runs in f64 on
                // |A| (for f64 input that is the same matching as on A).
                let result = match_order_metis_with(&magnitude_matrix(matrix)?, &options.metis)?;
                let ordering_perm = result.ordering;
                let symbolic = AptpSymbolic::analyze(
                    matrix.symbolic(),
                    SymmetricOrdering::Custom(ordering_perm.as_ref()),
                )?;

                // Transform scaling to elimination order
                let (perm_fwd, _) = symbolic.perm_vecs();
                let elim_scaling: Vec<f64> = (0..n).map(|i| result.scaling[perm_fwd[i]]).collect();

                Ok(Self::new_with_cached_perm(symbolic, Some(elim_scaling)))
            }
            // All other orderings don't need numeric values
            _ => Self::analyze(matrix.symbolic(), options),
        }
    }

    /// Numeric factorization phase.
    ///
    /// Computes P^T A P = L D L^T using multifrontal APTP.
    /// If scaling factors are present (from MC64 ordering), entries
    /// are scaled at assembly time.
    ///
    /// # Errors
    ///
    /// - `SparseError::DimensionMismatch` if matrix dimensions differ from analysis
    pub fn factor(
        &mut self,
        matrix: &SparseColMat<usize, T>,
        options: &FactorOptions,
    ) -> Result<(), SparseError> {
        let aptp_options = AptpOptions {
            threshold: options.threshold,
            fallback: options.fallback,
            outer_block_size: options.outer_block_size,
            inner_block_size: options.inner_block_size,
            par: options.par,
            nemin: options.nemin,
            small_leaf_threshold: options.small_leaf_threshold,
            l0_max_front: options.l0_max_front,
            pivoting: options.pivoting,
            ..AptpOptions::default()
        };

        // Drop old numeric before building new one to avoid holding both
        // in memory simultaneously. For H2O (max_front=9258), old+new
        // front_factors can exceed 7 GB.
        self.numeric = None;
        let numeric = AptpNumeric::factor(
            &self.symbolic,
            matrix,
            &aptp_options,
            self.scaling.as_deref(),
        )?;
        self.numeric = Some(numeric);
        Ok(())
    }

    /// Refactor with same sparsity pattern but different numeric values.
    ///
    /// Reuses the symbolic analysis from [`analyze_with_matrix`](Self::analyze_with_matrix),
    /// avoiding the cost of re-ordering and re-computing the elimination tree.
    /// This is the inner-loop operation for applications where the sparsity
    /// pattern is fixed but values change — interior-point iterations,
    /// time-stepping schemes, and parameter sweeps.
    ///
    /// Equivalent to calling [`factor`](Self::factor) again.
    pub fn refactor(
        &mut self,
        matrix: &SparseColMat<usize, T>,
        options: &FactorOptions,
    ) -> Result<(), SparseError> {
        self.factor(matrix, options)
    }

    /// Solve Ax = b (allocating).
    ///
    /// Returns the solution vector.
    ///
    /// # Errors
    ///
    /// - `SparseError::SolveBeforeFactor` if `factor()` has not been called
    /// - `SparseError::DimensionMismatch` if rhs length != matrix dimension
    pub fn solve(
        &self,
        rhs: &Col<T>,
        stack: &mut MemStack,
        par: Par,
    ) -> Result<Col<T>, SparseError> {
        let mut result = rhs.to_owned();
        self.solve_in_place(&mut result, stack, par)?;
        Ok(result)
    }

    /// Solve Ax = b (in-place).
    ///
    /// Modifies `rhs` to contain the solution.
    ///
    /// # Errors
    ///
    /// - `SparseError::SolveBeforeFactor` if `factor()` has not been called
    /// - `SparseError::DimensionMismatch` if rhs length != matrix dimension
    pub fn solve_in_place(
        &self,
        rhs: &mut Col<T>,
        stack: &mut MemStack,
        par: Par,
    ) -> Result<(), SparseError> {
        self.solve_in_place_mat(rhs.as_mat_mut(), stack, par)
    }

    /// Solve AX = B for several right-hand sides (allocating).
    ///
    /// `rhs` is `n × k`, one right-hand side per column; returns X. The
    /// columns are solved together, so each pass over the factor serves up
    /// to 64 of them at once, which is much faster than solving them one at
    /// a time.
    ///
    /// # Errors
    ///
    /// - `SparseError::SolveBeforeFactor` if `factor()` has not been called
    /// - `SparseError::DimensionMismatch` if `rhs.nrows()` != matrix dimension
    ///
    /// # Examples
    ///
    /// ```
    /// use faer::dyn_stack::{MemBuffer, MemStack};
    /// use faer::sparse::{SparseColMat, Triplet};
    /// use faer::{Mat, Par};
    /// use rivrs_sparse::symmetric::{AnalyzeOptions, FactorOptions, SparseLDLT};
    ///
    /// let triplets = vec![
    ///     Triplet::new(0, 0, 4.0f64),
    ///     Triplet::new(0, 1, 1.0), Triplet::new(1, 0, 1.0),
    ///     Triplet::new(1, 1, -3.0),
    /// ];
    /// let a: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(2, 2, &triplets).unwrap();
    /// let mut solver = SparseLDLT::analyze_with_matrix(&a, &AnalyzeOptions::default()).unwrap();
    /// solver.factor(&a, &FactorOptions::default()).unwrap();
    ///
    /// // Two right-hand sides: A * [1, 1]^T and A * [1, -1]^T.
    /// let b = Mat::from_fn(2, 2, |i, j| [[5.0f64, 3.0], [-2.0, 4.0]][i][j]);
    /// let mut mem = MemBuffer::new(solver.solve_scratch(b.ncols()));
    /// let x = solver.solve_mat(b.as_ref(), MemStack::new(&mut mem), Par::Seq).unwrap();
    /// assert!((x[(0, 0)] - 1.0f64).abs() < 1e-12 && (x[(1, 1)] + 1.0f64).abs() < 1e-12);
    /// ```
    pub fn solve_mat(
        &self,
        rhs: MatRef<'_, T>,
        stack: &mut MemStack,
        par: Par,
    ) -> Result<Mat<T>, SparseError> {
        let numeric = self.numeric_for_solve(rhs.nrows(), rhs.ncols())?;
        let (n, k) = (rhs.nrows(), rhs.ncols());
        let mut result = Mat::<T>::zeros(n, k);
        if n == 0 || k == 0 {
            return Ok(result);
        }
        let mut rhs_perm = self.permute_in(rhs, par);
        aptp_solve_mat(
            &self.symbolic,
            numeric,
            MatMut::from_column_major_slice_mut(&mut rhs_perm, n, k),
            stack,
            par,
        )?;
        self.permute_out(&rhs_perm, result.as_mut(), par);
        Ok(result)
    }

    /// Solve AX = B for several right-hand sides (in-place).
    ///
    /// `rhs` is `n × k`, one right-hand side per column, and is overwritten
    /// with X. See [`solve_mat`](Self::solve_mat).
    ///
    /// # Errors
    ///
    /// - `SparseError::SolveBeforeFactor` if `factor()` has not been called
    /// - `SparseError::DimensionMismatch` if `rhs.nrows()` != matrix dimension
    pub fn solve_in_place_mat(
        &self,
        rhs: MatMut<'_, T>,
        stack: &mut MemStack,
        par: Par,
    ) -> Result<(), SparseError> {
        let numeric = self.numeric_for_solve(rhs.nrows(), rhs.ncols())?;
        let (n, k) = (rhs.nrows(), rhs.ncols());
        if n == 0 || k == 0 {
            return Ok(());
        }

        let mut rhs_perm = self.permute_in(rhs.as_ref(), par);
        aptp_solve_mat(
            &self.symbolic,
            numeric,
            MatMut::from_column_major_slice_mut(&mut rhs_perm, n, k),
            stack,
            par,
        )?;
        self.permute_out(&rhs_perm, rhs, par);
        Ok(())
    }

    /// The factorization, after checking it exists and that an `nrows × k`
    /// right-hand side matches it.
    fn numeric_for_solve(&self, nrows: usize, k: usize) -> Result<&AptpNumeric<T>, SparseError> {
        let numeric = self
            .numeric
            .as_ref()
            .ok_or_else(|| SparseError::SolveBeforeFactor {
                context: "factor() must be called before solve()".to_string(),
            })?;
        let n = self.symbolic.nrows();
        if nrows != n {
            return Err(SparseError::DimensionMismatch {
                expected: (n, k),
                got: (nrows, k),
                context: "RHS rows must match matrix dimension".to_string(),
            });
        }
        Ok(numeric)
    }

    /// Gather `rhs` into elimination order and scale it:
    /// `out[new, j] = s[new] * rhs[perm_fwd[new], j]`, as an `n × k`
    /// column-major buffer.
    fn permute_in(&self, rhs: MatRef<'_, T>, par: Par) -> Vec<T> {
        let t_in = super::solve::tic!();
        let (n, k) = (rhs.nrows(), rhs.ncols());
        let mut buf = Vec::<T>::with_capacity(n * k);
        let scaling = self.scaling.as_deref();
        gather_rows(
            &mut buf.spare_capacity_mut()[..n * k],
            n,
            rhs,
            &self.perm_fwd,
            |new, _| scaling.map(|s| s[new]),
            par,
        );
        // SAFETY: gather_rows wrote every entry of the first n * k slots.
        unsafe { buf.set_len(n * k) };
        super::solve::toc!(t_in, 0, 0);
        buf
    }

    /// Unscale (the scaling is symmetric, so the same factors apply) and
    /// scatter back to the original order:
    /// `rhs[old, j] = s[perm_inv[old]] * x[perm_inv[old], j]`.
    fn permute_out(&self, x: &[T], mut rhs: MatMut<'_, T>, par: Par) {
        let t_out = super::solve::tic!();
        let (n, k) = (rhs.nrows(), rhs.ncols());
        let src = MatRef::from_column_major_slice(x, n, k);
        let scaling = self.scaling.as_deref();
        let scale = |_old: usize, new: usize| scaling.map(|s| s[new]);
        if rhs.row_stride() == 1 && rhs.col_stride() == n as isize {
            // SAFETY: contiguous n × k column-major storage; writing initialized
            // values through MaybeUninit<T> is sound.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    rhs.as_ptr_mut().cast::<core::mem::MaybeUninit<T>>(),
                    n * k,
                )
            };
            gather_rows(dst, n, src, &self.perm_inv, scale, par);
        } else {
            for j in 0..k {
                for old in 0..n {
                    let new = self.perm_inv[old];
                    let v = src[(new, j)];
                    rhs[(old, j)] = match scale(old, new) {
                        Some(s) => v * T::from_f64(s),
                        None => v,
                    };
                }
            }
        }
        super::solve::toc!(t_out, 12, 0);
    }

    /// Workspace requirement for solve.
    ///
    /// Returns the [`StackReq`] needed by [`solve`](Self::solve) or
    /// [`solve_in_place`](Self::solve_in_place). Allocate once with
    /// [`MemBuffer::new`](faer::dyn_stack::MemBuffer::new) and reuse across
    /// multiple solves to avoid repeated allocation.
    ///
    /// `rhs_ncols` is the number of right-hand side columns (1 for a single
    /// vector solve).
    pub fn solve_scratch(&self, rhs_ncols: usize) -> StackReq {
        if let Some(ref numeric) = self.numeric {
            aptp_solve_scratch(numeric, rhs_ncols)
        } else {
            StackReq::empty()
        }
    }

    /// One-shot: analyze + factor + solve.
    ///
    /// Convenience method that runs the full pipeline in a single call.
    /// For repeated solves (multiple RHS or refactorization), use the
    /// three-phase API instead to amortize the symbolic analysis cost.
    ///
    /// # Examples
    ///
    /// ```
    /// use faer::sparse::{SparseColMat, Triplet};
    /// use faer::Col;
    /// use rivrs_sparse::symmetric::{SparseLDLT, SolverOptions};
    ///
    /// let triplets = vec![
    ///     Triplet::new(0, 0, 4.0),
    ///     Triplet::new(0, 1, 1.0), Triplet::new(1, 0, 1.0),
    ///     Triplet::new(1, 1, 3.0),
    /// ];
    /// let a: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(2, 2, &triplets).unwrap();
    /// let b = Col::from_fn(2, |i| [5.0, 4.0][i]);
    /// let x = SparseLDLT::solve_full(&a, &b, &SolverOptions::default()).unwrap();
    /// assert!((x[0] - 1.0).abs() < 1e-12);
    /// ```
    pub fn solve_full(
        matrix: &SparseColMat<usize, T>,
        rhs: &Col<T>,
        options: &SolverOptions,
    ) -> Result<Col<T>, SparseError> {
        let analyze_opts = AnalyzeOptions {
            ordering: options.ordering.clone(),
            metis: options.metis,
        };
        let factor_opts = FactorOptions {
            threshold: options.threshold,
            fallback: options.fallback,
            par: options.par,
            nemin: options.nemin,
            small_leaf_threshold: options.small_leaf_threshold,
            l0_max_front: options.l0_max_front,
            pivoting: options.pivoting,
            ..FactorOptions::default()
        };

        let mut solver = Self::analyze_with_matrix(matrix, &analyze_opts)?;
        solver.factor(matrix, &factor_opts)?;

        let scratch = solver.solve_scratch(1);
        let mut mem = MemBuffer::new(scratch);
        let stack = MemStack::new(&mut mem);
        solver.solve(rhs, stack, options.par)
    }

    /// Get inertia (eigenvalue sign counts) from the most recent factorization.
    ///
    /// Returns the number of positive, negative, and zero eigenvalues of A.
    /// Useful for checking definiteness, verifying KKT optimality conditions
    /// (expected inertia `(n, m, 0)` for `n` primal and `m` dual variables),
    /// and detecting numerical singularity (zero eigenvalues).
    ///
    /// Returns `None` if [`factor`](Self::factor) has not been called, and
    /// always for complex scalars (`c32`, `c64`): a complex symmetric matrix
    /// has complex eigenvalues, so it has no inertia.
    pub fn inertia(&self) -> Option<Inertia> {
        // Inertia (eigenvalue sign counts) is only defined for real symmetric
        // matrices; a complex symmetric matrix has complex eigenvalues.
        if !T::IS_REAL {
            return None;
        }
        self.numeric.as_ref().map(|numeric| {
            let mut inertia = Inertia {
                positive: 0,
                negative: 0,
                zero: 0,
            };
            for ff in numeric.front_factors() {
                let local_inertia = ff.d11().inertia_of_real_parts();
                inertia.positive += local_inertia.positive;
                inertia.negative += local_inertia.negative;
                inertia.zero += local_inertia.zero;
            }
            inertia
        })
    }

    /// Get factorization statistics from the most recent factorization.
    ///
    /// Returns aggregate statistics including pivot counts (`total_1x1_pivots`,
    /// `total_2x2_pivots`), delayed pivot count (`total_delayed`), maximum
    /// front size, and supernode count. With the `diagnostic` feature enabled,
    /// also includes per-phase timing breakdowns.
    ///
    /// Returns `None` if [`factor`](Self::factor) has not been called.
    pub fn stats(&self) -> Option<&FactorizationStats> {
        self.numeric.as_ref().map(|n| n.stats())
    }

    /// Entries held by the retained L factors, allocated vs. minimum.
    ///
    /// Returns `None` if [`factor`](Self::factor) has not been called.
    pub fn factor_storage(&self) -> Option<super::numeric::FactorStorage> {
        self.numeric.as_ref().map(|n| n.factor_storage())
    }

    /// Get per-supernode diagnostic statistics from the most recent factorization.
    ///
    /// Returns one [`PerSupernodeStats`](super::numeric::PerSupernodeStats) per
    /// supernode with front size, pivot counts, and delay counts. With the
    /// `diagnostic` feature enabled, each entry also includes sub-phase timing
    /// (assembly, kernel, extraction, extend-add).
    ///
    /// Returns `None` if [`factor`](Self::factor) has not been called.
    pub fn per_supernode_stats(&self) -> Option<&[super::numeric::PerSupernodeStats]> {
        self.numeric.as_ref().map(|n| n.per_supernode_stats())
    }

    /// Matrix dimension (from symbolic analysis).
    pub fn n(&self) -> usize {
        self.symbolic.nrows()
    }
}

/// Entry-wise modulus |A| as an `f64` matrix, for MC64 matching (which works
/// on `log|a_ij|` and so needs `f64` weights whatever the scalar type).
fn magnitude_matrix<T: Scalar>(
    matrix: &SparseColMat<usize, T>,
) -> Result<SparseColMat<usize, f64>, SparseError> {
    let symbolic = matrix
        .symbolic()
        .to_owned()
        .map_err(|e| SparseError::AnalysisFailure {
            reason: format!("{e:?}"),
        })?;
    let vals = matrix.val().iter().map(|v| to_f64(v.mag())).collect();
    Ok(SparseColMat::new(symbolic, vals))
}

/// Rows per parallel task in [`gather_rows`].
const GATHER_CHUNK: usize = 1 << 14;

/// `dst[i, j] = scale(i, idx[i]) * src[idx[i], j]` for an `n × k` column-major
/// `dst` (fully written). Splits columns into row chunks across rayon threads
/// when `par` allows and the copy is large.
fn gather_rows<T: Scalar>(
    dst: &mut [core::mem::MaybeUninit<T>],
    n: usize,
    src: MatRef<'_, T>,
    idx: &[usize],
    scale: impl Fn(usize, usize) -> Option<f64> + Sync,
    par: Par,
) {
    debug_assert_eq!(dst.len(), n * src.ncols());
    debug_assert_eq!(idx.len(), n);
    if n == 0 {
        return;
    }
    let fill = |j: usize, row0: usize, out: &mut [core::mem::MaybeUninit<T>]| {
        let col = src.col(j);
        for (r, d) in out.iter_mut().enumerate() {
            let i = row0 + r;
            let v = col[idx[i]];
            d.write(match scale(i, idx[i]) {
                Some(s) => v * T::from_f64(s),
                None => v,
            });
        }
    };
    if par.degree() > 1 && dst.len() >= 2 * GATHER_CHUNK {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        let tasks: Vec<(usize, usize, &mut [core::mem::MaybeUninit<T>])> = dst
            .chunks_mut(n)
            .enumerate()
            .flat_map(|(j, col)| {
                col.chunks_mut(GATHER_CHUNK)
                    .enumerate()
                    .map(move |(c, out)| (j, c * GATHER_CHUNK, out))
            })
            .collect();
        tasks
            .into_par_iter()
            .for_each(|(j, row0, out)| fill(j, row0, out));
    } else {
        for (j, col) in dst.chunks_mut(n).enumerate() {
            fill(j, 0, col);
        }
    }
}

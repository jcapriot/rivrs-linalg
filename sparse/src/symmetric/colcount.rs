//! Elimination tree and Cholesky column counts in near-linear time.
//!
//! Given the upper-triangular pattern of a symmetric matrix `A` (column `j`
//! holds the rows `i < j`; the diagonal and any `i > j` entries are ignored),
//! this computes the elimination tree of `A` and the number of nonzeros in each
//! column of its Cholesky factor `L` (diagonal included), without forming the
//! structure of `L`.
//!
//! faer's `prefactorize_symbolic_cholesky` produces the same two arrays by
//! walking every row subtree, which costs `O(nnz(L))`. The column count method
//! here costs `O(nnz(A) * alpha(nnz(A), n))`, which matters on 3D problems where
//! `nnz(L)` is a few hundred times `nnz(A)`.
//!
//! # Method
//!
//! Row `i` of `L` has its nonzeros on the "row subtree" `T_r(i)`, a subtree of
//! the elimination tree rooted at `i` whose leaves are a subset of the columns
//! `j < i` with `a_ij != 0`. A column `j` with `a_ij != 0` is a leaf of `T_r(i)`
//! exactly when no other such column is a descendant of `j`. Visiting the
//! columns in a postorder of the tree, that test reduces to comparing the
//! first descendant of `j` with the most recent neighbor of `i` already seen.
//!
//! The count of column `j` is the number of row subtrees that contain `j`. Each
//! row subtree contributes `+1` at its leaves and `-1` at the least common
//! ancestor of each pair of consecutive leaves (in postorder), plus a `-1` at
//! the parent of every node, and a `+1` at every leaf of the elimination tree
//! (the rows with no off-diagonal entries). Summing these weights over the
//! subtree rooted at `j` gives its column count. The least common ancestors
//! come from a disjoint-set forest over the finished nodes, with path
//! compression.
//!
//! The elimination tree uses Liu's algorithm with path compression on the
//! virtual ancestor forest.
//!
//! # References
//!
//! - Gilbert, Ng & Peyton (1994), "An efficient algorithm to compute row and
//!   column counts for sparse Cholesky factorization", SIAM J. Matrix Anal.
//!   Appl. 15(4), 1075-1091. Row subtrees, skeleton leaves, and the weighted
//!   subtree sum used for the column counts.
//! - Liu (1986), "A compact row storage scheme for Cholesky factors using
//!   elimination trees", ACM TOMS 12(2), 127-148. Elimination tree with path
//!   compression.
//! - Liu (1990), "The role of elimination trees in sparse factorization",
//!   SIAM J. Matrix Anal. Appl. 11(1), 134-172.
//! - Tarjan (1979), "Applications of path compression on balanced trees",
//!   J. ACM 26(4), 690-715. Offline least common ancestors.

use faer::sparse::SymbolicSparseColMatRef;

const NONE: usize = usize::MAX;

/// Elimination tree parents (`-1` for a root) and column counts of `L`.
///
/// `upper` must be square. Only the entries with row index `i < j` in column
/// `j` are read. Duplicate entries are fine.
pub(crate) fn etree_and_col_counts(
    upper: SymbolicSparseColMatRef<'_, usize>,
) -> (Vec<isize>, Vec<usize>) {
    let n = upper.ncols();
    let parent = elimination_tree(upper);
    let post = postorder(&parent);
    let col_counts = column_counts(upper, &parent, &post);
    let etree = parent
        .iter()
        .map(|&p| if p == NONE { -1 } else { p as isize })
        .collect();
    debug_assert_eq!(col_counts.len(), n);
    (etree, col_counts)
}

/// Liu's elimination tree algorithm with path compression.
fn elimination_tree(upper: SymbolicSparseColMatRef<'_, usize>) -> Vec<usize> {
    let n = upper.ncols();
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for j in 0..n {
        for &i in upper.row_idx_of_col_raw(j) {
            if i >= j {
                continue;
            }
            // Climb from i to the root of its current subtree, pointing every
            // node on the way at j.
            let mut r = i;
            loop {
                let a = ancestor[r];
                if a == j {
                    break;
                }
                ancestor[r] = j;
                if a == NONE {
                    parent[r] = j;
                    break;
                }
                r = a;
            }
        }
    }
    parent
}

/// A postorder of the forest given by `parent` (children visited in increasing
/// index order).
fn postorder(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for j in (0..n).rev() {
        let p = parent[j];
        if p != NONE {
            next[j] = head[p];
            head[p] = j;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for root in (0..n).filter(|&j| parent[j] == NONE) {
        stack.push(root);
        while let Some(&top) = stack.last() {
            let child = head[top];
            if child == NONE {
                stack.pop();
                post.push(top);
            } else {
                head[top] = next[child];
                stack.push(child);
            }
        }
    }
    debug_assert_eq!(post.len(), n);
    post
}

/// Gilbert-Ng-Peyton column counts.
fn column_counts(
    upper: SymbolicSparseColMatRef<'_, usize>,
    parent: &[usize],
    post: &[usize],
) -> Vec<usize> {
    let n = parent.len();

    // first[j]: postorder position of the first descendant of j.
    let mut first = vec![NONE; n];
    for (k, &j) in post.iter().enumerate() {
        let mut r = j;
        while r != NONE && first[r] == NONE {
            first[r] = k;
            r = parent[r];
        }
    }

    // Lower pattern by columns: for column j, the rows i > j with a_ij != 0.
    // This is the transpose of the strict upper part of `upper`.
    let mut lower_ptr = vec![0usize; n + 1];
    for i in 0..n {
        for &j in upper.row_idx_of_col_raw(i) {
            if j < i {
                lower_ptr[j + 1] += 1;
            }
        }
    }
    for j in 0..n {
        lower_ptr[j + 1] += lower_ptr[j];
    }
    let mut fill = lower_ptr[..n].to_vec();
    let mut lower_idx = vec![0usize; lower_ptr[n]];
    for i in 0..n {
        for &j in upper.row_idx_of_col_raw(i) {
            if j < i {
                lower_idx[fill[j]] = i;
                fill[j] += 1;
            }
        }
    }
    drop(fill);

    // Weights: +1 at every leaf of the elimination tree, -1 at the parent of
    // every non-root node.
    let mut delta = vec![0isize; n];
    for (k, &j) in post.iter().enumerate() {
        if first[j] == k {
            delta[j] += 1;
        }
        if parent[j] != NONE {
            delta[parent[j]] -= 1;
        }
    }

    let mut prev_nbr = vec![NONE; n];
    let mut prev_leaf = vec![NONE; n];
    let mut set: Vec<usize> = (0..n).collect();
    for (k, &j) in post.iter().enumerate() {
        for &i in &lower_idx[lower_ptr[j]..lower_ptr[j + 1]] {
            // j is a leaf of the row subtree of i if no neighbor of i seen so
            // far (in postorder) is a descendant of j.
            let leaf = prev_nbr[i] == NONE || first[j] > prev_nbr[i];
            prev_nbr[i] = k;
            if !leaf {
                continue;
            }
            delta[j] += 1;
            let pl = prev_leaf[i];
            if pl != NONE {
                delta[find(&mut set, pl)] -= 1;
            }
            prev_leaf[i] = j;
        }
        if parent[j] != NONE {
            set[j] = parent[j];
        }
    }

    // Subtree sums, children before parents.
    for &j in post {
        if parent[j] != NONE {
            delta[parent[j]] += delta[j];
        }
    }
    delta.into_iter().map(|d| d as usize).collect()
}

/// Root of the set containing `x`, with path halving.
fn find(set: &mut [usize], mut x: usize) -> usize {
    while set[x] != x {
        let p = set[x];
        set[x] = set[p];
        x = p;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::sparse::SymbolicSparseColMat;
    use faer::sparse::linalg::cholesky::simplicial::{
        prefactorize_symbolic_cholesky, prefactorize_symbolic_cholesky_scratch,
    };

    /// Reference etree and counts from faer's row-subtree walk.
    fn faer_reference(upper: SymbolicSparseColMatRef<'_, usize>) -> (Vec<isize>, Vec<usize>) {
        let n = upper.ncols();
        let mut etree = vec![0isize; n];
        let mut counts = vec![0usize; n];
        let mut mem = MemBuffer::new(prefactorize_symbolic_cholesky_scratch::<usize>(
            n,
            upper.row_idx().len(),
        ));
        prefactorize_symbolic_cholesky(&mut etree, &mut counts, upper, MemStack::new(&mut mem));
        (etree, counts)
    }

    /// Pattern from a list of (row, col) pairs, stored unsorted in the given
    /// column order with optional mirrored and diagonal entries.
    fn pattern(n: usize, pairs: &[(usize, usize)], full: bool) -> SymbolicSparseColMat<usize> {
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &(i, j) in pairs {
            let (r, c) = if i < j { (i, j) } else { (j, i) };
            cols[c].push(r);
            if full && r != c {
                cols[r].push(c);
            }
        }
        for (j, col) in cols.iter_mut().enumerate() {
            col.push(j);
            // A fixed scramble so the rows are not sorted.
            col.reverse();
        }
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        for col in &cols {
            row_idx.extend_from_slice(col);
            col_ptr.push(row_idx.len());
        }
        SymbolicSparseColMat::new_unsorted_checked(n, n, col_ptr, None, row_idx)
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn check(n: usize, pairs: &[(usize, usize)]) {
        for full in [false, true] {
            let a = pattern(n, pairs, full);
            let ours = etree_and_col_counts(a.as_ref());
            let reference = faer_reference(a.as_ref());
            assert_eq!(ours, reference, "n = {n}, full = {full}, pairs = {pairs:?}");
        }
    }

    #[test]
    fn test_empty_and_diagonal() {
        check(0, &[]);
        check(1, &[]);
        check(5, &[]);
    }

    #[test]
    fn test_small_known() {
        // Tridiagonal: a path, every column count 2 except the last.
        let tri: Vec<_> = (0..5).map(|i| (i, i + 1)).collect();
        check(6, &tri);
        let (etree, counts) = etree_and_col_counts(pattern(6, &tri, false).as_ref());
        assert_eq!(etree, vec![1, 2, 3, 4, 5, -1]);
        assert_eq!(counts, vec![2, 2, 2, 2, 2, 1]);

        // Arrow with the dense row last: a star, no fill.
        let arrow: Vec<_> = (0..4).map(|i| (i, 4)).collect();
        let (etree, counts) = etree_and_col_counts(pattern(5, &arrow, false).as_ref());
        assert_eq!(etree, vec![4, 4, 4, 4, -1]);
        assert_eq!(counts, vec![2, 2, 2, 2, 1]);

        // Arrow with the dense row first: fills in completely.
        let arrow: Vec<_> = (1..5).map(|i| (0, i)).collect();
        let (etree, counts) = etree_and_col_counts(pattern(5, &arrow, false).as_ref());
        assert_eq!(etree, vec![1, 2, 3, 4, -1]);
        assert_eq!(counts, vec![5, 4, 3, 2, 1]);
        check(5, &arrow);
    }

    #[test]
    fn test_forest_and_duplicates() {
        // Two disconnected blocks plus an isolated vertex, with repeated pairs.
        let pairs = [
            (0, 2),
            (1, 2),
            (0, 2),
            (4, 6),
            (3, 6),
            (5, 6),
            (3, 5),
            (5, 3),
        ];
        check(8, &pairs);
    }

    #[test]
    fn test_grid_matches_faer() {
        for k in [2, 3, 7, 12] {
            let n = k * k;
            let mut pairs = Vec::new();
            for y in 0..k {
                for x in 0..k {
                    let v = y * k + x;
                    if x + 1 < k {
                        pairs.push((v, v + 1));
                    }
                    if y + 1 < k {
                        pairs.push((v, v + k));
                    }
                }
            }
            check(n, &pairs);
            // Same grid under a scrambled numbering.
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ k as u64;
            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                perm.swap(i, (xorshift(&mut state) % (i as u64 + 1)) as usize);
            }
            let scrambled: Vec<_> = pairs.iter().map(|&(i, j)| (perm[i], perm[j])).collect();
            check(n, &scrambled);
        }
    }

    #[test]
    fn test_random_matches_faer() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for trial in 0..200 {
            let n = 1 + (xorshift(&mut state) % 60) as usize;
            let density = 1 + (trial % 5) as u64;
            let m = (n as u64 * density) as usize;
            let pairs: Vec<_> = (0..m)
                .map(|_| {
                    (
                        (xorshift(&mut state) % n as u64) as usize,
                        (xorshift(&mut state) % n as u64) as usize,
                    )
                })
                .collect();
            check(n, &pairs);
        }
    }
}

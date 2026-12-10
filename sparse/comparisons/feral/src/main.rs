//! Side-by-side timing of rivrs-sparse and feral on the SuiteSparse registry.
//!
//! Both solvers run in-process with their default settings (no iterative
//! refinement). For each matrix and solver we time:
//!
//! - `first`: a fresh solver's analysis plus first factorization
//! - `refac`: a second factorization on the same pattern (analysis reused)
//! - `solve`: one right-hand side, `b = A * ones`
//!
//! and compute the backward error `||Ax - b|| / (||A|| ||x|| + ||b||)` with
//! the same routine for both. feral's `Solver::factor` analyzes on its first
//! call and caches the analysis, so `first - refac` is its analysis cost.
//!
//! Threads: with `--threads 1` rivrs runs `Par::Seq` and feral runs
//! `with_parallel(false)`. With `--threads T > 1` rivrs runs `Par::rayon(T)`
//! and feral builds its own pool, sized by `RAYON_NUM_THREADS`, so set that
//! variable to `T` as well (the binary warns when they disagree).
//!
//! Usage:
//!
//! ```text
//! cargo run --release -- [--ci-only] [--category C] [--matrix NAME]...
//!     [--threads T] [--reps R] [--solvers rivrs,feral] [--out FILE.jsonl]
//! ```

use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SparseColMat;
use faer::{Col, Par};
use serde::Serialize;

use rivrs_sparse::io::registry::{self, MatrixMetadata};
use rivrs_sparse::symmetric::{AnalyzeOptions, FactorOptions, SparseLDLT};
use rivrs_sparse::validate::sparse_backward_error;

#[derive(Debug, Clone, Serialize)]
struct RunResult {
    matrix: String,
    category: String,
    n: usize,
    solver: &'static str,
    threads: usize,
    rep: usize,
    status: String,
    first_s: f64,
    refac_s: f64,
    solve_s: f64,
    /// rivrs only: the analysis share of `first_s` (feral reports `first - refac`).
    analyse_s: Option<f64>,
    backward_error: f64,
    nnz_l: Option<usize>,
    note: String,
}

struct Args {
    ci_only: bool,
    category: Option<String>,
    matrices: Vec<String>,
    threads: usize,
    reps: usize,
    solvers: Vec<String>,
    out: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        ci_only: false,
        category: None,
        matrices: Vec::new(),
        threads: 1,
        reps: 1,
        solvers: vec!["rivrs".into(), "feral".into()],
        out: None,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut it = argv.iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--ci-only" => a.ci_only = true,
            "--category" => a.category = Some(val()?),
            "--matrix" => a.matrices.push(val()?),
            "--threads" => a.threads = val()?.parse().map_err(|e| format!("--threads: {e}"))?,
            "--reps" => a.reps = val()?.parse().map_err(|e| format!("--reps: {e}"))?,
            "--solvers" => a.solvers = val()?.split(',').map(str::to_string).collect(),
            "--out" => a.out = Some(val()?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    a.threads = a.threads.max(1);
    a.reps = a.reps.max(1);
    Ok(a)
}

fn select(args: &Args) -> Vec<MatrixMetadata> {
    let all = registry::load_registry().expect("failed to load the matrix registry");
    all.into_iter()
        .filter(|m| m.source == "suitesparse")
        .filter(|m| !args.ci_only || m.ci_subset)
        .filter(|m| args.category.as_ref().is_none_or(|c| &m.category == c))
        .filter(|m| args.matrices.is_empty() || args.matrices.contains(&m.name))
        .collect()
}

/// Lower triangle of a full symmetric CSC, rows sorted within each column,
/// in feral's storage convention.
fn to_feral(matrix: &SparseColMat<usize, f64>) -> feral::CscMatrix {
    let n = matrix.nrows();
    let cp = matrix.symbolic().col_ptr();
    let ri = matrix.symbolic().row_idx();
    let vals = matrix.val();
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_ptr.push(0);
    let mut col: Vec<(usize, f64)> = Vec::new();
    for j in 0..n {
        col.clear();
        col.extend((cp[j]..cp[j + 1]).filter(|&p| ri[p] >= j).map(|p| (ri[p], vals[p])));
        col.sort_unstable_by_key(|&(i, _)| i);
        for &(i, v) in &col {
            row_idx.push(i);
            values.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    feral::CscMatrix { n, col_ptr, row_idx, values }
}

/// `b = A * ones` from the full symmetric CSC.
fn rhs_ones(matrix: &SparseColMat<usize, f64>) -> Vec<f64> {
    let n = matrix.nrows();
    let cp = matrix.symbolic().col_ptr();
    let ri = matrix.symbolic().row_idx();
    let vals = matrix.val();
    let mut b = vec![0.0; n];
    for j in 0..n {
        for p in cp[j]..cp[j + 1] {
            b[ri[p]] += vals[p];
        }
    }
    b
}

struct Timings {
    first_s: f64,
    refac_s: f64,
    solve_s: f64,
    analyse_s: Option<f64>,
    x: Vec<f64>,
    nnz_l: Option<usize>,
    note: String,
}

fn run_rivrs(matrix: &SparseColMat<usize, f64>, b: &[f64], threads: usize) -> Result<Timings, String> {
    let par = if threads > 1 { Par::rayon(threads) } else { Par::Seq };
    let fopts = FactorOptions { par, ..FactorOptions::default() };

    let t0 = Instant::now();
    let mut s = SparseLDLT::analyze_with_matrix(matrix, &AnalyzeOptions::default())
        .map_err(|e| format!("analyse: {e}"))?;
    let analyse_s = t0.elapsed().as_secs_f64();
    s.factor(matrix, &fopts).map_err(|e| format!("factor: {e}"))?;
    let first_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    s.refactor(matrix, &fopts).map_err(|e| format!("refactor: {e}"))?;
    let refac_s = t1.elapsed().as_secs_f64();

    let bc = Col::from_fn(b.len(), |i| b[i]);
    let t2 = Instant::now();
    let mut mem = MemBuffer::new(s.solve_scratch(1));
    let x = s
        .solve(&bc, MemStack::new(&mut mem), par)
        .map_err(|e| format!("solve: {e}"))?;
    let solve_s = t2.elapsed().as_secs_f64();

    let nnz_l = s.factor_storage().map(|f| f.l11_lower + f.l21_logical);
    let note = s
        .stats()
        .map(|st| format!("2x2={} delayed={} maxfront={}", st.total_2x2_pivots, st.total_delayed, st.max_front_size))
        .unwrap_or_default();
    Ok(Timings {
        first_s,
        refac_s,
        solve_s,
        analyse_s: Some(analyse_s),
        x: (0..x.nrows()).map(|i| x[i]).collect(),
        nnz_l,
        note,
    })
}

fn run_feral(matrix: &feral::CscMatrix, b: &[f64], threads: usize) -> Result<Timings, String> {
    let mut s = feral::Solver::new();
    if threads == 1 {
        s = s.with_parallel(false);
    }
    let check = |st: feral::FactorStatus| match st {
        feral::FactorStatus::Success => Ok(()),
        other => Err(format!("{other:?}")),
    };

    let t0 = Instant::now();
    check(s.factor(matrix, None)).map_err(|e| format!("factor: {e}"))?;
    let first_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    check(s.factor(matrix, None)).map_err(|e| format!("refactor: {e}"))?;
    let refac_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let x = s.solve(b).map_err(|e| format!("solve: {e}"))?;
    let solve_s = t2.elapsed().as_secs_f64();

    let stats = s.last_factor_stats();
    let note = stats
        .as_ref()
        .map(|st| {
            format!(
                "ordering={:?} reused={} scaling={:?}",
                st.ordering_info.used, st.pattern_reused, st.scaling_info
            )
        })
        .unwrap_or_default();
    Ok(Timings {
        first_s,
        refac_s,
        solve_s,
        analyse_s: None,
        x,
        nnz_l: stats.map(|st| st.nnz_l),
        note,
    })
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if args.threads > 1 {
        let env = std::env::var("RAYON_NUM_THREADS").ok();
        if env.as_deref() != Some(&args.threads.to_string()) {
            eprintln!(
                "warning: --threads {} but RAYON_NUM_THREADS={:?}; feral sizes its pool from the variable",
                args.threads, env
            );
        }
    }
    let mut out = args.out.as_ref().map(|p| std::fs::File::create(p).expect("open --out"));

    println!(
        "{:<22} {:>9} {:<6} {:>9} {:>9} {:>9} {:>9} {:>10} {:>11}  note",
        "matrix", "n", "solver", "first", "analyse", "refac", "solve", "bwd_err", "nnz(L)"
    );
    for meta in select(&args) {
        let tm = match registry::load_test_matrix_from_entry(&meta) {
            Ok(Some(tm)) => tm,
            Ok(None) => {
                eprintln!("{}: matrix file not found, skipped", meta.name);
                continue;
            }
            Err(e) => {
                eprintln!("{}: load failed: {e}", meta.name);
                continue;
            }
        };
        let a = &tm.matrix;
        let b = rhs_ones(a);
        let bc = Col::from_fn(b.len(), |i| b[i]);
        let fa = args.solvers.iter().any(|s| s == "feral").then(|| to_feral(a));

        for rep in 0..args.reps {
            // Alternate which solver goes first so neither always runs on a cold cache.
            let mut order: Vec<&str> = args.solvers.iter().map(String::as_str).collect();
            if rep % 2 == 1 {
                order.reverse();
            }
            for solver in order {
                let res = catch_unwind(AssertUnwindSafe(|| match solver {
                    "rivrs" => run_rivrs(a, &b, args.threads),
                    "feral" => run_feral(fa.as_ref().expect("feral matrix"), &b, args.threads),
                    other => Err(format!("unknown solver {other}")),
                }))
                .unwrap_or_else(|_| Err("panicked".into()));
                let name: &'static str = if solver == "rivrs" { "rivrs" } else { "feral" };
                let r = match res {
                    Ok(t) => {
                        let xc = Col::from_fn(t.x.len(), |i| t.x[i]);
                        RunResult {
                            matrix: meta.name.clone(),
                            category: meta.category.clone(),
                            n: a.nrows(),
                            solver: name,
                            threads: args.threads,
                            rep,
                            status: "ok".into(),
                            first_s: t.first_s,
                            refac_s: t.refac_s,
                            solve_s: t.solve_s,
                            analyse_s: t.analyse_s,
                            backward_error: sparse_backward_error(a, &xc, &bc),
                            nnz_l: t.nnz_l,
                            note: t.note,
                        }
                    }
                    Err(e) => RunResult {
                        matrix: meta.name.clone(),
                        category: meta.category.clone(),
                        n: a.nrows(),
                        solver: name,
                        threads: args.threads,
                        rep,
                        status: e,
                        first_s: f64::NAN,
                        refac_s: f64::NAN,
                        solve_s: f64::NAN,
                        analyse_s: None,
                        backward_error: f64::NAN,
                        nnz_l: None,
                        note: String::new(),
                    },
                };
                let an = r.analyse_s.unwrap_or(r.first_s - r.refac_s);
                println!(
                    "{:<22} {:>9} {:<6} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>10.2e} {:>11}  {}{}",
                    r.matrix,
                    r.n,
                    r.solver,
                    r.first_s,
                    an,
                    r.refac_s,
                    r.solve_s,
                    r.backward_error,
                    r.nnz_l.map_or("-".into(), |v| v.to_string()),
                    if r.status == "ok" { "" } else { "FAILED " },
                    if r.status == "ok" { &r.note } else { &r.status },
                );
                if let Some(f) = out.as_mut() {
                    let _ = writeln!(f, "{}", serde_json::to_string(&r).expect("serialize"));
                }
            }
        }
    }
}

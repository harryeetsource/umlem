use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;

#[derive(Parser, Debug)]
#[command(
    name = "umlem",
    version,
    about = "UMLEM: Universal Machine Learning Efficiency Metric (E = q / c(C))."
)]
struct Cli {
    /// Metrics JSON for the evaluated model
    #[arg(long)]
    model: String,

    /// Metrics JSON for the reference model
    #[arg(long)]
    reference: String,

    /// How to choose the cost set C when cost keys differ between model and reference.
    #[arg(long, value_enum, default_value_t = CostPolicy::Intersection)]
    policy: CostPolicy,

    /// If set, only these cost keys are considered (comma-separated). Applied after policy.
    /// Example: --only latency_sec,model_bytes,rss_bytes
    #[arg(long)]
    only: Option<String>,

    /// Epsilon to avoid division-by-zero and log(0)
    #[arg(long, default_value_t = 1e-12)]
    eps: f64,

    /// Emit JSON output instead of human-readable report
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Print detailed computation trace (q, each ratio, product, exponent, c(C), E)
    #[arg(long, default_value_t = true)]
    trace: bool,
}

#[derive(ValueEnum, Debug, Clone, Copy)]
enum CostPolicy {
    /// Use only keys present in both model and reference (recommended default).
    Intersection,
    /// Require the sets of keys to match exactly (strictest, best for papers if you can enforce it).
    Exact,
}

#[derive(Debug, Deserialize)]
struct Metrics {
    /// Predictive quality score (higher is better), task-defined but comparable.
    quality: f64,

    /// Arbitrary cost measurements (latency, memory, size, compute, etc.)
    costs: BTreeMap<String, f64>,
}

#[derive(Serialize, Debug)]
struct CostRatioRow {
    name: String,
    model: f64,
    reference: f64,
    ratio: f64,
    log_ratio: f64,
    log_c_contrib: f64,
}

#[derive(Serialize, Debug)]
struct UmlemReport {
    // Benefit
    q_model: f64,
    q_ref: f64,
    q_ratio: f64,

    // Cost set
    cost_keys: Vec<String>,
    cost_set_size: usize,
    exponent: f64,

    // Cost index + final
    product_of_ratios: f64,
    cost_index_c: f64,
    e: f64,
    log_e: f64,

    // Breakdown
    costs: Vec<CostRatioRow>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let eps = cli.eps;

    let model: Metrics = load_json(&cli.model)?;
    let reference: Metrics = load_json(&cli.reference)?;

    // ---------------------------
    // 1) Compute q = Qm / Qr
    // ---------------------------
    let q = safe_div(model.quality, reference.quality, eps);

    // ---------------------------
    // 2) Choose cost set keys via policy
    // ---------------------------
    let model_keys: BTreeSet<String> = model.costs.keys().cloned().collect();
    let ref_keys: BTreeSet<String> = reference.costs.keys().cloned().collect();

    let mut keys: Vec<String> = match cli.policy {
        CostPolicy::Intersection => model_keys
            .intersection(&ref_keys)
            .cloned()
            .collect(),
        CostPolicy::Exact => {
            if model_keys != ref_keys {
                let only_in_model: Vec<_> = model_keys.difference(&ref_keys).cloned().collect();
                let only_in_ref: Vec<_> = ref_keys.difference(&model_keys).cloned().collect();
                bail!(
                    "cost key sets do not match exactly.\n  only in model: {:?}\n  only in reference: {:?}",
                    only_in_model,
                    only_in_ref
                );
            }
            model_keys.into_iter().collect()
        }
    };

    if let Some(only) = cli.only.as_ref() {
        let wanted: BTreeSet<String> = only
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        keys.retain(|k| wanted.contains(k));
    }

    if keys.is_empty() {
        bail!("cost set C is empty after applying policy/filters; cannot compute c(C).");
    }

    // Ensure stable output order for papers
    keys.sort();

    // ---------------------------
    // 3) Build ratios x_k = Xm_k / Xr_k, then c(C) = (Π x_k)^(1/|C|)
    // ---------------------------
    let n = keys.len();
    let exponent = 1.0 / (n as f64);

    let mut prod = 1.0_f64;
    let mut rows: Vec<CostRatioRow> = Vec::with_capacity(n);

    for k in &keys {
        let xm = *model.costs.get(k).context("missing model cost key unexpectedly")?;
        let xr = *reference.costs.get(k).context("missing reference cost key unexpectedly")?;
        let ratio = safe_div(xm, xr, eps);

        prod *= ratio;

        let log_ratio = ratio.max(eps).ln();
        let log_c_contrib = exponent * log_ratio;

        rows.push(CostRatioRow {
            name: k.clone(),
            model: xm,
            reference: xr,
            ratio,
            log_ratio,
            log_c_contrib,
        });
    }

    let c = prod.max(eps).powf(exponent);

    // ---------------------------
    // 4) Final efficiency: E = q / c(C)
    // ---------------------------
    let e = safe_div(q, c, eps);
    let log_e = q.max(eps).ln() - c.max(eps).ln();

    let report = UmlemReport {
        q_model: model.quality,
        q_ref: reference.quality,
        q_ratio: q,
        cost_keys: keys.clone(),
        cost_set_size: n,
        exponent,
        product_of_ratios: prod,
        cost_index_c: c,
        e,
        log_e,
        costs: rows,
    };

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_human(&report, cli.trace);
    }

    Ok(())
}

fn load_json<T: for<'de> Deserialize<'de>>(path: &str) -> Result<T> {
    let s = fs::read_to_string(path).with_context(|| format!("failed to read '{path}'"))?;
    Ok(serde_json::from_str(&s).with_context(|| format!("failed to parse JSON in '{path}'"))?)
}

#[inline]
fn safe_div(a: f64, b: f64, eps: f64) -> f64 {
    a / b.max(eps)
}

fn print_human(r: &UmlemReport, trace: bool) {
    println!("UMLEM report");
    println!("===========");
    println!("Invariant definition:");
    println!("  E = q / c(C)");
    println!("  q = Q_model / Q_ref");
    println!("  c(C) = (Π_{x∈C} x)^(1/|C|), with x = cost_model / cost_ref");
    println!();

    println!("Benefit:");
    println!("  Q_model = {:.6}", r.q_model);
    println!("  Q_ref   = {:.6}", r.q_ref);
    println!("  q       = {:.6}", r.q_ratio);
    println!();

    println!("Cost set C:");
    println!("  keys    = {:?}", r.cost_keys);
    println!("  |C|     = {}", r.cost_set_size);
    println!("  exponent= 1/|C| = {:.6}", r.exponent);
    println!();

    println!("Costs (ratios):");
    for row in &r.costs {
        println!(
            "  - {:<16} model={:.6} ref={:.6}  x=ratio={:.6}",
            row.name, row.model, row.reference, row.ratio
        );
    }
    println!();

    if trace {
        println!("Computation trace:");
        println!("  Π x = product_of_ratios = {:.12}", r.product_of_ratios);
        println!("  c(C) = (Π x)^(1/|C|)    = {:.12}", r.cost_index_c);
        println!("  E = q / c(C)            = {:.12}", r.e);
        println!("  log(E)                  = {:+.12}", r.log_e);
        println!();

        println!("Log-space contributions (optional analysis):");
        println!("  log(c(C)) = (1/|C|) * Σ log(x)");
        for row in &r.costs {
            println!(
                "  - {:<16} log(x)={:+.6}  contrib_to_log_c={:+.6}",
                row.name, row.log_ratio, row.log_c_contrib
            );
        }
        println!();
    }

    println!("Interpretation:");
    if r.e > 1.0 {
        println!("  E > 1 ⇒ more efficient than reference under this cost set C.");
    } else if (r.e - 1.0).abs() < 1e-9 {
        println!("  E ≈ 1 ⇒ roughly equal efficiency to the reference under C.");
    } else {
        println!("  E < 1 ⇒ less efficient than reference under this cost set C.");
    }
}

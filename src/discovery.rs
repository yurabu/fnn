use std::collections::BTreeSet;

use serde::Serialize;

use crate::{
    formula::{Formula, FormulaSpec, Result},
    learning::{
        Score, design_matrix, factor, fit_extension, score_rows, shortlist, solve, target_matrix,
        target_scales,
    },
};

struct Candidate {
    products: Vec<String>,
    model: Formula,
    folds: Vec<f64>,
    scores: Vec<Score>,
    loss: f64,
    meets_target: bool,
}

impl Candidate {
    fn evaluate(
        model: Formula,
        products: Vec<String>,
        blocks: &[Vec<Vec<f64>>],
        scales: &[f64],
        target: &[f64],
    ) -> Result<Self> {
        let mut folds = Vec::new();
        let mut scores = Vec::new();
        let mut meets_target = !target.is_empty();
        for block in blocks {
            let score = score_rows(&model, block.iter().map(Ok))?;
            folds.push(score.normalized_loss(scales)?);
            meets_target &= score
                .outputs
                .iter()
                .zip(target)
                .all(|(m, limit)| m.rmse <= *limit);
            scores.push(score);
        }
        let loss = folds.iter().map(|x| x / folds.len() as f64).sum();
        Ok(Self {
            products,
            model,
            folds,
            scores,
            loss,
            meets_target,
        })
    }

    fn improves(&self, simpler: &Self) -> bool {
        let gain = simpler.loss - self.loss;
        if gain <= 1e-12 || gain < simpler.loss * 0.01 {
            return false;
        }
        let n = self.folds.len() as f64;
        let deviations = simpler
            .folds
            .iter()
            .zip(&self.folds)
            .fold(0.0_f64, |norm, (old, new)| norm.hypot((old - new) - gain));
        gain > deviations / (n * (n - 1.0)).sqrt()
    }
}

#[derive(Serialize)]
pub struct DiscoveryReport {
    stop_reason: &'static str,
    products: Vec<String>,
    formulas_scored: usize,
    linear_baseline: Vec<Score>,
    validation_blocks: Vec<Score>,
    residuals: Vec<Residuals>,
}

#[derive(Serialize)]
struct Residuals {
    output: String,
    mean_actual_minus_predicted_by_block: Vec<f64>,
    persistent_bias: bool,
    above_three_sigma: Option<usize>,
}

pub fn discover(
    spec: FormulaSpec,
    train: &[Vec<f64>],
    blocks: &[Vec<Vec<f64>>],
    max_added: usize,
    target: &[f64],
    sigma: &[f64],
) -> Result<(Formula, DiscoveryReport)> {
    if blocks.len() < 2 || blocks.iter().any(Vec::is_empty) {
        return Err("provide at least two nonempty, separate validation blocks".into());
    }
    for (name, values) in [("target-rmse", target), ("noise-sigma", sigma)] {
        if !values.is_empty()
            && (values.len() != spec.outputs().len()
                || values.iter().any(|v| !v.is_finite() || *v <= 0.0))
        {
            return Err(format!(
                "{name} needs one positive finite number per output, in output order"
            )
            .into());
        }
    }
    let targets = target_matrix(&spec, train);
    let model = solve(
        spec.clone(),
        &factor(&design_matrix(&spec, train)?)?,
        &targets,
    )?;
    let scales = target_scales(&targets)?;
    let baseline = Candidate::evaluate(model, vec![], blocks, &scales, target)?;
    let linear_baseline = baseline.scores.clone();
    let mut beam = vec![baseline];
    let mut scored = 1;
    let reason = loop {
        if beam[0].meets_target {
            break "target_accuracy_reached";
        }
        if beam[0].products.len() >= max_added {
            break "search_budget_exhausted";
        }
        let mut next = Vec::new();
        let mut seen = BTreeSet::new();
        for parent in &beam {
            let spec = parent.model.spec();
            let design = design_matrix(spec, train)?;
            let qr = factor(&design)?;
            for product in shortlist(&parent.model, train, &design, &qr, &scales)? {
                let mut products = parent.products.clone();
                products.push(product.clone());
                products.sort();
                if !seen.insert(products.clone()) {
                    continue;
                }
                let Some(model) = fit_extension(spec, &product, train, &targets)? else {
                    continue;
                };
                next.push(Candidate::evaluate(
                    model, products, blocks, &scales, target,
                )?);
                scored += 1;
            }
        }
        next.sort_by(|a, b| {
            b.meets_target
                .cmp(&a.meets_target)
                .then_with(|| a.loss.total_cmp(&b.loss))
                .then_with(|| a.products.cmp(&b.products))
        });
        // Keep alternative paths, but don't replace the simpler incumbent on a noisy gain.
        let Some(winner) = next
            .iter()
            .position(|c| c.meets_target || c.improves(&beam[0]))
        else {
            break "no_reliable_validation_improvement";
        };
        let best = next.remove(winner);
        next.truncate(2);
        next.insert(0, best);
        beam = next;
    };
    let selected = beam.remove(0);
    let model = selected.model;
    let mut diagnostics: Vec<_> = model
        .spec()
        .outputs()
        .iter()
        .map(|output| Residuals {
            output: output.clone(),
            mean_actual_minus_predicted_by_block: vec![],
            persistent_bias: false,
            above_three_sigma: (!sigma.is_empty()).then_some(0),
        })
        .collect();
    let validation_blocks = selected.scores;
    for block in blocks {
        let mut means = vec![0.0; diagnostics.len()];
        for row in block {
            let (inputs, targets) = row.split_at(model.spec().inputs().len());
            for (j, predicted) in model.predict(inputs)?.into_iter().enumerate() {
                let residual = targets[j] - predicted;
                means[j] += residual / block.len() as f64;
                if let Some(count) = &mut diagnostics[j].above_three_sigma {
                    *count += usize::from(residual.abs() / sigma[j] > 3.0);
                }
            }
        }
        for (diagnostic, mean) in diagnostics.iter_mut().zip(means) {
            diagnostic.mean_actual_minus_predicted_by_block.push(mean);
        }
    }
    for (j, diagnostic) in diagnostics.iter_mut().enumerate() {
        let means = &diagnostic.mean_actual_minus_predicted_by_block;
        diagnostic.persistent_bias = [1.0, -1.0].iter().any(|sign| {
            means
                .iter()
                .zip(&validation_blocks)
                .all(|(mean, block)| sign * mean > 0.5 * block.outputs[j].rmse)
        });
    }
    Ok((
        model,
        DiscoveryReport {
            stop_reason: reason,
            products: selected.products,
            formulas_scored: scored,
            linear_baseline,
            validation_blocks,
            residuals: diagnostics,
        },
    ))
}

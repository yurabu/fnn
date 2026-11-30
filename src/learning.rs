use std::io::BufRead;

use faer::{
    Mat,
    linalg::solvers::{ColPivQr, SolveLstsq},
};
use serde::Serialize;

use crate::{
    data::{Format, rows},
    formula::{Formula, FormulaSpec, Result},
};

pub fn fit(spec: FormulaSpec, data: impl BufRead, format: Format) -> Result<Formula> {
    let columns = spec.labeled_columns();
    let (design, targets) = {
        let raw = rows(data, format, &columns)?.collect::<Result<Vec<_>>>()?;
        (design_matrix(&spec, &raw)?, target_matrix(&spec, &raw))
    };
    let qr = factor(&design)?;
    solve(spec, &qr, &targets)
}

pub(crate) fn design_matrix(spec: &FormulaSpec, rows: &[Vec<f64>]) -> Result<Mat<f64>> {
    let mut design = Mat::zeros(rows.len(), spec.term_count());
    for (i, row) in rows.iter().enumerate() {
        for (j, value) in spec.term_values(&row[..spec.inputs().len()])?.enumerate() {
            design[(i, j)] = value.map_err(|error| format!("data row {}: {error}", i + 1))?;
        }
    }
    Ok(design)
}

pub(crate) fn target_matrix(spec: &FormulaSpec, rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), spec.outputs().len(), |i, j| {
        rows[i][spec.inputs().len() + j]
    })
}

pub(crate) fn factor_candidate(design: &Mat<f64>) -> Result<Option<ColPivQr<f64>>> {
    let (row_count, term_count) = design.shape();
    if row_count < term_count {
        return Ok(None);
    }
    let qr = design.col_piv_qr();
    let r = qr.R();
    // Pivoted QR places the largest column norm first; use it to scale the rank cutoff.
    let cutoff = r[(0, 0)].abs() * (f64::EPSILON * row_count as f64);
    if (0..term_count).any(|i| !r[(i, i)].is_finite()) {
        return Err("non-finite QR factor; check training input magnitudes".into());
    }
    if (0..term_count).any(|i| r[(i, i)].abs() <= cutoff) {
        return Ok(None);
    }
    Ok(Some(qr))
}

pub(crate) fn factor(design: &Mat<f64>) -> Result<ColPivQr<f64>> {
    if design.nrows() < design.ncols() {
        return Err(format!(
            "need at least {} training rows, got {}",
            design.ncols(),
            design.nrows()
        )
        .into());
    }
    factor_candidate(design)?.ok_or_else(|| "training design is rank deficient or numerically singular; remove redundant terms or supply richer data".into())
}

pub(crate) fn solve(spec: FormulaSpec, qr: &ColPivQr<f64>, targets: &Mat<f64>) -> Result<Formula> {
    let fit = qr.solve_lstsq(targets);
    let coefficients = (0..spec.outputs().len())
        .map(|output| {
            (0..spec.term_count())
                .map(|term| fit[(term, output)])
                .collect()
        })
        .collect();
    Formula::new(spec, coefficients)
}

#[derive(Clone, Serialize)]
pub struct Metrics {
    output: String,
    pub(crate) rmse: f64,
    mae: f64,
}

#[derive(Clone, Serialize)]
pub struct Score {
    rows: usize,
    pub(crate) outputs: Vec<Metrics>,
}

impl Score {
    pub(crate) fn normalized_loss(&self, scales: &[f64]) -> Result<f64> {
        let loss: f64 = self
            .outputs
            .iter()
            .zip(scales)
            .filter(|(_, s)| **s > 0.0)
            .map(|(metric, s)| metric.rmse / s)
            .sum();
        if !loss.is_finite() {
            return Err("normalized validation error overflow".into());
        }
        Ok(loss)
    }
}

pub fn score(formula: &Formula, data: impl BufRead, format: Format) -> Result<Score> {
    let columns = formula.spec().labeled_columns();
    score_rows(formula, rows(data, format, &columns)?)
}

pub(crate) fn score_rows<R: AsRef<[f64]>>(
    formula: &Formula,
    rows: impl Iterator<Item = Result<R>>,
) -> Result<Score> {
    let spec = formula.spec();
    let mut sums = vec![(0.0, 0.0); spec.outputs().len()];
    let mut count = 0;
    for row in rows {
        let row = row?;
        let (inputs, targets) = row.as_ref().split_at(spec.inputs().len());
        count += 1;
        let predictions = formula
            .predict(inputs)
            .map_err(|error| format!("data row {count}: {error}"))?;
        for ((squared, absolute), (prediction, target)) in
            sums.iter_mut().zip(predictions.into_iter().zip(targets))
        {
            let error = prediction - target;
            *squared += error * error;
            *absolute += error.abs();
        }
    }
    if count == 0 {
        return Err("scoring requires at least one labeled row".into());
    }
    let outputs = spec
        .outputs()
        .iter()
        .zip(sums)
        .map(|(output, (squared, absolute))| {
            let rmse = (squared / count as f64).sqrt();
            let mae = absolute / count as f64;
            if !rmse.is_finite() || !mae.is_finite() {
                return Err(format!("error metrics overflow for output {output:?}").into());
            }
            Ok(Metrics {
                output: output.clone(),
                rmse,
                mae,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Score {
        rows: count,
        outputs,
    })
}

#[derive(Serialize)]
pub struct SuggestionReport {
    baseline: Score,
    candidates: Vec<Trial>,
    recommendation: Option<String>,
}

#[derive(Serialize)]
struct Trial {
    product: String,
    validation: Score,
    relative_improvement: Option<f64>,
}

pub fn suggest(
    spec: &FormulaSpec,
    train: impl BufRead,
    train_format: Format,
    validation: impl BufRead,
    validation_format: Format,
) -> Result<SuggestionReport> {
    let columns = spec.labeled_columns();
    let train = rows(train, train_format, &columns)?.collect::<Result<Vec<_>>>()?;
    let validation = rows(validation, validation_format, &columns)?.collect::<Result<Vec<_>>>()?;
    if train == validation && !train.is_empty() {
        return Err("training and validation data must be separate".into());
    }
    let design = design_matrix(spec, &train)?;
    let targets = target_matrix(spec, &train);
    let qr = factor(&design)?;
    let baseline_model = solve(spec.clone(), &qr, &targets)?;
    let baseline = score_rows(&baseline_model, validation.iter().map(Ok))?;

    let scales = target_scales(&targets)?;
    let shortlist = shortlist(&baseline_model, &train, &design, &qr, &scales)?;
    let baseline_error = baseline.normalized_loss(&scales)?;
    let mut candidates = Vec::new();
    for product in shortlist {
        let Some(formula) = fit_extension(spec, &product, &train, &targets)? else {
            continue;
        };
        let validation = score_rows(&formula, validation.iter().map(Ok))?;
        let error = validation.normalized_loss(&scales)?;
        let relative_improvement =
            (baseline_error > 1e-12).then(|| (baseline_error - error) / baseline_error);
        if relative_improvement.is_some_and(|gain| !gain.is_finite()) {
            return Err(format!("relative validation improvement overflow for {product}").into());
        }
        candidates.push(Trial {
            product,
            validation,
            relative_improvement,
        });
    }
    let recommendation = candidates
        .iter()
        .filter_map(|trial| trial.relative_improvement.map(|gain| (trial, gain)))
        .filter(|(_, gain)| *gain >= 0.01)
        .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.product.cmp(&a.product)))
        .map(|(trial, _)| trial.product.clone());
    Ok(SuggestionReport {
        baseline,
        candidates,
        recommendation,
    })
}

pub(crate) fn fit_extension(
    spec: &FormulaSpec,
    product: &str,
    train: &[Vec<f64>],
    targets: &Mat<f64>,
) -> Result<Option<Formula>> {
    let mut extended = spec.clone();
    extended.add_product(product)?;
    let design = design_matrix(&extended, train)?;
    factor_candidate(&design)?
        .map(|qr| solve(extended, &qr, targets))
        .transpose()
}

pub(crate) fn target_scales(targets: &Mat<f64>) -> Result<Vec<f64>> {
    let n = targets.nrows();
    let scales: Vec<_> = (0..targets.ncols())
        .map(|j| {
            let mean = (0..n).map(|i| targets[(i, j)] / n as f64).sum::<f64>();
            if (1..n).all(|i| targets[(i, j)] == targets[(0, j)]) {
                return 0.0;
            }
            ((0..n)
                .map(|i| (targets[(i, j)] - mean).powi(2) / n as f64)
                .sum::<f64>())
            .sqrt()
        })
        .collect();
    if scales.iter().any(|scale| !scale.is_finite()) {
        return Err("training target scale overflow".into());
    }

    Ok(scales)
}

pub(crate) fn shortlist(
    model: &Formula,
    train: &[Vec<f64>],
    design: &Mat<f64>,
    qr: &ColPivQr<f64>,
    scales: &[f64],
) -> Result<Vec<String>> {
    let spec = model.spec();
    let mut residuals = vec![Vec::with_capacity(train.len()); spec.outputs().len()];
    for row in train {
        let (inputs, targets) = row.split_at(spec.inputs().len());
        for ((residual, prediction), target) in residuals
            .iter_mut()
            .zip(model.predict(inputs)?)
            .zip(targets)
        {
            residual.push(target - prediction);
        }
    }
    let mut shortlist = Vec::new();
    if design.nrows() > design.ncols() && scales.iter().any(|&scale| scale > 0.0) {
        for (term, product) in spec.product_candidates() {
            let candidate = Mat::from_fn(train.len(), 1, |i, _| term.evaluate(&train[i]));
            let norm = (0..train.len()).fold(0.0_f64, |norm, i| norm.hypot(candidate[(i, 0)]));
            if !norm.is_finite() {
                return Err(format!("non-finite training values for {product}").into());
            }
            if norm == 0.0 {
                continue;
            }
            // Remove the part of the candidate already explained by the current design.
            let projection = design * qr.solve_lstsq(&candidate);
            let remaining = |i| candidate[(i, 0)] - projection[(i, 0)];
            let unique_norm = (0..train.len()).fold(0.0_f64, |norm, i| norm.hypot(remaining(i)));
            if !unique_norm.is_finite() {
                return Err(format!("non-finite projection for {product}").into());
            }
            if unique_norm <= (f64::EPSILON * train.len() as f64) * norm.max(qr.R()[(0, 0)].abs()) {
                continue;
            }
            let strength = residuals
                .iter()
                .zip(scales)
                .filter(|(_, scale)| **scale > 0.0)
                .map(|(residual, scale)| {
                    residual
                        .iter()
                        .enumerate()
                        .map(|(i, error)| (remaining(i) / unique_norm) * (error / scale))
                        .sum::<f64>()
                        .powi(2)
                })
                .sum::<f64>();
            if !strength.is_finite() {
                return Err(format!("non-finite residual score for {product}").into());
            }
            shortlist.push((product, strength));
        }
    }
    shortlist.sort_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.cmp(b)));
    Ok(shortlist
        .into_iter()
        .take(5)
        .map(|(product, _)| product)
        .collect())
}

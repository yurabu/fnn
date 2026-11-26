use std::io::BufRead;

use faer::{Mat, linalg::solvers::SolveLstsq};

use crate::{
    data::{Format, rows},
    formula::{Formula, FormulaSpec, Result},
};

pub fn fit(spec: FormulaSpec, data: impl BufRead, format: Format) -> Result<Formula> {
    let columns: Vec<_> = spec
        .inputs()
        .iter()
        .chain(spec.outputs())
        .cloned()
        .collect();
    let mut design_rows = Vec::new();
    let mut target_rows = Vec::new();
    for (index, row) in rows(data, format, &columns)?.enumerate() {
        let row = row?;
        let (inputs, targets) = row.split_at(spec.inputs().len());
        design_rows.push(
            spec.expand(inputs)
                .map_err(|error| format!("data row {}: {error}", index + 1))?,
        );
        target_rows.push(targets.to_vec());
    }

    let (row_count, term_count) = (design_rows.len(), spec.term_count());
    if row_count < term_count {
        return Err(format!("need at least {term_count} training rows, got {row_count}").into());
    }
    let design = Mat::from_fn(row_count, term_count, |row, term| design_rows[row][term]);
    let targets = Mat::from_fn(row_count, spec.outputs().len(), |row, output| {
        target_rows[row][output]
    });
    let qr = design.col_piv_qr();
    let r = qr.R();
    // Pivoted QR places the largest column norm first; use it to scale the rank cutoff.
    let cutoff = r[(0, 0)].abs() * (f64::EPSILON * row_count as f64);
    if (0..term_count).any(|i| !r[(i, i)].is_finite() || r[(i, i)].abs() <= cutoff) {
        return Err("training design is rank deficient or numerically singular; remove redundant terms or supply richer data".into());
    }
    let fit = qr.solve_lstsq(&targets);
    let coefficients = (0..spec.outputs().len())
        .map(|output| (0..term_count).map(|term| fit[(term, output)]).collect())
        .collect();
    Formula::new(spec, coefficients)
}

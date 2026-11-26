use crate::{
    data::{Format, rows},
    formula::{Formula, FormulaSpec, Result},
    learning,
};

const TRAIN: &str = "x,z,y1,y2
-1,-1,5,2.625
-1,1,-1,3.375
1,-1,9,0.375
1,1,3,1.625
0,0,4,2
2,0,8,0";

const HOLDOUT: &str = "x,z,y1,y2
0.5,-2,11,0.375
-0.5,2,-3,3.375";

pub fn run() -> Result<f64> {
    let mut spec =
        FormulaSpec::linear(vec!["x".into(), "z".into()], vec!["y1".into(), "y2".into()])?;
    spec.add_product("x*z")?;
    let formula = learning::fit(spec, TRAIN.as_bytes(), Format::Csv)?;
    let replay = Formula::from_json(formula.to_json()?.as_bytes())?;
    let columns: Vec<_> = replay
        .spec()
        .inputs()
        .iter()
        .chain(replay.spec().outputs())
        .cloned()
        .collect();

    let mut residual_sq = [0.0; 2];
    let mut target_sq = [0.0; 2];
    for row in rows(HOLDOUT.as_bytes(), Format::Csv, &columns)? {
        let row = row?;
        let (inputs, targets) = row.split_at(replay.spec().inputs().len());
        for (output, (prediction, target)) in
            replay.predict(inputs)?.into_iter().zip(targets).enumerate()
        {
            residual_sq[output] += (prediction - target).powi(2);
            target_sq[output] += target.powi(2);
        }
    }

    let mut max_error: f64 = 0.0;
    for output in 0..2 {
        let error = (residual_sq[output] / target_sq[output]).sqrt();
        if !error.is_finite() || error >= 1e-9 {
            return Err(format!(
                "output {}: relative L2 error {error} is not below 1e-9",
                output + 1
            )
            .into());
        }
        max_error = max_error.max(error);
    }
    Ok(max_error)
}

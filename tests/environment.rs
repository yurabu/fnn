use std::{
    fmt::Write as _,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

fn report(output: Output) -> serde_json::Value {
    serde_json::from_str(&success(output)).unwrap()
}

#[test]
fn discover_selects_curvature_only_when_it_generalizes() {
    let dir = TestDir::new("discover");
    for (quadratic, out) in [(true, "quad.json"), (false, "line.json")] {
        for (split, shift) in [
            ("train.csv", 0.0),
            ("a.csv", 0.125),
            ("b.csv", -0.25),
            ("test.csv", 0.375),
        ] {
            let mut data = String::from("x,y\n");
            for i in -5..=5 {
                let x = f64::from(i) + shift;
                let clean = 2.0 + 0.5 * x + if quadratic { 1.5 * x * x } else { 0.0 };
                for noise in [-0.125, 0.125] {
                    writeln!(data, "{x},{}", clean + noise).unwrap();
                }
            }
            dir.write(split, &data);
        }
        let args = [
            "discover",
            "--train",
            "train.csv",
            "--inputs",
            "x",
            "--outputs",
            "y",
            "--validation",
            "a.csv",
            "--validation",
            "b.csv",
            "--out",
            out,
        ];
        let result = report(cli(&dir.0, &args));
        let expected = if quadratic {
            serde_json::json!(["x*x"])
        } else {
            serde_json::json!([])
        };
        assert_eq!(result["products"], expected);
        assert_eq!(result["stop_reason"], "no_reliable_validation_improvement");
        let test = report(cli(
            &dir.0,
            &["score", "--model", out, "--data", "test.csv"],
        ));
        assert!((test["outputs"][0]["rmse"].as_f64().unwrap() - 0.125).abs() < 1e-10);
        if quadratic {
            let mut options = args.to_vec();
            *options.last_mut().unwrap() = "goal.json";
            options.extend(["--target-rmse", "0.13", "--noise-sigma", "0.03"]);
            let goal = report(cli(&dir.0, &options));
            assert_eq!(goal["stop_reason"], "target_accuracy_reached");
            assert_eq!(goal["products"], expected);
            assert_eq!(goal["residuals"][0]["above_three_sigma"], 44);
            options.truncate(args.len());
            *options.last_mut().unwrap() = "budget.json";
            options.extend(["--max-added", "0", "--target-rmse", "0.13"]);
            let limited = report(cli(&dir.0, &options));
            assert_eq!(limited["stop_reason"], "search_budget_exhausted");
            assert_eq!(limited["products"], serde_json::json!([]));
        }
    }
}

#[test]
fn discover_combines_two_products_and_checks_all_output_targets() {
    let dir = TestDir::new("discover-pair");
    for (name, shift) in [("train.csv", 0.0), ("a.csv", 0.1), ("b.csv", -0.1)] {
        let mut data = String::from("x,z,y1,y2\n");
        for i in -3..=3 {
            for j in -3..=3 {
                let x = f64::from(i) + shift;
                let z = f64::from(j) - shift;
                writeln!(data, "{x},{z},{},{}", x * x, x * z).unwrap();
            }
        }
        dir.write(name, &data);
    }
    let result = report(cli(
        &dir.0,
        &[
            "discover",
            "--train",
            "train.csv",
            "--inputs",
            "x,z",
            "--outputs",
            "y1,y2",
            "--validation",
            "a.csv",
            "--validation",
            "b.csv",
            "--target-rmse",
            "0.001,0.001",
            "--out",
            "selected.json",
        ],
    ));
    assert_eq!(result["products"], serde_json::json!(["x*x", "x*z"]));
    assert_eq!(result["stop_reason"], "target_accuracy_reached");
    for block in result["validation_blocks"].as_array().unwrap() {
        for output in block["outputs"].as_array().unwrap() {
            assert!(output["rmse"].as_f64().unwrap() < 1e-10);
        }
    }
}

#[test]
fn cli_scores_each_output_and_rejects_empty_data() {
    let dir = TestDir::new("score");
    dir.write("train.csv", "x,y1,y2\n0,1,1\n1,3,4\n2,5,7\n");
    success(cli(
        &dir.0,
        &[
            "fit",
            "--train",
            "train.csv",
            "--inputs",
            "x",
            "--outputs",
            "y1,y2",
            "--out",
            "base.json",
        ],
    ));
    dir.write(
        "label.jsonl",
        "{\"x\":3,\"y1\":6,\"y2\":10}\n{\"x\":4,\"y1\":6,\"y2\":15}\n",
    );
    let args = ["score", "--model", "base.json", "--data", "label.jsonl"];
    let result = report(cli(&dir.0, &args));
    assert_eq!(result["rows"], 2);
    for (i, rmse, mae) in [(0, 5_f64.sqrt(), 2.0), (1, 2_f64.sqrt(), 1.0)] {
        assert_eq!(result["outputs"][i]["output"], format!("y{}", i + 1));
        assert!((result["outputs"][i]["rmse"].as_f64().unwrap() - rmse).abs() < 1e-12);
        assert!((result["outputs"][i]["mae"].as_f64().unwrap() - mae).abs() < 1e-12);
    }
    dir.write("label.jsonl", "\n");
    failure(cli(&dir.0, &args), "requires at least one labeled row");
}

#[test]
fn cli_suggests_a_real_interaction_but_not_for_a_sufficient_baseline() {
    let dir = TestDir::new("suggest");
    let table = |shift: f64, interaction: bool| {
        let mut csv = String::from("x,z,noise,binary,y\n");
        for x in [-2.0 + shift, shift, 2.0 + shift] {
            for z in [-1.0 - shift, -shift, 1.0 - shift] {
                for noise in [-2, 0, 1] {
                    for binary in [0, 1] {
                        let mut y = 2.0 + x - z;
                        if interaction {
                            y += 3.0 * x * z;
                        }
                        writeln!(csv, "{x},{z},{noise},{binary},{y}").unwrap();
                    }
                }
            }
        }
        csv
    };
    for interaction in [true, false] {
        let model = if interaction {
            "interact.json"
        } else {
            "linear.json"
        };
        dir.write("train.csv", &table(0.0, interaction));
        dir.write("validation.csv", &table(0.5, interaction));
        success(cli(
            &dir.0,
            &[
                "fit",
                "--train",
                "train.csv",
                "--inputs",
                "x,z,noise,binary",
                "--outputs",
                "y",
                "--out",
                model,
            ],
        ));
        let result = report(cli(
            &dir.0,
            &[
                "suggest",
                "--model",
                model,
                "--train",
                "train.csv",
                "--validation",
                "validation.csv",
            ],
        ));
        let candidates = result["candidates"].as_array().unwrap();
        assert!(
            !candidates
                .iter()
                .any(|trial| trial["product"] == "binary*binary")
        );
        if interaction {
            assert_eq!(result["recommendation"], "x*z");
            let trial = candidates
                .iter()
                .find(|trial| trial["product"] == "x*z")
                .unwrap();
            assert!(trial["relative_improvement"].as_f64().unwrap() > 0.99);
            assert!(trial["validation"]["outputs"][0]["rmse"].as_f64().unwrap() < 1e-12);
        } else {
            assert!(result["recommendation"].is_null());
        }
    }
    dir.write("validation.csv", &table(0.0, false));
    failure(
        cli(
            &dir.0,
            &[
                "suggest",
                "--model",
                "linear.json",
                "--train",
                "train.csv",
                "--validation",
                "validation.csv",
            ],
        ),
        "training and validation data must be separate",
    );
}

const TRAIN: &str = "x,z,y1,y2
-1,-1,5,2.625
-1,1,-1,3.375
1,-1,9,0.375
1,1,3,1.625
0,0,4,2
2,1,5,0.75
";

struct TestDir(PathBuf);

impl TestDir {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("formula-learning-{}-{name}", std::process::id()));
        fs::create_dir(&path).expect("create isolated test directory");
        Self(path)
    }

    fn write(&self, name: &str, data: &str) {
        fs::write(self.0.join(name), data).expect("write fixture");
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_formula-learning"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("launch formula-learning")
}

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("UTF-8 result")
}

fn failure(output: Output, message: &str) {
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(message), "{stderr}");
}

fn fit(dir: &Path) -> String {
    success(cli(
        dir,
        &[
            "fit",
            "--train",
            "train.csv",
            "--inputs",
            "x,z",
            "--outputs",
            "y1,y2",
            "--out",
            "base.json",
        ],
    ))
}

fn extend(dir: &Path, model: &str, product: &str, out: &str) -> Output {
    cli(
        dir,
        &[
            "extend",
            "--model",
            model,
            "--train",
            "train.csv",
            "--product",
            product,
            "--out",
            out,
        ],
    )
}

fn evaluate(dir: &Path, model: &str) -> Output {
    cli(
        dir,
        &["evaluate", "--model", model, "--data", "holdout.csv"],
    )
}

fn predictions(csv: &str) -> Vec<(f64, f64)> {
    let mut reader = csv::Reader::from_reader(csv.as_bytes());
    assert!(reader.headers().unwrap().iter().eq(["y1", "y2"]));
    reader.deserialize().map(|row| row.unwrap()).collect()
}

#[test]
fn cli_fits_and_replays_two_outputs() {
    let output = Command::new(env!("CARGO_BIN_EXE_formula-learning"))
        .arg("smoke")
        .output()
        .expect("launch formula-learning");

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 smoke result");
    assert!(stdout.contains("Smoke test passed"), "{stdout}");
}

#[test]
fn cli_extends_saved_formula_and_refits_existing_terms() {
    let dir = TestDir::new("extend");
    dir.write("train.csv", TRAIN);
    dir.write("holdout.csv", "z,x\n-2,0.5\n2,-0.5\n");

    fit(&dir.0);
    let base_file = fs::read(dir.0.join("base.json")).unwrap();
    let baseline = predictions(&success(evaluate(&dir.0, "base.json")));
    assert!((baseline[0].1 - 0.375).abs() > 0.01);
    failure(
        extend(&dir.0, "base.json", "x*z", "base.json"),
        "cannot save new formula",
    );

    let equations = success(extend(&dir.0, "base.json", "x*z", "extended.json"));
    assert!(equations.contains("y2 =") && equations.contains(" * x * z"));
    assert_eq!(fs::read(dir.0.join("base.json")).unwrap(), base_file);
    fs::remove_file(dir.0.join("train.csv")).unwrap();

    let actual = predictions(&success(evaluate(&dir.0, "extended.json")));
    assert_eq!(actual.len(), 2);
    for (a, b) in actual.into_iter().zip([(11.0, 0.375), (-3.0, 3.375)]) {
        assert!(((a.0 - b.0) / b.0).abs() < 1e-9, "{a:?} != {b:?}");
        assert!(((a.1 - b.1) / b.1).abs() < 1e-9, "{a:?} != {b:?}");
    }
}

#[test]
fn cli_rejects_redundant_extensions_and_invalid_models() {
    let dir = TestDir::new("invalid");
    dir.write("train.csv", TRAIN);
    dir.write("holdout.csv", "x,z\n1,1\n");
    fit(&dir.0);
    success(extend(&dir.0, "base.json", "x*z", "extended.json"));
    failure(
        extend(&dir.0, "extended.json", "z*x", "rejected.json"),
        "already in the formula",
    );

    dir.write(
        "train.csv",
        "x,z,y1,y2\n0,0,0,0\n0,1,1,2\n1,0,1,2\n1,1,2,4\n",
    );
    failure(
        extend(&dir.0, "base.json", "x*x", "rejected.json"),
        "rank deficient",
    );
    assert!(!dir.0.join("rejected.json").exists());

    let saved = fs::read(dir.0.join("extended.json")).unwrap();
    let mut model: serde_json::Value = serde_json::from_slice(&saved).unwrap();
    model["spec"]["terms"][3]["right"] = serde_json::json!(99);
    dir.write("malformed.json", &model.to_string());
    failure(
        evaluate(&dir.0, "malformed.json"),
        "invalid or repeated formula term",
    );
}

#[test]
fn cli_fits_tsv_extends_jsonl_and_outputs_json() {
    let dir = TestDir::new("formats");
    dir.write("train.TSV", &TRAIN.replace(',', "\t"));
    success(cli(
        &dir.0,
        &[
            "fit",
            "--train",
            "train.TSV",
            "--inputs",
            "x,z",
            "--outputs",
            "y1,y2",
            "--out",
            "base.json",
        ],
    ));
    let records: String = csv::Reader::from_reader(TRAIN.as_bytes())
        .deserialize::<std::collections::BTreeMap<String, f64>>()
        .map(|row| format!("{}\n", serde_json::to_string(&row.unwrap()).unwrap()))
        .collect();
    dir.write("training.ndjson", &records);
    let equations = success(cli(
        &dir.0,
        &[
            "extend",
            "--model",
            "base.json",
            "--train",
            "training.ndjson",
            "--product",
            "x*z",
            "--out",
            "extended.json",
        ],
    ));
    assert_eq!(
        success(cli(&dir.0, &["inspect", "--model", "extended.json"])),
        equations
    );
    dir.write(
        "holdout.json",
        r#"[{"z":-2,"x":0.5,"ignored":null},{"x":-0.5,"z":2}]"#,
    );
    let args = [
        "evaluate",
        "--model",
        "extended.json",
        "--data",
        "holdout.json",
        "--out",
        "predictions.json",
    ];
    assert!(success(cli(&dir.0, &args)).is_empty());
    let output = fs::read(dir.0.join("predictions.json")).unwrap();
    let rows: Vec<std::collections::BTreeMap<String, f64>> =
        serde_json::from_slice(&output).unwrap();
    assert_eq!(rows.len(), 2);
    for (row, (y1, y2)) in rows.iter().zip([(11.0, 0.375), (-3.0, 3.375)]) {
        assert_eq!(row.len(), 2);
        assert!((row["y1"] - y1).abs() < 1e-9);
        assert!((row["y2"] - y2).abs() < 1e-9);
    }
    failure(cli(&dir.0, &args), "cannot create prediction file");
    assert_eq!(fs::read(dir.0.join("predictions.json")).unwrap(), output);
}

#[test]
fn cli_streams_jsonl_and_reports_bad_fields() {
    let dir = TestDir::new("streams");
    dir.write("train.csv", TRAIN);
    fit(&dir.0);
    let mut child = Command::new(env!("CARGO_BIN_EXE_formula-learning"))
        .current_dir(&dir.0)
        .args([
            "evaluate",
            "--model",
            "base.json",
            "--data",
            "-",
            "--input-format",
            "jsonl",
            "--output-format",
            "tsv",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"\n{\"x\":0.5,\"z\":-2}\n")
        .unwrap();
    let stdout = success(child.wait_with_output().unwrap());
    let mut tsv = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_reader(stdout.as_bytes());
    assert!(tsv.headers().unwrap().iter().eq(["y1", "y2"]));
    let output: Vec<(f64, f64)> = tsv.deserialize().map(|row| row.unwrap()).collect();
    dir.write("holdout.csv", "x,z\n0.5,-2\n");
    assert_eq!(output, predictions(&success(evaluate(&dir.0, "base.json"))));

    let jsonl = success(cli(
        &dir.0,
        &[
            "evaluate",
            "--model",
            "base.json",
            "--data",
            "holdout.csv",
            "--output-format",
            "jsonl",
        ],
    ));
    assert_eq!(jsonl.lines().count(), 1);
    let record: serde_json::Value = serde_json::from_str(&jsonl).unwrap();
    assert_eq!(record["y1"].as_f64(), Some(output[0].0));
    assert_eq!(record["y2"].as_f64(), Some(output[0].1));

    dir.write("bad.jsonl", "\n{\"x\":null,\"z\":1}\n");
    failure(
        cli(
            &dir.0,
            &["evaluate", "--model", "base.json", "--data", "bad.jsonl"],
        ),
        "line 2: column \"x\": expected a finite JSON number",
    );
}

mod data;
mod discovery;
mod formula;
mod learning;
mod smoke;

use std::{
    fs::{File, OpenOptions},
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand};

use data::{Format, rows, write_rows};
use formula::{Formula, FormulaSpec, Result};

#[derive(Parser)]
#[command(version, about = "Learn explicit formulas from numerical data")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Training {
    /// Full training data; '-' reads stdin.
    #[arg(long)]
    train: PathBuf,
    /// Override format inferred from the training path.
    #[arg(long, value_enum)]
    input_format: Option<Format>,
    /// Save the model as JSON to a new file.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Subcommand)]
enum Command {
    /// Fit and replay a synthetic two-output formula on the CPU.
    Smoke,
    /// Fit an intercept and the named input columns to one or more outputs.
    Fit {
        #[command(flatten)]
        training: Training,
        #[arg(long, value_delimiter = ',', required = true)]
        inputs: Vec<String>,
        #[arg(long, value_delimiter = ',', required = true)]
        outputs: Vec<String>,
    },
    /// Add products (including squares) and refit all coefficients.
    Extend {
        #[arg(long)]
        model: PathBuf,
        #[command(flatten)]
        training: Training,
        /// Product of two input names, e.g. x*z or x*x. Repeat for more terms.
        #[arg(long, required = true)]
        product: Vec<String>,
    },
    /// Load a formula and write predictions (CSV on stdout by default).
    Evaluate {
        #[arg(long)]
        model: PathBuf,
        /// Input data path; '-' reads stdin.
        #[arg(long)]
        data: PathBuf,
        /// Override format inferred from the input path.
        #[arg(long, value_enum)]
        input_format: Option<Format>,
        /// Write predictions to a new file instead of stdout.
        #[arg(long, default_value = "-")]
        out: PathBuf,
        /// Override format inferred from the output path.
        #[arg(long, value_enum)]
        output_format: Option<Format>,
    },
    /// Print the equations from a saved JSON formula.
    Inspect {
        #[arg(long)]
        model: PathBuf,
    },
    /// Report per-output RMSE and MAE as JSON on labeled data.
    Score {
        #[arg(long)]
        model: PathBuf,
        /// Labeled data path; '-' reads stdin.
        #[arg(long)]
        data: PathBuf,
        #[arg(long, value_enum)]
        input_format: Option<Format>,
    },
    /// Recommend at most one new product using separate labeled validation data.
    Suggest {
        /// Saved formula defining the starting terms; coefficients are refit.
        #[arg(long)]
        model: PathBuf,
        /// Labeled training file.
        #[arg(long)]
        train: PathBuf,
        #[arg(long, value_enum)]
        input_format: Option<Format>,
        /// Separate labeled validation file, not the final test set.
        #[arg(long)]
        validation: PathBuf,
        #[arg(long, value_enum)]
        validation_format: Option<Format>,
    },
    /// Search for a small quadratic formula; save the model and print a JSON report.
    Discover {
        #[command(flatten)]
        training: Training,
        #[arg(long, value_delimiter = ',', required = true)]
        inputs: Vec<String>,
        #[arg(long, value_delimiter = ',', required = true)]
        outputs: Vec<String>,
        /// Separate labeled validation block. Repeat at least twice.
        #[arg(long, required = true)]
        validation: Vec<PathBuf>,
        #[arg(long, value_enum)]
        validation_format: Option<Format>,
        /// Maximum number of squares/products added beyond the linear model.
        #[arg(long, default_value_t = 3)]
        max_added: usize,
        /// Optional RMSE goal per output, in original units and output order.
        #[arg(long, value_delimiter = ',')]
        target_rmse: Vec<f64>,
        /// Independent noise SD per output; diagnostic only.
        #[arg(long, value_delimiter = ',')]
        noise_sigma: Vec<f64>,
    },
}

fn open(path: &Path) -> Result<File> {
    File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()).into())
}

fn load_model(path: &Path) -> Result<Formula> {
    Formula::from_json(BufReader::new(open(path)?))
        .map_err(|error| format!("invalid formula at {}: {error}", path.display()).into())
}

fn data_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    if path == Path::new("-") {
        Ok(Box::new(io::stdin().lock()))
    } else {
        Ok(Box::new(BufReader::new(open(path)?)))
    }
}

fn new_file(path: &Path) -> io::Result<File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

fn fit_and_save(spec: FormulaSpec, training: Training) -> Result<()> {
    let Training {
        train,
        input_format,
        out,
    } = training;
    let format = Format::resolve(input_format, &train)?;
    let formula = learning::fit(spec, data_reader(&train)?, format)
        .map_err(|error| format!("cannot fit {}: {error}", train.display()))?;
    save(&formula, &out)?;
    print_equations(&formula)
}

fn save(formula: &Formula, out: &Path) -> Result<()> {
    let json = formula.to_json()?;
    new_file(out)
        .and_then(|mut file| writeln!(file, "{json}"))
        .map_err(|error| format!("cannot save new formula at {}: {error}", out.display()))?;
    Ok(())
}

fn print_equations(formula: &Formula) -> Result<()> {
    let mut stdout = io::stdout().lock();
    for equation in formula.equations() {
        writeln!(stdout, "{equation}")?;
    }
    Ok(())
}

fn print_report(report: &impl serde::Serialize) -> Result<()> {
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, report)?;
    writeln!(stdout)?;
    Ok(())
}

fn run(command: Command) -> Result<()> {
    match command {
        Command::Smoke => {
            let error = smoke::run()?;
            writeln!(
                io::stdout().lock(),
                "Smoke test passed: maximum relative L2 error {error:.3e}"
            )?;
            Ok(())
        }
        Command::Fit {
            training,
            inputs,
            outputs,
        } => fit_and_save(FormulaSpec::linear(inputs, outputs)?, training),
        Command::Extend {
            model,
            training,
            product,
        } => {
            let mut spec = load_model(&model)?.spec().clone();
            for term in product {
                spec.add_product(&term)?;
            }
            fit_and_save(spec, training)
        }
        Command::Evaluate {
            model,
            data,
            input_format,
            out,
            output_format,
        } => {
            let formula = load_model(&model)?;
            let input_format = Format::resolve(input_format, &data)?;
            let output_format = Format::resolve(output_format, &out)?;
            let predictions = rows(data_reader(&data)?, input_format, formula.spec().inputs())?
                .enumerate()
                .map(|(index, row)| {
                    formula
                        .predict(&row?)
                        .map_err(|error| format!("data row {}: {error}", index + 1).into())
                });
            let writer: Box<dyn Write> = if out == Path::new("-") {
                Box::new(io::stdout().lock())
            } else {
                Box::new(BufWriter::new(new_file(&out).map_err(|error| {
                    format!("cannot create prediction file {}: {error}", out.display())
                })?))
            };
            write_rows(writer, output_format, formula.spec().outputs(), predictions)
        }
        Command::Inspect { model } => print_equations(&load_model(&model)?),
        Command::Discover {
            training,
            inputs,
            outputs,
            validation,
            validation_format,
            max_added,
            target_rmse,
            noise_sigma,
        } => {
            let spec = FormulaSpec::linear(inputs, outputs)?;
            let columns = spec.labeled_columns();
            let read = |path: &Path, format| -> Result<Vec<Vec<f64>>> {
                rows(data_reader(path)?, Format::resolve(format, path)?, &columns)?.collect()
            };
            let train = read(&training.train, training.input_format)?;
            let mut blocks = Vec::new();
            for path in validation {
                if path == Path::new("-") {
                    return Err("validation requires named files".into());
                }
                let block = read(&path, validation_format)?;
                if block == train || blocks.contains(&block) {
                    return Err("training and validation blocks must be separate".into());
                }
                blocks.push(block);
            }
            let (model, report) =
                discovery::discover(spec, &train, &blocks, max_added, &target_rmse, &noise_sigma)?;
            save(&model, &training.out)?;
            print_report(&report)
        }
        Command::Score {
            model,
            data,
            input_format,
        } => {
            let formula = load_model(&model)?;
            let format = Format::resolve(input_format, &data)?;
            let report = learning::score(&formula, data_reader(&data)?, format)
                .map_err(|error| format!("cannot score {}: {error}", data.display()))?;
            print_report(&report)
        }
        Command::Suggest {
            model,
            train,
            input_format,
            validation,
            validation_format,
        } => {
            let formula = load_model(&model)?;
            let train_format = Format::resolve(input_format, &train)?;
            let validation_format = Format::resolve(validation_format, &validation)?;
            let report = learning::suggest(
                formula.spec(),
                BufReader::new(open(&train)?),
                train_format,
                BufReader::new(open(&validation)?),
                validation_format,
            )?;
            print_report(&report)
        }
    }
}

fn main() -> ExitCode {
    let command = Cli::parse().command;
    let label = match &command {
        Command::Smoke => "Smoke test",
        Command::Fit { .. } => "Fit",
        Command::Extend { .. } => "Extend",
        Command::Evaluate { .. } => "Evaluate",
        Command::Inspect { .. } => "Inspect",
        Command::Score { .. } => "Score",
        Command::Suggest { .. } => "Suggest",
        Command::Discover { .. } => "Discover",
    };
    match run(command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{label} failed: {error}");
            ExitCode::FAILURE
        }
    }
}

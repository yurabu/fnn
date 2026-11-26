# Formula Learning

`formula-learning` fits readable formulas to named numeric data. It supports
multiple inputs and outputs and saves models that can predict without the
original training data.

```sh
cargo install --path . --locked
formula-learning --help
formula-learning smoke
```

## Commands

```sh
formula-learning fit --train train.csv --inputs "x,z" --outputs "y1,y2" --out linear.json
formula-learning extend --model linear.json --train train.csv --product "x*z" --product "x*x" --out quadratic.json
formula-learning inspect --model quadratic.json
formula-learning evaluate --model quadratic.json --data holdout.tsv --out predictions.jsonl
```

- **`fit`** learns an intercept and one coefficient per input for each output.
- **`extend`** adds squares or pairwise products. Supply the full training set,
  including historical rows; it refits every coefficient, not just the new ones.
- **`inspect`** prints equations from an existing model.
- **`evaluate`** predicts from the saved model. It writes only predicted output
  columns, in input row order; it does not calculate metrics.
- **`smoke`** checks fitting and replay on an embedded synthetic example. It
  requires no download.

Model snapshots are always versioned JSON. Commands refuse to overwrite output
files. If an error occurs while streaming predictions, discard any partial output.

### Data formats

| Format | Input and prediction layout |
|---|---|
| CSV (`.csv`) | Comma-separated, with a header row |
| TSV (`.tsv`) | Tab-separated, with a header row |
| JSON (`.json`) | Array of objects, e.g. `[{"x":0.5,"z":-2}]` |
| JSON Lines (`.jsonl`, `.ndjson`) | One JSON object per line; blank lines are ignored |

Formats are inferred from file extensions. Use `--input-format` and, for
predictions, `--output-format` to override them. Use `--train -` or `--data -`
for stdin; `evaluate` writes to stdout unless `--out` names a file. Streams
and extensionless paths default to CSV unless a format is specified.

Selected fields must be finite numbers. Extra fields are ignored. Training
requires both input and target fields; prediction only needs the named inputs,
in any order. JSON arrays are loaded as a whole; use CSV, TSV, or JSONL for
streaming input.

## How it works

For each training row the learner evaluates the chosen terms, such as
`[1, x, z, x*z]`, and stacks them into a design matrix. It uses `faer`'s
column-pivoted QR in CPU `f64` to minimize squared prediction error. The
factorization is shared across outputs, but each output gets independent
coefficients. The saved JSON records input names, output names, ordered terms,
and coefficients indexed as `[output][term]`. At prediction time each output
is the dot product of its coefficients with the row's term values.

With `N` rows, `P` terms and `K` outputs, fitting costs roughly
`O(NP² + NPK)` time and `O(N(P+K))` memory; evaluation costs `O(PK)` per
row after parsing. You need at least as many training rows as terms, and
redundant or numerically singular terms are rejected. Terms are selected
manually; there is no automatic feature search, regularization, or GPU backend.
Keep holdout data separate when choosing terms, and shortlist products instead
of expanding every pair. If repeated refits become expensive, profile term
scoring and the solver separately before considering acceleration.

## External benchmarks

No datasets are bundled. Download them separately and keep their attribution
and license with any derived files.

### UCI Energy Efficiency

Download the [official CSV](https://archive.ics.uci.edu/static/public/242/data.csv)
([dataset citation and license](https://doi.org/10.24432/C51307)). Split it by
building geometry (`X1`–`X5`), not by random row. To reproduce the earlier
comparison, put all rows with `X1` equal to `0.64`, `0.74`, or `0.86` in
`energy-holdout.csv` (192 rows) and the rest in `energy-train.csv` (576 rows).
Keep the original headers.

```sh
formula-learning fit --train energy-train.csv --inputs "X1,X3,X4,X5,X7" --outputs "Y1,Y2" --out energy-linear.json
formula-learning extend --model energy-linear.json --train energy-train.csv --product "X5*X7" --product "X7*X7" --out energy-extended.json
formula-learning evaluate --model energy-linear.json --data energy-holdout.csv --out energy-linear-predictions.csv
formula-learning evaluate --model energy-extended.json --data energy-holdout.csv --out energy-extended-predictions.csv
```

Drop redundant `X2` (`X2 = X3 + 2*X4`). Omit categorical codes `X6` and `X8`
unless you encode them first. Compare the prediction rows with the holdout
targets in the same order and report heating and cooling RMSE separately.

### UCI Optical Recognition of Handwritten Digits

Download and extract the [official archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip)
([dataset citation and license](https://doi.org/10.24432/C50P49)). Keep
`optdigits.tra` for training and `optdigits.tes` for testing; the writers
differ between splits. Convert the headerless rows to named CSV columns
`p00` through `p63` plus `label`. Drop training-constant columns (`p00`
and `p39`) from the input list for both splits. For training, encode `label`
as ten targets, `digit0` through `digit9`, with `1` for the true digit and
`0` for the others. Pass the retained pixels to `fit --inputs` and the ten
target names to `fit --outputs`, then run `evaluate` on the test CSV.
Choose the highest score per row and compare the digit with `label`. Scores
are not probabilities.

The same approach applies to [MNIST](https://archive.ics.uci.edu/ml/datasets/mnist):
flatten its images to named columns, keep the official split, and derive
any feature filtering from training data only. For time-series datasets like
[UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), keep a
chronological holdout instead.

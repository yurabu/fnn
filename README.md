# Formula Learning

`formula-learning` fits readable formulas to named numeric data. It supports
multiple inputs and outputs and saves models that can predict without the
original training data.

Start with the [research spec](specs/formula-learning.md) for the question,
the behavior a solution must demonstrate, and how to judge an experiment.
Use this README to run the current implementation.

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
formula-learning score --model quadratic.json --data holdout.tsv
formula-learning suggest --model linear.json --train train.csv --validation validation.csv
```

- **`fit`** learns an intercept and one coefficient per input for each output.
- **`extend`** adds squares or pairwise products. Supply the full training set,
  including historical rows; it refits every coefficient, not just the new ones.
- **`inspect`** prints equations from an existing model.
- **`evaluate`** predicts from the saved model. It writes only predicted output
  columns, in input row order; it does not calculate metrics.
- **`score`** reports row count, RMSE, and MAE per output as JSON on labeled data.
- **`suggest`** reports baseline and candidate validation scores as JSON. It
  refits the starting terms on the training file and never changes the model.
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
redundant or numerically singular terms are rejected. There is no
regularization or GPU backend.

### Choosing terms

`suggest` checks squares and pairwise products one at a time. On training
data, it removes the part of each candidate already explained by the
existing terms, skips redundant candidates, and ranks the rest by how well
they explain the remaining prediction errors. It refits at most five
candidates and recommends the best only if it reduces the sum of normalized
validation RMSEs by at least 1%. It normalizes each output by its training
standard deviation and excludes constant training outputs from selection.
If the baseline's normalized error is effectively zero or no candidate
meets the threshold, the recommendation is `null`.

Use `extend` to accept a suggestion. Give `suggest` a separate validation
set and keep the final test set untouched until you've chosen the model.
For grouped or time-series data, preserve those boundaries in all splits.

### Discovering a small formula

```sh
formula-learning discover --train train.csv --inputs "x,z" --outputs y --validation block1.csv --validation block2.csv --out discovered.json --target-rmse 0.25 --noise-sigma 0.20
formula-learning inspect --model discovered.json
formula-learning score --model discovered.json --data final-test.csv
```

`discover` starts with a linear fit and searches combinations of squares and
pairwise products, not arbitrary functions. At each depth it shortlists up
to five products per parent on training data and retains up to three distinct
formulas for the next depth. `--max-added` caps depth (default 3). The saved
model is fitted only on training rows. Provide at least two separate labeled
validation blocks, split by group or time when appropriate. These are fixed
validation blocks, not rotating cross-validation training folds. Keep them
disjoint from training, each other, and the final test set.

Blocks receive equal weight. Unless the explicit target is reached, a
larger model must reduce mean normalized loss by at least 1%, and its
paired mean improvement must exceed one estimated standard error across
blocks (a simplicity heuristic, not a significance test). Loss is the sum
of per-output RMSEs divided by training standard deviations; constant
training targets are excluded from ranking. The JSON report distinguishes:

- `target_accuracy_reached`: each output met its `--target-rmse` on **every**
  validation block. Give one positive tolerance per output in original units.
- `no_reliable_validation_improvement`: no shortlisted extension cleared
  the selection rule, or no usable candidates remained.
- `search_budget_exhausted`: the maximum number of added terms was reached.

Both `--target-rmse` and `--noise-sigma` are optional comma-separated lists
in output order. Supply sigma from independent measurements, not residuals
of the model being judged. The report counts validation misses beyond three
sigma; it never deletes them or uses this count to accept a model. It also
reports signed mean residuals per block and flags persistent bias when all
block means have the same sign and exceed half their block RMSE in magnitude.
These diagnostics cannot prove a formula is the true function outside the
observed range.

## External benchmarks

No datasets are bundled. Download them separately and keep their attribution
and license with any derived files.

### Visual demos: concrete strength and mercury pressure

#### Concrete: predicting strength for unseen recipes

On **200 held-out measurements**, discovery reduced RMSE from **10.32 to
8.14 MPa** and MAE from **8.00 to 6.16 MPa**. The seven ingredient quantities
define a recipe; all measurements for a recipe stay in the same split.
The upper panels show how the predicted strength changes with age for three
test recipes, chosen by age coverage rather than fit quality. Below, points
on the diagonal are exact predictions.

![Strength versus age for three concrete recipes, followed by actual versus predicted strength for the linear and discovered models.](docs/images/concrete-demo.svg)

Source: [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67),
I.-C. Yeh, UCI Machine Learning Repository (CC BY 4.0).

#### Mercury: a better curve is not necessarily a physical law

Adding `temperature*temperature` reduced test RMSE from **122.49 to
79.83 mm Hg**. The open circles mark the **three held-out temperatures**;
the lower panels show their signed errors on the same scale. This is a
small interpolation example, not evidence that the quadratic extrapolates.

![Mercury pressure versus temperature with linear and quadratic fits, and held-out residuals for both models.](docs/images/pressure-demo.svg)

Source: [R's mercury vapor pressure dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/pressure.html),
via [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/datasets/pressure.csv).

#### Reproduce the figures

After installing the CLI, run the [demo script](examples/visualize.py) with
Python 3 (standard library only). Choose a **new output directory** per run:

```sh
python examples/visualize.py concrete --out target/concrete-demo
python examples/visualize.py pressure --out target/pressure-demo
```

Open `demo.svg` in each output directory. `--cli PATH` selects a local
executable instead of the installed command. The script downloads the source
CSV, writes the train/validation/test splits and both models, and records the
source checksum, selected terms, stop reason, and test scores in `report.json`.
Both curves and test predictions come from the Rust evaluator.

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
unless you encode them first. Use `score` on the holdout to report heating
and cooling RMSE separately.

To reproduce the automatic suggestion example, split `energy-train.csv`
again: reserve the geometries with `X1` equal to `0.69`, `0.79`, or `0.90`
for `energy-validation.csv` (192 rows) and use the other 384 rows for
`energy-search.csv`. The best candidate on this validation split was
`X4*X7`, but its improvement was only 0.35%, so the command recommended
keeping the baseline. After selecting a formula, refit it on all 576
development rows and use `score` on `energy-holdout.csv`. Do not select
terms on the holdout.

```sh
formula-learning fit --train energy-search.csv --inputs "X1,X3,X4,X5,X7" --outputs "Y1,Y2" --out energy-search.json
formula-learning suggest --model energy-search.json --train energy-search.csv --validation energy-validation.csv
formula-learning score --model energy-linear.json --data energy-holdout.csv
```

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

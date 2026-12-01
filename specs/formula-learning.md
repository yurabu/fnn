# Formula learning: research in a nutshell

**Question.** When can a short equation stand in for a table of measurements?
Given rows of named inputs `x` and observed outputs `y`, learn a formula `f`
such that `f(x)` approximates `y` on cases not used to choose the formula.
The same result serves two purposes: it predicts a new output and gives a
reader an explicit representation of the relationship in the data.

For example, `strength = f(ingredients, age)` can be evaluated at several
ages with the ingredients held fixed. The resulting curve represents how the
model expects strength to vary; it does not recover the original measurements
or establish that changing one ingredient causes the predicted change.

## What a solution must demonstrate

| Requirement | Observable acceptance case |
|---|---|
| **Fit.** Learn from named numeric inputs and targets, starting with an affine formula (intercept plus weighted inputs). | For observations from two affine outputs on full-rank inputs, predict both outputs on unseen inputs to numerical precision. |
| **Represent.** Save the relationship, not just its predictions. The saved form must identify the inputs, outputs, terms and coefficients needed to read and evaluate each equation. | Reload the model and predict from input-only rows with the columns reordered. No training rows or target values are needed; predictions follow the supplied row order. |
| **Select.** Consider squares and pairwise products without assuming a larger formula is better. Fit coefficients on training data; choose terms on at least two separate validation blocks for automatic discovery. | On the paired-noise fixture, keep the affine formula for a line but select `x*x` for a quadratic. Both must reach test RMSE `0.125` within `1e-10`, the error due to the fixture's noise. |

The [CLI acceptance tests](../tests/environment.rs) exercise fitting, saved
model replay and selection. Run `cargo test --locked --test environment`.
These requirements concern observable results, not the solver or file format.

## How to judge a research claim

1. State what counts as a new case and separate training, validation and test
   data accordingly. For concrete strength, keep every age measurement for
   one recipe in the same split. For the mercury pressure tutorial, interleave
   temperatures to study interpolation, not extrapolation.
2. Before looking at test results, choose the accuracy needed per output (in
   its original units), or state that the comparison is exploratory. Compare
   the affine baseline and the selected formula on the same untouched cases.
3. Report the equations or saved models, term counts, split rule and sizes,
   and test RMSE and MAE per output. Examine where predictions miss, not just
   their average error. Report no improvement or a missed target as a result.
   The [worked examples](../README.md#visual-demos-concrete-strength-and-mercury-pressure)
   and [figure generator](../examples/visualize.py) show this comparison.

**Open question: is the representation smaller?** Replay alone is not evidence
of compression. To test that claim, keep the input rows fixed and compare the
bytes needed for the observed target columns with those needed for the saved
formula, declaring the encodings and acceptable reconstruction error first.
If exact recovery is claimed, count any stored residuals too. Lossless table
storage and discovery of a physical law are not requirements.

## Changing the project

For a change in behavior, edit the requirement and its acceptance case first,
then add or update the corresponding test and implement the change. For a new
research hypothesis, specify the baseline, split, metric and decision rule
before running the experiment. Keep observed results separate from guarantees.

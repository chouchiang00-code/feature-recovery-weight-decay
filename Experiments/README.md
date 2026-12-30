# Five studies of feature recovery

**When Can Exploration Restore a Feature Suppressed by Weight Decay?**  
Qiang Qiu · Neurocomputing manuscript · Research materials

The experiments here ask how the timing and amount of exploration affect recovery. The data include unsuccessful trajectories, the original depth grid and subsequent checks. The numerical work uses simulated rewards, including for the real handwritten digit images. Recorded Jester ratings belong to the earlier work documented under `Earlier_studies` in the complete research archive.

## Run the studies

Keep the complete v1.1.0 archive together. `run_all.py` copies the two Fig. 8 plotting modules from [Figures/source](../Figures/source/) into a fresh run. The study renderer reads the newly generated `E2_pooled.csv` and `E2_contrasts.csv`. It requires Poppler (`pdftoppm`) for the PNG preview. See the [figure guide](../Figures/README.md) for fonts, versions and the independent comparison of all 56 files, including artwork.

Use Python 3.12 on a 64-bit machine, install `requirements.txt` in a new virtual environment, then run these commands from this directory. Do not disable assertions. The tested environment was CPython 3.12.13 on Windows x64. No GPU or external account is used. After installation, the five studies run offline. Scikit-learn supplies the digit inputs.

```text
python -m pip install -r requirements.txt
python -B -X utf8 run_all.py --check
python -B -X utf8 conditions.py
python -B -X utf8 run_all.py --output ../independent_run --threads 8 --strict
```

The first audit reads the supplied records, integrates independent differential equations and repeats selected training paths. The second check prints the six parameter checks for Theorem 9. The full command copies the code into a **new** directory, generates all 16 raw files, 17 summary CSVs, eight LaTeX table bodies and five vector figures and runs the audit again. The target must not already exist. The strict option compares raw records and table files with the archive byte by byte. Numerical libraries, file formats and versions stored in metadata can change file hashes across platforms. Omit `--strict` to inspect such differences. Renderer and font differences can change the artwork without changing the underlying estimates. Use a short path on Windows.

The driver runs `unknown.py`, `dense.py`, `geometry.py`, `followup.py`, `exchange.py`, `allowance.py`, `analyse.py`, `audit.py`, `paper_tables.py`, `figures.py` and `extra_figures.py`, in that order. To change the design, work on a copy. The single-stage scripts write their own outputs under their current project directory. `common.py` defines the rescaled time, baseline, cap, file formats and thread count. `plotting.py` sets the vector artwork conventions.

## Reading order and provenance

| Study | Unit and comparison | Where to find it |
| --- | --- | --- |
| E1 | 2,048 histories for each of two depths and three reward laws. Fixed and fitted pulse versus the corresponding spread, with no intervention, known-law and score-margin references. | Sections 7 and 9, Fig. 6, Table 5, Fig. S7a,b, Tables S14–S17 |
| E2 | Two fixed splits, two lengths of prior training, two activations and three depths. Each of the 24 settings has 128 shared training streams and five policies. | Section 10.1, Fig. 8, Appendix K, Table S18 |
| E3 | 25 decay values by 31 starts, each with 128 histories. The growth threshold and the finite-deadline crossing threshold answer different questions. | Section 8.3, Fig. 5a,b, Appendix J.2 |
| E4 | Two depths and 1,024 streams per depth, with four weight-decay schedules per stream. Match expected decay conditional on the same state. | Section 8.4, Table 4, Fig. S7c,d |
| E5 | Two to six factors, three step sizes, 512 streams per combination, paired over starting sizes. The outcome is first crossing by time 120. | Section 8.3, Fig. 5c,d, Fig. S6, Table S13 |

`PLAN.md` records the local plan before these five studies. This was not a public preregistration. The earlier studies informed the design. `FOLLOW_UP.md` records two changes prompted by results. The first tests the variance correction on fresh streams. The second extends the two-factor search range after the first grid missed 50% at step size 0.01. `DIAGNOSTIC.md` exchanges complete durations within pairs. `ALLOWANCE.md` divides only the additional time within pairs and repeats the selected example on 4,096 fresh histories. The latter two controls are secondary. They preserve combined expenditure within each pair. They do not impose a fixed cost on each history.

## File and variable guide

The ordered `seed` identifies a training stream within its design. Match rows using the full design key and seed, excluding the policy being compared. Independent pairs use consecutive seeds within a fixed design. The same seed can appear in multiple pilot lengths, intervention arms or initial states. Treating these rows as independent replications will understate or misrepresent uncertainty.

- `d` is the number of product factors. `hidden` is the number of hidden layers of an untied dense network. `world` takes values 0, 1 and 2 for A, B and C. `eta` is the SGD step size, `lam` the decay coefficient and `s0` the common initial factor. `N` counts intervention updates. All deficits and delays use the time scale stated in the corresponding table.
- `first_q` records the first positive favorable score. `first_entry` also requires a negative unfavorable score. A value of −1 denotes no such event by the deadline. `active_deadline` and `active_final` are individual checks. `retained` requires the deadline and every baseline follow-up step. `fraction` is the proportion of those states with both signs correct. E5 stops at first crossing.
- `cost` sums changes in the *scheduled* exploration rate multiplied by the step size. `pulls` counts actual risky choices. `conditional_reward` sums the true conditional means for the chosen actions. `realized_reward` includes reward noise. These outcome columns are for evaluation only.
- `E1_unknown` stores all initial policy outcomes. `E1_informed` records deterministic forecasts. `E1_pilot` and `E1_validation_pilots` store observations available at the pilot endpoint and the forecasts. `status` is 0 for an interior calculation, 1 for no predicted crossing in time, 2 for clipping the upper quantile, 3 for a positive favorable score and 4 for insufficient data. In validation, the clipping flag refers to the adjusted rule. The fitted estimate can be missing under the fallback.
- `E1_validation` compares direct and adjusted durations. `E1_exchange` stores the exchanged whole pulses. `E1_allowance` stores the direct, adjusted and shared total steps and outcomes. The summary column `diff_adj_equal` is adjusted minus shared in probability units. Table S17 reverses the sign and interval endpoints to report the gain from sharing in percentage points.
- `E2_dense` contains 15,360 policy paths. `E2_checks.npz` contains the 51 check times and a `traces` array with the same row order. Its last dimension holds the greedy value divided by the optimum and the half score gap. `value90` is the fraction of checks at or above 0.9. It says nothing about intervening states. `E2_design.json` records the two train/test splits and stream settings.
- `E3_grid` and `E4_clock` include both first entry and retention. `shrink_integral` sums the rescaled coefficients actually applied. `E3_thresholds` and `E5_thresholds` contain the growth and deterministic time-120 thresholds. In E5, grid IDs 0–12 are planned ratios, 13 fixes the initial slope, and 14–24 expand the search at depth two. `E5_midpoints` retains unbracketed estimates as missing and counts unbracketed bootstrap samples.
- Each `artwork/*.json` links the drawing to exact input hashes. PDF is the vector master and PNG is a preview. `tables/tex` supplies the table bodies directly. The readable CSVs retain more precision than the printed tables.

## Interpretation and checks

Use pointwise 95% Wilson intervals for single binary proportions. For contrasts, the resampling unit is a stream or an independent pair for exchanges and shared allowances. The bootstrap uses 4,000 draws. Dense-network streams are resampled within each split and the split means have equal weight. The intervals describe Monte Carlo error conditional on the chosen design. They provide no multiplicity correction or population inference about handwriting or recommendation users. A degenerate empirical contrast is identified explicitly.

`audit.py` checks timing derivatives and covariance against the full factor model, repeats the deterministic crossing checks, recomputes pilot estimates, checks paid budgets and Wilson intervals, reaggregates 783,360 digit checks, verifies independent SGD trajectories and checks the shortcut for skipped safe updates. It also verifies every paired budget in the sharing control and replays all 12,288 fresh policy outcomes with separate factors. `conditions.py` integrates a separate slope equation and evaluates the sufficient inequalities used for the six reward settings.

## Inputs and software

The binary classification inputs are from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository (1998), via `sklearn.datasets.load_digits`. The reward draws are generated locally. The package contains no original Jester rating matrix.

Numerical work uses Python, NumPy, SciPy, pandas, scikit-learn and Numba. Matplotlib generated the new figures directly from computed data. OpenAI Codex assisted with derivations, software, execution, analysis, artwork and manuscript preparation. The article gives the full disclosure. The literature, statistical-analysis and scientific-visualization procedures also used guidance from T. Kassis, V. Agarwal, Y. He, D. Patel and A. M. Brueckner, [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065) (2026).

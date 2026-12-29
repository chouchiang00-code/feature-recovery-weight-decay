# Reproducing the observed-feedback experiments

These programs accompany Sections 9.3, 10.2 and 10.3, Tables 6 and 7, Figs. 7 and 9, Tables S7 and S9–S12, and Fig. S5. All commands below start in the Earlier_studies directory. Use an unmodified copy for verification and a separate working copy to regenerate outputs. No GPU or service account is needed.

## Offline verification

```text
python -B -X utf8 field/verify_tables.py
python -B -X utf8 field/figures.py
```

The first command verifies shapes, costs, the observed-rating shortfall identity, alarm counts, every stored digits qualification mask, 112 paired contrasts and bootstrap intervals, the hidden-change comparisons and the plotted input hashes. It also reports the ranges after omitting each independent unit in turn. It does not need the raw Jester ratings. The second redraws the three vector PDFs using the archived numerical tables. It does not query the gallery at run time.

## Reconstructing the data

Jester Dataset 1 contains anonymous ratings on a scale from −10 to 10. Use the files from [Berkeley](https://goldberg.berkeley.edu/jester-data/) for research under the provider's conditions. Please cite [Goldberg et al. (2001)](https://doi.org/10.1023/A:1011419012209). The contextual-bandit design follows the 32/8 structure of [Riquelme, Tucker and Snoek (2018)](https://openreview.net/forum?id=SyYe6k-CW). We reconstructed the dense table from the original ratings. The historical processed file was unavailable. Do not assume the same byte sequence, item split or user set as that file.

The following two commands retrieve the public archives. Each uses a second Berkeley-hosted copy on GitHub as a fallback. The script checks a fixed SHA-256 digest before reading the spreadsheet. If the archives are already available locally, append a path to the relevant ZIP to each command. The first file determines the columns for both. The raw ZIPs, spreadsheets and local NumPy rating matrices are intentionally excluded from this distribution.

```text
python -B -X utf8 field/get_jester.py
python -B -X utf8 field/get_jester.py --second
```

File 1 has 24,983 rows. Code 99 denotes missing data. The 40 most frequently observed jokes are selected before filtering, with ties broken by increasing ID. Complete rows give matrices of 19,181 × 40 and 18,095 × 40 (file 2). The JSON records contain exact item IDs and digests of little-endian float64 values in row-major order. Fixed items use the last eight sorted IDs for actions. The shuffled analysis randomizes the partition once per run. Every user appears once per run. No unchosen rating enters the learner update. Only the evaluation code can see all candidate rewards on a row. A complete-case evaluation can differ systematically from recommendations to a general population.

## Full run

```text
python -B -X utf8 field/jester.py --workers 4
python -B -X utf8 field/jester.py --second --workers 4
python -B -X utf8 field/digits.py --workers 4
python -B -X utf8 field/digits_followup.py --workers 4
python -B -X utf8 field/unknown.py
python -B -X utf8 field/analyze.py
python -B -X utf8 field/audit_jester.py
python -B -X utf8 field/figures.py
python -B -X utf8 field/verify_tables.py
```

The worker count may be reduced. Use the pinned numerical environment and single-threaded BLAS. Export OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS as 1 before starting. The numerical trajectories are sensitive to library versions and floating-point implementation. Most directly, the archived Jester decisions can be rescored after running just the two data reconstruction commands and then the audit. The audit verifies every recorded return from chosen actions, recomputes neural action masks, tests agreement up to each assigned alarm, independently updates selected full network histories and checks a 768-step LinUCB prefix against direct solves in each design.

## Files and units

* `analysis_plan.md` is a local plan. The original digits outcomes were known when the metric was changed. The other three plan files describe follow-ups. The plans were not publicly preregistered.
* `rule.py` takes completed-step counts as its time variable. The block alarm uses a count threshold of at least 231 out of 256 at 90%. The error alarm uses the first 16 pulls as reference, then disjoint blocks of eight. Alarms affect the following update. A time of −1 means no alarm.
* `actions/<design>_<arm>.npz` holds selected and greedy indices, a timing field, extra scheduled randomization, realized random draws and final norm. Non-neural placeholder arrays have no interpretation beyond the selected actions. The base learner records a shadow trigger for the timing control. A swapped time is the neighbor's baseline trigger. The CSV first_alarm field is −1 for policies that do not use the alarm. All extra_eps values are sums of epsilon increments. A uniform exploratory draw may match the greedy action.
* `digits` and `follow` contain Boolean qualification masks, rows from update 12,000 through 17,000, and 250-update diagnostics. Diagnostic columns in order are norm, half score gap, greedy value ratio, false-negative rate, false-positive rate and cumulative conditional reward. No-change digit runs keep only the alarm times. The error alarm uses absolute training time. The concentration alarm and first qualifying grid time use updates since the change.
* `results/jester_runs.csv` stores a row per run and policy. The tail is the mean after round 12,000. The oracle sees each row's highest rating and best_fixed is the best retrospective constant arm. `jester_curve.csv` stores cumulative selected-rating shortfall. File 2 is always reported separately.
* `results/digits_runs.csv` uses extra_u in unscaled binary pull opportunities. Multiply by 0.02 to get scheduled cost. `digits_followup.csv` keeps the additional streams separate. `transfer.csv` averages the original two batches in the checkpoint records. The 1,024 fresh two-stage pairs are in `checks/holdout_summary.csv` as time_fraction for both clocks.
* `results/unknown_runs.csv` reports cost in rescaled time with step 0.01. The arm named `null` has no signal change. Its scoring fields are blank. With pandas, use `keep_default_na=False, na_values=['']` so that the literal arm name is retained. The hidden change and no-change histories share draws. Outcomes on that control only serve to measure false alarms.
* In summary files, lo and hi are empirical minima and maxima. In `contrasts.csv`, they are the 2.5% and 97.5% percentiles of 20,000 paired bootstrap means. Means subtract the right arm from the left. The digits fraction is on a 0–1 scale. Exchanged-time comparisons use adjacent two-run blocks. Standard errors use sample standard deviations and the number of independent units. No within-trajectory state is treated as an independent replicate.

The fixed, shuffled and second-file Jester designs use 128 independent streams each, seeds 2026122701, 2026122702 and 2026122707. The bootstrap seed is 2026122703 and the latent-change seed is 2026122704. Digits use the two archived protocols, then seeds 2026122705 and 2026122706 for the additional ordered and reversed splits. The latter reuses the same collection.

## Policy identifiers

| Identifier | Intervention |
| --- | --- |
| base | Unchanged exploration and decay |
| monitor, monitor80, monitor98 | One pulse after 90%, 80% or 98% concentration |
| release, pause, both | At the 90% alarm reduce decay persistently, suspend it temporarily, or combine the pulse with a persistent reduction |
| lower, off | Reduce decay to 0.001 or remove it from the start of the intervention window |
| early, late, uniform | Fixed early or late pulse, or extra exploration spread over the window |
| early_low, uniform_low | Corresponding schedules with decay reduced from the change |
| swapped | Exchange times between adjacent independent runs, including non-triggers |
| error, error_release | Pulse or reduce decay at a prediction-error alarm |
| random, linucb | Uniform recommendations and disjoint LinUCB |
| known | Pulse at the known change time in the hidden-change experiment |

In the hidden-change study the name release refers to reduction at the error alarm. The early comparison starts at 5,000 completed updates, the earliest possible change.

## Checking manuscript numbers

Run `python -B -X utf8 field/check_paper.py` to regenerate the numeric rows of Tables 6, 7, S7, S9, S10 and S12 from run records. To compare directly with the extracted manuscript source package, append the path to main.tex followed by the path to supplement.tex. The checker compares every numeric result in the body of those tables, including Monte Carlo standard errors, counts and mean exploration amounts. Use the root-level `check_tables.py` with the same paths for the 15 earlier tables, including the new duration profile in Table S11.


## Vector figures

The entry point figures.py regenerates Figs. 7, 9 and S5 using the plotting functions in ../figures/src/article_feedback.py. It reads the archived tables and digit traces. It needs no Jester rating matrix. See the root README for full provenance and verification commands.

# Earlier studies and plotting sources

**When Can Exploration Restore a Feature Suppressed by Weight Decay?**

Qiang Qiu · Neurocomputing manuscript

This directory preserves the earlier program identifiers. In the revised article, original plot IDs Fig5 and Fig6 appear as Figs. 7 and 9. The original three main tables now appear as Tables 3, 6 and 7. The other four main tables cover notation, the roadmap, decay and fitted pulses. Figure identifiers S1–S5 and table identifiers S1–S12 are unchanged. Run the commands below from this directory.

## Reading order

The article develops the main comparison in Lemma 1 and Theorem 4 and the finite-horizon limit in Theorem 7. The earlier material appears in Appendices A–H, Figs. S1–S5 and Tables S1–S12. This archive contains code, protocols, numerical records and the plotting sources. The old internal numbers in program and data filenames identify experiments and stay constant across revisions.

* Start with [field/README.md](field/README.md) for the Jester contextual bandit, observable alarms, interventions on decay, hidden changes, mean qualifying-state fractions and swapped-time controls. It explains how to reproduce these studies, audit saved actions and reconstruct the public data. Jester rating matrices are not redistributed.
* `paper_v1/code` and `paper_v1/data` hold the original studies. Protocols 10–18 concern feedback through action selection. The earlier fixed-threshold studies 1–9 are retained as historical records only.
* `checks` contains the follow-up studies, complete paired outcomes and stream specifications. Additional samples remain separate from the earlier experiments.
* `figures/src` reads the plotting tables in `figures/derived`, the original data and additional assessment records. The replay outputs are under `validation`. An optional entry point for just the three observed-feedback graphics is `field/figures.py`.
* `SHA256SUMS.txt` records the archived files. Check the untouched copy before regenerating any outputs.

## Quick verification without the raw Jester files

Run the following commands from Earlier_studies. Use a clean Python environment with the versions pinned in requirements.txt. The reference environment is CPython 3.12.14 on Windows x64. Use UTF-8 and keep Python assertions enabled. No network connection is needed after installing dependencies for these commands. The handwritten features come from scikit-learn's copy of the UCI Optical Recognition of Handwritten Digits dataset, attributed to Alpaydin and Kaynak (1998). Its rewards are simulated. Jester uses real observed ratings.

```text
python -B -X utf8 verify_archive.py
python -B -X utf8 paper_v1/code/verify_closed_loop.py
python -B -X utf8 paper_v1/code/check_two_step_example.py
python -B -X utf8 paper_v1/code/exploration_budget.py --test
python -B -X utf8 checks/verify_results.py
python -B -X utf8 field/verify_tables.py
python -B -X utf8 figures/src/draw_article.py
python -B -X utf8 figures/src/check_wait.py
python -B -X utf8 figures/src/verify_plates.py
```

The first command verifies file digests. The next five check the policy records, finite-step example, costs, qualification masks and paired comparisons. The last three check the revised Figs. 1 and 3, reconstruct the other nine earlier figures, independently check the waiting calculation and verify the numerical panels. The course of each run is fixed in this archive. No new histories are drawn by the plotting code. Verify the untouched copy first. Redrawing in another environment may change the rendering hashes.

To check the typeset tables, extract the manuscript source package and supply the actual paths to their TeX files.

```text
python -B -X utf8 check_tables.py ../../Source/main.tex ../../Source/supplement.tex
```

The comparison reads the three earlier article tables and the twelve earlier supplement tables. It checks 710 numerical entries including counts, standard errors, displayed parameter values, and the endpoints of reported intervals. It compares numeric entries after the relevant rounding, including outward rounding of the finite-time certificate. The six-table program in `field/check_paper.py` is called by this checker.

## Recreating the artwork

For the revised Figs. 1 and 3, use the [full rebuild and numerical checks](../Figures/README.md). Their original master paths are kept here so that the figure index, archived scripts and article source ZIPs agree. The first release and its earlier layouts remain [available separately](https://github.com/chouchiang00-code/feature-recovery-weight-decay/releases/tag/v1.0.0). Work on a copy when running the earlier plotting pipeline, which writes local outputs. The reference environment for the other nine earlier drawings uses fontTools 4.67.0.

Use the plot identifiers in the first column below. The plot identifiers refer to the earlier article. With no figure names the command processes all eleven. The optional export requires Poppler (pdftoppm) for Figs. 1 and 3. It writes PDFs, SVGs, PNGs and a provenance JSON file per figure. The Fig. 3 export copies the checked TikZ master. Use the full rebuild command above to recompile it. The 27 numerical tables for the figures are written under `figures/data`. The existing source archive retains older internal filenames for compatibility.

```text
python -B -X utf8 figures/src/draw_article.py --export ../art --dpi 600
python -B -X utf8 figures/src/draw_article.py Fig5 FigS5 --export ../selected
```

| Original plot ID | PDF inside the archive | Source module in `figures/src` | Evidence |
| --- | --- | --- | --- |
| Fig. 1 | figures/final/Threshold.pdf | article_model.py | Signed relative growth and six matched counts |
| Fig. 2 | figures/final/Fig1.pdf | article_model.py | Phase portrait, moving boundary and 121 waiting times |
| Fig. 3 | figures/final/PulseFlow.pdf | draw_flow.py and ../flow/ | Pulse length from a target probability and paired retention |
| Fig. 4 | figures/final/Fig4.pdf | article_model.py | Calibration errors and equal-cost paired gains |
| Fig. 5 | field/results/Alarm.pdf | article_protocol.py and article_feedback.py | Hidden change, alarm assignment and follow-up |
| Fig. 6 | field/results/Field.pdf | article_feedback.py | 30 paired rating contrasts and learning curves |
| Fig. S1 | figures/final/Fig2.pdf | article_checks.py | Tanh width and conditional-mean decay controls |
| Fig. S2 | figures/final/Fig3.pdf | article_checks.py | First-entry distributions and deadline performance |
| Fig. S3 | figures/final/Fig5.pdf | article_checks.py | Training cutoff and nested deadline errors |
| Fig. S4 | figures/final/Fig6.pdf | article_checks.py | Assessment frequency and time origin |
| Fig. S5 | field/results/Trajectories.pdf | article_feedback.py | Digits learning curves and duration profiles |

## Figure design and provenance

[AgentFigureGallery](https://github.com/Dsadd4/AgentFigureGallery) (local revision 167a76a9a07dec5c1942b4c77f3c474225221c04) provided layout references for the redesigned plates. The multi-panel examples informed linked comparisons, the benchmark plots informed row-aligned estimates with uncertainty, the line plots informed shared scales, and the heat maps informed numerical error matrices. Each panel is plotted from the study’s records or deterministic equations. No reference artwork, preference files or third-party notebook code are distributed. The gallery is not required to reproduce the figures.

| Reference IDs | Source repository |
| --- | --- |
| LINE-9FB961AD83 | [BiyuHeLab/NatCommun_Levinson2021](https://github.com/BiyuHeLab/NatCommun_Levinson2021) |
| MULTI-2DCCE28D70, MULTI-D55F9088E9 | [KULL-Centre/AF2chi](https://github.com/KULL-Centre/AF2chi) |
| HEAT-00F398D0DA | [YeoLab/singlecell_pnm](https://github.com/YeoLab/singlecell_pnm) |
| HEAT-2BEFC736E2 | [YongxinLiu/MicrobiomeStatPlot](https://github.com/YongxinLiu/MicrobiomeStatPlot) |
| BENCH-97D9AF11EF, BENCH-F72491922E, LINE-0CE0F034E8, LINE-CEB0556031 | [berenslab/mini-atlas](https://github.com/berenslab/mini-atlas) |
| HEAT-E31F01F413 | [emanuelemassaro/LST_exposure](https://github.com/emanuelemassaro/LST_exposure) |
| BENCH-FEA01A89E7 | [goodfire-ai/evee-manuscript](https://github.com/goodfire-ai/evee-manuscript) |

For the original v1.0.0 Fig. 3, we studied the layout of [Stutz et al., Learning Optimal Conformal Classifiers, Fig. 1 (ICLR 2022)](https://arxiv.org/pdf/2110.09192#page=2). The layout separates the forward computation from a secondary path and places an example alongside the method. The two branches in that version indicate distinct negative outcomes. They do not represent a gradient or a sample split. The aligned time bars were informed by AgentFigureGallery reference MULTI-916600B5C7 from [captainbioinfo/AI_and_Biotech_Project](https://github.com/captainbioinfo/AI_and_Biotech_Project). All equations, results and graphic elements in Fig. 3 are specific to this study.

The gallery IDs above document the earlier design study. The present figures also draw on the diagnostic comparisons in [Nikishin et al.](https://proceedings.mlr.press/v162/nikishin22a.html), [Sokar et al.](https://proceedings.mlr.press/v202/sokar23a.html) and [Lyle et al.](https://proceedings.mlr.press/v274/lyle25a.html). The duration profile adapts a statistical display from [Agarwal et al.](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) to a single task. Intervals on that profile are pointwise Wilson intervals over training histories.

The records in `figures/review/checks/*_canvas.json` and `field/results/{Alarm,Field,Trajectories}.json` give the printed identifier, an image description, input and numerical-export digests, and checks of all visible text boxes at article width. Most reference plots use Arial with DejaVu Sans for mathematical symbols and as a fallback. Fig. 1 uses Arial and STIX, and Fig. 3 uses Arial and Latin Modern. Inspect rendering when changing fonts. `article_style.py` sets dimensions, line styles and export options. `draw_revision.py` accepts the legacy internal stems in the second column. The older standalone plotting modules are retained for historical reproducibility only.

* Fig. 1 solves the smaller positive cap root numerically. A balanced depth-three factor obeys a relative growth rate of `u*s*(1.5-s**3)-0.0085`. Retention includes the deadline and 5,000 subsequent states. The plotted cost is rescaled by the step size.
* Fig. 2 evaluates 121 integer waits from 0 to 120. The original pulse ends at first contact. Applying that pulse after a wait gives the score deficit in panel c. Extending the pulse to contact gives the cost in d. A separate integration of the original three-dimensional dynamics checks this calculation.
* Fig. 3 follows the balanced two-factor case at step size 0.01. All three rows share 768 histories. Each row checks both decisions at the deadline and over 500 further updates. The hatching denotes assessment at the baseline rate. The observed percentages are finite-step results, and the normal approximation is asymptotic.
* Fig. 4 shows 36 target-setting combinations and 16 pulse-minus-uniform differences at the 90% target. The Wilson endpoints are shifted by the target. Paired SEs use discordant outcomes within each history. The six unequal-unit cases are numerical extrapolations.
* Fig. 5 assigns neighboring histories each other's pulse starts, including absence of a trigger. Panel a displays the first adjacent pair. In each condition 4,089 starts contribute to b–d and all 4,096 histories enter e. Differences use 2,048 independent pairs. Histograms share a square-root count scale, 250-update bins and inclusive last edges. Lag equals assigned start minus actual change.
* Fig. 6 uses 128 runs per design, or 64 two-run blocks when exchanging times. Paired percentile bootstrap intervals use 20,000 draws. The cumulative shortfall of unchanged training minus the shortfall of the comparator, divided by the number of users seen, is the running gain per user.
* Fig. S1 distinguishes stationary signs from finite-window retention. Panel c counts errors per 10,000 states. Fig. S2 uses the inverse empirical CDF and checks both sides of each jump, including ties. Fig. S3 separates 6 independent midpoint checks from 24 groups assessed at 4 nested deadlines each.
* Fig. S4 pools two batches for each original task in panels a and b. Panel c shows the second batch minus the first. Panel d draws on 1,024 independent new pairs. Passing at least 99% of follow-up allows 50 failures in 5,001 states.
* Fig. S5 uses snapshots every 250 updates in panels a–d. Panels e and f use all 5,001 states per history. The survival function includes ties, so its value at 100% equals uninterrupted success and its integral equals the mean qualifying fraction. The twelve-policy quartiles in Table S11 use linear interpolation. The bundled CSV files include both sets of estimates.

## Original experiments and checks

Perform regeneration in a working copy. The simulations can take appreciably longer than verification. The two original reproduction drivers run in temporary directories. Other generation programs write tables under their own project tree.

```text
python -B -X utf8 paper_v1/code/reproduce_closed_loop.py
python -B -X utf8 paper_v1/code/reproduce_benchmark.py
```

The original records for Experiments 1–8 store the versions used when first generated. The benchmark driver compares numerical content separately from platform and elapsed-time metadata. Exact file comparisons can be sensitive to library versions, numerical backends and line endings.

For a fresh rebuild of the plotting inputs, run the following programs in order. The first three recreate benchmark and auxiliary records. They can be skipped when the supplied `validation` tables are used. The subsequent programs check the intermediate data and regenerate the plotted tables. Figure S4 uses the expanded checks directly.

```text
python -B -X utf8 figures/src/replay.py
python -B -X utf8 figures/src/recheck_controls.py
python -B -X utf8 figures/src/extensions.py
python -B -X utf8 figures/src/compute.py
python -B -X utf8 figures/src/policy_data.py
python -B -X utf8 figures/src/draw_article.py
```

## Follow-up experiments

The following sequence regenerates the additional results in place. Keep the default seeds, stream order and batch sizes. Paired schedules share exogenous random draws within a history. The computational unit for each paired comparison is the history.

```text
python -B -X utf8 checks/geometry_checks.py
python -B -X utf8 checks/decay_controls.py
python -B -X utf8 checks/checkpoint_audit.py
python -B -X utf8 checks/stage_audit.py
python -B -X utf8 checks/holdout_branch.py
python -B -X utf8 checks/aggregate_audit.py
python -B -X utf8 checks/adaptive_crossing.py
python -B -X utf8 checks/critical_slack.py
python -B -X utf8 checks/critical_midpoint.py
python -B -X utf8 checks/verify_results.py
python -B -X utf8 figures/src/draw_article.py
```

| Result | Records | Interpretation |
| --- | --- | --- |
| Geometry and threshold examples | `witnesses.json`, `product_hessian.csv`, `width_face.csv` | Theorem 2 at equality, moving boundary, parity, non-entry and switching faces |
| Decay | `decay_pairs.csv`, `decay_summary.csv` | Four rules at two widths. Each conditional-mean pair shares a penalty level at a given state |
| Figure S4(a–c), Table S8 | `checkpoint_pairs.csv`, `checkpoint_summary.csv` | Batch 0 is primary and batch 1 is the independent repeat. Each uses the original task and digit split |
| Figure S4(d) | `holdout_plan.json`, `holdout_pairs.csv`, `holdout_summary.csv`, `holdout_missed.csv` | Additional 1,024 pairs in eight substreams. The local plan followed the first two batches. The primary contrast uses all 5,001 states from the common deadline |
| Error location | `stage_policies.csv`, `stage_breakdown.csv`, `stage_summary.csv` | Exact returns for 16 deterministic policies and failures between scheduled checks |
| Transverse calibration | `calibration.csv`, `transverse_scales.csv`, `transverse_summary.csv` | Original settings and the independent 16-setting adaptive comparison. The latter uses 4,096 histories per setting |
| Nested deadlines | `nested_errors.csv`, `nested_reference.csv` | Four deadlines share each path. The reference uses multinomial counts from the limiting probabilities |
| Critical experiments | `slack_summary.csv`, `midpoint_summary.csv` and corresponding path tables | Eight initial paired settings and six independent 50% settings. The larger-ceiling arm can spend through the deadline |
| Historical fixed-threshold study | `figures/derived/schedules.csv`, `validation/replay/schedule_runs.csv` | Sample standard deviations use the unrounded values with denominator n−1. At nominal budget 75 the uniform group gives 87.48884585698251 |

## Conventions

At regular crossings the controller pays for the selected exploration rate on every history. Rescaled cost equals step size times nominal extra opportunities. A hit occurs on first strict entry. Retention in the binary controlled experiments checks both signs through the complete follow-up. The simulated transfer tasks evaluate greedy expected return on the task distribution. Scheduled checks and per-update checks span the same 5,000-update interval. For the two-stage task the deadline clock begins at episode 32,000 after the change. The withdrawal clock begins at episode 8,000 or 32,000 for the early and late pulse, respectively. Each contrast in Figure S4(d) is late minus early. Paired SE uses the sample standard deviation of the differences divided by the square root of the number of pairs.

## Software and assistance

The reference environment uses NumPy, SciPy, scikit-learn, pandas, Matplotlib and Pillow. The programs retain their original seed and protocol identifiers. OpenAI Codex assisted with simulation implementation, analysis and figure preparation. OpenAI image generation assisted the layout studies for Figs. 3 and 5a. The diagrams were drawn from the equations and saved records with TikZ and Matplotlib, respectively. They contain no generated bitmap. The statistical checks and rendering review also used the statistical analysis and scientific visualization resources in the following software library.

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065).
## Rebuilding the worked example in Fig. 3

Run `python -B -X utf8 figures/src/draw_article.py Fig3` from this directory for a numerical check without TeX. The script checks the first zero of the maximum-rate path, the covariance and the three target probabilities against the saved paired histories. It verifies the input and vector hashes. The model and outcomes come from `paper_v1/data/closed_loop/frontier_protocol.json`, `frontier_summary.csv` and `frontier_runs.csv`.

For an independent typeset copy run `python -B -X utf8 figures/src/draw_flow.py --typeset ../../pulse_rebuild` using the environment for the revised figures. The [TikZ source](../Figures/source/pulse.tex) reads [macros](../Figures/source/pulse_data.tex) calculated by [pulse.py](../Figures/source/pulse.py). The local copies `figures/flow/PulseFlow.tex` and `figures/flow/pulse_data.tex` contain the same geometry and values. The four historical programs `layout_flow.py`, `typeset.py`, `editable.py` and `measure_flow.py` describe the v1.0.0 layout only. Use that tagged copy to work with them.

A numerical search that has yet to find a zero does not establish that contact is impossible. The negative branch in panel a applies only if the deterministic contact time is infinite.

## Rebuilding the procedure in Fig. 5a

Run the following from the extracted directory. Omit ``--zh`` to export only the English copy. The optional Chinese typesetting uses Microsoft YaHei. The final command writes editable flat OpenDocument drawings for LibreOffice Draw, with no external images.

```sh
python -B -X utf8 figures/src/article_protocol.py --export ../flow --zh
python -B -X utf8 figures/src/protocol_draw.py --export ../flow --zh
```

The plotted example is runs 0 and 1 in ``field/results/unknown_runs.csv``, in index order. An alarm uses only the prediction errors for actually selected risky actions. See ``ErrorAlarm.add`` in ``field/rule.py`` and the start-time assignment in ``field/unknown.py``. The cut-off counts all updates. Times are the number of completed updates at the boundary. A pulse assigned to time 6,265 starts on update 6,266.

In the paired comparison, history i receives the start of i XOR 1, including the no-start code −1. Both change times stay fixed. The script checks assignments and costs for all 2,048 pairs and maps the window 5,000 to 9,000 to equal lengths on both sides. The short colored lines connect each change and its assigned pulse start. They do not show the 3,000-update pulse duration.

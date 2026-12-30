# Feature recovery under weight decay

**When Can Exploration Restore a Feature Suppressed by Weight Decay?**

Qiang Qiu, [release v1.1.0](https://github.com/chouchiang00-code/feature-recovery-weight-decay/releases/tag/v1.1.0)

The experiments ask when a temporary increase in exploration can restore a predictive feature after weight decay has weakened it. The programs compare schedules under a common cost, test what happens when rewards must be estimated and examine whether the predictions transfer to dense networks and recorded ratings.

## Revised figures

[View the drawings and reproduction commands](Figures/README.md) for Figs. [1](Figures/Fig1.pdf), [3](Figures/Fig3.pdf) and [8](Figures/Fig8.pdf). The release includes vector PDF and SVG files, 600 dpi PNGs, the Python and TikZ sources and a numerical audit. All run-level data, summary tables and the other 13 figure PDFs are unchanged from [v1.0.0](https://github.com/chouchiang00-code/feature-recovery-weight-decay/releases/tag/v1.0.0). The earlier release remains available for comparison.

## Start with a result

| Question | Code and records | Article |
| --- | --- | --- |
| How much extra time does a noisy reward estimate require? | [Pilot and validation results](Experiments/tables/E1_validation.csv), [sharing controls](Experiments/tables/E1_allowance.csv) | Fig. 6 and Tables S14–S17 |
| Does an early pulse help a dense network? | [Pooled results](Experiments/tables/E2_pooled.csv), [paired comparisons](Experiments/tables/E2_contrasts.csv) | Fig. 8 and Table S18 |
| When is growth too slow to reach the decision boundary? | [Grid](Experiments/tables/E3_rates.csv) and [depth comparison](Experiments/tables/E5_midpoints.csv) | Figs. 5 and S6 |
| Does it matter which updates apply decay? | [Decay schedules](Experiments/tables/E4_rates.csv) | Table 4 and Fig. S7 |
| Can reducing decay outperform a pulse on recorded ratings? | [Jester summaries](Earlier_studies/field/results/jester_summary.csv) and [input reconstruction](Earlier_studies/field/README.md) | Fig. 9 and Table 7 |

Download the [release ZIP](https://github.com/chouchiang00-code/feature-recovery-weight-decay/releases/download/v1.1.0/Research_archive_v1.1.0.zip) or clone this repository. Use [RECORDS.csv](RECORDS.csv) to identify variables and array dimensions, [FIGURES.csv](FIGURES.csv) for the figure map, and [DATA_SOURCES.md](DATA_SOURCES.md) for provenance and data access. The archive contains experimental results and code. The article and its supplementary manuscript are distributed separately.

## Contents

- [Experiments](Experiments/README.md) contains the five new studies and subsequent controls. This includes run-level outcomes, an analysis plan and its amendments, eight typeset table bodies and five new vector drawings.
- [Earlier studies](Earlier_studies/README.md) contains the preceding simulations and offline studies, including the inputs and code for 11 figures and 15 tables. Original numerical records and program identifiers are preserved. The documentation, table selection in the checker and checksums have been updated for the expanded article.
- [Verification](Verification/) contains independent numerical checks, the six E1 condition checks and the manifest of the independently repeated five-study run. Every path in `replication_sha256.txt` is relative to `Experiments`.
- The archive omits the original Jester rating matrices. See the [reconstruction procedure](Earlier_studies/field/README.md) for the dataset access point, item selection, exclusions and checks. The digit features are provided through scikit-learn. All reward outcomes on the digit task are simulated.

## Verify before regenerating

From the extracted archive root, use Python 3.12 with assertions enabled. Use `Experiments/requirements.txt` for the five studies or `Figures/requirements.txt` for the studies and PDF checks. Install them in an isolated environment. Complete reruns use Poppler for the new Fig. 8 preview. The [figure guide](Figures/README.md) includes rendering dependencies and separate version pins for the earlier graphics. Rebuilding the external Jester input from the downloaded XLS files additionally requires `xlrd==2.0.2`.

```text
python -B verify_archive.py
python -B -X utf8 Experiments/run_all.py --check
python -B -X utf8 Experiments/conditions.py
python -B -X utf8 Earlier_studies/figures/src/check_wait.py
python -B -X utf8 Earlier_studies/figures/src/verify_plates.py
```

The checks above are independent of the manuscript. If you also have the two source ZIPs provided to the journal, run the following command with their actual paths.

```text
python -B -X utf8 verify_paper.py ../Manuscript_LaTeX.zip ../Supplementary_LaTeX.zip
```

This optional check compares 23 numerical tables with their source records or generated rows, checks the two reading aids against the section structure and matches all 16 figures to the archived masters and checks the versioned citation in both source packages. To regenerate the five new studies in a fresh location run

```text
python -B -X utf8 Experiments/run_all.py --output ../new_results --threads 8 --strict
```

The individual READMEs describe the script order, estimands, inputs, historical checks and version information. The repeated runs check computational reproducibility on the same machine. They are separate from the fresh random streams used to assess selected predictions.

## Figure and table numbering

| Current item | Directory and identifier |
| --- | --- |
| Figs. 1–4, 7, 9 | `Earlier_studies` with plot identifiers Fig1–Fig4, Fig5 and Fig6 respectively |
| Figs. S1–S5 | `Earlier_studies` with the corresponding S identifier |
| Figs. 5, 6, 8, S6, S7 | `Experiments/artwork` with the current number |
| Tables 1 and 2 | Editable notation guide and experimental roadmap in `main.tex`. `check_all.py` validates their structure and the ten linked subsections. |
| Tables 3, 6, 7 and S1–S12 | `Earlier_studies/check_tables.py` and `Earlier_studies/field/check_paper.py` |
| Tables 4, 5 and S13–S18 | `Experiments/paper_tables.py` and `Experiments/tables/tex` |

The original program identifiers can differ from the PDF filenames inside the earlier archive. Follow the map in its README. In the manuscript source package, every PDF uses its current printed number.

## Interpretation

Appendices A–E and I contain the theoretical arguments. Appendices F–H document the earlier studies and J–K document E1–E5. These experiments distinguish first crossing, strict retention, the fraction of evaluation checks passed, and mean selected rating. Their numerical values are not interchangeable. The sharing control in Table S17 matches the total cost of two histories and uses both pilots. It is a diagnostic of where the additional time goes. It cannot be implemented using one isolated learner's observations.


## Citation and reuse

Use [CITATION.cff](CITATION.cff) for the software citation. The original code is available under the [MIT License](LICENSE). Qiang Qiu's original experimental results are available under [CC BY 4.0](LICENSE-DATA.md). Third-party data and package licenses are separate. The original Jester matrices and digit dataset are excluded.

The manuscript numbers Fig. 7a as the alarm diagram. The earlier plotting pipeline calls this diagram Fig. 5a. The [figure index](FIGURES.csv) uses the current numbers and points to the matching masters, including the revised drawings at the original paths.

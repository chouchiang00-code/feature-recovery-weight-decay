# Figures 1, 3 and 8

The v1.1.0 release contains the three revised figures used in the article. The [previous release](https://github.com/chouchiang00-code/feature-recovery-weight-decay/releases/tag/v1.0.0) preserves the first layouts and code. The measured outcomes and estimands are unchanged. The [index](../FIGURES.csv) maps all nine main and seven supplementary figures to the files used by the experiment pipelines.

| Article | What to look for | Master and exports | Drawing code |
| --- | --- | --- | --- |
| Fig. 1 | A safe action gives no correction. The threshold at 0.05667 marks zero local growth at the cap. Only the early pulse from 0.12 retained both decisions in all 512 histories. | [PDF](Fig1.pdf) · [SVG](Fig1.svg) · [PNG](Fig1.png) | [mechanism.py](source/mechanism.py) |
| Fig. 3 | Read the conditions before using the normal quantile. At 90% the formula gives 2,027 updates. The observed retention was 684/768 (89.06%). | [PDF](Fig3.pdf) · [SVG](Fig3.svg) · [PNG](Fig3.png) | [pulse.py](source/pulse.py) · [pulse.tex](source/pulse.tex) · [generated macros](source/pulse_data.tex) |
| Fig. 8 | Each row aligns five means with a paired contrast. At 5,000 updates, early exploration gained 59.70 percentage points over uniform for two ReLU layers. Open symbols mark 256 paired ties. | [PDF](Fig8.pdf) · [SVG](Fig8.svg) · [PNG](Fig8.png) | [networks.py](source/networks.py) · [study entry point](../Experiments/figures.py) |

The PDFs contain embedded fonts. The SVGs for Figs. 1 and 3 preserve letters as paths. Edit labels in the source files. Fig. 8 retains text in the SVG. The PNGs are 600 dpi previews. See also the [text alternatives](source/alt_text.txt), [shared style](source/layout.py), [plot data](source/data/), [input hashes](source/data/inputs.json) and [version comparison](source/revision.json).

## Rebuild the three revised figures

Run the commands from the root of the complete repository or extracted research archive. Use Python 3.12 with assertions enabled. Choose a new directory for each output. The verification of existing PDFs requires no TeX installation.

```text
python -m pip install -r Figures/requirements.txt
python -B -X utf8 Figures/source/verify.py Figures Figures/source/data
python -B -X utf8 Figures/source/redraw.py ../redrawn --bootstrap --verify --strict
```

The reference environment used CPython 3.12.13 on Windows x64, the versions in [requirements.txt](requirements.txt), Arial, XeLaTeX (MiKTeX 26.5 with standalone, TikZ, fontspec, Latin Modern and AMS packages), and Poppler 26.11.0 (`pdftoppm` and `pdftocairo` on PATH). Arial is omitted from this repository. The fallback font changes text metrics. For byte comparisons match the fonts and software, and leave `SOURCE_DATE_EPOCH` unset or at `1798502400`. Omit `--strict` to examine rendering differences on another platform. Use `--dpi 0` to skip PNG output.

- `--bootstrap` runs [extract.py](source/extract.py) in a temporary directory. It checks the archived trajectories, recomputes the covariance ODE and replays the stratified bootstrap in the original sampling order. The exported tables and source fingerprints must agree with the supplied inputs. Without this option the renderer uses the included plot data.
- `--verify` reads the PDF drawing objects, checks plotted values and label positions, and checks the pulse and follow-up boundaries. `--strict` compares each generated PDF, SVG and PNG against its released counterpart. Generated files and audit records stay in the new directory.
- For Fig. 1 the 504 input rows have 503 distinct horizontal positions because 0.12 appears twice. The zero of the growth curve is separate from the decision boundary. The six counts each summarize 512 histories.
- In Fig. 3 the normal density is analytic. The three rows use the same 768 histories. Each outcome requires a correct decision at the deadline and 500 subsequent updates. The shaded probability and empirical proportion answer different questions.
- In Fig. 8 each of 60 means averages 51 checks over 128 histories in each of two fixed splits. The 12 early-minus-uniform contrasts use unrounded observations. For example, 93.5892% minus 33.8848% rounds to 59.70 points. Subtracting the two printed percentages can give 59.71. Pointwise 95% intervals use 4,000 paired bootstrap resamples stratified by split. Three rows have all observed paired differences equal to zero. The open symbols describe those observations only.

## Compare every regenerated PDF and all five studies

First run the three-figure command above. In the same Python environment run the following command. The new study directory receives the plotter and shared style but no cached data for Fig. 8.

```text
python -B -X utf8 Experiments/run_all.py --output ../studies --threads 8 --strict
```

For the remaining nine earlier figures, use a **separate** environment with CPython 3.12.14, Arial and [Earlier_studies/requirements.txt](../Earlier_studies/requirements.txt), including fontTools 4.67.0. A newer fontTools release can change PDF subset sizes even when the rendered pages agree. Make a working copy of the entire archive first, because the earlier renderer also writes intermediate files in that copy. Run this command from the root of the working copy, using a separate destination. The legacy identifiers Fig5 and Fig6 correspond to article Figs. 7 and 9.

```text
python -m pip install -r Earlier_studies/requirements.txt
python -B -X utf8 Earlier_studies/figures/src/draw_article.py Fig2 Fig4 Fig5 Fig6 FigS1 FigS2 FigS3 FigS4 FigS5 --export ../earlier --dpi 600
```

From the untouched reference archive, supply the actual paths to the three output directories. This read-only comparison checks 56 study files, the revised drawings and TeX inputs, and all 16 article PDFs. It uses the standard library.

```text
python -B Verification/verify_rebuild.py --studies ../studies --redraw ../redrawn --earlier ../earlier
```

## Layout references and attribution

The arrangements draw on [Schrittwieser et al., Fig. 1](https://arxiv.org/pdf/1911.08265#page=3) for the mechanism beside the outcomes, [Angelopoulos and Bates, Fig. 2](https://arxiv.org/pdf/2107.07511#page=4) and [Guo et al., Fig. 1](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf#page=1) for the quantile and calibration comparison, and [Chen et al., Fig. 5](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf#page=4) and [Agarwal et al., Fig. 9](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf#page=8) for the annotated grid and aligned intervals. All displayed curves, counts and contrasts come from this study. See [data provenance](../DATA_SOURCES.md) for the underlying inputs and assistance disclosure. The original code uses the [MIT license](../LICENSE). The original results and derived plots use [CC BY 4.0](../LICENSE-DATA.md).

# Data sources and reuse

This archive accompanies *When Can Exploration Restore a Feature Suppressed by Weight Decay?* by Qiang Qiu. It includes the experiment code, numerical outputs, seeds, checks and plotting inputs. Use the records from the same study when comparing estimators. Definitions of success differ across experiments.

## Simulations and handwritten digits

The product models simulate the contexts, action choices and potential rewards. The dense-network experiments use features from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, 1998. The [UCI record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as the dataset license. The code loads the digit data through scikit-learn. It selects classes and constructs the experimental splits and learning inputs as described in Supplementary Appendices G, H and K. The learner receives simulated rewards. The archive does not include a separate copy of the original digit dataset.

## Recorded ratings

The recommendation analysis uses [Berkeley Jester Dataset 1](https://goldberg.berkeley.edu/jester-data/), files 1 and 2. Berkeley makes the data available for research with acknowledgment. Cite K. Goldberg, T. Roeder, D. Gupta and C. Perkins, [Eigentaste: A Constant Time Collaborative Filtering Algorithm](https://doi.org/10.1023/A:1011419012209), *Information Retrieval* 4 (2001), 133–151.

Obtain the original inputs from the provider under its terms. The archive excludes the download ZIP files, spreadsheets and reconstructed user-by-item rating matrices. The [reconstruction guide](Earlier_studies/field/README.md) describes how to obtain and verify the two input files. The item set is chosen from file 1 and carried over to file 2. The analysis keeps rows complete on the chosen items. See `Earlier_studies/field/source.json` and `source2.json` for item IDs, row counts and digests.

The files in `Earlier_studies/field/actions/` contain simulated action indices, greedy choices and run diagnostics. They do not contain the original rating matrix. The rating summaries and contrasts in `Earlier_studies/field/results/` describe the selected runs. Each run is an independent simulation stream conditional on a fixed input table. It is not an independent sample of users.

## Scope and provenance

- The experiment plans, revisions and follow-up checks are identified in [Experiments/README.md](Experiments/README.md). Keep the original design and the follow-up streams distinct.
- [RECORDS.csv](RECORDS.csv) lists the relative path, file size, checksum and contents of each original payload file. For CSV files it gives the number of records and the column names. For NumPy archives it gives array keys, shapes and data types. [FIGURES.csv](FIGURES.csv) maps final figure numbers to the source files and their provenance records.
- The experiment directories identify package versions and seeds. OpenAI Codex assisted with code, study design, execution, analysis and drawing scripts. OpenAI image generation was used for layout sketches for Fig. 3 and Fig. 7a. The final drawings use TikZ and Matplotlib. Data plots derive from numerical records. The article describes the use of AI tools.
- The research materials do not grant additional rights to third-party data, software or cited publications. For each external resource, consult the provider and credit the original creators.

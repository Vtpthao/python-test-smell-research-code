# Python Multi-Label Test Smell Detection

Source-free research artifacts accompanying **Construction of a Multi-Label
Test Smell Dataset and Cross-Project Evaluation of Detection Methods for
Python Test Code**, submitted to FJCAI 2027.

The study builds a four-label Python test-smell research-reference dataset,
documents its label provenance and quality-control limitations, and compares
lexical, structural, pretrained and hybrid representations under a common
cross-project evaluation. It investigates both overall performance and the
particularly difficult Eager Test label.

## Dataset and labels

The [source-free metadata projection](dataset/final/python_4label_test_smell_metadata_v2.csv)
contains 14,755 test methods from eight open-source projects, primarily
unittest-style tests. Ten unresolved Eager Test cases were excluded from the
14,765-method canonical population. The projection preserves sample order,
IDs, projects and labels; it omits `source_code`. Its checksum and schema are
recorded in [metadata_contract.json](configs/metadata_contract.json). The
original source-bearing experimental dataset has SHA-256
`ad1d9cd262f11b6ba29287e791c4cdd1be3d8dd3bbb36b949821b8bd807448da`
and is not distributed here.

| Project | Methods | AR | CTL | MNT | ET |
|---|---:|---:|---:|---:|---:|
| chainer | 3185 | 547 | 337 | 233 | 207 |
| clusterfuzz | 1750 | 634 | 110 | 345 | 85 |
| grimoirelab-perceval | 1012 | 618 | 423 | 357 | 40 |
| numba | 6238 | 1597 | 2207 | 568 | 616 |
| pika | 78 | 35 | 7 | 28 | 7 |
| psutil | 703 | 334 | 270 | 2 | 73 |
| pyftpdlib | 198 | 56 | 42 | 0 | 20 |
| python-driver | 1591 | 754 | 377 | 311 | 232 |
| **Total** | **14755** | **4575** | **3773** | **1844** | **1280** |

- **Assertion Roulette (AR):** multiple supported assertions without
  descriptive failure messages.
- **Conditional Test Logic (CTL):** selected conditional or iterative
  constructs within a test.
- **Magic Number Test (MNT):** numeric literals in recognized assertion
  contexts under the implemented rules.
- **Eager Test (ET):** a test verifies two or more distinct production
  behaviors or responsibilities. Multiple calls or assertions alone are not
  sufficient. Setup, fixtures, mocks, patches, assertion helpers and repeated
  calls for the same behavior are not by themselves evidence of independent
  production behaviors. Candidate cases require contextual assessment.

The four labels are not mutually exclusive: 7,318 methods have no positive
label and 2,984 have at least two. AR, CTL and MNT are deterministic static
silver references; ET is a separate assistant-semantic V2 reference. The
provenance field identifies the reference lineage, **not an individual
human-review status**. See [label provenance and review scope](docs/label_provenance.md).

## Labeling and quality control

The paper describes deterministic AR/CTL/MNT rules, comparisons with PyNose
for selected static labels, and separate ET screening and contextual
assessment. It reports human involvement in 2,752 uncertain ET cases, including
737 difficult cases supported by AI-assisted analysis; it also reports 48
detector-disagreement cases and a separately selected random sample of 500
that did not overlap the 2,752 ET cases. The total of 3,300 counts review
cases, not necessarily distinct methods.

The paper describes human responsibility for final ET decisions. The
historical freeze identifies an assistant-semantic ET reference; this
designation alone does not establish AI use or human-review status for an
individual method. The available records do not independently establish a
final human decision for each method or fully reconcile the scope of AI
assistance. Complete method-level review records and paired detector outputs
are not included; review cohorts, detector agreement and population-wide
expert accuracy cannot be independently reconstructed from this release.
These are research-reference labels, not independently adjudicated expert-gold
labels.

## Experimental setup

Each of eight Leave-One-Project-Out (LOPO) folds holds out one whole project;
the other seven are used for training. Four independent Binary Relevance
Logistic Regression classifiers use L2 regularization, `C=1`, `liblinear`,
`max_iter=2000`, seed 42 and the default 0.5 decision threshold. TF-IDF is
fitted on training projects only. Saved out-of-project predictions cover the
frozen dataset once per configuration.

The primary representations are TF-IDF code unigrams/bigrams; AST features
of the target method located by parsing its full source file; frozen
`microsoft/unixcoder-base` embeddings; and TF-IDF + AST, concatenating TF-IDF
with row-L2-normalized `log1p` AST counts. UniXcoder embeddings are 768
dimensional, masked-mean pooled and not fine-tuned; inputs use up to 512 tokens,
retaining the first and last 254 content tokens when truncated. The exact
historical checkpoint revision was not recorded.

TF-IDF + AST (balanced) is a secondary sensitivity experiment: it changes
only the Logistic Regression class weight to `balanced`, not the representation
or folds. It is not a fifth representation. Computational `zero_division` is
0; pyftpdlib has no positive MNT test examples.

## Saved results

The following are historical pooled LOPO results, not newly trained models.

| Representation | Hamming loss | Exact match | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.1145 | 0.6309 | 0.6893 | 0.5327 |
| AST | 0.1129 | 0.6449 | 0.6842 | 0.5451 |
| UniXcoder | 0.1514 | 0.5450 | 0.6215 | 0.5398 |
| TF-IDF + AST | 0.0851 | 0.7113 | 0.7642 | 0.5955 |
| TF-IDF + AST (balanced), sensitivity | 0.1319 | 0.5898 | 0.7183 | 0.6607 |

| Label F1 | TF-IDF + AST | TF-IDF | AST | UniXcoder |
|---|---:|---:|---:|---:|
| AR | 0.7904 | 0.7297 | 0.6687 | 0.7105 |
| CTL | 0.9361 | 0.8195 | 0.9917 | 0.7187 |
| MNT | 0.6228 | 0.5798 | 0.3104 | 0.5373 |
| ET | 0.0328 | 0.0016 | 0.2096 | 0.1926 |

| Held-out project Micro-F1 | TF-IDF + AST | TF-IDF | AST | UniXcoder |
|---|---:|---:|---:|---:|
| chainer | 0.758 | 0.674 | 0.675 | 0.599 |
| clusterfuzz | 0.752 | 0.645 | 0.576 | 0.663 |
| grimoirelab-perceval | 0.793 | 0.786 | 0.812 | 0.737 |
| numba | 0.753 | 0.671 | 0.655 | 0.586 |
| pika | 0.785 | 0.634 | 0.304 | 0.672 |
| psutil | 0.802 | 0.714 | 0.878 | 0.555 |
| pyftpdlib | 0.680 | 0.556 | 0.723 | 0.579 |
| python-driver | 0.775 | 0.704 | 0.660 | 0.658 |

Balancing raises ET recall from 0.0172 to 0.4875, with precision 0.1929 and
F1 0.2764, while reducing pooled Micro-F1. Pooled scores are influenced by
project sizes and label prevalence; they do not imply uniform superiority
across labels or projects.

Paired method-level bootstrap uses 10,000 shared-index resamples, seed
20261006, and two-sided 95% percentile intervals over saved predictions:
TF-IDF + AST minus TF-IDF **0.0749 [0.0698, 0.0800]**, minus AST
**0.0800 [0.0731, 0.0867]**, and minus UniXcoder
**0.1427 [0.1349, 0.1505]**. These intervals concern methods in the observed
projects, not newly sampled projects or model refitting.

The [saved predictions and metrics](experiments/v2/) and
[bootstrap results](results/paired_bootstrap_results.csv) retain full precision.
The CSV also includes additional macro-F1, exact-match, per-label F1 and
Hamming-loss contrasts; for Hamming loss a positive difference means that the
hybrid has lower loss. [Figures 1–6](figures/) are extracted from the submitted
PDF; their numerical inputs can be plotted again using the script below.

## Verify the public artifacts

From the repository root, validate metadata, folds, manifest hashes and 1,980
saved metric cells without training or downloads, using only the standard
library:

```sh
python -B scripts/validate_release.py
```

For bootstrap verification and figure regeneration, install the optional
dependencies in [requirements-figures.txt](requirements-figures.txt)
(tested with Python 3.12.14):

```sh
python -m pip install -r requirements-figures.txt
python -B scripts/verify_paired_bootstrap.py
python -B scripts/generate_figures.py --output-dir regenerated-figures
```

The bootstrap command recomputes 24 stored contrasts and fails on a
discrepancy; it does not train or refit models. `--emit` writes recomputed CSV
to standard output. Figure generation reads public metadata, saved metrics
and bootstrap results; its output directory must not already exist. Regenerated
plots use the same values but need not be byte-identical to the embedded PDF
images. Neither command modifies the frozen data or experiment outputs.

## Availability and limitations

The release includes source-free metadata, fold assignments, original
experimental scripts, saved predictions and metrics, bootstrap verification
and figures. It does **not** include third-party test source, the complete
labeling pipeline, pretrained weights or embeddings, or all historical inputs.
The metadata records relative locations but not a complete source-revision
manifest. No current project revision is substituted for an unknown
historical revision.

Consequently, saved evaluation metrics and the stated bootstrap procedure can
be independently checked; full end-to-end retraining cannot be reproduced from
these public files alone. The historical runners require the exact original
source-bearing data and other omitted inputs. Do not execute them in this
release: they cannot run from the metadata projection, and some historical
output paths can overwrite or remove frozen references.

The dataset focuses on eight projects and mainly unittest-style tests. The
reference labels are not expert-gold; static features may learn static labeling
rules. Binary Relevance does not model label dependence. ET predictions and
practical use require contextual human inspection.

## Licenses and citation

Original first-party code is covered by [LICENSE](LICENSE). Owner-held
annotation and metadata contributions are covered by [LICENSE-DATA.md](LICENSE-DATA.md)
to the extent of the owner's rights; these grants do not cover third-party
source, model assets, trademarks or privacy rights. No third-party source is
redistributed. Original source acquisition or redistribution, including the
six DSE-origin methods, remains subject to applicable third-party rights.
Dependencies retain their own licenses.

Use [CITATION.cff](CITATION.cff) for the repository-only citation.

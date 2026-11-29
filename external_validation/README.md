# External H5AD age prediction with DELIGHT-FM

The [TAURUS IBD notebook](notebooks/01_calli_external_validation.ipynb) demonstrates
processing, merged DELIGHT-FM age inference, four lineage-specific age predictions,
and donor-level evaluation on one external study. Internal `calli` task IDs are retained for compatibility. It includes compact saved results
from the completed run of 28 November 2026. Generic Python code is preserved from
that executed workflow; `provenance/source_files.json` records its original hashes.
Only Calli is configured and released here. No NEC or polyp data/notebooks are included.

## Files and destinations

- `delight_external/`: reusable normalization, metadata mapping, tokenization, exact model loading,
  optional merged-head training, resumable prediction, evaluation and result collection.
- `config/`: Calli configuration, four-lineage alternative, merged-refitting recipe,
  custom-cohort template, and checksum-pinned asset manifests.
- `scripts/`: portable command wrapper, verified asset downloads and optional Slurm submission.
- `notebooks/01_calli_external_validation.ipynb`: worked example; saved results display without GPU inference.
- `reference_results/`: completed Calli metrics, donor/sample summaries and figures; no per-cell prediction cache.
- `provenance/`: source/model/resource hashes and fitting settings.

The local H5AD package is `huggingface/dataset/external-taurus/`. Its contents belong
to a separate Hugging Face dataset, proposed ID
`chloehlee/delight-fm-external-taurus`. Exact merged age weights are staged separately for
proposed model repository `chloehlee/delight-fm-age`. These are new publication targets;
their revision fields remain null until uploaded. The four lineage age models and
foundation are pinned to existing publication records. Downloaded files are checked
against the hashes of the exact local models used in validation.

## Environment

Use Python 3.10, CUDA 11.8 and a compatible GPU. Install PyTorch 2.2.2 for CUDA 11.8
first, then `pip install -r requirements.txt`, followed by
`pip install --no-build-isolation mamba-ssm==2.2.2 causal-conv1d==1.4.0`.
Select this environment as the notebook kernel. CPU-only use supports inspection,
preparation, tokenization and evaluation; full Mamba inference needs the compiled runtime.
Use a GPU batch size of 8–16 initially. The original cluster requested 48 GB host RAM
for prediction; adjust to your workload. Preparation and tokenization write large caches;
allow substantially more disk space than the 11.83 GiB H5AD input alone.

## Run from a GitHub checkout

Run these commands from `external_validation/` in an activated environment:

```bash
# After the dataset is published, use its immutable commit SHA:
python scripts/fetch_assets.py dataset --revision FULL_DATASET_COMMIT_SHA
python scripts/fetch_assets.py models
# For all five tasks, publish/download the exact merged checkpoint too:
python scripts/fetch_assets.py models --include-merged --revision FULL_MERGED_MODEL_COMMIT_SHA
python -m delight_external list
python -m delight_external run-all --plan
python -m delight_external run-all --batch-size 16
```

The default five-task workflow is audit → prepare → tokenize → predict → evaluate → collect.
It reuses the saved merged age checkpoint. For the four published lineage models only:

```bash
python -m delight_external --config config/calli_lineage_only.json run-all --batch-size 16
```

Individual stages accept `prepare --dataset calli` and `tokenize`, `predict` or
`evaluate --task TASK_NAME`. Outputs are under `results/` (`results_lineage/` for the
lineage-only configuration). The notebook shows every stage and how to inspect its results.
Existing completed stages verify their receipts before reuse. Use a fresh output directory
when changing completed-run configuration, code, model resources or prediction batch size.

Optional Slurm: `python scripts/submit_workflow.py --plan`. Review GPU/CPU partition and
resource requests, then omit `--plan` to submit. Activate/export the Python environment
before submission (`PYTHON_BIN` can override the interpreter). No fixed task count or host
path is required by the dispatcher. The default GPU partition is `gpu-ada`; change it for your cluster.

## What the example does

The original H5AD is retained unchanged. `X` is declared raw counts. Preparation
collapses duplicate gene IDs, normalizes each cell to 10,000, log1p transforms,
and writes bounded-size sparse shards. No additional mitochondrial/doublet/minimum-gene
filter is applied. This does not imply the original study had no QC.

Each checkpoint uses its own frozen gene statistics and preprocessing configuration:
positive mapped expression, reference z scores, clipping at ±5 and up to 2,048 ranked
tokens. Cells without any positive mapped gene are excluded from that model's prediction
and recorded in `excluded_cells.csv`. Coverage and per-cell tokenization QC are saved.

`bucket` routes ileal epithelium to `epi-ileum-age`, non-ileal epithelium to `epi-colon-age`,
Stroma to `stromal-age`, and the six immune buckets to `immune-age`. The merged model
predicts all eligible cells. See the JSON for exact mappings and cohort-specific column names.

Age heads predict log2(PCW); PCW = `2**prediction`, age years = `(PCW - 40)/52`.
Actual Calli age is converted with `Age*52 + 40`. Residual is predicted minus actual.
Sample units combine donor, sample, disease and location; donor means weight samples
equally on the log2 scale. Cell metrics are descriptive. Disease comparisons resample
biological donors jointly across disease groups and include age-adjusted analyses.
See `delight_external/evaluate.py` for the implemented statistics. These are associations
subject to age and tissue-composition differences.

## Merged age model and optional refitting

The public merged foundation is a classifier and its auxiliary PCW output is not a
calibrated age regression prediction. The external validation fitted a new linear age
head and fine-tuned the backbone on 531,101 original training cells only, then reused
that saved fit for all external predictions. No external cells/labels were used in fitting.
The four published lineage regressors were not refitted.

The exact merged checkpoint is in the adjacent release upload folder
`huggingface/models/delight-fm-age/`. If publishing it, upload it as a separate model
repository before running the five-task tutorial from a standalone checkout. For an
independent refit, download the original DELIGHT-FM training inputs using
`python tools/dataset.py download --run-dir external_validation/training_data --revision SHA`
from the GitHub repository root, then use `config/calli_refit_merged.json`. The recipe
runs one epoch at LR 0.000804, weight decay 0.01, 100 warmup steps, batch 8, seed 73.
A new fit may differ numerically from the saved checkpoint; saved reference results
always describe the original completed run.

## Apply to another H5AD

Copy `config/custom_dataset.example.json` into `config/`, edit the path, metadata columns,
expression source/kind, age units, disease/control labels and lineage mapping. All paths
are relative to this directory (the parent of `config/`), or may be absolute. Explicitly
subset each lineage in its task; the custom template applies its model to all input cells.
No patient identifiers, disease names or gene lists are hard-coded in the Python package.

## Study attribution

Thomas, T., Friedrich, M., Rich-Griffin, C. et al. *A longitudinal single-cell atlas of
anti-tumour necrosis factor treatment in inflammatory bowel disease*. Nature Immunology
25, 2152–2165 (2024). https://doi.org/10.1038/s41590-024-01994-8.

The release file is named `TAURUS_IBD.h5ad`. The original local validation filename
was `Calli_pediatric_IBD.h5ad`; only the release filename changed, with identical file
contents and SHA-256. Its metadata contains ages 17–77. See the Hugging Face dataset
card for upstream attribution and data terms.

## Validation

The generic numerical code is copied from the completed workflow. The publication package
is checked separately for configuration portability, H5AD checksums, metadata/routing,
notebook syntax and agreement with the released tokenizers. Full GPU prediction is not
rerun during packaging; reference outputs come from the completed analysis.

Source verification: the TAURUS study attribution matches the local cohort structure.
Zenodo v3 is CC BY 4.0 and corrects earlier metadata. The local H5AD MD5 differs from
the corrected upstream pooled file; its re-export history and correction status are
unverified. See `provenance/study_verification.json` and the dataset card.

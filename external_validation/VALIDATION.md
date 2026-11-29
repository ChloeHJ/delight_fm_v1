# Publication-package validation

- 13 unit/workflow tests passed in the Python 3.10 DELIGHT-FM environment.
- Tokenization matches the released reference tokenizer for all five resource packages.
- Synthetic sparse preparation, duplicate-gene handling, lineage H5AD export, tokenization,
  donor/sample aggregation and evaluation passed.
- The notebook passed schema and code-syntax validation, then executed its complete
  saved-results mode in a Python/Jupyter environment; outputs are embedded.
- The staged H5AD SHA-256 matches the original local validation input; no input alteration.
- Local H5AD metadata was inspected in backed mode: 987743 × 33075, 41 donors,
  216 samples; 9 source buckets map to four lineage tasks. Ages span 17–77 years.
- Original local MD5 differs from corrected upstream Zenodo v3; provenance records this.
- Full GPU inference and merged fitting were not rerun during packaging. Reference
  evaluation tables/figures are from the completed 28 November 2026 analysis.

Run tests from this directory:

```bash
DELIGHT_MODEL_DIR=/path/to/downloaded/models python -m unittest discover -s tests -v
```

Two model-resource integration checks skip if model assets are unavailable.


The core repository tests are separate, under `src/tests/` (18 checks); see
[their instructions](../src/README.md#developer-checks). The unused empty root `tests/`
folder was removed. The latest combined audit passed 31 checks with model resources
available, and reconfirmed the final dataset/model paths and mirrored manifests/cards.

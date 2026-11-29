# Packaging changes relative to executed workflow

Numerical processing, tokenization, prediction and statistical calculations are unchanged.
The evaluator report replaces the NEC-specific age note with a dataset-neutral note.
Paths/configurations and launchers are made portable; publication examples contain Calli only.
Original source hashes are in source_files.json. Existing original completion receipts bind
the old code/config paths and cannot be reused directly by the packaged workflow.
Saved reference results are copies of completed Calli evaluation outputs, not regenerated predictions.

Host-specific model paths in copied provenance are replaced by relative model paths.
The irrelevant NEC-specific note is omitted from copied Calli JSON reports; all counts,
metrics, comparisons, CSV data and figure content are preserved.

The staged dataset was renamed from Calli_pediatric_IBD.h5ad to TAURUS_IBD.h5ad.
Only its name changed; file contents and SHA-256 are unchanged.

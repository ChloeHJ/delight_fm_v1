---
pretty_name: DELIGHT-FM v1 data
# license: ""
tags:
- single-cell
- gene-expression
- foundation-model
---
# DELIGHT-FM v1 data

This dataset package contains 137 files (161.94 GiB): source Seurat RDS files, matched expression H5AD and Matrix Market exports, five tokenized train/test datasets, metadata, and gene statistics. `manifest.json` records relative paths, byte sizes, cohort and SHA-256. Files retain the directory layout expected by `runs` in the [delight_fm_v1](https://github.com/ChloeHJ/delight_fm_v1/) code repository.

The five cohorts are merged DELIGHT-FM, immune, stromal, colon epithelium and ileum epithelium. Frozen donor assignments and supporting regulatory reference tables accompany the code repository. Training and evaluation use separate donors. See the code repository README for exact counts and selection methodology.

## Install

The dataset is available at [chloehlee/delight_fm_v1-data](https://huggingface.co/datasets/chloehlee/delight_fm_v1-data). Download and verify the inputs with the helper in [ChloeHJ/delight_fm_v1](https://github.com/ChloeHJ/delight_fm_v1/):

```bash
git clone https://github.com/ChloeHJ/delight_fm_v1.git
cd delight_fm_v1
python -m pip install huggingface_hub
```

Replace `DATASET_COMMIT_SHA` below with the dataset's full 40-character commit SHA, available in the [dataset commit history](https://huggingface.co/datasets/chloehlee/delight_fm_v1-data/commits/main). Open a commit and copy the full 40-character SHA from the end of its URL. Pin the revision used for your analysis so the downloaded data and checksum manifest are reproducible.

```bash
python tools/dataset.py download \
  --repo-id chloehlee/delight_fm_v1-data \
  --revision DATASET_COMMIT_SHA \
  --run-dir runs
```

The helper downloads the 137 manifest-listed files (approximately 161.94 GiB). Input paths resolve relative to `runs/`, training and analysis configuration in the GitHub repository. See its [run instructions](https://github.com/ChloeHJ/delight_fm_v1/blob/main/runs/README.md) for the modeling environment and workflow commands.

The tokenized train/test datasets retain Hugging Face `save_to_disk` format and can be opened with `datasets.load_from_disk` in the modeling environment. The Seurat RDS and Matrix Market files support optional expression export and rebuilding; the prepared tokenized datasets are used for the standard training workflow.

## Release metadata

| Field | Information to complete |
|---|---|
| Dataset release version | `""` |
| Release date | `""` |
| Authors / data contributors | `""` |
| Maintainer and contact | `""` |
| Dataset DOI or persistent identifier | `""` |
| Associated publication / preprint | `""` |
| Dataset license | `""` |
| Permitted uses and access conditions | `""` |
| Redistribution terms | `""` |
| Required attribution | `""` |


### Source datasets and terms

| Study / source | Accession or source URL | Source citation | License / terms | Attribution or redistribution conditions |
|---|---|---|---|---|
| `""` | `""` | `""` | `""` | `""` |

### Citation

`""`

Fill the empty BibTeX fields below with the final citation details. Add the associated publication citation when available.

```bibtex
@misc{delight_fm_v1_data,
  author       = "",
  title        = {DELIGHT-FM v1 reproducibility inputs},
  year         = "",
  version      = "",
  doi          = "",
  url          = {https://huggingface.co/datasets/chloehlee/delight_fm_v1-data}
}
```

## Code and data

Full training and analysis scripts, fixed donor assignments and regulatory references: [GitHub: ChloeHJ/delight_fm_v1](https://github.com/ChloeHJ/delight_fm_v1). Published dataset: [chloehlee/delight_fm_v1-data](https://huggingface.co/datasets/chloehlee/delight_fm_v1-data).

## External validation: TAURUS IBD

The external-validation package is organized locally under `external-taurus/`, alongside
these DELIGHT-FM training/reproducibility inputs. It has its own card, summary and
checksum manifest, and is staged for a separate Hugging Face dataset repository:
[chloehlee/delight-fm-external-taurus](https://huggingface.co/datasets/chloehlee/delight-fm-external-taurus).
The existing 137-file training-input manifest and download commands above exclude this
additional external dataset; they retain their existing content and size.

**`TAURUS_IBD.h5ad`** contains **987,743 cells × 33,075 genes**, from **41 donors and
216 samples**. It represents the TAURUS longitudinal gut-biopsy atlas of anti-TNF
(adalimumab) treatment in inflammatory bowel disease, including Crohn's disease (CD),
ulcerative colitis (UC) and healthy controls. Recorded ages span **17–77 years**.
The local filename was previously `Calli_pediatric_IBD.h5ad`; the publication filename
was changed to reflect the study, with identical H5AD contents.

| Disease group | Cells |
|---|---:|
| Healthy | 56,693 |
| Crohn's disease (CD) | 445,182 |
| Ulcerative colitis (UC) | 485,868 |

The input includes ileal epithelium (49,782 cells), non-ileal epithelium (305,862), stroma
(174,862) and immune cells (457,237). The external workflow uses raw counts from `X`,
normalizes each cell to 10,000 and applies log1p before checkpoint-specific frozen
reference tokenization. The supplied H5AD and its original metadata are retained;
preparation adds no further cell QC filters. It is used for external prediction and
evaluation, without fitting the age models on these cells.

Use the [five-model GitHub notebook](https://github.com/ChloeHJ/delight_fm_v1/blob/main/external_validation/notebooks/01_calli_external_validation.ipynb)
for merged and lineage-specific age predictions, or the
[DELIGHT-FM Age TAURUS notebook](https://huggingface.co/chloehlee/delight-fm-age/blob/main/notebooks/01_taurus_external_validation.ipynb)
for the saved merged age model alone. The external dataset is approximately **11.83 GiB**
and can be downloaded independently with the GitHub external-validation helper:

```bash
cd external_validation
python scripts/fetch_assets.py dataset --revision FULL_EXTERNAL_DATASET_COMMIT_SHA
```

**Source:** Thomas, T., Friedrich, M., Rich-Griffin, C. et al. *A longitudinal single-cell
atlas of anti-tumour necrosis factor treatment in inflammatory bowel disease*.
Nature Immunology 25, 2152–2165 (2024).
[Publication](https://doi.org/10.1038/s41590-024-01994-8).
The [corrected upstream Zenodo v3 release](https://zenodo.org/records/14007626) is
**CC BY 4.0**; retain attribution to its creators. Those terms apply to TAURUS and do
not establish a common license for the other training-input sources.
The local H5AD MD5 differs from the upstream pooled file; byte identity and metadata
correction status have not been established. This release preserves the exact local
validation input. See the external dataset card and its `study_verification.json`.

# Model tasks and notebooks

The [DELIGHT-FM family](https://huggingface.co/chloehlee/) has ten local release packages:
five foundations and five fitted age models. The original nine repositories are published;
the merged `delight-fm-age` package is staged locally for publication.

| Task | Foundation models | Fine-tuned models |
|---|---|---|
| Broad-cell classification with saved pretraining labels | Saved 17-class head | Use foundation companion |
| Cluster classification with saved pretraining labels | Saved 62-class head | Use foundation companion |
| New cell-type or cluster labels | Fine-tune and save a task head | Use foundation companion for new tasks |
| Location classification | Fine-tune location head | Use foundation companion |
| Predicted developmental age, log2(PCW) | Use the merged or matching lineage age companion | Saved age head and fine-tuned backbone |
| Individual gene and SCENIC+ age deletion | Use lineage age models | Supported directly |
| Marker gene and CollecTRI broad-cell deletion | Supported using saved broad-cell head | Use merged (`delight-fm`) model |

Foundation notebook order is:

1. `01_saved_head_classification.ipynb` — inference using that repository's saved broad-cell/cluster heads.
2. `02_verified_perturbations.ipynb` — merged DELIGHT-FM only, using its own saved broad-cell head for marker/CollecTRI deletion.
3. `03_finetune.ipynb` — fit a new classifier starting from that repository's foundation backbone.

Lineage foundation packages contain `01_saved_head_classification.ipynb` and `02_finetune.ipynb`; their age perturbations belong exclusively to the matching `-age` package. Each lineage age package contains `01_predict_age.ipynb` and `02_gene_scenic_age_perturbations.ipynb`, both loading its own saved age model.

Foundation auxiliary PCW scores are not calibrated log2(PCW). Pretraining broad-cell/cluster heads use the released label maps and differ from separately fine-tuned downstream evaluation heads. Colon and ileum each have one tissue location, so location classification is not meaningful within those cohorts.

SCENIC+ and CollecTRI notebooks use joint token deletion, optionally including the TF. Edge signs identify programs or regulatory evidence. Every screen reuses one saved model, matching released statistics and one verified baseline. Examples run empty/absent deletion controls before edits and export model/baseline/program bindings and token coverage.

New input AnnData must use compatible natural-log1p library-normalized expression and tissue-matched preprocessing. Exact reproduction on original cells should reuse the released tokenized rows.

## Model notebook locations

| Model | Notebook directory |
|---|---|
| Merged atlas foundation | [Classification and fine-tuning](https://huggingface.co/chloehlee/delight-fm/tree/main/notebooks) |
| Merged atlas age (staged) | [TAURUS external prediction/evaluation](https://huggingface.co/chloehlee/delight-fm-age/tree/main/notebooks) |
| Ileum epithelium foundation | [Classification and fine-tuning](https://huggingface.co/chloehlee/delight-fm-epi-ileum/tree/main/notebooks) |
| Ileum epithelium age | [Prediction and perturbations](https://huggingface.co/chloehlee/delight-fm-epi-ileum-age/tree/main/notebooks) |
| Colon epithelium foundation | [Classification and fine-tuning](https://huggingface.co/chloehlee/delight-fm-epi-colon/tree/main/notebooks) |
| Colon epithelium age | [Prediction and perturbations](https://huggingface.co/chloehlee/delight-fm-epi-colon-age/tree/main/notebooks) |
| Immune foundation | [Classification and fine-tuning](https://huggingface.co/chloehlee/delight-fm-immune/tree/main/notebooks) |
| Immune age | [Prediction and perturbations](https://huggingface.co/chloehlee/delight-fm-immune-age/tree/main/notebooks) |
| Stromal foundation | [Classification and fine-tuning](https://huggingface.co/chloehlee/delight-fm-stromal/tree/main/notebooks) |
| Stromal age | [Prediction and perturbations](https://huggingface.co/chloehlee/delight-fm-stromal-age/tree/main/notebooks) |

## Merged age model: external TAURUS example

The additional `delight-fm-age` package is staged locally for `chloehlee/delight-fm-age`.
Its saved age head and fine-tuned backbone use the original merged training partition.
Its `01_taurus_external_validation.ipynb` covers independent-cohort preparation, prediction
and donor-level evaluation, using only that saved model. This differs from the two
lineage-age prediction/perturbation tutorials. The GitHub `external_validation/` notebook
compares the merged model and four lineage models on the same TAURUS dataset.

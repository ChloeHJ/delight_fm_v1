from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from .common import resolve, output, signature, sha256, dump, code_hashes, check_complete, complete, verify_complete
from .tokenize import Tokenizer


def tasks(cfg, selected=None):
    for name, spec in cfg['tasks'].items():
        if selected is None or name == selected:
            yield name, spec


def tokenize_task(cfg, task):
    spec = cfg['tasks'][task]
    prepared = output(cfg) / 'prepared' / spec['dataset']
    if not (prepared / 'complete.json').exists():
        raise ValueError(f'Run prepare for {spec["dataset"]} first')
    verify_complete(prepared)
    manifest = json.loads((prepared / 'manifest.json').read_text())
    repo = resolve(cfg, cfg['models'][spec.get('resources', spec['model'])])
    resource_hashes = {n: sha256(repo / 'resources' / n) for n in ['gene_statistics.csv', 'preprocessor_config.json']}
    binding = signature(dict(task=spec, prepared=sha256(prepared / 'complete.json'),
                             resources=resource_hashes, code=code_hashes()))
    dest = output(cfg) / 'tokens' / task
    if check_complete(dest, binding):
        print('Tokens already complete:', task, flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    processor = Tokenizer(repo)
    parts, exclusions, qc = [], [], []
    from datasets import Dataset
    for i, part in enumerate(manifest['parts']):
        a = ad.read_h5ad(prepared / part)
        if spec.get('lineage'):
            a = a[a.obs.lineage.eq(spec['lineage']).to_numpy()].copy()
        if not a.n_obs:
            continue
        rows, excluded = processor.tokenize(a)
        exclusions.extend(excluded)
        qc.extend(processor.qc)
        if rows:
            name = f'part-{i:06d}.parquet'
            Dataset.from_list(rows).to_parquet(str(dest / name))
            parts.append(name)
        if i % 20 == 0:
            print(f'Tokenize {task}: part {i+1}/{len(manifest["parts"])}', flush=True)
    pd.DataFrame(qc, columns=['cell_id', 'n_positive_mapped_genes', 'n_tokens', 'n_truncated', 'n_clipped', 'excluded']).to_csv(dest / 'tokenization_qc.csv.gz', index=False)
    pd.DataFrame(exclusions, columns=['cell_id', 'reason']).to_csv(dest / 'excluded_cells.csv', index=False)
    dump(dest / 'manifest.json', dict(task=spec, parts=parts, resource_hashes=resource_hashes,
         gene_coverage=processor.matches, excluded_cells=len(exclusions), ranking=processor.config))
    complete(dest, binding, task=task)


def predict_task(cfg, task, batch_size=16, device='cuda'):
    from .models import model_files, load_age, predict_rows
    import torch
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU visible; run on a GPU node or explicitly choose --device cpu for tiny tests')
    spec = cfg['tasks'][task]
    repo = resolve(cfg, cfg['models'][spec['model']])
    if not (repo / 'model.safetensors').exists():
        raise FileNotFoundError(f'Missing fitted model {repo}. Run fit-merged for merged tasks.')
    tokens = output(cfg) / 'tokens' / task
    if not (tokens / 'complete.json').exists():
        raise ValueError(f'Run tokenize --task {task} first')
    verify_complete(tokens)
    manifest = json.loads((tokens / 'manifest.json').read_text())
    hashes = model_files(repo)
    for name, expected in manifest['resource_hashes'].items():
        if hashes['resources/' + name] != expected:
            raise ValueError('Tokenization resources differ from the fitted model: ' + name)
    binding = signature(dict(task=spec, token_completion=sha256(tokens / 'complete.json'),
                             model=hashes, batch_size=batch_size, device=device, code=code_hashes()))
    dest = output(cfg) / 'predictions' / task
    if check_complete(dest, binding):
        print('Predictions already complete:', task, flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    prepared = output(cfg) / 'prepared' / spec['dataset']
    meta = pd.read_csv(prepared / 'metadata.csv.gz', index_col='cell_id',
        dtype={c: str for c in ['cell_id', 'donor_id', 'sample_id', 'disease', 'health_group', 'location', 'cell_type', 'lineage']},
        keep_default_na=False, na_values={c: [''] for c in ['true_pcw', 'true_log2_pcw', 'true_age_years']})
    required = ['donor_id', 'sample_id', 'disease', 'health_group', 'location', 'cell_type', 'lineage',
                'true_pcw', 'true_log2_pcw', 'true_age_years', 'age_label_source', 'age_was_overridden', 'lineage_assignment_status', 'lineage_assignment_reason']
    extra = cfg['datasets'][spec['dataset']].get('retain_columns', [])
    meta = meta[list(dict.fromkeys(required + extra))]
    model = load_age(repo, device)
    parts = []
    for i, name in enumerate(manifest['parts']):
        target = dest / name
        marker = dest / (name + '.json')
        part_binding = signature(dict(binding=binding, token_sha256=sha256(tokens / name)))
        if marker.exists() and target.exists():
            old = json.loads(marker.read_text())
            if old['binding'] != part_binding or sha256(target) != old['sha256']:
                raise ValueError(f'Changed partial predictions: {target}; choose a fresh output directory')
            parts.append(name)
            continue
        table = pd.read_parquet(tokens / name)
        rows = table.to_dict('records')
        values = predict_rows(model, rows, batch_size)
        ids = table.cell_id.astype(str).tolist()
        frame = meta.loc[ids].copy()
        frame['pred_log2_pcw'] = values
        frame['pred_pcw'] = np.exp2(values.astype(np.float64))
        frame['pred_age_years'] = (frame.pred_pcw - 40.) / 52.
        frame['residual_log2_pcw'] = frame.pred_log2_pcw - frame.true_log2_pcw
        frame['residual_age_years'] = frame.pred_age_years - frame.true_age_years
        frame['sample_disease_id'] = [json.dumps([d, s, c], separators=(',', ':'))
                                     for d, s, c in zip(frame.donor_id, frame.sample_id, frame.disease)]
        frame['dataset'] = spec['dataset']; frame['model'] = spec['model']; frame['task'] = task
        frame['n_tokens'] = table.length.to_numpy()
        frame.to_parquet(target)
        dump(marker, dict(binding=part_binding, sha256=sha256(target), n_cells=len(frame)))
        parts.append(name)
        print(f'Predict {task}: {i+1}/{len(manifest["parts"])} parts', flush=True)
    dump(dest / 'manifest.json', dict(task=spec, parts=parts, model_directory=str(repo), model_files=hashes,
         batch_size=batch_size, precision='float32; autocast/TF32 off', code=code_hashes(),
         newly_fitted_merged=(repo / 'fit_complete.json').exists()))
    complete(dest, binding, task=task)

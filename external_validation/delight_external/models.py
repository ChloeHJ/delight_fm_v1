"""Load reviewed local release code; fit a separate merged regression model if needed."""
from pathlib import Path
import importlib.util
import json
import shutil
import sys
import numpy as np
from .common import resolve, output, sha256, dump, code_hashes


def release_module(repo):
    # All models share this filename; load only the requested local package in each process.
    path = Path(repo) / 'geneformer_mamba_model.py'
    spec = importlib.util.spec_from_file_location('geneformer_mamba_model', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def model_files(repo):
    repo = Path(repo)
    files = ['config.json', 'model.safetensors', 'geneformer_mamba_model.py',
             'resources/gene_statistics.csv', 'resources/preprocessor_config.json']
    return {name: sha256(repo / name) for name in files}


def load_age(repo, device):
    import torch
    module = release_module(repo)
    config = module.GeneformerMambaConfig.from_pretrained(repo)
    if config.num_labels != 1 or config.problem_type != 'regression':
        raise ValueError(f'{repo} is not a fitted log2-PCW regression checkpoint. Run fit-merged first.')
    model, info = module.GeneformerMambaForSequenceClassification.from_pretrained(
        repo, config=config, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v}
    if bad:
        raise ValueError(f'Non-exact checkpoint loading: {bad}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model.float().to(device).eval()


def collate(rows, pad=0):
    import torch
    width = max(len(r['input_ids']) for r in rows)
    batch = dict(input_ids=torch.full((len(rows), width), pad, dtype=torch.long),
                 attention_mask=torch.zeros((len(rows), width), dtype=torch.long),
                 expression_values=torch.zeros((len(rows), width), dtype=torch.float32))
    for i, row in enumerate(rows):
        n = len(row['input_ids'])
        if n != len(row['expression_values']):
            raise ValueError('Token/expression length mismatch')
        batch['input_ids'][i, :n] = torch.tensor(row['input_ids'], dtype=torch.long)
        batch['expression_values'][i, :n] = torch.tensor(row['expression_values'], dtype=torch.float32)
        batch['attention_mask'][i, :n] = 1
    if rows and 'labels' in rows[0]:
        batch['labels'] = torch.tensor([r['labels'] for r in rows], dtype=torch.float32)
    return batch


def predict_rows(model, rows, batch_size):
    import torch
    device = next(model.parameters()).device
    predictions = []
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, len(rows), batch_size):
            batch = {k: v.to(device) for k, v in collate(rows[start:start+batch_size], model.config.pad_token_id).items()}
            predictions.extend(model(**batch).logits.squeeze(-1).cpu().numpy().tolist())
    values = np.asarray(predictions, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite predictions')
    return values


def fit_merged(cfg, resume=False):
    import torch
    from datasets import load_from_disk
    from transformers import Trainer, TrainingArguments, set_seed
    spec = cfg['merged_fit']
    dest = resolve(cfg, cfg['models']['delight-fm-age'])
    if (dest / 'fit_complete.json').exists():
        raise FileExistsError(f'Already fitted: {dest}; reuse it or configure a new model directory')
    if not torch.cuda.is_available():
        raise RuntimeError('Merged model fitting requires a CUDA GPU and compiled Mamba extensions')
    foundation = resolve(cfg, spec['foundation'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = release_module(foundation)
    set_seed(spec['seed'])
    config = module.GeneformerMambaConfig.from_pretrained(foundation)
    # Explicit initialization, then exact transfer of every backbone tensor.
    config.num_labels = 1
    config.id2label = {0: 'log2_PCW'}; config.label2id = {'log2_PCW': 0}
    config.problem_type = 'regression'
    config.architectures = ['GeneformerMambaForSequenceClassification']
    config.auto_map = {'AutoConfig': 'geneformer_mamba_model.GeneformerMambaConfig',
                       'AutoModelForSequenceClassification': 'geneformer_mamba_model.GeneformerMambaForSequenceClassification'}
    model = module.GeneformerMambaForSequenceClassification(config)
    from safetensors.torch import load_file
    state = load_file(str(foundation / 'model.safetensors'))
    backbone = {k.removeprefix('backbone.'): v for k, v in state.items() if k.startswith('backbone.')}
    model.backbone.load_state_dict(backbone, strict=True)
    del state, backbone
    train_path = resolve(cfg, spec['train_dataset'])
    train = load_from_disk(str(train_path))
    train_donors = sorted(set(map(str, train['donor_id'])))
    held_out_path = train_path.with_name('test.dataset')
    if held_out_path.exists():
        held_out = load_from_disk(str(held_out_path))
        overlap = set(train_donors).intersection(map(str, held_out['donor_id']))
        if overlap:
            raise ValueError('Original train/test donor overlap: ' + str(sorted(overlap)))
        del held_out
    target = spec.get('label_column', 'log2_PCW')
    labels = np.asarray(train[target], dtype=np.float32)
    if not np.isfinite(labels).all():
        raise ValueError('Nonfinite training age labels')
    train = train.add_column('labels', labels.tolist())
    keep = ['input_ids', 'expression_values', 'labels']
    train = train.remove_columns([c for c in train.column_names if c not in keep])
    dest.mkdir(parents=True, exist_ok=True)
    plan = dict(foundation=str(foundation), source_files=model_files(foundation),
         train_donors=train_donors, train_arrow_files={p.name: sha256(p) for p in sorted(train_path.glob('*.arrow'))},
         train_dataset=str(train_path), train_dataset_info_sha256=sha256(train_path / 'dataset_info.json'),
         train_state_sha256=sha256(train_path / 'state.json'), train_cells=len(train), settings=spec,
         code=code_hashes(), note='New merged age fine-tuning; no external-validation cells or labels used')
    if (dest / 'fit_plan.json').exists():
        old = json.loads((dest / 'fit_plan.json').read_text())
        if old != plan:
            raise ValueError('Fit plan or training inputs changed; choose a new model directory')
        if not resume and list((dest / 'trainer').glob('checkpoint-*')):
            raise FileExistsError('An incomplete fit has checkpoints; use --resume or run-all')
        if not resume:
            print('Restarting incomplete fit: no saved Trainer checkpoint exists', flush=True)
    dump(dest / 'fit_plan.json', plan)
    args = TrainingArguments(output_dir=str(dest / 'trainer'), num_train_epochs=spec['epochs'],
        learning_rate=spec['learning_rate'], weight_decay=spec['weight_decay'], warmup_steps=spec['warmup_steps'],
        per_device_train_batch_size=spec['batch_size'], seed=spec['seed'], data_seed=spec['seed'],
        save_strategy='steps', save_steps=2000, save_total_limit=2, logging_steps=100,
        evaluation_strategy='no', report_to=[], remove_unused_columns=False, fp16=False, bf16=False, tf32=False)
    trainer = Trainer(model=model, args=args, train_dataset=train, data_collator=collate)
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(dest))
    shutil.copy2(foundation / 'geneformer_mamba_model.py', dest / 'geneformer_mamba_model.py')
    shutil.copytree(foundation / 'resources', dest / 'resources', dirs_exist_ok=True)
    dump(dest / 'fit_complete.json', dict(source='newly fitted merged age model', model_files=model_files(dest),
         training_settings=spec, train_cells=len(train), external_data_used=False))

"""Execute the full workflow as sequential subprocesses with persistent logs."""
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess
import sys
from .common import resolve, output, dump, sha256


def fitting_step(cfg):
    if not any(t['model'] == 'delight-fm-age' for t in cfg['tasks'].values()):
        return None
    dest = resolve(cfg, cfg['models']['delight-fm-age'])
    record = dest / 'fit_complete.json'
    if record.exists():
        from .models import model_files
        saved = json.loads(record.read_text())
        if saved['model_files'] != model_files(dest):
            raise ValueError('Completed merged model files changed; restore them or use a new model directory')
        if cfg.get('merged_fit') and saved['training_settings'] != cfg['merged_fit']:
            raise ValueError('Merged fitting settings changed; use a new model directory')
        return None
    if 'merged_fit' not in cfg:
        if not (dest / 'model.safetensors').exists():
            raise FileNotFoundError('No merged age model or merged_fit configuration supplied')
        return None  # An explicitly supplied fitted checkpoint is checked by predict.
    checkpoints = list((dest / 'trainer').glob('checkpoint-*'))
    return ['fit-merged', '--resume'] if checkpoints else ['fit-merged']


def plan(cfg, chunk_size, batch_size, bootstrap, device):
    steps = [(['audit']), (['prepare', '--chunk-size', str(chunk_size)]), ['tokenize']]
    fit = fitting_step(cfg)
    if fit:
        steps.append(fit)
    steps += [['predict', '--batch-size', str(batch_size), '--device', device],
              ['evaluate', '--bootstrap', str(bootstrap)], ['collect']]
    return steps


def run_all(cfg, chunk_size=2048, batch_size=16, bootstrap=2000, device='cuda', dry_run=False):
    steps = plan(cfg, chunk_size, batch_size, bootstrap, device)
    for i, step in enumerate(steps, 1):
        print(f'{i}/{len(steps)}: ' + ' '.join(step), flush=True)
    if dry_run:
        return
    root = output(cfg)
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    status = dict(started_utc=stamp, config=cfg['_path'], config_sha256=sha256(cfg['_path']),
                  state='running', steps=[], merged_model_reused=not any(s[0]=='fit-merged' for s in steps))
    status_file = root / 'run_status.json'
    for i, step in enumerate(steps, 1):
        log = logs / f'{stamp}.{i:02d}.{step[0]}.log'
        command = [sys.executable, '-m', 'delight_external', '--config', cfg['_path'], *step]
        record = dict(stage=step[0], command=command, log=str(log), state='running')
        status['steps'].append(record)
        dump(status_file, status)
        print(f'\n=== Stage {i}/{len(steps)}: {step[0]} (log: {log}) ===', flush=True)
        process = None
        try:
            with log.open('w') as handle:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                for line in process.stdout:
                    handle.write(line); handle.flush()
                    print(line, end='', flush=True)
                code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait()
            record['state'] = 'failed'
            record['error'] = str(error)
            status['state'] = 'failed'
            dump(status_file, status)
            raise
        record['state'] = 'complete'
        dump(status_file, status)
    status['state'] = 'complete'
    status['finished_utc'] = datetime.now(timezone.utc).isoformat()
    dump(status_file, status)
    print(f'\nAll stages complete. Combined tables: {root / "combined"}', flush=True)

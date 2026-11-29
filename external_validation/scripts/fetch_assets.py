#!/usr/bin/env python
"""Download and verify release assets; no remote writes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def verify(folder, files):
    for name, record in files.items():
        path = folder/name
        expected = record['sha256'] if isinstance(record, dict) else record
        if not path.is_file() or sha(path) != expected:
            raise ValueError('Missing or checksum mismatch: '+str(path))
        if isinstance(record, dict) and path.stat().st_size != record['bytes']:
            raise ValueError('Size mismatch: '+str(path))
        print('Verified', path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('asset', choices=['dataset','models'])
    p.add_argument('--revision', help='Immutable dataset commit or merged model commit (when --include-merged)')
    p.add_argument('--repo-id', help='Override dataset or merged model repository ID')
    p.add_argument('--include-merged', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    if a.asset == 'dataset':
        m = json.loads((ROOT/'config/dataset_manifest.json').read_text())
        entries = [('data', a.repo_id or m['repo_id'], a.revision or m['revision'], m['files'], 'dataset')]
    else:
        models = json.loads((ROOT/'config/model_manifest.json').read_text())
        entries = [('models/'+name, (a.repo_id or m['repo_id']) if name=='delight-fm-age' else m['repo_id'],
                    (a.revision or m['revision']) if name=='delight-fm-age' else m['revision'],
                    m['files'], 'model') for name,m in models.items() if name!='delight-fm-age' or a.include_merged]
    # Validate every requested revision before downloading anything.
    if not a.verify_only:
        for _,repo,revision,_,_ in entries:
            if not revision or not re.fullmatch('[0-9a-fA-F]{40}',revision):
                p.error('Supply an immutable --revision for '+repo+' after publication; see README.md')
    for folder,repo,revision,files,kind in entries:
        dest = ROOT/folder
        if not a.verify_only:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo, repo_type=kind, revision=revision, local_dir=str(dest),
                              allow_patterns=(list(files) if kind=='dataset' else ['*.py','*.json','*.safetensors','resources/*','LICENSE','NOTICE']))
        verify(dest,files)
        if not a.verify_only:
            (dest/'download_provenance.json').write_text(json.dumps(dict(repo_id=repo,revision=revision),indent=2)+'\n')

if __name__ == '__main__': main()

#!/usr/bin/env python
"""Download one public DELIGHT-FM snapshot at an explicit immutable revision."""
import argparse
import json
from pathlib import Path
import re
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo-id', required=True, help='For example chloehlee/delight-fm-epi-ileum-age')
p.add_argument('--revision', required=True, help='Full 40-character Hugging Face commit SHA')
p.add_argument('--destination', type=Path, required=True)
a = p.parse_args()
if not re.fullmatch(r'[0-9a-fA-F]{40}', a.revision):
    p.error('--revision must be an immutable full 40-character commit SHA')
a.destination.mkdir(parents=True, exist_ok=True)
snapshot_download(a.repo_id, revision=a.revision, local_dir=str(a.destination))
(a.destination / 'download_provenance.json').write_text(json.dumps(
    dict(repo_id=a.repo_id, revision=a.revision), indent=2)+'\n')

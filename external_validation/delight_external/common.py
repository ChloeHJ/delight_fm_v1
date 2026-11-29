from pathlib import Path
import hashlib
import json
import os


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    cfg['_base'] = str(path.parent.parent)
    cfg['_path'] = str(path)
    return cfg


def resolve(cfg, value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (Path(cfg['_base']) / p).resolve()


def output(cfg):
    return resolve(cfg, cfg.get('output', 'results'))


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def code_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def file_stamp(path):
    p = Path(path)
    return dict(path=str(p.resolve()), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)


def verify_complete(directory):
    directory = Path(directory)
    record = json.loads((directory / "complete.json").read_text())
    for name, expected in record["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Incomplete or modified output: {directory}/{name}")
    return record


def check_complete(directory, binding):
    p = Path(directory) / 'complete.json'
    if not p.exists():
        return False
    record = json.loads(p.read_text())
    if record['binding'] != binding:
        raise ValueError(f'Inputs/config/code changed for {directory}; use a new output directory')
    verify_complete(directory)
    return True


def complete(directory, binding, **details):
    directory = Path(directory)
    files = {str(p.relative_to(directory)): sha256(p) for p in sorted(directory.rglob('*'))
             if p.is_file() and p.name != 'complete.json' and not p.name.endswith('.tmp')}
    dump(directory / 'complete.json', dict(binding=binding, files=files, **details))

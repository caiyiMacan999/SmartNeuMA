"""Verify frozen package and restore deduplicated files without overwriting anything.
Uses only Python's standard library. Run from any working directory.
"""
from pathlib import Path
import hashlib, json, zipfile
ROOT = Path(__file__).resolve().parent
REPRO = ROOT / 'repro'
def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()
def checked_path(root, rel):
    path = (root / rel).resolve()
    if root.resolve() not in path.parents and path != root.resolve(): raise ValueError(f'Unsafe path: {rel}')
    return path
def member_index(archive):
    """Resolve legacy Windows separators without rewriting archive bytes."""
    index = {}
    for info in archive.infolist():
        key = info.filename.replace(chr(92), '/')
        if key in index:
            raise RuntimeError(f'Ambiguous normalized ZIP member: {key}')
        index[key] = info
    return index

def main():
    checks = json.loads((ROOT/'SHA256.json').read_text(encoding='utf-8'))
    for rel,h in checks.items():
        p=checked_path(ROOT,rel)
        if not p.is_file() or digest(p)!=h: raise RuntimeError(f'Package file mismatch: {rel}')
    m=json.loads((ROOT/'materialize.json').read_text(encoding='utf-8'))
    restored=0
    for name,h in m['archives'].items():
        source=checked_path(REPRO,name)
        if digest(source)!=h: raise RuntimeError(f'Archive mismatch: {name}')
        with zipfile.ZipFile(source) as z:
            if z.testzip(): raise RuntimeError(f'CRC error: {name}')
            members = member_index(z)
            for rel,entry in m['files'].items():
                if entry['archive']!=name: continue
                dest=checked_path(REPRO,rel)
                key = entry['member'].replace(chr(92), '/')
                if key not in members:
                    raise RuntimeError(f'Missing ZIP member: {name}: {key}')
                data=z.read(members[key])
                if hashlib.sha256(data).hexdigest()!=entry['sha256']: raise RuntimeError(f'Member mismatch: {rel}')
                if dest.exists():
                    if digest(dest)!=entry['sha256']: raise RuntimeError(f'Existing file differs; not overwritten: {rel}')
                else:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('xb') as f:f.write(data)
                    restored+=1
    for manifest in ('figure_inputs_sha256.json','table_inputs_sha256.json'):
        for rel,h in json.loads((REPRO/manifest).read_text()).items():
            if digest(checked_path(REPRO,rel))!=h: raise RuntimeError(f'Frozen input mismatch: {rel}')
    print(f'PASS: {len(checks)} packaged files, {len(m["archives"])} archives, {len(m["files"])} materialized inputs checked; {restored} restored.')
    print('Frozen package integrity only; not a full training or reviewer-access test.')
if __name__=='__main__':main()

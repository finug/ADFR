"""Check distributed payload hashes without importing ML libraries."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import hashlib
import re

ROOT=Path(__file__).resolve().parent

def verify():
    checked=0
    seen=set()
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        if '  ' not in line: raise ValueError('Malformed checksum manifest')
        expected,name=line.split('  ',1)
        parts=PurePosixPath(name).parts
        if not re.fullmatch('[0-9a-f]{64}',expected): raise ValueError('Malformed checksum digest')
        if not name or name in seen: raise ValueError('Empty or duplicate manifest entry')
        if PureWindowsPath(name).drive or PurePosixPath(name).is_absolute() or '..' in parts or '\\' in name:
            raise ValueError('Manifest entry must be a relative forward-slash path')
        if any(part=='.git' or part=='.venv' or part.startswith('.venv-') for part in parts):
            raise ValueError('Manifest includes an excluded directory')
        seen.add(name)
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT): raise ValueError('Manifest path escapes bundle')
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
        if h.hexdigest()!=expected:
            with p.open('rb') as f: prefix=f.read(64)
            if prefix.startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError('Git LFS content is missing; run git lfs pull: '+name)
            raise ValueError('Checksum mismatch: '+name)
        checked+=1
    if not checked: raise ValueError('Checksum manifest is empty')
    return checked

if __name__=='__main__': print(f'Verified {verify()} files.')

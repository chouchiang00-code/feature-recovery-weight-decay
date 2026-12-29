"""Validate every distributed file against SHA256SUMS.txt using the standard library."""
from pathlib import Path, PurePosixPath
import hashlib

BASE = Path(__file__).resolve().parent
entries = (BASE / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
for line in entries:
    expected, rel = line.split('  ', 1)
    f = (BASE / PurePosixPath(rel)).resolve()
    if not f.is_relative_to(BASE) or not f.is_file():
        raise ValueError(f'Missing or invalid release file {rel}')
    if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch in {rel}')
print(f'Archive checks passed for {len(entries)} files.')

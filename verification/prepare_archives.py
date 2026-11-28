"""Remove local paths from replay logs and update archive integrity references."""
import hashlib
import io
from pathlib import Path
import re
import sys
import zipfile

LOCAL = re.compile(rb'/Users/[^\s"\x27,]+')
PATTERNS = re.compile(rb'/Users/|/private/var/folders/|(?i:github_pat_|ghp_|sk-proj-)[A-Za-z0-9_]{12,}')
TEXT = ('.txt', '.md', '.log', '.json', '.py', '.cpp', '.hpp', '.sh', '.sha256')


def digest(data):
    return hashlib.sha256(data).hexdigest().encode()


def clean(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        entries = {n: archive.read(n) for n in archive.namelist()}
    original_hashes = {n: digest(b) for n, b in entries.items()}
    replacements = {}
    for name, body in entries.items():
        if name.endswith('.zip'):
            updated = clean(body)
            entries[name] = updated
            replacements[digest(body)] = digest(updated)
        elif name.endswith('.log'):
            entries[name] = LOCAL.sub(b'[local-path]', body)
    for name, body in entries.items():
        if name.endswith(TEXT) and not name.endswith('SHA256SUMS.txt'):
            for old, new in replacements.items():
                body = body.replace(old, new)
            assert not PATTERNS.search(body), name
            entries[name] = body
    for name, body in entries.items():
        if name.endswith('SHA256SUMS.txt'):
            lines = []
            for line in body.splitlines():
                old, rel = line.split(b'  ', 1)
                key = str(Path(name).parent / rel.decode())
                assert original_hashes[key] == old, key
                lines.append(digest(entries[key]) + b'  ' + rel)
            entries[name] = b'\n'.join(lines) + b'\n'
    if all(digest(body) == original_hashes[name] for name, body in entries.items()):
        return data
    result = io.BytesIO()
    with zipfile.ZipFile(result, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, body in entries.items():
            archive.writestr(name, body)
    return result.getvalue()


if __name__ == '__main__':
    source, destination = map(Path, sys.argv[1:])
    destination.write_bytes(clean(source.read_bytes()))

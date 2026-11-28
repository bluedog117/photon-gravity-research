"""Check release file hashes and all nested zip files."""
import hashlib
import io
from pathlib import Path
import stat
import zipfile

from prepare_archives import PATTERNS, TEXT

ROOT = Path(__file__).resolve().parents[1]


def check_zip(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        seen = set()
        for entry in archive.infolist():
            name = entry.filename
            path = Path(name)
            assert name not in seen
            seen.add(name)
            assert not path.is_absolute() and '..' not in path.parts
            assert not stat.S_ISLNK(entry.external_attr >> 16)
            if name.endswith('.zip'):
                check_zip(archive.read(entry))
            elif name.endswith(TEXT):
                assert not PATTERNS.search(archive.read(entry)), name
                if path.name == 'SHA256SUMS.txt':
                    for line in archive.read(entry).decode().splitlines():
                        checksum, rel = line.split('  ', 1)
                        member = archive.read((path.parent / rel).as_posix())
                        assert hashlib.sha256(member).hexdigest() == checksum, rel


def main():
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        hash_text, name = line.split('  ', 1)
        data = (ROOT/name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == hash_text, name
        if name.endswith('.zip'):
            check_zip(data)
    print('Release checksums, archive integrity and path scan passed.')


if __name__ == '__main__':
    main()

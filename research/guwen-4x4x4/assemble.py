"""Reconstruct the large numerical archives from their checked parts."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def local(name):
    p=(ROOT/name).resolve()
    if not p.is_relative_to(ROOT):raise ValueError("Invalid part path")
    return p
def main():
    for item in json.loads((ROOT/"parts.json").read_text()):
        dst=local(item["path"])
        if dst.exists():
            if dst.stat().st_size!=item["size"] or digest(dst)!=item["sha256"]:
                raise ValueError("Existing file differs: "+item["path"])
            continue
        tmp=dst.with_name(dst.name+".assembling")
        with tmp.open("xb") as out:
            try:
                for part in item["parts"]:
                    with local(part).open("rb") as src:
                        while chunk:=src.read(1024*1024):out.write(chunk)
            except BaseException:
                out.close()
                tmp.unlink()
                raise
        if tmp.stat().st_size!=item["size"] or digest(tmp)!=item["sha256"]:
            tmp.unlink()
            raise ValueError("Checksum mismatch: "+item["path"])
        if dst.exists():
            tmp.unlink()
            raise FileExistsError(dst)
        os.rename(tmp,dst)
        print("Reconstructed",item["path"],flush=True)
if __name__=="__main__":main()

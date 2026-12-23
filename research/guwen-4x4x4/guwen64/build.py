"""Compile the residual extension against the frozen round-62 definitions."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "guwen62"


def compile_in(out, names):
    out.mkdir(parents=True, exist_ok=True)
    # Reuse exactly the previous orbit ordering and the exact word-distance test.
    for file, start, end in [("shells", "using Mask =", "struct Parent"),
                             ("distance", "struct Decoder", "int main("),
                             ("full", "struct Action", "void moments(")]:
        source = (PARENT / (file + ".cpp")).read_text()
        suffix = "};\n" if file == "full" else ""
        (out / (file + ".hpp")).write_text(source[source.index(start):source.index(end)] + suffix)
    for name in names:
        subprocess.run(["clang++", "-O3", "-std=c++17", "-I", out, HERE / (name + ".cpp"),
                        "-o", out / name], check=True)

if __name__ == "__main__":
    import sys
    compile_in(Path(sys.argv[1]), sys.argv[2:])

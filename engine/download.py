"""Download only pinned data files. Never execute model repository code."""
import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1] / ".models" / "smollm2"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/{REVISION}"
FILES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}


def valid(path, digest):
    if not path.exists():
        return False
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest() == digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true", help="optional 360M checkpoint")
    args = parser.parse_args()
    base, root, files = BASE, ROOT, FILES.copy()
    if args.large:
        root = ROOT.parent / "smollm2-360m"
        rev = "a10cc1512eabd3dde888204e902eca88bddb4951"
        base = f"https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/{rev}"
        files.update({
            "config.json": "224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee",
            "model.safetensors": "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e",
        })
    root.mkdir(exist_ok=True, parents=True)
    for filename, digest in files.items():
        target = root / filename
        if not valid(target, digest):
            temp = root / (filename + ".part")
            if not valid(temp, digest):
                subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "2",
                            "--max-time", "900", "-o", str(temp), f"{base}/{filename}"],
                           check=True)
            if not valid(temp, digest):
                raise RuntimeError(f"unexpected SHA-256 for {filename}")
            temp.replace(target)
        print(f"verified {filename}")


if __name__ == "__main__":
    main()

"""Download the public source documents listed in data/sources.json.

Usage:
    python scripts/download_data.py          # skip files that already exist
    python scripts/download_data.py --force  # download everything again
"""
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def download(url: str, dest: Path) -> int:
    # curl uses the operating system's certificate store, which avoids
    # certificate errors that Python's bundled store gives on some machines.
    if shutil.which("curl"):
        result = subprocess.run(
            ["curl", "-sSL", "--fail", "-m", "120", "-A", HEADERS["User-Agent"], url],
            capture_output=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.decode(errors="ignore").strip())
        body = result.stdout
    else:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read()
    if not body.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")
    dest.write_bytes(body)
    return len(body)


def main() -> None:
    force = "--force" in sys.argv
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    failed = []
    for kb, docs in sources.items():
        (DATA / kb).mkdir(parents=True, exist_ok=True)
        for doc in docs:
            dest = DATA / kb / doc["file"]
            if dest.exists() and not force:
                print(f"[skip] {kb}/{doc['file']}")
                continue
            try:
                size = download(doc["url"], dest)
                print(f"[ok]   {kb}/{doc['file']} ({size / 1024:.0f} KB)")
            except Exception as exc:  # keep going, report at the end
                failed.append(f"{kb}/{doc['file']}: {exc}")
                print(f"[fail] {kb}/{doc['file']}: {exc}")
    if failed:
        print(f"\n{len(failed)} file(s) failed:")
        for f in failed:
            print("  -", f)
        sys.exit(1)


if __name__ == "__main__":
    main()

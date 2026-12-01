"""Download the public NASA documents listed in corpus/manifest.json into corpus/raw/."""
import hashlib
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "corpus" / "raw"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "corpus" / "manifest.json").read_text())
    for doc in manifest["documents"]:
        target = RAW / doc["file"]
        if target.exists() and target.stat().st_size > 0:
            print(f"have  {doc['file']}")
            continue
        print(f"fetch {doc['url']}")
        req = urllib.request.Request(doc["url"], headers={"User-Agent": "spacerag-fetch/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            target.write_bytes(resp.read())
        digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
        print(f"  saved {target.name} sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

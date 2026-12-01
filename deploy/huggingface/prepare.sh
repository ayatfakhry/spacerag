#!/usr/bin/env bash
# Assemble a folder that can be uploaded as a Hugging Face Docker Space.
# Usage: deploy/huggingface/prepare.sh /path/to/output-dir
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:?output directory required}"
rm -rf "$out" && mkdir -p "$out/corpus"
cp -r "$root/spacerag" "$root/scripts" "$out/"
find "$out" -name __pycache__ -type d -prune -exec rm -rf {} +
cp "$root/corpus/manifest.json" "$out/corpus/"
cp "$root/requirements.txt" "$out/"
cp "$here/Dockerfile" "$here/README.md" "$out/"
echo "Space folder ready in $out"

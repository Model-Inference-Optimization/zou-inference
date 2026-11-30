#!/usr/bin/env bash
set -euo pipefail
# Validate the archive and show the build/run recipe; no build unless requested.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -I "$root/container/verify_archive.py" --root "$root"
if [[ "${1:---check}" == --build ]]; then
  exec docker build -f "$root/container/Dockerfile" -t zou-c128:be47189f3 "$root"
fi
if [[ "${1:---check}" != --check ]]; then
  printf 'Usage: %s [--check|--build]\n' "$0" >&2
  exit 2
fi
printf 'Archive passed. Image is not built by --check.\n'
printf 'Build: bash container/prepare_container.sh --build\n'

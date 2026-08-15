#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Stage the Cholec-tinytools dataset. This should be run once, on the login node.
#
#   bash scripts/get_data.sh                     # -> ./data/cholec-tinytools
#   bash scripts/get_data.sh /storage/projects/prof/proj/data
#
# The reason for staging on the login node rather than within a job:
#   - compute nodes may have no route to the external network, in which case the
#     download blocks until the wall-clock limit expires, consuming a GPU
#     allocation without performing any work;
#   - downloading the same 44 MB in every job, or in every array task, wastes
#     both bandwidth and queue time;
#   - a job that depends on network availability will fail for reasons unrelated
#     to the code under test.
#
# Stage the data once, direct jobs to it through $CHOLEC_DATA_ROOT, and exclude
# it from version control.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

URL="https://s3.unistra.fr/camma_public/github/ai4surgery/cholec-tinytools.zip"
DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data}"
TARGET="$DEST/cholec-tinytools"

# The script is idempotent, so it may safely be re-run and may safely be
# documented as the first step in a README.
if [ -d "$TARGET/train" ]; then
  echo "Dataset already present at $TARGET"
  echo "Images: $(find "$TARGET" -name '*.png' | wc -l) (expected 1999)"
  echo
  echo "Point your jobs at it with:"
  echo "  export CHOLEC_DATA_ROOT=$TARGET"
  exit 0
fi

echo "Downloading Cholec-tinytools (~44 MB) to $DEST ..."
mkdir -p "$DEST"
cd "$DEST"

if command -v wget >/dev/null 2>&1; then
  wget -q --show-progress -O cholec-tinytools.zip "$URL"
elif command -v curl >/dev/null 2>&1; then
  curl -fL --progress-bar -o cholec-tinytools.zip "$URL"
else
  echo "ERROR: neither wget nor curl is available." >&2
  echo "Download $URL on your laptop and copy it over with:" >&2
  echo "  rsync -avz cholec-tinytools.zip <user>@10.24.6.55:$DEST/" >&2
  exit 1
fi

echo "Extracting ..."
unzip -q cholec-tinytools.zip
rm -f cholec-tinytools.zip

COUNT=$(find "$TARGET" -name '*.png' | wc -l)
echo
echo "Done: $TARGET"
echo "Images: $COUNT (expected 1999)"
[ "$COUNT" -eq 1999 ] || echo "WARNING: unexpected image count. The download may be incomplete."
echo
echo "  train      1200   clipper 246  grasper 417  hook 407  scissor 130"
echo "  validation  200"
echo "  test        599"
echo
echo "Point your jobs at it with:"
echo "  export CHOLEC_DATA_ROOT=$TARGET"
echo
echo "Licence: CC-BY-NC-SA 4.0, for non-commercial use only. See $TARGET/LICENSE."
echo "Work published using this dataset should cite Twinanda et al. 2016 (EndoNet)"
echo "and Vardazaryan et al. 2018. See README.md."

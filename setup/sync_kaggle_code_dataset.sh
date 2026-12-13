#!/usr/bin/env bash
# Repackage vislm/, experiments/{blt_qwen,hnet_qwen}/, setup/, tests/ and the uv.lock export into the Kaggle
# Dataset that Kaggle training kernels mount (see phases/phase-2-small-train.md). Run
# this after any change to vislm/ before pushing a Kaggle training kernel.
# Another account: KAGGLE_CONFIG_DIR=<dir with its kaggle.json> KAGGLE_OWNER=<its username>.
set -euo pipefail
OWNER="${KAGGLE_OWNER:-nguyennn263}"
KAGGLE="${KAGGLE:-kaggle}"

EXPORT_DIR="$(mktemp -d)"
trap 'rm -rf "$EXPORT_DIR"' EXIT

cp -R vislm "$EXPORT_DIR/"
cp -R setup "$EXPORT_DIR/"
# Kernels pip-install this export of uv.lock, so Kaggle runs the same pinned stack as `uv sync --extra kernels`
cp pyproject.toml uv.lock "$EXPORT_DIR/"
uv export --frozen --extra kernels --no-dev --no-emit-project --no-hashes --quiet -o "$EXPORT_DIR/requirements-kaggle.txt"
# BLT-/H-Net-on-Qwen testbeds: configs at their repo-relative path + tests (run in the smoke kernels)
mkdir -p "$EXPORT_DIR/experiments"
cp -R experiments/blt_qwen experiments/hnet_qwen "$EXPORT_DIR/experiments/"
cp -R tests "$EXPORT_DIR/"
find "$EXPORT_DIR" -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

cat > "$EXPORT_DIR/dataset-metadata.json" << EOF
{
  "title": "vislm-research-code",
  "id": "$OWNER/vislm-research-code",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

if $KAGGLE datasets files $OWNER/vislm-research-code >/dev/null 2>&1; then
  $KAGGLE datasets version -p "$EXPORT_DIR" -m "sync $(date -u +%Y%m%dT%H%M%SZ)" --dir-mode zip
else
  $KAGGLE datasets create -p "$EXPORT_DIR" --dir-mode zip
fi

echo "Mounted at /kaggle/input/datasets/$OWNER/vislm-research-code/ in kernels with dataset_sources: [\"$OWNER/vislm-research-code\"]"

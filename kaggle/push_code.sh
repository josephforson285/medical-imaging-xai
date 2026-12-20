#!/usr/bin/env bash
# Upload the committed code (HEAD) as a new version of the private Kaggle
# dataset josephforson/medical-imaging-xai-code, for use by Kaggle jobs.
#
# Only committed files are sent (git archive). Kaggle unpacks the archive on
# upload, so a COMMIT file records which commit it is. Refuses to run with
# uncommitted changes in the bundled paths.
#
# Usage: kaggle/push_code.sh "<version message>"
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

PATHS=(src tests pytest.ini results/data_checks/split_counts.json scripts/analyse.py results/confirmatory/weights_sha256.json
       scripts/analyse_gradcam.py scripts/time_cpu.py results/evaluation/logits.npz results/evaluation/analysis.json)
MESSAGE="${1:?version message required}"

if [ -n "$(git status --porcelain -- "${PATHS[@]}")" ]; then
  echo "Uncommitted changes in ${PATHS[*]}; commit first." >&2
  exit 1
fi

COMMIT=$(git rev-parse --short HEAD)
DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT

git archive --format=tar.gz --add-virtual-file="COMMIT:$COMMIT" \
  -o "$DIR/code-$COMMIT.tar.gz" HEAD "${PATHS[@]}"
cat > "$DIR/dataset-metadata.json" <<EOF
{
  "title": "medical-imaging-xai code",
  "subtitle": "git archive of the project code for running tests and training jobs",
  "description": "Private. git archive of one commit of Joseph Forson's medical-imaging-xai project (see the COMMIT file). All rights reserved.",
  "id": "josephforson/medical-imaging-xai-code",
  "licenses": [{"name": "other"}]
}
EOF

kaggle datasets version -p "$DIR" -m "$MESSAGE (commit $COMMIT)" -r skip
echo "Pushed commit $COMMIT"

#!/usr/bin/env bash
# Run the resumable ViCo trajectory-synthesis pipeline.
#
#   bash scripts/run_synthesis.sh
#   bash scripts/run_synthesis.sh --source vico_train --limit 10
#   SYNTHESIS_WORKERS=8 SYNTHESIS_TIMEOUT=3600 bash scripts/run_synthesis.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

exec python -m vico.sft.synthesize \
  --workers "${SYNTHESIS_WORKERS:-1}" \
  --timeout-seconds "${SYNTHESIS_TIMEOUT:-1800}" \
  "$@"

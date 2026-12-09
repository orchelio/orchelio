#!/usr/bin/env bash
# Dependency vulnerability scan: the locked runtime dependencies of all packages
# (no dev group, no workspace members) against the PyPI advisory database via pip-audit.
#   bash scripts/audit.sh          # exit 1 on any known vulnerability (bash: needs pipefail)
# Same command runs in CI (.github/workflows/ci.yml, job `audit`).
set -euo pipefail
cd "$(dirname "$0")/.."
req="$(mktemp "${TMPDIR:-/tmp}/audit-req.XXXXXX")"   # template form works on both GNU and BSD mktemp
uv export --all-packages --no-dev --no-hashes --no-emit-workspace -o "$req" >/dev/null
echo "auditing $(grep -c '==' "$req") pinned runtime dependencies"
uvx pip-audit -r "$req" --no-deps --progress-spinner off --strict
rm -f "$req"

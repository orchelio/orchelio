#!/usr/bin/env bash
# CI guard: the product name may appear only in
#   - docs and READMEs (prose)
#   - packaging metadata (pyproject.toml, uv.lock) and the import root directory name
#   - branding.py (the single code location for the name)
#   - import statements (`from orchelio...` / `import orchelio`) in tests and packages
#   - the environment-variable namespace (ORCHELIO_*), which is itself built from branding.ENV_PREFIX
#   - tests and developer scripts (not shipped)
# Any other occurrence in code must go through branding.py constants. Exit 1 if one is found.
set -euo pipefail
cd "$(dirname "$0")/.."

# (GNU grep prints ./path, BSD/macOS grep prints path — accept both)
ALLOWED_PATHS='^(\./)?(README\.md|CLAUDE\.md|CHANGELOG\.md|LICENSE|NOTICE|TRADEMARKS\.md|CONTRIBUTING\.md|SECURITY\.md|packages/[^/]+/(LICENSE|NOTICE)|uv\.lock|pyproject\.toml|Dockerfile|docker-compose\.yml|\.dockerignore|docs/|examples/|scripts/|packages/[^/]+/tests/|\.github/|packages/[^/]+/README\.md|packages/[^/]+/pyproject\.toml|packages/orchelio/src/orchelio/branding\.py|packages/orchelio-core/src/orchelio_core/__init__\.py|packages/orchelio-core/tests/route_utility\.py|packages/orchelio-core/tests/test_route_utility_ported\.py|packages/orchelio-daemon/src/orchelio_daemon/__init__\.py|packages/orchelio-daemon/tests/answer_extraction\.py|packages/orchelio-daemon/tests/test_answer_extraction_ported\.py)'
# import statements of either package root, and references to the import root `orchelio_core` (a package
# name), are not brand literals
ALLOWED_LINES=':[0-9]+:([[:space:]]*(from orchelio[._ ]|import orchelio\b)|.*orchelio_core|.*orchelio_daemon|.*ORCHELIO_[A-Z0-9_]+)'

hits=$(grep -rIn -i 'orchelio' . \
    --exclude-dir=.venv --exclude-dir=.git --exclude-dir=node_modules \
    --exclude-dir=.pytest_cache --exclude-dir=.ruff_cache --exclude-dir=.mypy_cache --exclude-dir=__pycache__ \
  | grep -v -E "$ALLOWED_PATHS" \
  | grep -v -E "$ALLOWED_LINES" || true)

if [[ -n "$hits" ]]; then
  echo "Brand literal found outside branding.py / docs / packaging:"
  echo "$hits"
  exit 1
fi
echo "branding check OK"

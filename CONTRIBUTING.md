# Contributing

Thank you for helping. This repository is the Orchelio daemon (the part that runs on your machine)
under the Apache License 2.0. The measured tables and the cloud service live elsewhere and are not
open source.

## How to take part

- Bug reports and feature requests: open an issue. Say what you ran, what you expected and what
  happened; `orchelio version` and `orchelio status` help.
- Pull requests are not accepted yet. We will open them once the first release has settled; until
  then, an issue is the way to propose a change. The daemon's HTTP surface is a contract
  (`docs/contract_v1.md`), so a change there starts as a change to that document.
- Security problems: not in an issue — see `SECURITY.md`.

## Development

```
uv sync --all-packages
uv run pytest -q
uv run ruff check .
bash scripts/check_branding.sh
```

- Supported Python: 3.11–3.13. The code still keeps to syntax that Python 3.10 can import
  (`requires-python >= 3.10`), so no 3.11-only syntax.
- Product names stay in `packages/orchelio/src/orchelio/branding.py` (the branding check enforces it).
- Tests live next to each package; the contract document is checked against the types by
  `packages/orchelio/tests/test_contract_doc.py`.

## Trademarks

"Orchelio" is a trademark of MindTech LLC; see `TRADEMARKS.md`. A fork should use its own name.

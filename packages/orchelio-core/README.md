# orchelio-core

The text side of routing. Pure functions over plain dicts; no HTTP, no Ollama, no files except the
loaders in `pool.py`.

Not in this package: the *selection* — the candidate table, the utility that ranks it, the statistics
tables and their loaders, the "worth adding" gains. That runs in Orchelio Cloud (contract §11);
`route()` hands the text-free `Features` to whatever `selector` it is given, and the daemon's is the
cloud client.

| module | role |
|:--|:--|
| `utility.py` | what one LLM costs and how long it takes; the decisions made after LLMs have answered (agreement, majority) |
| `format.py`, `format_i18n.py` | output format from the final prompt (mc / cls / gen / code), in English and ten other languages |
| `prompts.py` | the final prompt an LLM would receive (token counting, format inference) and the text the classifier reads |
| `pool.py` | the `Pool` type and the daemon's light pool (LLM list + speed tables; the statistics never leave the cloud) |
| `declared.py` | LLMs the user declares in `rules.models`: not in the measured tables, routable with the user's own quality estimate |
| `suggest.py` | `ModelGain`, the wire shape of one "worth adding" suggestion (computed on the cloud) |
| `dispatcher.py` | the category classifier (sentence embedding + linear head). Heavy; loaded lazily |
| `confidence.py` | logprob features → confidence score |
| `route.py` | `route(...)` → internal Plan: static rules, eligibility, the `Features` for the selector |

"""Routing brain (the product name lives in orchelio.branding).

Heavy dependencies (the classifier's embedding runtime) are imported lazily inside
`dispatcher`; importing this package stays light.
"""

from . import confidence, declared, format, pool, prompts, route, suggest, utility

# `dispatcher` is importable but not imported here: it pulls its embedding backend lazily.
__all__ = ["confidence", "declared", "format", "pool", "prompts", "route", "suggest", "utility"]

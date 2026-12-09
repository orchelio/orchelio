"""SDK package (the product name lives in branding.py).

Public surface:
    - schemas: the contract types (RouteRequest / RouteResponse / ...)
    - branding: product constants
"""

from . import branding, schemas
from .branding import package_version

__version__ = package_version()

__all__ = ["branding", "schemas", "__version__"]

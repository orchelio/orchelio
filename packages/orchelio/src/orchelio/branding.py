"""Single place that knows the product's name.

Everything user-visible that carries the brand must go through these constants:
display names, User-Agent, env var prefix, config dir, default API host, reserved
model id, header prefix. Nowhere else in the code base may the literal brand
string appear (CI greps for it). Renaming the product = editing this file, the
distribution name in pyproject.toml, and the src/<package>/ directory.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

PACKAGE_NAME = "orchelio"            # distribution + import name
PRODUCT_NAME = "Orchelio"            # human-readable product name
ENV_PREFIX = "ORCHELIO_"             # ORCHELIO_API_KEY, ORCHELIO_BASE_URL, ...
APP_DIR_NAME = "orchelio"            # ~/.config/<APP_DIR_NAME>/, cache dirs
HEADER_PREFIX = "X-Orchelio-"        # e.g. X-Orchelio-Plan-Kind (X-Request-Id is brand-neutral)
RESERVED_MODEL_ID = "orchelio"       # the model id that means "let the router decide" in integrations

# The daemon runs on the user's machine, so the default endpoint is the local daemon (settings.port).
DEFAULT_BASE_URL = "http://127.0.0.1:8765/v1"
DOCS_URL = "https://orchelio.com"
DEFAULT_CLOUD_URL = "https://api.orchelio.com"   # contract §11: the cloud (tables + selection), /cloud/v1/...

# Default pool ids exposed by the server (see contract §4). Brand-neutral on purpose.
DEFAULT_POOL_OSS_LOCAL = "oss-local"
DEFAULT_POOL_COMMERCIAL = "commercial"


def package_version() -> str:
    try:
        return _dist_version(PACKAGE_NAME)
    except PackageNotFoundError:  # running from a source checkout without install
        return "0.0.0+local"


def user_agent() -> str:
    return f"{PACKAGE_NAME}/{package_version()}"

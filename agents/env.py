"""Read the hosted API key from the environment or a git-ignored ``.env`` file.

The key is returned to the caller only; it is never printed, logged, written to a result
file or put into ``os.environ`` (so child processes do not inherit it). Error messages name
the variable, never its value. Uses the standard library rather than a dotenv dependency:
only ``NAME=value`` lines are understood, with optional quotes and ``export``.
"""

from __future__ import annotations

import os
from pathlib import Path


class MissingAPIKeyError(RuntimeError):
    pass


def read_api_key(var: str, env_file: Path) -> str:
    """The value of ``var`` from the environment, else from ``env_file``."""
    value = os.environ.get(var, "").strip()
    if value:
        return value
    if env_file.is_file():
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = line.removeprefix("export ").strip()
            name, sep, rest = line.partition("=")
            if sep and name.strip() == var:
                value = rest.strip().strip("'\"").strip()
                if value:
                    return value
    raise MissingAPIKeyError(f"{var} is not set in the environment or in {env_file}")


def api_key_present(var: str, env_file: Path) -> bool:
    """Whether a non-empty key is available (for status messages that must not show it)."""
    try:
        read_api_key(var, env_file)
    except MissingAPIKeyError:
        return False
    return True

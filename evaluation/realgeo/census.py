"""Census API key loader (v3, D7).

Reads ``CENSUS_API_KEY`` from the project ``.env`` file. A value already set in the shell
environment takes precedence over the file (python-dotenv ``override=False``). The key is
never printed or written to a manifest.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
KEY_VAR = "CENSUS_API_KEY"
PLACEHOLDER = "paste-your-key-here"


class MissingCensusKeyError(RuntimeError):
    """Raised when no usable Census key is configured."""


def load_census_key(env_file: Path = ENV_FILE) -> str:
    """Return the Census API key, or raise ``MissingCensusKeyError``."""
    load_dotenv(dotenv_path=env_file, override=False)
    key = os.environ.get(KEY_VAR, "").strip()
    if not key or key == PLACEHOLDER:
        raise MissingCensusKeyError(
            f"{KEY_VAR} is not set. Put it in {env_file} or export it in the shell."
        )
    return key

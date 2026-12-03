"""API keys, kept out of git (the repo is public): the environment variable <NAME>_API_KEY,
else the file ~/.config/stretch_swag/<name>_key (one line, chmod 600)."""

import os
import pathlib


def api_key(name: str) -> str:
    key = os.environ.get(f"{name.upper()}_API_KEY", "").strip()
    path = pathlib.Path.home() / ".config" / "stretch_swag" / f"{name}_key"
    if not key and path.exists():
        key = path.read_text().strip()
    return key

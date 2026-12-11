"""Read personal settings from config.toml in the repo root (copied from config.example.toml).

Everywhere the code needs the Google Drive content folder, it calls content_dir(); other settings
(embedding model, Qdrant, whisper, Drive API) come from setting(section, key, default, env).

  from project_config import content_dir
  folder = content_dir()          # Path to the content folder; clear error if not set up
  out = output_dir()              # where generated videos / CSVs are saved (output_dir, else ./outputs)

Check your setup (and find your content folder):
  poetry run python src/project_config.py

The environment variables CONTENT_DIR / OUTPUT_DIR override config.toml (handy for Docker or one-off runs).
"""
from __future__ import annotations

import os
import platform
import string
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = REPO_ROOT / "config.toml"
EXAMPLE_FILE = REPO_ROOT / "config.example.toml"
CONTENT_SUBPATH = Path("Shared drives") / "HFundsMarketing" / "content"


class ConfigError(RuntimeError):
    """Settings missing or wrong; the message says how to fix it."""


def load_config() -> dict:
    if not CONFIG_FILE.exists():
        return {}
    try:
        with CONFIG_FILE.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"{CONFIG_FILE.name} has a syntax error: {exc}\n"
            "Tip: put paths in single quotes, e.g.  content_dir = 'G:\\Shared drives\\HFundsMarketing\\content'"
        ) from exc


def setting(section: str, key: str, default=None, env: str | None = None):
    """One value from config.toml: the env var `env` if set, else [section] key, else default.

    Empty strings in config.toml count as "not set", so the example file can list every option.
    """
    if env and os.environ.get(env):
        return os.environ[env]
    try:
        value = load_config().get(section, {}).get(key)
    except ConfigError:
        value = None
    return default if value is None or (isinstance(value, str) and not value.strip()) else value


def content_dir(must_exist: bool = True) -> Path:
    """The Google Drive content folder from config.toml (or the CONTENT_DIR env var)."""
    value = os.environ.get("CONTENT_DIR") or load_config().get("google_drive", {}).get("content_dir", "")
    if not str(value).strip():
        how = (f"Copy {EXAMPLE_FILE.name} to {CONFIG_FILE.name} in the repo root"
               if not CONFIG_FILE.exists() else f"Open {CONFIG_FILE.name} in the repo root")
        raise ConfigError(
            f"The Google Drive content folder isn't set.\n{how} and set content_dir to your path.\n"
            "Run  poetry run python src/project_config.py  to find it."
        )
    path = Path(str(value).strip()).expanduser()
    if must_exist and not path.is_dir():
        raise ConfigError(
            f"content_dir in {CONFIG_FILE.name} doesn't exist: {path}\n"
            "Is Google Drive for Desktop running and signed in? Is the path right?"
        )
    return path


def _writable_dir(name: str, value: str, default: Path) -> Path:
    """A folder for generated files: `value` (or `default` if empty), never inside the content folder.

    Created if missing (only the last folder: its parent must exist, so a typo can't create a
    stray folder tree in Drive). Originals in the content folder are only read.
    """
    path = Path(str(value).strip()).expanduser() if str(value).strip() else default
    try:
        content = content_dir(must_exist=False).resolve()
    except ConfigError:
        content = None
    if content and (path.resolve() == content or content in path.resolve().parents):
        raise ConfigError(f"{name} must not be inside the content folder (originals are read-only): {path}")
    if not path.is_dir():
        if not path.parent.is_dir():
            raise ConfigError(f"{name}'s parent folder doesn't exist: {path.parent}\n"
                              f"Check {name} in config.toml (is Google Drive for Desktop running?)")
        path.mkdir()
    return path


def output_dir() -> Path:
    """Where generated files go: output_dir in config.toml (or the OUTPUT_DIR env var), else ./outputs."""
    value = os.environ.get("OUTPUT_DIR") or load_config().get("google_drive", {}).get("output_dir", "")
    return _writable_dir("output_dir", value, REPO_ROOT / "outputs")


def qa_dir() -> Path:
    """Where long-form Q&A videos go: qa_dir in config.toml (or QA_DIR), else <output_dir>/qa."""
    value = os.environ.get("QA_DIR") or load_config().get("google_drive", {}).get("qa_dir", "")
    return _writable_dir("qa_dir", value, output_dir() / "qa")


def reranked_dir() -> Path:
    """Where reranked videos go: reranked_dir in config.toml (or RERANKED_DIR), else <output_dir>/reranked."""
    value = os.environ.get("RERANKED_DIR") or load_config().get("google_drive", {}).get("reranked_dir", "")
    return _writable_dir("reranked_dir", value, output_dir() / "reranked")


def find_content_dirs() -> list[Path]:
    """Content folders Google Drive for Desktop shows on this computer."""
    candidates = []
    if platform.system() == "Darwin":
        candidates += sorted((Path.home() / "Library" / "CloudStorage").glob("GoogleDrive-*"))
        candidates.append(Path("/Volumes/GoogleDrive"))
    elif platform.system() == "Windows":
        candidates += [Path(f"{letter}:\\") for letter in string.ascii_uppercase[3:]]  # D: .. Z:
    else:
        candidates += sorted(Path.home().glob("*[Gg]oogle*[Dd]rive*"))
    return [root / CONTENT_SUBPATH for root in candidates if (root / CONTENT_SUBPATH).is_dir()]


def main() -> int:
    print(f"Settings file: {CONFIG_FILE}  ({'found' if CONFIG_FILE.exists() else 'MISSING'})")
    try:
        print(f"content_dir:   {content_dir()}  OK")
        print(f"output_dir:    {output_dir()}  OK")
        return 0
    except ConfigError as exc:
        print(f"\nProblem: {exc}\n")
    found = find_content_dirs()
    if found:
        print("Content folders found on this computer (use one of these in config.toml):")
        for path in found:
            print(f"  content_dir = '{path}'")
    else:
        print("No Google Drive content folder found automatically. Open Google Drive for Desktop,")
        print("find Shared drives > HFundsMarketing > content, and copy that folder's path.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

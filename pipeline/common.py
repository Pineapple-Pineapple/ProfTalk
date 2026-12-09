"""Shared pipeline plumbing: settings, data paths, atomic file writes, logging."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time
from dataclasses import dataclass

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_settings() -> dict:
    path = REPO_ROOT / "settings.yaml"
    try:
        return yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError:
        sys.exit(f"Error: {path} not found. Create it before running the pipeline.")


@dataclass(frozen=True)
class Paths:
    raw: pathlib.Path        # scraped source data (pipeline-only)
    artifacts: pathlib.Path  # CSV/JSON the API reads
    vector_db: pathlib.Path  # Chroma store the API reads

    @property
    def data_root(self) -> pathlib.Path:
        return self.vector_db.parent

    @property
    def staging(self) -> pathlib.Path:
        return self.data_root / ".staging"

    @property
    def previous(self) -> pathlib.Path:
        return self.data_root / ".previous"

    @property
    def manifest(self) -> pathlib.Path:
        return self.data_root / "manifest.json"

    @classmethod
    def from_settings(cls, settings: dict) -> "Paths":
        def resolve(key):
            try:
                p = pathlib.Path(settings[key])
            except KeyError:
                sys.exit(f"Error: missing required key '{key}' in settings.yaml")
            return p if p.is_absolute() else REPO_ROOT / p
        return cls(resolve("output_dir"), resolve("artifacts_dir"), resolve("vector_db_dir"))


def atomic_write_text(path: pathlib.Path, text: str) -> None:
    """Write via a temp file + rename, so readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: pathlib.Path, obj, indent: int | None = 2) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent))


def read_json(path: pathlib.Path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

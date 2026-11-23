"""Paths, configuration and secrets shared across the pipeline."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PATHS = {
    "raw": ROOT / "data" / "raw",
    "processed": ROOT / "data" / "processed",
    "figures": ROOT / "outputs" / "figures",
    "tables": ROOT / "outputs" / "tables",
    "spec": ROOT / "spec" / "main_spec.yaml",
    "sources": ROOT / "config" / "sources.yaml",
    "manifest": ROOT / "data" / "raw" / "MANIFEST.json",
}


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


@lru_cache
def spec() -> dict:
    """The main specification (spec/main_spec.yaml)."""
    return _load_yaml(PATHS["spec"])


@lru_cache
def sources() -> dict:
    """Data sources and series IDs (config/sources.yaml)."""
    return _load_yaml(PATHS["sources"])


def fred_api_key() -> str:
    """Read the FRED API key from the environment or a .env file."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        sys.exit("FRED_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def not_implemented(step: int, what: str) -> None:
    """Stop a pipeline stage that has not been built yet, without pretending it ran."""
    sys.exit(f"{what} is not built yet (step {step} in the plan).")

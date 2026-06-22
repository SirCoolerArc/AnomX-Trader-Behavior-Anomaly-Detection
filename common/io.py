"""Shared path/config helpers so every modeling script runs standalone."""
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def resolve(rel_path: str) -> Path:
    """Resolve a repo-relative path to an absolute Path."""
    return REPO_ROOT / rel_path


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}")

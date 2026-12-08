"""Carregamento da configuração e resolução de caminhos."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


class Config:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        text = self.path.read_text(encoding="utf-8")
        self.data: dict[str, Any] = yaml.safe_load(text) or {}
        self.sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        self.root = (self.path.parent / self.data.get("root", "..")).resolve()

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def section(self, name: str) -> dict:
        return self.data.get(name) or {}

    def p(self, key: str) -> Path:
        """Caminho absoluto de uma entrada de `paths`."""
        return self.root / self.data["paths"][key]

    def abs(self, rel: str | Path) -> Path:
        rel = Path(rel)
        return rel if rel.is_absolute() else self.root / rel

    def rel(self, path: str | Path) -> str:
        try:
            return Path(path).resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

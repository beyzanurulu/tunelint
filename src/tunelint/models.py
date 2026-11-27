"""Example, Finding ve Config veri sınıfları."""

from dataclasses import dataclass
from typing import Any, Literal

Severity = Literal["error", "warning"]


@dataclass
class Example:
    id: int  # dosyadaki satır numarası (1'den başlar)
    prompt: str
    response: str
    raw: Any  # dosyadan okunan ham kayıt, temiz çıktıya olduğu gibi yazılır

    @property
    def is_chat(self) -> bool:
        return isinstance(self.raw, dict) and "messages" in self.raw


@dataclass
class Finding:
    check: str
    severity: Severity
    example_ids: list[int]
    message: str


@dataclass
class Config:
    model: str | None = None
    max_tokens: int = 2048
    min_tokens: int = 5
    near_dup_threshold: float = 0.85
    conflict_threshold: float = 0.5

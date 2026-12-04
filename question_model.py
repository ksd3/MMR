"""Shared question format for the practice decks."""

from dataclasses import dataclass
from textwrap import dedent


@dataclass(frozen=True)
class Question:
    id: str
    topic: str
    level: str
    title: str
    prompt: str
    example: str
    checks: str
    provided_code: str = ""

    def __post_init__(self):
        for field in ("example", "checks", "provided_code"):
            object.__setattr__(self, field, dedent(getattr(self, field)).strip())

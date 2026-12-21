from __future__ import annotations

from pathlib import Path

from .base import BaseParser, ParseOptions, Run


class ParserManager:
    """Registered parsers, tried in registration order."""

    def __init__(self):
        self._parsers: dict[str, BaseParser] = {}

    def register(self, parser_cls: type[BaseParser]) -> None:
        inst = parser_cls()
        self._parsers[inst.name] = inst

    def pick(self, d: Path) -> BaseParser:
        for p in self._parsers.values():
            if p.detect(d):
                return p
        raise ValueError("no supported parser detected")


manager = ParserManager()

# import concrete parsers and register
from .af2 import AF2Parser
from .af3 import AF3Parser
from .boltz import Boltz2Parser

manager.register(AF2Parser)
manager.register(AF3Parser)
manager.register(Boltz2Parser)

pick_parser = manager.pick
register_parser = manager.register

__all__ = [
    "AF2Parser",
    "AF3Parser",
    "BaseParser",
    "Boltz2Parser",
    "ParseOptions",
    "ParserManager",
    "Run",
    "manager",
    "pick_parser",
    "register_parser",
]

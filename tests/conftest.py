"""Gemeinsame Fixtures: der Kapazitätsfall und sein zweiter Fall (ausgedachte Zahlen, GE)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nue_scenario as S  # noqa: E402


@pytest.fixture
def case():
    """Kapazitätsfall: G = +200 oder -100 (je 1/2), K = sicher +30."""
    return S.CASES["Kapazitätsfall"]


@pytest.fixture
def case2():
    """Zweiter Fall: G = +200 oder -50 (je 1/2), K = sicher +30."""
    return S.CASES["Zweiter Fall (größerer Vorsprung)"]

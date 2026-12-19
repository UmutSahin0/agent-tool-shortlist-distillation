import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import generate_all  # noqa: E402


@pytest.fixture(scope="session")
def all_tasks():
    return generate_all()


@pytest.fixture(scope="session")
def by_family(all_tasks):
    out = {}
    for t in all_tasks:
        out.setdefault(t.template_family, []).append(t)
    return out

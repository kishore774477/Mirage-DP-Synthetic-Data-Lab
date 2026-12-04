import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["MIRAGE_SEED"] = "1"

from mirage.data import generate_real   # noqa: E402


@pytest.fixture(scope="session")
def real():
    return generate_real(2000, seed=1)


@pytest.fixture(scope="session")
def real_test():
    return generate_real(500, seed=50_001)

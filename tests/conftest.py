from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def train_path() -> Path:
    return EXAMPLES / "train.jsonl"


@pytest.fixture
def eval_path() -> Path:
    return EXAMPLES / "eval.jsonl"

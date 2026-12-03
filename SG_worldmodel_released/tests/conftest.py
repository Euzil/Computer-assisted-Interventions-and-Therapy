import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


@pytest.fixture(params=["gallbladder", "pancreas"])
def organ(request):
    if not (ROOT / "checkpoints/gallbladder_final.pt").exists():
        pytest.skip("Numerical migration checks require the local artifact package")
    return request.param

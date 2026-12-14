import numpy as np
import pytest

from medharm.data import to_float01
from medharm.data.synthetic import make_toy_dataset


@pytest.fixture(scope="session")
def toy_images() -> dict[str, list[np.ndarray]]:
    data = make_toy_dataset(4, size=128, seed=0)
    return {s: [to_float01(im) for im in ims] for s, ims in data.items()}

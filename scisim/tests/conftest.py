"""Shared settings. Experiments and reports written by tests go to a temporary folder."""

import os
import tempfile

import numpy as np
import pytest

os.environ["SCISIM_HOME"] = tempfile.mkdtemp(prefix="scisim-tests-")


@pytest.fixture
def rng():
    return np.random.default_rng(20261227)

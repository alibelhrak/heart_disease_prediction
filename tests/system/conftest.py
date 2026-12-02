"""Test data for the system tests. The running system itself comes from
tests/harness.py (system, start_system)."""
import pytest

from tests.conftest import generated_dataset, make_raw_df


def to_csv(df) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.fixture(scope="session")
def dataset_920(tmp_path_factory) -> bytes:
    """The project's own 920-row dataset (data/raw/generate.py), as a file a
    clinician would upload. It has blank cells, like the real UCI data."""
    df = generated_dataset(tmp_path_factory.mktemp("dataset"))
    return to_csv(df.drop(columns=["num"]))


@pytest.fixture
def patients_csv():
    def make(n=10, seed=0, missing=False):
        return to_csv(make_raw_df(n=n, seed=seed, missing=missing).drop(columns=["num"]))
    return make

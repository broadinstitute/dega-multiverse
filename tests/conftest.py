from pathlib import Path

import pytest

TESTS = Path(__file__).parent


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own $DEGA_MULTIVERSE_HOME and sees the test methods."""
    home = tmp_path / "home"
    monkeypatch.setenv("DEGA_MULTIVERSE_HOME", str(home))
    monkeypatch.setenv("DEGA_MULTIVERSE_METHODS_PATH", str(TESTS / "methods"))
    monkeypatch.setenv("DEGA_MULTIVERSE_IDLE_EXIT_S", "2")
    monkeypatch.setenv("DEGA_MULTIVERSE_ACCELERATOR", "cpu")
    yield home
    from dega_multiverse import supervisor

    if supervisor.is_running():
        supervisor.stop_supervisor(timeout=15)


@pytest.fixture
def adata():
    from dega_multiverse.synthetic import make_dataset

    return make_dataset(n_cells=500, n_genes=40, seed=1)


@pytest.fixture
def mv(adata, tmp_path):
    import dega_multiverse as dmv

    return dmv.prepare(adata, tmp_path / "mv", obs_columns=["cell_type", "cluster"], provenance="synthetic test data")


def run_inline(mv, analyses=None, **kwargs):
    from dega_multiverse.runner import submit

    return submit(mv, analyses, inline=True, show=False, **kwargs)

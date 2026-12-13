from dega_multiverse.cli import main


def test_cli_end_to_end(adata, tmp_path, capsys):
    h5ad = tmp_path / "in.h5ad"
    adata.write_h5ad(h5ad)
    work = str(tmp_path / "w")
    assert main(["prepare", str(h5ad), work, "--obs-columns", "cell_type"]) == 0
    assert main(["sweep", work, "dummy", "--grid", "n_bands=2,3"]) == 0
    assert main(["methods"]) == 0
    assert "dummy_b2" in capsys.readouterr().out
    import dega_multiverse as dmv
    from conftest import run_inline

    run_inline(dmv.open(work))
    assert main(["status", work]) == 0
    assert "done" in capsys.readouterr().out
    out = tmp_path / "c.h5ad"
    assert main(["collect", work, str(out)]) == 0 and out.exists()


def test_method_new(tmp_path):
    assert main(["method", "new", "mymethod", "--dir", str(tmp_path)]) == 0
    from dega_multiverse.registry import load_method

    m = load_method(tmp_path / "mymethod")
    assert m.name == "mymethod"

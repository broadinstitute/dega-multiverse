import hashlib
import tarfile

import pytest

from dega_multiverse import envs
from dega_multiverse.registry import load_method


def write_method(tmp_path, assets_toml):
    folder = tmp_path / "withassets"
    folder.mkdir()
    (folder / "run.py").write_text("")
    (folder / "method.toml").write_text(
        '[method]\nname = "withassets"\n[envs.main]\npython = "system"\n' + assets_toml
    )
    return load_method(folder)


def test_url_asset_is_downloaded_checked_and_unpacked(tmp_path):
    src = tmp_path / "src" / "pkg-1.0"
    src.mkdir(parents=True)
    (src / "model.pt").write_text("weights")
    archive = tmp_path / "pkg-1.0.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(src, arcname="pkg-1.0")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    method = write_method(
        tmp_path,
        f'[[assets]]\nname = "ckpt"\nurl = "{archive.as_uri()}"\nsha256 = "{sha}"\nunpack = true\nfiles = ["model.pt"]\n',
    )
    assert not envs.assets_ready(method)
    found = envs.ensure_assets(method)
    assert (envs.asset_dir(method, method.assets[0]) / "model.pt").read_text() == "weights"
    assert envs.assets_ready(method)
    info = envs.asset_info(method)["ckpt"]
    assert info["sha256"] == sha and info["path"] == found["ckpt"]


def test_url_asset_with_wrong_sha_fails(tmp_path):
    f = tmp_path / "table.rpt"
    f.write_text("x")
    method = write_method(tmp_path, f'[[assets]]\nname = "table"\nurl = "{f.as_uri()}"\nsha256 = "00"\n')
    with pytest.raises(envs.EnvBuildError, match="sha256"):
        envs.ensure_assets(method)


def test_manual_asset_explains_where_to_put_it(tmp_path):
    method = write_method(
        tmp_path,
        '[[assets]]\nname = "weights"\nfiles = ["best_model.pt"]\nmanual = "Download it from the authors."\n',
    )
    with pytest.raises(envs.EnvBuildError, match="Download it from the authors"):
        envs.ensure_assets(method)
    folder = envs.asset_dir(method, method.assets[0])
    folder.mkdir(parents=True)
    (folder / "best_model.pt").write_text("w")
    assert envs.ensure_assets(method)["weights"] == str(folder)
    assert envs.assets_ready(method)


def test_manual_file_with_a_pinned_sha_is_checked(tmp_path):
    method = write_method(
        tmp_path,
        '[[assets]]\nname = "table"\nfile = "t.rpt"\nsha256 = "00"\nmanual = "Get it from the lab."\n',
    )
    folder = envs.asset_dir(method, method.assets[0])
    folder.mkdir(parents=True)
    (folder / "t.rpt").write_text("x")
    with pytest.raises(envs.EnvBuildError, match="expected 00"):
        envs.ensure_assets(method)


def test_failed_download_shows_the_manual_instructions(tmp_path):
    method = write_method(
        tmp_path,
        f'[[assets]]\nname = "w"\nurl = "{(tmp_path / "nowhere.pt").as_uri()}"\nmanual = "Ask the authors."\n',
    )
    with pytest.raises(envs.EnvBuildError, match="Ask the authors"):
        envs.ensure_assets(method)

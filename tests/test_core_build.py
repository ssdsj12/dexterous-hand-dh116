import importlib
import json
import hashlib
from pathlib import Path
import pytest

def test_build_rejects_mutated_source_before_creating_outputs(tmp_path):
    mod = importlib.import_module('dh116.physics.solver')
    source = tmp_path / 'vendor/ropesim'
    source.mkdir(parents=True)
    (source / 'CMakeLists.txt').write_text('changed')
    config = tmp_path / 'configs/runtime'
    config.mkdir(parents=True)
    (config / 'ropesim_source_lock.json').write_text(json.dumps({'source_sha256': {'CMakeLists.txt': '0' * 64}}))
    with pytest.raises(ValueError, match='source SHA'):
        mod.verify_source(tmp_path)

def test_build_output_is_new_and_confined_to_project_build(tmp_path):
    mod = importlib.import_module('dh116.physics.solver')
    with pytest.raises(ValueError):
        mod.new_output(tmp_path, tmp_path / 'src/output')
    target = tmp_path / 'build/ropesim'
    assert mod.new_output(tmp_path, target) == target
    target.mkdir(parents=True)
    with pytest.raises(ValueError, match='new'):
        mod.new_output(tmp_path, target)

def test_project_outputs_reject_escape_and_symlink(tmp_path):
    from dh116.env.contracts import ProjectPaths
    paths = ProjectPaths(tmp_path)
    with pytest.raises(ValueError):
        paths.output('../outside')
    outside = tmp_path.parent / 'outside'
    outside.mkdir(exist_ok=True)
    (tmp_path / 'runs').symlink_to(outside)
    with pytest.raises(ValueError):
        paths.output('runs/escape')
    with pytest.raises(ValueError):
        paths.file(outside / 'input')


def test_native_routing_loader_reuses_only_the_selected_binary(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from dh116.rl.routing import _load_candidate

    binary = tmp_path / 'candidate.so'
    other = tmp_path / 'other.so'
    binary.touch()
    other.touch()
    loaded = SimpleNamespace(__file__=str(binary))
    monkeypatch.setitem(sys.modules, 'ropesim._ropesim', loaded)
    assert _load_candidate(SimpleNamespace(binary_path=binary)) is loaded
    with pytest.raises(RuntimeError, match='another native ropesim binary already loaded'):
        _load_candidate(SimpleNamespace(binary_path=other))

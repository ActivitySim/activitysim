"""Regression tests for reusing a multiprocess estimation output directory."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from activitysim.core.steps import output


@pytest.fixture
def coalesce(tmp_path, monkeypatch):
    state = Mock()
    state.filesystem.get_output_dir.return_value = str(tmp_path)
    state.settings.multiprocess_steps = [SimpleNamespace(name="mp_households")]
    monkeypatch.setattr(
        output.EstimationConfig,
        "read_settings_file",
        Mock(return_value=SimpleNamespace(DELETE_MP_SUBDIRS=True)),
    )
    return lambda: output._coalesce_estimation_data_bundles(state)


def write_workers(bundle, version, snapshot=True):
    """Write two shards with matching metadata and different observations."""
    for i in range(2):
        worker = bundle / f"mp_households_{i}"
        worker.mkdir(parents=True)
        for file in (
            "model_coefficients.csv",
            "model_settings.yaml",
            "model_landuse.csv",
            "model_size_terms.csv",
        ):
            (worker / file).write_text(str(version))
        spec = f"temp,,_DIST@df.distance * {version},1\nterm,,_DIST + {version},coef\n"
        (worker / "model_SPEC.csv").write_text(spec)
        if snapshot:
            (worker / "model_SPEC.original.csv").write_text(spec)
        (worker / "observations.csv").write_text(f"id,value\n{i},{version}\n")


@pytest.mark.parametrize("legacy,version", [(False, 1), (False, 2), (True, 2)])
def test_regenerate_edb(tmp_path, coalesce, legacy, version):
    bundle = tmp_path / "model"
    write_workers(bundle, 1, snapshot=not legacy)
    coalesce()
    (bundle / "model_SPEC.csv").write_text("manual edit")
    notes = bundle / "mp_households_notes"
    notes.mkdir()
    (notes / "notes.txt").write_text("keep")
    write_workers(bundle, version)
    other = tmp_path / "other_segment"
    write_workers(other, 3)
    coalesce()
    for directory, value in [(bundle, version), (other, 3)]:
        spec = (directory / "model_SPEC.csv").read_text()
        assert f"_DIST@df.distance * {value}" in spec
        assert spec == (directory / "model_SPEC.original.csv").read_text()
        assert pd.read_csv(directory / "observations.csv").value.tolist() == [
            value,
            value,
        ]
        for file in (
            "model_coefficients.csv",
            "model_settings.yaml",
            "model_landuse.csv",
            "model_size_terms.csv",
        ):
            assert (directory / file).read_text() == str(value)
        assert not list(directory.glob("mp_households_[0-9]*"))
    assert (notes / "notes.txt").read_text() == "keep"


@pytest.mark.parametrize("problem", ["missing", "mismatch", "different_workers"])
def test_inconsistent_specs_leave_existing_bundles_intact(tmp_path, coalesce, problem):
    bundles = [tmp_path / "first", tmp_path / "second"]
    for bundle in bundles:
        write_workers(bundle, 1)
    coalesce()
    for bundle in bundles:
        write_workers(bundle, 2)
    worker = bundles[1] / "mp_households_1"
    snapshot = worker / "model_SPEC.original.csv"
    if problem == "missing":
        snapshot.unlink()
    else:
        snapshot.write_text("inconsistent")
        if problem == "different_workers":
            (worker / "model_SPEC.csv").write_text("inconsistent")
    with pytest.raises(ValueError, match="model_SPEC"):
        coalesce()
    for bundle in bundles:
        assert (
            "_DIST@df.distance * 1" in (bundle / "model_SPEC.original.csv").read_text()
        )
        assert pd.read_csv(bundle / "observations.csv").value.tolist() == [1, 1]
        assert len(list(bundle.glob("mp_households_*"))) == 2


def test_legacy_workers_do_not_inherit_stale_snapshot(tmp_path, coalesce):
    bundle = tmp_path / "model"
    write_workers(bundle, 1)
    coalesce()
    write_workers(bundle, 2, snapshot=False)
    coalesce()
    assert "_DIST@df.distance * 2" in (bundle / "model_SPEC.csv").read_text()
    assert not (bundle / "model_SPEC.original.csv").exists()


def test_temporary_mapping_regeneration(tmp_path, coalesce):
    bundle = tmp_path / "model"
    name = "model_temporary_columns.yaml"
    write_workers(bundle, 1)
    workers = sorted(bundle.glob("mp_households_*"))
    mapping = "_DIST: __asim_temp_DIST\n"
    (workers[0] / name).write_text(mapping)
    with pytest.raises(ValueError, match=name):
        coalesce()
    (workers[1] / name).write_text("_DIST: __asim_temp_DIST_1\n")
    with pytest.raises(ValueError, match=name):
        coalesce()
    (workers[1] / name).write_text(mapping)
    coalesce()
    assert (bundle / name).read_text() == mapping
    write_workers(bundle, 2)
    coalesce()
    assert not (bundle / name).exists()

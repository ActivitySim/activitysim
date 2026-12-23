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


def _frequency_inputs(folder, version):
    """Mirror the shared files emitted once per run or once per worker."""
    from activitysim.core.frequency_bundle import BUNDLE

    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("SPEC.csv", "SPEC.original.csv"):
        (folder / f"{BUNDLE}_{suffix}").write_text(version)
    (folder / f"{BUNDLE}_model_settings.yaml").write_text("settings")
    (folder / f"{BUNDLE}_alternatives.csv").write_text("id,tours\n0,0\n")


def test_switch_frequency_layout(tmp_path, coalesce):
    from activitysim.core.frequency_bundle import BUNDLE, stage_frequency_bundle

    root = tmp_path / BUNDLE
    _frequency_inputs(root, "old")
    (root / "notes.csv").write_text("keep")
    for name in ("worker", "student"):
        for i in range(2):
            _frequency_inputs(root / name / f"mp_households_{i}", "new")
    coalesce()
    assert not list(root.glob(f"{BUNDLE}_*"))
    for name in ("worker", "student"):
        assert (root / name / f"{BUNDLE}_SPEC.csv").read_text() == "new"
        assert (
            root / name / f"{BUNDLE}_alternatives.csv"
        ).read_text() == "id,tours\n0,0\n"
    with stage_frequency_bundle(tmp_path) as staging:
        _frequency_inputs(staging / BUNDLE, "latest")
        for name in ("worker", "student"):
            (staging / BUNDLE / name).mkdir()
    assert not list(root.glob(f"*/{BUNDLE}_*"))
    assert (root / f"{BUNDLE}_SPEC.csv").read_text() == "latest"
    assert (root / "notes.csv").read_text() == "keep"


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(
    "edit",
    [
        "SPEC.csv",
        "model_settings.yaml",
        "alternatives.csv",
        "missing_snapshot",
        "mapping",
        "mixed",
    ],
)
def test_protect_frequency_edits(tmp_path, shared, edit):
    from activitysim.core.frequency_bundle import BUNDLE, stage_frequency_bundle

    root = tmp_path / BUNDLE
    old = root if shared else root / "worker"
    _frequency_inputs(old, "old")
    if edit == "mixed":
        _frequency_inputs(root / "worker" if shared else root, "other")
    elif edit == "mapping":
        (root / "worker").mkdir(exist_ok=True)
        (root / "worker" / f"{BUNDLE}_temporary_columns.yaml").write_text("edited")
    elif edit == "missing_snapshot":
        (old / f"{BUNDLE}_SPEC.original.csv").unlink()
    else:
        (old / f"{BUNDLE}_{edit}").write_text("edited")

    def contents():
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = contents()
    with pytest.raises(ValueError, match="Save any edits"):
        with stage_frequency_bundle(tmp_path) as staging:
            new = staging / BUNDLE
            _frequency_inputs(new / "worker" if shared else new, "new")
            (new / "worker").mkdir(exist_ok=True)
    assert contents() == before


def test_frequency_failure_rolls_back(tmp_path, monkeypatch):
    from pathlib import Path

    from activitysim.core.frequency_bundle import BUNDLE, stage_frequency_bundle

    root = tmp_path / BUNDLE
    _frequency_inputs(root, "old")
    old = root / "worker" / f"{BUNDLE}_choosers_combined.parquet"
    old.parent.mkdir()
    old.write_bytes(b"previous")
    manifest = root / "active_segments.json"
    manifest.write_text('["worker", "student"]')
    original = Path.replace

    def fail_publication(path, target):
        if target == root / "worker" / f"{BUNDLE}_SPEC.csv":
            raise OSError("publish failed")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", fail_publication)
    with pytest.raises(OSError, match="publish failed"):
        with stage_frequency_bundle(tmp_path) as staging:
            _frequency_inputs(staging / BUNDLE / "worker", "new")
            (
                staging / BUNDLE / "worker" / f"{BUNDLE}_choosers_combined.csv"
            ).write_text("new")
    assert (root / f"{BUNDLE}_SPEC.csv").read_text() == "old"
    assert list(root.glob("*/*")) == [old]
    assert old.read_bytes() == b"previous"
    assert manifest.read_text() == '["worker", "student"]'


@pytest.mark.parametrize(
    "old,new",
    [
        (a, b)
        for a in ("csv", "pkl", "parquet")
        for b in ("csv", "pkl", "parquet")
        if a != b
    ],
)
@pytest.mark.parametrize("shared,updated", [(True, False), (False, True), (True, True)])
def test_frequency_format_switch(tmp_path, old, new, shared, updated):
    """Changing format and layout together must retire the previous people."""
    from activitysim.core.edb_tables import read_observations
    from activitysim.core.frequency_bundle import BUNDLE, stage_frequency_bundle

    def generate(root, shared_spec, fmt, person):
        segment = root / BUNDLE / "worker"
        segment.mkdir(parents=True)
        _frequency_inputs(segment.parent if shared_spec else segment, "spec")
        for stem in ("choosers_combined", "alternatives_combined"):
            table = segment / f"{BUNDLE}_{stem}.{fmt}"
            df = pd.DataFrame({"person_id": [person]})
            if fmt == "pkl":
                df.to_pickle(table)
            else:
                getattr(df, "to_" + fmt)(table, index=False)

    generate(tmp_path, shared, old, 1)
    segment = tmp_path / BUNDLE / "worker"
    notes = segment / "notes.csv"
    notes.write_text("keep")
    with stage_frequency_bundle(tmp_path) as staging:
        generate(staging, updated, new, 2)
    for stem in ("choosers_combined", "alternatives_combined"):
        path = segment / f"{BUNDLE}_{stem}.csv"
        assert not path.with_suffix("." + old).exists()
        assert read_observations(path).person_id.tolist() == [2]
    assert notes.read_text() == "keep"


def test_coalesce_observation_formats(tmp_path, coalesce):
    """Only generated tables participate in format retirement."""
    root = tmp_path / "model"
    write_workers(root, 1)
    (root / "model_values_combined.parquet").write_bytes(b"old")
    for worker in root.iterdir():
        if worker.is_dir():
            (worker / "model_values_combined.csv").write_text("id,value\n1,2\n")
    coalesce()
    assert not (root / "model_values_combined.parquet").exists()
    assert pd.read_csv(root / "model_values_combined.csv").value.tolist() == [2, 2]


@pytest.mark.parametrize(
    "missing",
    ["choosers_combined", "alternatives_combined", "both", "values_combined", "format"],
)
def test_incomplete_worker_preserves_all_outputs(tmp_path, coalesce, missing):
    """A bad segment must fail before any model is published."""
    bundle = tmp_path / "school_location"
    settings = output.EstimationConfig.read_settings_file.return_value
    simple = missing == "values_combined"
    settings.estimation_table_types = {
        "school_location": "simple_simulate"
        if simple
        else "interaction_sample_simulate"
    }
    other = tmp_path / "other"
    write_workers(other, 1)
    (other / "observations.csv").write_text("previous")
    folder = bundle / "segment"
    write_workers(folder, 2)
    tables = (
        ["values_combined"]
        if simple
        else ["choosers_combined", "alternatives_combined"]
    )
    for worker in sorted(folder.iterdir()):
        for table in tables:
            if worker.name.endswith("_1") and missing in (table, "both"):
                continue
            path = worker / f"school_location_{table}.csv"
            if worker.name.endswith("_1") and missing == "format":
                pd.DataFrame({"id": [1]}).to_parquet(path.with_suffix(".parquet"))
            else:
                path.write_text("id\n1\n")

    def contents():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = contents()
    with pytest.raises(ValueError, match="(Missing|Conflicting).*mp_households_1"):
        coalesce()
    assert contents() == before


def test_skipped_observations(tmp_path, coalesce):
    """The writer intentionally omits omnibus tables for skipped bundles."""
    settings = output.EstimationConfig.read_settings_file.return_value
    settings.estimation_table_types = {"model": "interaction_simulate"}
    settings.SKIP_BUNDLE_WRITE_FOR = ["model"]
    write_workers(tmp_path / "model", 1)
    coalesce()
    assert (tmp_path / "model/model_SPEC.csv").exists()


def test_frequency_segment_absent_on_one_worker(tmp_path, coalesce):
    """Only workers that had choosers for this segment must contribute."""
    from activitysim.core.frequency_bundle import BUNDLE, active_segments

    settings = output.EstimationConfig.read_settings_file.return_value
    settings.estimation_table_types = {BUNDLE: "interaction_simulate"}
    root = tmp_path / BUNDLE
    for segment, count in [("student", 1), ("worker", 2)]:
        for i in range(count):
            worker = root / segment / f"mp_households_{i}"
            _frequency_inputs(worker, "spec")
            for table in ["choosers_combined", "alternatives_combined"]:
                (worker / f"{BUNDLE}_{table}.csv").write_text(f"id\n{i}\n")
    coalesce()
    assert active_segments(root) == {"student", "worker"}
    assert len(pd.read_csv(root / "student" / f"{BUNDLE}_choosers_combined.csv")) == 1

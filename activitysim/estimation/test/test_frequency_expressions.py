"""Availability for edited nonmandatory tour frequency expressions."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from activitysim.estimation.larch import component_model

pytest.importorskip("larch")


@pytest.mark.parametrize(
    "wide,segmented,chunks",
    [(False, False, 1), (True, False, 1), (True, False, 2), (False, True, 1)],
)
@pytest.mark.parametrize("use_alias", [False, True])
@pytest.mark.parametrize(
    "condition", ["tours == [1] & max_tours == 0", "@df.tours > df.max_tours"]
)
def test_edited_frequency_availability(
    tmp_path, wide, segmented, chunks, use_alias, condition
):
    name = "non_mandatory_tour_frequency"
    segment = tmp_path / "worker"
    segment.mkdir()
    (tmp_path / f"{name}_model_settings.yaml").write_text(
        "SPEC_SEGMENTS: [{NAME: worker}]\n"
    )
    (tmp_path / f"{name}_alternatives.csv").write_text("alt_id,tours\n0,0\n1,1\n")
    (segment / f"{name}_coefficients_worker.csv").write_text(
        "coefficient_name,value,constrain\nlimit,-999,T\n"
    )
    (segment / f"{name}_choosers_combined.csv").write_text(
        "person_id,override_choice,max_tours\n1,0,0\n2,1,1\n"
    )
    (segment / f"{name}_alternatives_combined.csv").write_text(
        "person_id,variable,0,1\n1,tours,0,1\n1,prohibited,0,0\n2,tours,0,1\n2,prohibited,0,0\n"
        if wide
        else "person_id,alt_id,tours,prohibited\n1,0,0,0\n1,1,1,0\n2,0,0,0\n2,1,1,0\n"
    )
    header = "Label,Description,Expression,worker,student\n"
    spec_dir = segment if segmented else tmp_path
    (spec_dir / f"{name}_SPEC.original.csv").write_text(
        header + "prohibited,,tours > 1,limit,limit\n"
    )
    (spec_dir / f"{name}_SPEC.csv").write_text(
        header + f"prohibited,,{condition},limit,limit\n"
    )
    if use_alias:
        # Values and temporary mappings are always per segment, even when
        # the editable specification is shared by all segments.
        (segment / f"{name}_temporary_columns.yaml").write_text(
            "_tours: __asim_temp_tours\n"
        )
        table = segment / f"{name}_alternatives_combined.csv"
        table.write_text(
            table.read_text()
            .replace(",tours,", ",__asim_temp_tours,")
            .replace("prohibited", "_tours")
        )
        for path in spec_dir.glob("*_SPEC*.csv"):
            path.write_text(
                path.read_text()
                .replace("prohibited", "_tours")
                .replace("df.tours", "_tours")
                .replace("tours == [1]", "_tours == [1]")
            )
    if segmented:
        # A second segment retains the original term. Loading either copy
        # for both segments would silently assign the wrong availability.
        other = shutil.copytree(segment, tmp_path / "student")
        (other / f"{name}_coefficients_worker.csv").rename(
            other / f"{name}_coefficients_student.csv"
        )
        (tmp_path / f"{name}_model_settings.yaml").write_text(
            "SPEC_SEGMENTS: [{NAME: worker}, {NAME: student}]\n"
        )
        shutil.copyfile(other / f"{name}_SPEC.original.csv", other / f"{name}_SPEC.csv")

    def load():
        return component_model(
            "nonmand_tour_freq",
            edb_directory=str(tmp_path),
            alts_in_cv_format=wide,
            num_chunks=chunks,
        )

    models = load()
    if segmented:
        np.testing.assert_array_equal(
            models["student"].datatree.root_dataset["_avail_"], [[1, 1], [1, 1]]
        )
    model = models["worker"]
    np.testing.assert_array_equal(
        model.datatree.root_dataset["_avail_"], [[1, 0], [1, 1]]
    )
    assert model.loglike() == pytest.approx(-np.log(2))
    if chunks > 1:
        assert (tmp_path / "worker_x_ca.pkl").exists()
        table = segment / f"{name}_alternatives_combined.csv"
        # Change the first worker's tour count and keep every label intact.
        tours = "__asim_temp_tours" if use_alias else "tours"
        table.write_text(table.read_text().replace(f"1,{tours},0,1", f"1,{tours},0,0"))
        np.testing.assert_array_equal(
            load()["worker"].datatree.root_dataset["_avail_"], [[1, 1], [1, 1]]
        )


def test_wide_scheduling(tmp_path):
    """A replacement expression needs raw variables, but not unrelated text."""
    from activitysim.estimation.larch.scheduling import schedule_choice_model

    (tmp_path / "schedule_model_settings.yaml").write_text("{}")
    (tmp_path / "schedule_coefficients.csv").write_text(
        "coefficient_name,value,constrain\ncoef,-0.5,F\n"
    )
    header = "Label,Description,Expression,Coefficient\n"
    (tmp_path / "schedule_SPEC.original.csv").write_text(
        header + "term,,distance,coef\n"
    )
    (tmp_path / "schedule_SPEC.csv").write_text(
        header + "term,,@df.distance * 2,coef\n"
    )
    (tmp_path / "schedule_choosers_combined.csv").write_text(
        "tour_id,override_choice,model_choice\n1,0,0\n2,1,1\n"
    )
    table = tmp_path / "schedule_alternatives_combined.csv"
    table.write_text("tour_id,tdd,distance,term\n1,0,1,1\n1,1,4,4\n2,0,3,3\n2,1,2,2\n")
    reference = schedule_choice_model("schedule", edb_directory=str(tmp_path))
    table.write_text(
        "tour_id,variable,0,1\n1,distance,1,4\n1,term,1,4\n1,notes,a,b\n"
        "2,distance,3,2\n2,term,3,2\n2,notes,c,d\n"
    )
    model = schedule_choice_model(
        "schedule", edb_directory=str(tmp_path), alts_in_cv_format=True
    )
    np.testing.assert_array_equal(model.utility(), reference.utility())
    np.testing.assert_array_equal(model.utility()[:, :2], [[-1, -4], [-3, -2]])


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("distance == [0]", [[1, 0, 1], [1, 1, 0]]),
        ("_term == [-2]", [[1, 1, 0], [1, 1, 0]]),
        ("@df.distance == 0", [[1, 0, 1], [1, 1, 0]]),
        ("@df.distance", [[0, 1, 1], [0, 0, 0]]),
        ("@df.distance <= 0", [[1, 0, 0], [1, 1, 0]]),
        ("@_term < -1", [[1, 1, 0], [1, 1, 0]]),
        ("@df.distance < -1", [[1, 1, 0], [1, 1, 0]]),
        ("@df.distance > 2", [[1, 1, 1], [0, 1, 0]]),
        ("distance == 0 | distance > 2", [[1, 0, 1], [0, 1, 0]]),
        ("@df.group_id == 1", [[0, 0, 0], [1, 1, 0]]),
        ("distance > 99", [[1, 1, 1], [1, 1, 0]]),
    ],
)
def test_scheduling_availability(tmp_path, expression, expected):
    """Check the mask directly, including padding, before any doctor repairs."""
    from activitysim.estimation.larch.scheduling import schedule_choice_model

    (tmp_path / "schedule_model_settings.yaml").write_text("{}")
    (tmp_path / "schedule_coefficients.csv").write_text(
        "coefficient_name,value,constrain\nlimit,-999,T\n"
    )
    header = "Label,Description,Expression,Coefficient\n"
    (tmp_path / "schedule_SPEC.original.csv").write_text(
        header + "term,,distance > 99,limit\n"
    )
    (tmp_path / "schedule_SPEC.csv").write_text(header + f"term,,{expression},limit\n")
    (tmp_path / "schedule_choosers_combined.csv").write_text(
        "tour_id,override_choice,model_choice,group_id\n1,0,0,1\n2,1,1,2\n"
    )
    (tmp_path / "schedule_alternatives_combined.csv").write_text(
        "tour_id,tdd,distance,term\n1,0,1,0\n1,1,0,0\n1,2,-2,0\n2,0,3,0\n2,1,2,0\n"
    )
    if expression.startswith(("@_term", "_term")):
        (tmp_path / "schedule_temporary_columns.yaml").write_text(
            "_term: __asim_temp_term\n"
        )
        table = tmp_path / "schedule_alternatives_combined.csv"
        table.write_text(
            table.read_text().replace("distance,term", "__asim_temp_term,_term")
        )
        for path in tmp_path.glob("*_SPEC*.csv"):
            path.write_text(path.read_text().replace("term,,", "_term,,"))
    model = schedule_choice_model("schedule", edb_directory=str(tmp_path))
    np.testing.assert_array_equal(model.dataset["av"], expected)


@pytest.mark.parametrize("parameter", ["limit", "-999", "-999.0", "-9.99e2"])
def test_schedule_prohibition_parameter(tmp_path, parameter):
    from activitysim.estimation.larch.scheduling import schedule_choice_model

    (tmp_path / "schedule_model_settings.yaml").write_text("{}")
    (tmp_path / "schedule_coefficients.csv").write_text(
        "coefficient_name,value,constrain\nlimit,-901,T\ncoef,0.1,F\n"
    )
    (tmp_path / "schedule_choosers_combined.csv").write_text(
        "tour_id,override_choice,model_choice\n1,0,0\n2,1,1\n"
    )
    (tmp_path / "schedule_alternatives_combined.csv").write_text(
        "tour_id,tdd,distance,term\n1,0,1,0\n1,1,0,0\n2,0,3,0\n2,1,2,0\n"
    )
    for suffix, expr in [("original.csv", "distance > 99"), ("csv", "distance == 0")]:
        (tmp_path / f"schedule_SPEC.{suffix}").write_text(
            "Label,Description,Expression,Coefficient\n"
            f"term,,{expr},{parameter}\ndist,,distance,coef\n"
        )
    model = schedule_choice_model("schedule", edb_directory=str(tmp_path))
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [1, 1]])


def test_segmented_scheduling_prohibitions(tmp_path):
    """An edited rule applies only within its segment, alongside stored rules."""
    from activitysim.estimation.larch.scheduling import schedule_choice_model

    (tmp_path / "schedule_model_settings.yaml").write_text(
        "SEGMENT_IDS: {student: 1, worker: 2}\nCHOOSER_SEGMENT_COLUMN_NAME: group_id\n"
    )
    (tmp_path / "schedule_coefficients.csv").write_text(
        "coefficient_name,value,constrain\nlimit,-999,T\n"
    )
    header = "Label,Description,Expression,student,worker\n"
    original = (
        header + "first,,distance > 99,limit,\nsecond,,distance > 2,limit,limit\n"
    )
    (tmp_path / "schedule_SPEC.original.csv").write_text(original)
    (tmp_path / "schedule_SPEC.csv").write_text(
        original.replace("distance > 99", "distance == 0")
    )
    (tmp_path / "schedule_choosers_combined.csv").write_text(
        "tour_id,override_choice,model_choice,group_id\n1,0,0,1\n2,1,1,2\n"
    )
    (tmp_path / "schedule_alternatives_combined.csv").write_text(
        "tour_id,tdd,distance,first,second\n1,0,1,0,0\n1,1,0,0,0\n2,0,3,0,1\n2,1,0,0,0\n"
    )
    model = schedule_choice_model("schedule", edb_directory=str(tmp_path))
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [0, 1]])


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_mixed_frequency_layout(tmp_path, suffix):
    from activitysim.estimation.larch.nonmand_tour_freq import interaction_simulate_data

    name = "non_mandatory_tour_frequency"
    segment = tmp_path / "worker"
    segment.mkdir()
    for folder in (segment, tmp_path):
        extension = suffix if folder == segment else "csv"
        (folder / f"{name}_SPEC.{extension}").write_text("conflicting inputs")
        (folder / f"{name}_model_settings.yaml").write_text(
            "SPEC_SEGMENTS: [{NAME: worker}]"
        )
    with pytest.raises(ValueError, match="Ambiguous.*SPEC"):
        interaction_simulate_data(edb_directory=str(tmp_path))


@pytest.mark.parametrize(
    "first_shared,second_shared",
    [(True, True), (False, False), (True, False), (False, True)],
)
def test_empty_frequency_segment(tmp_path, first_shared, second_shared):
    """A segment with no current choosers must not reuse prior observations."""
    from activitysim.core.frequency_bundle import BUNDLE, stage_frequency_bundle

    def generate(shared, segments):
        with stage_frequency_bundle(tmp_path) as staging:
            for segment in segments:
                folder = staging / BUNDLE / segment
                folder.mkdir(parents=True)
                inputs = folder.parent if shared else folder
                (inputs / f"{BUNDLE}_model_settings.yaml").write_text(
                    "SPEC_SEGMENTS: [{NAME: worker}, {NAME: student}]\n"
                )
                (inputs / f"{BUNDLE}_alternatives.csv").write_text(
                    "alt_id,tours\n0,0\n1,1\n"
                )
                for ext in ("csv", "original.csv"):
                    (inputs / f"{BUNDLE}_SPEC.{ext}").write_text(
                        "Label,Description,Expression,worker,student\nterm,,tours,coef,coef\n"
                    )
                (folder / f"{BUNDLE}_coefficients_{segment}.csv").write_text(
                    "coefficient_name,value,constrain\ncoef,0.1,F\n"
                )
                (folder / f"{BUNDLE}_choosers_combined.csv").write_text(
                    "person_id,override_choice\n1,0\n2,1\n"
                )
                (folder / f"{BUNDLE}_alternatives_combined.csv").write_text(
                    "person_id,alt_id,tours,term\n1,0,0,0\n1,1,1,1\n2,0,0,0\n2,1,1,1\n"
                )

    root = tmp_path / BUNDLE

    def load(subset=()):
        return component_model(
            "nonmand_tour_freq", edb_directory=str(root), segment_subset=subset
        )

    generate(first_shared, ["student", "worker"])
    assert set(load()) == {"worker", "student"}
    edited = root / "student" / f"{BUNDLE}_coefficients_student.csv"
    edited.write_text("saved edit")
    generate(second_shared, ["worker"])
    assert edited.read_text() == "saved edit"
    assert set(load()) == {"worker"}
    with pytest.raises(ValueError, match="No observations.*student"):
        load(["student"])
    if not second_shared:
        generate(True, ["worker"])
        assert set(load()) == {"worker"}
    generate(second_shared, ["worker", "student"])
    assert set(load()) == {"worker", "student"}

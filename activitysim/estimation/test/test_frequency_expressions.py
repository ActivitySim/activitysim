"""Availability for edited nonmandatory tour frequency expressions."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from activitysim.estimation.larch import component_model

pytest.importorskip("larch")


@pytest.mark.parametrize(
    "wide,segmented", [(False, False), (True, False), (False, True)]
)
def test_edited_frequency_availability(tmp_path, wide, segmented):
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
        header + "prohibited,,@df.tours > df.max_tours,limit,limit\n"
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

    models = component_model(
        "nonmand_tour_freq", edb_directory=str(tmp_path), alts_in_cv_format=wide
    )
    if segmented:
        np.testing.assert_array_equal(
            models["student"].datatree.root_dataset["_avail_"], [[1, 1], [1, 1]]
        )
    model = models["worker"]
    np.testing.assert_array_equal(
        model.datatree.root_dataset["_avail_"], [[1, 0], [1, 1]]
    )
    assert model.loglike() == pytest.approx(-np.log(2))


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

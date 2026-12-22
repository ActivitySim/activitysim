"""Availability for edited nonmandatory tour frequency expressions."""

from __future__ import annotations

import numpy as np
import pytest

from activitysim.estimation.larch import component_model

pytest.importorskip("larch")


def test_edited_frequency_availability(tmp_path):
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
        "person_id,alt_id,tours,prohibited\n1,0,0,0\n1,1,1,0\n2,0,0,0\n2,1,1,0\n"
    )
    header = "Label,Description,Expression,worker\n"
    (tmp_path / f"{name}_SPEC.original.csv").write_text(
        header + "prohibited,,tours > 1,limit\n"
    )
    (tmp_path / f"{name}_SPEC.csv").write_text(
        header + "prohibited,,@df.tours > df.max_tours,limit\n"
    )
    model = component_model("nonmand_tour_freq", edb_directory=str(tmp_path))["worker"]
    np.testing.assert_array_equal(
        model.datatree.root_dataset["_avail_"], [[1, 0], [1, 1]]
    )
    assert model.loglike() == pytest.approx(-np.log(2))

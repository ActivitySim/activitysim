"""Regression coverage for remixing school location EDB inputs (issue #1024)."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from activitysim.core.estimation import Estimator
from activitysim.estimation.larch import component_model

pytest.importorskip("larch")


@pytest.fixture
def school_edb(tmp_path):
    """Two students with different incomes, each choosing between two schools."""
    (tmp_path / "school_location_model_settings.yaml").write_text(
        "CHOOSER_SEGMENT_COLUMN_NAME: school_segment\nSEGMENT_IDS: {highschool: 2}\n"
        "CONSTANTS: {LOW_INCOME: 1}\n"
    )
    (tmp_path / "school_location_choosers_combined.csv").write_text(
        "person_id,school_segment,income_segment,override_choice\n1,2,1,10\n2,2,2,20\n"
    )
    (tmp_path / "school_location_landuse.csv").write_text(
        "zone_id,enrollment\n10,1\n20,1\n"
    )
    (tmp_path / "school_location_size_terms.csv").write_text(
        "segment,model_selector,enrollment\nhighschool,school,1\n"
    )
    (tmp_path / "school_location_coefficients.csv").write_text(
        "coefficient_name,value,constrain\ncoef_new,-0.5,F\n"
    )

    def build(expression, label="new_term", **columns):
        (tmp_path / "school_location_SPEC.csv").write_text(
            "Label,Description,Expression,highschool\n"
            "local_dist,,_DIST@skims['DIST'],1\n"
            f'{label},,"{expression}",coef_new\n'
        )
        pd.DataFrame(
            dict(person_id=[1, 1, 2, 2], alt_dest=[10, 20, 10, 20], **columns)
        ).to_csv(tmp_path / "school_location_alternatives_combined.csv", index=False)
        return component_model("school_location", edb_directory=str(tmp_path))

    return build


# Supply the temporary explicitly to isolate expression syntax from EDB contents.
DISTANCE = [1, 4, 3, 2]


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("income_segment == 1", [1, 1, 0, 0]),
        ("@df['income_segment'] == 1", [1, 1, 0, 0]),
        ("@df.income_segment == 1", [1, 1, 0, 0]),
        ("@(df['income_segment']==1) * distance", [1, 4, 0, 0]),
        ("@(df['income_segment']==1) * _DIST", [1, 4, 0, 0]),
        ("@(income_segment==1) * _DIST", [1, 4, 0, 0]),
        ("@np.log1p(_DIST)", np.log1p(DISTANCE)),
        (
            "@(df.income_segment == LOW_INCOME) * np.log1p(df.distance)",
            np.log1p([1, 4, 0, 0]),
        ),
    ],
)
def test_new_expression(school_edb, expression, expected):
    """The new expression should give the same utilities as a stored EDB term."""
    inputs = dict(distance=DISTANCE, _DIST=DISTANCE)
    # Larch collapses chooser-only columns to one dimension. Use distinct
    # labels so compiled flows never reuse a name with a different shape.
    label = "income_flag" if expected[0] == expected[1] else "distance_term"
    reference = school_edb(expression, label, **{label: expected}, **inputs)
    expected_utility = reference.utility()
    expected_loglike = reference.loglike()
    model = school_edb(expression, label, **inputs)
    np.testing.assert_allclose(model.utility(), expected_utility, rtol=1e-6)
    assert model.loglike() == pytest.approx(expected_loglike)


def test_missing_distance(school_edb):
    """A stored distance band does not bind the simulation temporary."""
    with pytest.raises(NameError, match="new_term.*_DIST.*estimation data bundle"):
        school_edb("@(income_segment==1) * _DIST", util_dist_0_1=[1, 1, 1, 1])


def test_missing_chooser_column(school_edb):
    with pytest.raises(
        NameError, match="new_term.*unknown_income.*estimation data bundle"
    ):
        school_edb("@df['unknown_income'] == 1")


def test_edit_stored_expression(school_edb, tmp_path):
    """Changing a formula must bypass its stale column even with the same label."""
    original = "@(df['income_segment']==1) * _DIST"
    edited = "@(df['income_segment']<=2) * _DIST"
    inputs = dict(_DIST=DISTANCE, new_term=[1, 4, 0, 0])
    baseline = school_edb(original, **inputs)
    spec = tmp_path / "school_location_SPEC.csv"
    snapshot = spec.with_suffix(".original.csv")
    source = tmp_path / "school_location.csv"
    source.write_bytes(spec.read_bytes())
    estimator = Mock()
    estimator.state.filesystem.get_config_file_path.return_value = source
    estimator.output_file_path.return_value = spec
    Estimator.write_spec(estimator, file_name=source.name)
    assert snapshot.read_bytes() == source.read_bytes()

    changed = school_edb(edited, **inputs)
    reference = school_edb(edited, label="precomputed", precomputed=DISTANCE)
    assert changed.loglike() != pytest.approx(baseline.loglike())
    np.testing.assert_array_equal(changed.utility(), reference.utility())
    assert changed.loglike() == pytest.approx(reference.loglike())
    assert snapshot.read_bytes() == source.read_bytes()


def test_legacy_bundle_uses_stored_label(school_edb):
    """Without original expressions, preserve the historical label lookup."""
    stored = school_edb("@skims['DIST']", new_term=DISTANCE)
    expected = school_edb("@_DIST", _DIST=DISTANCE)
    np.testing.assert_array_equal(stored.utility(), expected.utility())
    assert stored.loglike() == pytest.approx(expected.loglike())


def test_unchanged_stored_expression(school_edb, tmp_path):
    """Coefficient edits alone must not require reevaluating a simulation skim."""
    expression = "@skims['DIST']"
    spec = tmp_path / "school_location_SPEC.original.csv"
    spec.write_text(
        "Label,Description,Expression,highschool\nnew_term,,@skims['DIST'],old_coef\n"
    )
    model = school_edb(expression, new_term=DISTANCE)
    assert np.isfinite(model.loglike())


def test_changed_expression_missing_input(school_edb, tmp_path):
    """A stale column must not hide a missing input in the replacement."""
    spec = tmp_path / "school_location_SPEC.original.csv"
    spec.write_text("Label,Description,Expression,highschool\nnew_term,,1,coef_new\n")
    with pytest.raises(NameError, match="new_term.*_DIST"):
        school_edb("@df.income_segment * _DIST", new_term=DISTANCE)

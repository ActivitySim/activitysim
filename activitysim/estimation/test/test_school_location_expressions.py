"""Regression coverage for remixing school location EDB inputs (issue #1024)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from activitysim.estimation.larch import component_model

pytest.importorskip("larch")


@pytest.fixture
def school_edb(tmp_path):
    """Two students with different incomes, each choosing between two schools."""
    (tmp_path / "school_location_model_settings.yaml").write_text(
        "CHOOSER_SEGMENT_COLUMN_NAME: school_segment\nSEGMENT_IDS: {highschool: 2}\n"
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
DF_ERROR = pytest.mark.xfail(
    strict=True, raises=NameError, reason="#1024: undefined df"
)
DISTANCE = [1, 4, 3, 2]


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("income_segment == 1", [1, 1, 0, 0]),
        pytest.param("@df['income_segment'] == 1", [1, 1, 0, 0], marks=DF_ERROR),
        pytest.param("@df.income_segment == 1", [1, 1, 0, 0], marks=DF_ERROR),
        pytest.param(
            "@(df['income_segment']==1) * distance", [1, 4, 0, 0], marks=DF_ERROR
        ),
        pytest.param(
            "@(df['income_segment']==1) * _DIST", [1, 4, 0, 0], marks=DF_ERROR
        ),
        ("@(income_segment==1) * _DIST", [1, 4, 0, 0]),
        ("@np.log1p(_DIST)", np.log1p(DISTANCE)),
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
    model = school_edb("@(income_segment==1) * _DIST", util_dist_0_1=[1, 1, 1, 1])
    # A previously compiled flow looks up the missing column directly.
    with pytest.raises((NameError, KeyError), match="_DIST"):
        model.loglike()

"""Check prohibitive terms before repairing any observed choices."""

from __future__ import annotations

import numpy as np
import pytest

from activitysim.estimation.larch import mode_choice_model, simple_simulate_model

pytest.importorskip("larch")


@pytest.fixture
def mode_bundle(tmp_path):
    (tmp_path / "mode_model_settings.yaml").write_text("NESTS: {}\n")
    (tmp_path / "mode_coefficients.csv").write_text(
        "coefficient_name,value,constrain\ncoef,-0.2,F\n"
    )
    (tmp_path / "mode_coefficients_template.csv").write_text(
        "coefficient_name,work,school\npenalty,-999,coef\n"
    )
    (tmp_path / "mode_values_combined.csv").write_text(
        "tour_id,tour_type,age,blocked,other,override_choice\n"
        "10,work,15,0,0,walk\n20,school,15,0,0,walk\n"
        "30,work,25,0,1,walk\n40,school,35,0,0,drive\n"
    )
    original = (
        "Label,Description,Expression,drive,walk\n"
        "blocked,,age < 10,-999,\nother,,unavailable,-999,\n"
        "time,,age,coef,coef\n"
    )
    (tmp_path / "mode_SPEC.original.csv").write_text(original)

    def edit(expr):
        (tmp_path / "mode_SPEC.csv").write_text(original.replace("age < 10", expr))
        return str(tmp_path)

    return edit


@pytest.mark.parametrize(
    "expr",
    [
        "@df.age.astype(int) < 18",
        "@np.log1p(df.age) < 3",
        "age < 18 & age > 10",
        '"age == [15, 17]"',
    ],
)
@pytest.mark.parametrize("simple", [True, False])
def test_edited_availability(mode_bundle, expr, simple):
    directory = mode_bundle(expr)
    if simple:
        models = [
            simple_simulate_model(
                "mode", directory, construct_avail=True, values_index_col="tour_id"
            )
        ]
        expected = [[[0, 1], [0, 1], [0, 1], [1, 1]]]
    else:
        models = list(mode_choice_model("mode", directory))
        expected = [[[0, 1], [0, 1]], [[0, 1], [1, 1]]]
    assert len(models) == len(expected)
    for model, mask in zip(models, expected):
        np.testing.assert_array_equal(model.dataset["av"], mask)


def test_new_purpose_specific_availability(mode_bundle, tmp_path):
    directory = mode_bundle("age < 10")
    with (tmp_path / "mode_SPEC.csv").open("a") as spec:
        spec.write("extra,,@df.age < 18,penalty,\n")
    models, data = mode_choice_model("mode", directory, return_data=True)
    np.testing.assert_array_equal(data.avail[1], [0, 1, 0, 1])
    work, school = models
    np.testing.assert_array_equal(work.dataset["av"], [[0, 1], [0, 1]])
    np.testing.assert_array_equal(school.dataset["av"], [[1, 1], [1, 1]])


@pytest.mark.parametrize("penalty", ["-999", "-999.0", "-9.99e2", "-1000", "coef"])
def test_numeric_availability(mode_bundle, tmp_path, penalty):
    """Blank cells force pandas to infer a floating-point penalty column."""
    directory = mode_bundle("age < 18")
    (tmp_path / "mode_SPEC.csv").write_text(
        "Label,Description,Expression,drive,walk\n"
        f"blocked,,age < 18,{penalty},\ntime,,age,,coef\n"
    )
    (tmp_path / "mode_coefficients.csv").write_text(
        "coefficient_name,value,constrain\ncoef,-999,F\n"
    )
    work, school = mode_choice_model("mode", directory)
    expected = int(penalty in {"-1000", "coef"})
    for model in (work, school):
        np.testing.assert_array_equal(model.dataset["av"], [[expected, 1], [1, 1]])

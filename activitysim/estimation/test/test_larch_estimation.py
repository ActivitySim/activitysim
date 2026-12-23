from __future__ import annotations

import csv
import datetime
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import platformdirs
import pytest

from activitysim.core import workflow


@pytest.fixture(scope="module")
def est_data():
    cwd = os.getcwd()
    working_dir = Path(platformdirs.user_cache_dir(appname="ActivitySim")).joinpath(
        f"estimation-test-base"
    )
    working_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(working_dir)
    if not working_dir.joinpath("success.txt").exists():
        import activitysim.abm

        state = workflow.create_example("example_estimation_sf", directory=working_dir)
        state.run.all()
        working_dir.joinpath("success.txt").write_text(
            datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")
        )

    os.chdir(working_dir.joinpath("example_estimation_sf"))
    yield str(working_dir.joinpath("example_estimation_sf"))

    os.chdir(cwd)


def _regression_check(dataframe_regression, df, basename=None, rtol=None):
    # Single-model parameters have unique names. The nonmandatory-frequency
    # check concatenates segment tables with repeated names; retain its grouping.
    if df.index.is_unique:
        df = df.sort_index()
    if rtol is None:
        rtol = 0.1
    dataframe_regression.check(
        df.select_dtypes("number")
        .drop(columns=["holdfast", "minimum", "maximum"], errors="ignore")
        .clip(-9e9, 9e9),
        # pandas 1.3 handles int8 dtypes as actual numbers, so holdfast needs to be dropped manually
        # we're dropping it not adding to the regression check so older pandas will also work.
        basename=basename,
        default_tolerance=dict(atol=1e-6, rtol=rtol),
        # can set a little loose, as there is sometimes a little variance in these
        # results when switching backend implementations. We're checking all
        # the parameters and the log likelihood, so modest variance in individual
        # parameters, especially those with high std errors, is not problematic.
    )


@pytest.mark.parametrize(
    "name,method",
    [
        ("free_parking", "BHHH"),
        ("mandatory_tour_frequency", "SLSQP"),
        ("joint_tour_frequency", "SLSQP"),
        ("joint_tour_composition", "SLSQP"),
        ("joint_tour_participation", "SLSQP"),
        ("mandatory_tour_frequency", "BHHH"),
        ("atwork_subtour_frequency", "SLSQP"),
        ("auto_ownership", "BHHH"),
        ("trip_mode_choice", "SLSQP"),
    ],
)
def test_simple_simulate(est_data, num_regression, dataframe_regression, name, method):
    from activitysim.estimation.larch import component_model

    m = component_model(name)
    m.load_data()
    m.doctor(repair_ch_av="-")
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method=method, options={"maxiter": 1000, "ftol": 1e-9})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename=f"test_simple_simulate_{name}_{method}_loglike",
        default_tolerance=dict(atol=1e-6, rtol=1e-3),
    )
    _regression_check(dataframe_regression, m.pf)


@pytest.mark.parametrize(
    "name,method,rtol",
    [
        ("workplace_location", "SLSQP", None),
        ("school_location", "SLSQP", None),
        ("school_location", "BHHH", None),
        ("non_mandatory_tour_destination", "SLSQP", None),
        ("atwork_subtour_destination", "BHHH", None),
        ("trip_destination", "BHHH", None),
        ("trip_destination", "SLSQP", None),
        # trip_destination model has unusual parameter variance on a couple
        # parameters when switching platforms, possibly related to default data
        # types and high standard errors.  Most parameters and the overall
        # log likelihoods behave fine, suggesting it is just a numerical
        # precision issue.
    ],
)
def test_location_model(
    est_data, num_regression, dataframe_regression, name, method, rtol
):
    from activitysim.estimation.larch import component_model, update_size_spec

    m, data = component_model(name, return_data=True)

    if name == "trip_destination":
        # this model is overspecified in the example, so we need to lock a
        # parameter to make it identifiable.
        m.lock_value("coef_prox_dest_outbound_work", 0.0)
        m.set_cap(25.0)

    m.doctor(repair_av_zq="-", repair_nan_utility=True)
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method=method, options={"maxiter": 1000, "ftol": 1.0e-8})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename=f"test_loc_{name}_{method}_loglike",
    )
    _regression_check(dataframe_regression, m.pf, rtol=rtol)
    size_spec = update_size_spec(
        m,
        data,
        result_dir=None,
        output_file=None,
    )
    dataframe_regression.check(
        size_spec,
        basename=f"test_loc_{name}_{method}_size_spec",
        default_tolerance=dict(atol=1e-6, rtol=5e-2),
        # set a little loose, as there is sometimes a little variance in these
        # results when switching backend implementations.
    )


@pytest.mark.parametrize(
    "name,method",
    [
        ("non_mandatory_tour_scheduling", "SLSQP"),
        ("joint_tour_scheduling", "SLSQP"),
        # ("atwork_subtour_scheduling", "SLSQP"),  # TODO this test is unstable, needs to be updated with better data
        ("mandatory_tour_scheduling_work", "SLSQP"),
        ("mandatory_tour_scheduling_school", "SLSQP"),
    ],
)
def test_scheduling_model(est_data, num_regression, dataframe_regression, name, method):
    from activitysim.estimation.larch import component_model

    m, data = component_model(name, return_data=True)
    m.load_data()
    m.doctor(repair_ch_av="-")
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method=method, options={"maxiter": 1000, "ftol": 1.0e-9})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename=f"test_{name}_loglike",
    )
    _regression_check(dataframe_regression, m.pf)


def test_stop_freq_model(est_data, num_regression, dataframe_regression):
    from activitysim.estimation.larch import component_model

    name = "stop_frequency"
    m, data = component_model(name, return_data=True)
    m.load_data()
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method="SLSQP", options={"maxiter": 1000, "ftol": 1.0e-9})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename=f"test_{name}_loglike",
    )
    _regression_check(dataframe_regression, m.pf)


def test_workplace_location(est_data, num_regression, dataframe_regression):
    from activitysim.estimation.larch import component_model, update_size_spec

    m, data = component_model("workplace_location", return_data=True)
    m.load_data()
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method="SLSQP")
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename="test_workplace_location_loglike",
    )
    _regression_check(dataframe_regression, m.pf)
    size_spec = update_size_spec(
        m,
        data,
        result_dir=None,
        output_file=None,
    )
    dataframe_regression.check(
        size_spec,
        basename="test_workplace_location_size_spec",
        default_tolerance=dict(atol=1e-6, rtol=1e-2),
    )


def test_school_location(est_data, num_regression, dataframe_regression):
    from activitysim.estimation.larch import component_model, update_size_spec

    m, data = component_model("school_location", return_data=True)
    m.load_data()
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method="BHHH")
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename="test_school_location_loglike",
    )
    _regression_check(dataframe_regression, m.pf)
    size_spec = update_size_spec(
        m,
        data,
        result_dir=None,
        output_file=None,
    )
    dataframe_regression.check(
        size_spec,
        basename="test_school_location_size_spec",
        default_tolerance=dict(atol=1e-6, rtol=1e-2),
    )


def test_cdap_model(est_data, num_regression, dataframe_regression):
    from larch import P

    from activitysim.estimation.larch.cdap import cdap_model

    m = cdap_model()

    assert len(m) == 5
    assert len(m[0].utility_co) == 3
    assert len(m[1].utility_co) == 9
    assert len(m[2].utility_co) == 27
    assert len(m[3].utility_co) == 81
    assert len(m[4].utility_co) == 243

    # check that interaction parameters are assigned correctly
    assert P.coef_M_xxx in m[2].utility_co[1]
    assert P.coef_M_xxxxx not in m[2].utility_co[1]
    assert P.coef_M_xxx not in m[4].utility_co[1]
    assert P.coef_M_xxxxx in m[4].utility_co[1]

    m.load_data()
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method="SLSQP", options={"maxiter": 1000, "ftol": 1.0e-7})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename="test_cdap_model_loglike",
    )
    _regression_check(dataframe_regression, m.pf)


def test_nonmand_and_joint_tour_dest_choice(
    est_data, num_regression, dataframe_regression
):
    from activitysim.estimation.larch import component_model

    modelname = ("non_mandatory_tour_destination", "joint_tour_destination")
    m, d = component_model(modelname, return_data=True)
    m.load_data()
    m.doctor(repair_ch_av="-")
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method="SLSQP", options={"maxiter": 1000})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename="test_nonmand_and_joint_tour_dest_choice_loglike",
    )
    _regression_check(dataframe_regression, m.pf)


def test_tour_and_subtour_mode_choice(est_data, num_regression, dataframe_regression):
    from activitysim.estimation.larch.mode_choice import (
        atwork_subtour_mode_choice_model,
        tour_mode_choice_model,
    )

    m = tour_mode_choice_model()
    s = atwork_subtour_mode_choice_model()
    m.extend(s)  # join the atwork subtour model to the main group
    m.load_data()
    m.doctor(repair_ch_av="-")
    loglike_prior = m.loglike()
    r = m.maximize_loglike(method="SLSQP", options={"maxiter": 1000, "ftol": 1.0e-9})
    num_regression.check(
        {"loglike_prior": loglike_prior, "loglike_converge": r.loglike},
        basename="test_tour_mode_choice_loglike",
    )
    _regression_check(dataframe_regression, m.pf)


def test_nonmand_tour_freq(est_data, num_regression, dataframe_regression):
    from activitysim.estimation.larch.nonmand_tour_freq import nonmand_tour_freq_model

    m = nonmand_tour_freq_model(condense_parameters=True)
    loglike_prior = {}
    expected_n_params = {
        "PTYPE_FULL": 72,
        "PTYPE_PART": 51,
        "PTYPE_UNIVERSITY": 70,
        "PTYPE_NONWORK": 77,
        "PTYPE_RETIRED": 53,
        "PTYPE_DRIVING": 43,
        "PTYPE_SCHOOL": 34,
        "PTYPE_PRESCHOOL": 25,
    }
    for segment_name in m:
        m[segment_name].load_data()
        m[segment_name].doctor(repair_ch_av="-")
        loglike_prior[segment_name] = m[segment_name].loglike()
        assert len(m[segment_name].pf) == expected_n_params[segment_name]
        assert len(m[segment_name].utility_ca) == 210
    r = {}
    for segment_name in m:
        r[segment_name] = m[segment_name].maximize_loglike(
            method="SLSQP", options={"maxiter": 1000}
        )
    loglike_priors = [value for key, value in sorted(loglike_prior.items())]
    loglike_converge = [value.loglike for key, value in sorted(r.items())]
    num_regression.check(
        {"loglike_prior": loglike_priors, "loglike_converge": loglike_converge},
        basename="test_nonmand_tour_freq_loglike",
    )
    _regression_check(dataframe_regression, pd.concat([x.pf for x in m.values()]))


def test_nonmand_tour_freq_not_condensed(
    est_data, num_regression, dataframe_regression
):
    from activitysim.estimation.larch.nonmand_tour_freq import nonmand_tour_freq_model

    m = nonmand_tour_freq_model(condense_parameters=False)
    for segment_name in m:
        assert len(m[segment_name].pf) == 210
        assert len(m[segment_name].utility_ca) == 210


@pytest.mark.parametrize(
    "name,segment,target,source",
    [
        ("auto_ownership", "", "util_drivers_2", "util_drivers_3"),
        (
            "atwork_subtour_mode_choice",
            "",
            "util_DRIVEALONEFREE_In_vehicle_time",
            "util_DRIVEALONEFREE_Terminal_time",
        ),
        (
            "mandatory_tour_scheduling_school",
            "",
            "util_roundtrip_auto_time_to_work",
            "duration",
        ),
        (
            "non_mandatory_tour_frequency",
            "PTYPE_FULL",
            "util_total_number_of_tours_is_1",
            "util_shopping_tour",
        ),
        (
            "stop_frequency",
            "work",
            "util_number_of_hh_persons",
            "util_number_of_students_in_hh",
        ),
        ("trip_destination", "", "util_distance_inbound", "util_distance_outbound"),
    ],
)
def test_remix_utility(est_data, tmp_path, name, segment, target, source):
    """Check both an additional row and an edited row against precomputed data."""
    from activitysim.estimation.larch import component_model

    # The shared example cache may predate the original-spec snapshot. Only
    # edit private copies and keep the original model's parameter mappings.
    bundle = shutil.copytree(
        Path(est_data) / "output/estimation_data_bundle" / name, tmp_path / name
    )
    spec_dir = bundle / segment if name == "stop_frequency" else bundle
    spec = spec_dir / f"{name}_SPEC.csv"
    snapshot = spec.with_suffix(".original.csv")
    if not snapshot.exists():
        shutil.copyfile(spec, snapshot)
    with spec.open(newline="") as f:
        rows = list(csv.reader(f))
    idx = next(i for i, row in enumerate(rows) if row and row[0] == target)
    table = next((bundle / segment).glob("*_alternatives_combined.parquet"), None)
    if table is None:
        table = bundle / segment / f"{name}_values_combined.parquet"
    data = pd.read_parquet(table)

    def evaluate():
        if name == "non_mandatory_tour_frequency":
            model = component_model(
                "nonmand_tour_freq", edb_directory=str(bundle), segment_subset=[segment]
            )[segment]
        else:
            model = component_model(name, edb_directory=str(bundle))
        # Keep a copy because doctor can modify availability in place.
        parts = list(model) if hasattr(model, "__iter__") else [model]
        before = [m.dataset["av"].values.copy() for m in parts]
        if name == "trip_destination":
            model.doctor(repair_av_zq="-", repair_nan_utility=True)
        else:
            model.doctor(repair_ch_av="-")
        likelihood = model.loglike()
        return likelihood, [
            (m.utility(), raw, m.dataset["av"].values) for m, raw in zip(parts, before)
        ]

    if name == "mandatory_tour_scheduling_school":
        # Load a model with a different logsum shape in the same process.
        # Its compiled availability rule must not leak into school scheduling.
        component_model("joint_tour_scheduling").load_data()

    baseline = evaluate()[0]
    for append in (False, True):
        revised = rows.copy()
        row = rows[idx].copy()
        if append:
            row[0] = "extra_term"
            revised.append(row)
        else:
            revised[idx] = row
        row[2] = f"@df['{source}'] * 0.5"
        with spec.open("w", newline="") as f:
            csv.writer(f).writerows(revised)
        actual, arrays = evaluate()
        assert actual != pytest.approx(baseline)

        if append and name in ("mandatory_tour_scheduling_school", "stop_frequency"):
            # New labels can also be evaluated in bundles without snapshots.
            snapshot.unlink()
            assert evaluate()[0] == actual

        # Emulate a simulation that wrote the revised utility term itself.
        reference = data.assign(**{row[0]: data[source] * 0.5})
        reference.to_parquet(table, index=False)
        shutil.copyfile(spec, snapshot)
        expected, reference_arrays = evaluate()
        assert actual == pytest.approx(expected, abs=1e-8)
        assert len(arrays) == len(reference_arrays)
        for (utility, raw, av), (expected_utility, expected_raw, expected_av) in zip(
            arrays, reference_arrays
        ):
            np.testing.assert_array_equal(raw, expected_raw)
            np.testing.assert_array_equal(av, expected_av)
            np.testing.assert_allclose(utility, expected_utility, rtol=1e-6, atol=1e-7)
        data.to_parquet(table, index=False)
        with snapshot.open("w", newline="") as f:
            csv.writer(f).writerows(rows)


def test_remix_cdap(est_data, tmp_path):
    """CDAP must translate person inputs separately for every household member."""
    from activitysim.estimation.larch import component_model

    output = Path(est_data) / "output"
    bundle = shutil.copytree(output / "estimation_data_bundle/cdap", tmp_path / "cdap")
    table = bundle / "cdap_values_combined.parquet"
    data = pd.read_parquet(table)
    data["adult_probe"] = (data.age >= 21).astype(float)
    data.to_parquet(table, index=False)
    spec = bundle / "cdap_INDIV_AND_HHSIZE1_SPEC.csv"
    original = pd.read_csv(spec, comment="#")

    def evaluate(rows):
        rows.to_csv(spec, index=False)
        model = component_model(
            "cdap",
            edb_directory=str(bundle),
            households_file=str(output / "final_households.csv"),
            persons_file=str(output / "final_persons.csv"),
        )
        return [m.utility() for m in model]

    baseline = evaluate(original)
    for append in (False, True):
        rows = original.copy()
        idx = len(rows) if append else 0
        rows.loc[idx] = original.iloc[0]
        rows.loc[idx, "Expression"] = "@df['age'] >= 21"
        actual = evaluate(rows)
        rows.loc[idx, "Expression"] = "adult_probe"
        expected = evaluate(rows)
        assert len(actual) == len(expected) == len(baseline)
        assert any(not np.array_equal(a, b) for a, b in zip(actual, baseline))
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

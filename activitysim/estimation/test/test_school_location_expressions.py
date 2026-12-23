"""Regression coverage for remixing school location EDB inputs (issue #1024)."""

from __future__ import annotations

import os
from unittest.mock import Mock, patch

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

    def build(expression, label="new_term", availability_expression=None, **columns):
        (tmp_path / "school_location_SPEC.csv").write_text(
            "Label,Description,Expression,highschool\n"
            "local_dist,,_DIST@skims['DIST'],1\n"
            f'{label},,"{expression}",coef_new\n'
        )
        pd.DataFrame(
            dict(person_id=[1, 1, 2, 2], alt_dest=[10, 20, 10, 20], **columns)
        ).to_csv(tmp_path / "school_location_alternatives_combined.csv", index=False)
        return component_model(
            "school_location",
            edb_directory=str(tmp_path),
            availability_expression=availability_expression,
        )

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
        ("@(df.distance > 2).astype(int)", [0, 1, 1, 0]),
        ("@(df.distance / 2).astype(np.int32)", [0, 2, 1, 1]),
        ("@df.distance.astype('float32') / 2", [0.5, 2, 1.5, 1]),
        ("@(_DIST - 1).astype(dtype=bool)", [0, 1, 1, 1]),
        ("_DIST * 2", [2, 8, 6, 4]),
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
    # Use an independent, precomputed reference with no stale snapshot.
    assert snapshot.read_bytes() == source.read_bytes()
    snapshot.unlink()
    reference = school_edb(edited, label="precomputed", precomputed=DISTANCE)
    assert changed.loglike() != pytest.approx(baseline.loglike())
    np.testing.assert_array_equal(changed.utility(), reference.utility())
    assert changed.loglike() == pytest.approx(reference.loglike())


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
        "Label,Description,Expression,highschool\n"
        "local_dist,,_DIST@skims['DIST'],1\n"
        "new_term,,@skims['DIST'],old_coef\n"
    )
    model = school_edb(expression, new_term=DISTANCE)
    assert np.isfinite(model.loglike())


def test_changed_expression_missing_input(school_edb, tmp_path):
    """A stale column must not hide a missing input in the replacement."""
    spec = tmp_path / "school_location_SPEC.original.csv"
    spec.write_text(
        "Label,Description,Expression,highschool\n"
        "local_dist,,_DIST@skims['DIST'],1\n"
        "new_term,,1,coef_new\n"
    )
    with pytest.raises(NameError, match="new_term.*_DIST"):
        school_edb("@df.income_segment * _DIST", new_term=DISTANCE)


@pytest.mark.parametrize("label", ["income_segment", "distance"])
def test_new_label_matches_input(school_edb, tmp_path, label):
    reference = school_edb("@df.distance * 2", new_term=[2, 8, 6, 4])
    spec = tmp_path / "school_location_SPEC.csv"
    spec.with_suffix(".original.csv").write_bytes(spec.read_bytes())
    model = school_edb("@df.distance * 2", label, distance=DISTANCE)
    np.testing.assert_array_equal(model.utility(), reference.utility())
    assert model.loglike() == pytest.approx(reference.loglike())


@pytest.mark.parametrize("key", [None, "custom_rule"])
def test_edited_location_availability(school_edb, tmp_path, key):
    label = key or "util_no_attractions"
    old = {label: [0, 0, 0, 0]}
    school_edb("@df.distance > 9", label, key, distance=DISTANCE, **old)
    spec = tmp_path / "school_location_SPEC.csv"
    spec.with_suffix(".original.csv").write_bytes(spec.read_bytes())
    model = school_edb(
        "@df.distance > df.income_segment + 1", label, key, distance=DISTANCE, **old
    )
    np.testing.assert_array_equal(
        model.datatree.root_dataset["_avail_"], [[1, 0], [1, 1]]
    )
    assert model.loglike() == pytest.approx(-np.log(2))


@pytest.mark.parametrize(
    "replacement", ["_DIST@skims['DIST'] * 2", "_OTHER@skims['DIST']", ""]
)
def test_changed_temporary_is_rejected(school_edb, tmp_path, replacement):
    school_edb("@_DIST", _DIST=DISTANCE, new_term=DISTANCE)
    spec = tmp_path / "school_location_SPEC.csv"
    original = spec.read_text()
    spec.with_suffix(".original.csv").write_text(original)
    spec.write_text(original.replace("_DIST@skims['DIST']", replacement))
    with pytest.raises(ValueError, match="school_location.*_DIST.*regenerate"):
        component_model("school_location", edb_directory=str(tmp_path))


def test_edited_availability_preserves_unsampled_zones(school_edb, tmp_path):
    # The first student has only one sampled school. The second slot in
    # the rectangular Larch arrays must stay unavailable after reevaluation.
    school_edb(
        "@df.distance > 9",
        "util_no_attractions",
        distance=DISTANCE,
        util_no_attractions=[0, 0, 0, 0],
    )
    table = tmp_path / "school_location_alternatives_combined.csv"
    pd.read_csv(table).drop(index=1).to_csv(table, index=False)
    spec = tmp_path / "school_location_SPEC.csv"
    spec.with_suffix(".original.csv").write_bytes(spec.read_bytes())
    spec.write_text(
        spec.read_text().replace("@df.distance > 9", "@df.income_segment > 2")
    )
    model = component_model("school_location", edb_directory=str(tmp_path))
    np.testing.assert_array_equal(
        model.datatree.root_dataset["_avail_"], [[1, 0], [1, 1]]
    )


@pytest.mark.parametrize(
    "method,reason",
    [
        ("astype('object')", "unsupported astype dtype"),
        ("astype(int, copy=False)", "single numeric dtype"),
        ("fillna(0)", "unsupported pandas method"),
    ],
)
def test_unsupported_method(school_edb, method, reason):
    with pytest.raises(ValueError, match=f"new_term.*df.distance.*{reason}"):
        school_edb(f"@df.distance.{method}", distance=DISTANCE)


def test_unlabeled_wide_location(school_edb, tmp_path):
    """Assigning synthetic labels must preserve raw variables in legacy bundles."""
    reference = school_edb("@df.distance * 2", distance=DISTANCE)
    (tmp_path / "school_location_SPEC.csv").write_text(
        "Description,Expression,highschool\n,@df.distance * 2,coef_new\n"
    )
    (tmp_path / "school_location_alternatives_combined.csv").write_text(
        "person_id,variable,10,20\n1,distance,1,4\n2,distance,3,2\n"
    )
    model = component_model(
        "school_location", edb_directory=str(tmp_path), alts_in_cv_format=True
    )
    np.testing.assert_array_equal(model.utility(), reference.utility())


@pytest.mark.parametrize(
    "expression",
    [
        "income_segment == 1 & distance > 2",
        "income_segment == 1 | distance > 2",
        "(income_segment == 1) & (distance > 2)",
        "income_segment == 1 & ~(distance <= 2) | distance == 3",
        "income_segment == 1 and not (distance <= 2)",
        "1 < distance <= 3",
        "@(df.income_segment == 1) & (df.distance > 2)",
        # Bitwise AND binds more tightly than comparison in Python.
        "@df.distance & 1 == 0",
    ],
)
def test_expression_precedence(school_edb, expression):
    """Compare with the evaluator used by the simulation for each syntax."""
    from activitysim.core.fast_eval import fast_eval

    df = pd.DataFrame(dict(income_segment=[1, 1, 2, 2], distance=DISTANCE))
    if expression.startswith("@"):
        expected = eval(expression[1:], {"df": df})
    else:
        expected = fast_eval(df, expression)
    model = school_edb(expression, distance=DISTANCE)
    np.testing.assert_array_equal(
        model.utility()[:, :2], -0.5 * expected.to_numpy().reshape(2, 2)
    )


def test_expression_preserves_quoted_operators():
    from activitysim.estimation.larch.general import _translate_expression

    translated = _translate_expression(
        "category == 'A&B' | category == 'C|D'", "flag", {"category"}
    )
    assert translated == "(category == 'A&B') | (category == 'C|D')"


def test_incomplete_pandas_expression(school_edb):
    with pytest.raises(ValueError, match="new_term.*distance"):
        school_edb("distance > 1 & (", distance=DISTANCE)


def test_removed_availability(school_edb, tmp_path):
    school_edb("distance", distance=DISTANCE)
    spec = tmp_path / "school_location_SPEC.csv"
    spec.with_suffix(".original.csv").write_text(
        spec.read_text() + "util_no_attractions,,distance > 2,coef_new\n"
    )
    table = tmp_path / "school_location_alternatives_combined.csv"
    pd.read_csv(table).assign(util_no_attractions=[0, 1, 1, 0]).drop(index=1).to_csv(
        table, index=False
    )
    model = component_model("school_location", edb_directory=str(tmp_path))
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [1, 1]])
    explicit = component_model(
        "school_location",
        edb_directory=str(tmp_path),
        availability_expression="util_no_attractions",
    )
    np.testing.assert_array_equal(explicit.dataset["av"], [[1, 0], [0, 1]])


def test_renamed_availability(school_edb, tmp_path):
    """A pure rename still works when the skim input isn't in the EDB."""
    school_edb(
        "@skims['DIST'] > 2", "util_no_attractions", util_no_attractions=[0, 1, 1, 0]
    )
    spec = tmp_path / "school_location_SPEC.csv"
    spec.with_suffix(".original.csv").write_bytes(spec.read_bytes())
    model = school_edb(
        "@skims['DIST'] > 2", "restricted", util_no_attractions=[0, 1, 1, 0]
    )
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="availability_expression"):
        school_edb(
            "distance > 3",
            "restricted",
            distance=DISTANCE,
            util_no_attractions=[0, 1, 1, 0],
        )
    removed = school_edb(
        "distance > 3",
        "restricted",
        False,
        distance=DISTANCE,
        util_no_attractions=[0, 1, 1, 0],
    )
    np.testing.assert_array_equal(removed.dataset["av"], [[1, 1], [1, 1]])
    edited = school_edb(
        "distance > 3",
        "restricted",
        "restricted",
        distance=DISTANCE,
        util_no_attractions=[0, 1, 1, 0],
    )
    np.testing.assert_array_equal(edited.dataset["av"], [[1, 0], [1, 1]])


@pytest.mark.parametrize("raw", [None, "interaction", "sample_only"])
def test_collision_round_trip(school_edb, tmp_path, raw):
    """A bare temporary and a same-named cached field survive two writer chunks."""
    from activitysim.core import interaction_simulate, workflow

    name = "school_location"
    writer_state = Mock()
    writer_state.settings.multiprocess = False
    writer_state.filesystem.get_output_dir.return_value = tmp_path
    recipe = Mock(
        omnibus_tables={"alternatives_combined": ["interaction_expression_values"]},
        omnibus_tables_append_columns=[],
    )
    if raw:
        from activitysim.core.estimation import ESTIMATION_TABLE_RECIPES

        recipe = Mock(**ESTIMATION_TABLE_RECIPES["interaction_sample_simulate"])
    estimator = Estimator(
        writer_state,
        name,
        name,
        recipe,
        Mock(EDB_FILETYPE="csv", SKIP_BUNDLE_WRITE_FOR=[]),
    )
    estimator.set_alt_id("alt_dest")
    state = workflow.State().default_settings()
    state.settings.check_for_variability = False
    spec = pd.DataFrame(
        {"coefficient": [1.0, -0.5, -0.5]},
        index=pd.MultiIndex.from_tuples(
            [
                ("_DIST@df.distance", "local_dist"),
                ("@df.distance + 10", "_DIST"),
                ("@df.distance + 20", "__asim_temp_DIST"),
            ],
            names=["Expression", "Label"],
        ),
    )
    df = pd.DataFrame(
        dict(alt_dest=[10, 20, 10, 20], distance=DISTANCE),
        index=pd.Index([1, 1, 2, 2], name="person_id"),
    )
    if raw:
        df["_DIST"] = df.distance + 10
        estimator.write_interaction_sample_alternatives(df)
        if raw == "sample_only":
            df = df.drop(columns="_DIST")
        estimator.write_choosers(
            pd.read_csv(
                tmp_path / "school_location_choosers_combined.csv",
                index_col="person_id",
            )
        )
        spec.index = spec.index.set_levels(
            ["cached" if x == "_DIST" else x for x in spec.index.levels[1]], level=1
        )
    for chunk in [df.iloc[:2], df.iloc[2:]]:
        interaction_simulate.eval_interaction_utilities(
            state,
            spec,
            chunk,
            locals_d=None,
            trace_label="collision",
            trace_rows=None,
            estimator=estimator,
        )
    estimator.write_omnibus_table()
    bundle = tmp_path / name
    table = pd.read_csv(bundle / "school_location_alternatives_combined.csv")
    np.testing.assert_array_equal(table["__asim_temp_DIST_1"], DISTANCE)
    np.testing.assert_array_equal(table["_DIST"], np.add(DISTANCE, 10))
    np.testing.assert_array_equal(table["__asim_temp_DIST"], np.add(DISTANCE, 20))

    school_edb("distance", distance=DISTANCE)
    for source in tmp_path.glob("school_location_*"):
        if not (bundle / source.name).exists():
            (bundle / source.name).write_bytes(source.read_bytes())
    original = (
        "Label,Description,Expression,highschool\n"
        "local_dist,,_DIST@df.distance,1\n_DIST,,@df.distance + 10,coef_new\n"
        "__asim_temp_DIST,,@df.distance + 20,coef_new\n"
    )
    if raw:
        original = original.replace("\n_DIST,,", "\ncached,,")
    (bundle / "school_location_SPEC.original.csv").write_text(original)
    (bundle / "school_location_SPEC.csv").write_text(
        original + "extra,,@_DIST * 2 + df._DIST,coef_new\n"
    )
    model = component_model(name, edb_directory=str(bundle))
    expected = -0.5 * (5 * np.array(DISTANCE) + 40)
    np.testing.assert_array_equal(model.utility()[:, :2], expected.reshape(2, 2))
    (bundle / "school_location_SPEC.csv").write_text(
        original + "util_no_attractions,,@_DIST > 2,coef_new\n"
    )
    restricted = component_model(name, edb_directory=str(bundle))
    np.testing.assert_array_equal(restricted.dataset["av"], [[1, 0], [0, 1]])
    (bundle / "school_location_SPEC.csv").write_text(
        original.replace("_DIST@df.distance", "_DIST@df.distance * 2")
    )
    with pytest.raises(ValueError, match="_DIST.*regenerate"):
        component_model(name, edb_directory=str(bundle))


def test_legacy_location_availability(school_edb):
    """Without a snapshot, stored indicators still apply even without a row."""
    model = school_edb("distance", distance=DISTANCE, util_no_attractions=[0, 1, 1, 0])
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="unknown_rule"):
        school_edb(
            "distance", availability_expression="unknown_rule", distance=DISTANCE
        )


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("snapshot", [False, True])
def test_unlabeled_retained_input(school_edb, tmp_path, wide, snapshot):
    """Reordered cached terms and new terms may refer to the same raw field."""
    table = tmp_path / "school_location_alternatives_combined.csv"
    skim = "@skims['TIME']"
    fields = pd.DataFrame(
        {
            "person_id": [1, 1, 2, 2],
            "alt_dest": [10, 20, 10, 20],
            "distance": DISTANCE,
            skim: [4, 3, 2, 1],
            "variable_label0000": [10, 20, 30, 40],
        }
    )
    if wide:
        fields = (
            fields.melt(["person_id", "alt_dest"])
            .pivot(index=["person_id", "variable"], columns="alt_dest", values="value")
            .reset_index()
        )
    fields.to_csv(table, index=False)
    spec = tmp_path / "school_location_SPEC.csv"
    header = "Description,Expression,highschool\n"
    if snapshot:
        spec.with_suffix(".original.csv").write_text(
            header + f",{skim},coef_new\n,distance,coef_new\n,distance + 1,coef_new\n"
        )
    spec.write_text(
        header + f",distance,coef_new\n,@df.distance * 2,coef_new\n,{skim},coef_new\n"
        ",@df['distance'] + variable_label0000,coef_new\n,distance + 3,coef_new\n"
        ",@df['size_term'].apply(np.log1p),coef_new\n"
    )
    model, data = component_model(
        "school_location",
        edb_directory=str(tmp_path),
        alts_in_cv_format=wide,
        return_data=True,
    )
    assert "variable_label0000" not in set(data.spec.Label)
    # The alias should not duplicate a potentially large alternatives array.
    dataset = model.datatree.root_dataset
    label = data.spec.loc[data.spec.Expression == "distance", "Label"].item()
    assert np.shares_memory(dataset.distance.values, dataset[label].values)
    expected = 5 * np.array(DISTANCE) + [17, 26, 35, 44]
    np.testing.assert_array_equal(model.utility()[:, :2], -0.5 * expected.reshape(2, 2))


@pytest.mark.parametrize(
    "expression",
    [
        "distance == [1, 2]",
        "distance != [1, 2]",
        "distance == []",
        "distance != [3]",
        "distance in [1, 2, 1]",
        "distance not in [1, 2]",
        "distance == [-1, 2.5, 3]",
        "distance == [1, 3] & income_segment == 1",
        "[1, 2] == distance",
        "distance == (1, 2)",
    ],
)
def test_membership(school_edb, expression):
    from activitysim.core.fast_eval import fast_eval

    df = pd.DataFrame(dict(distance=DISTANCE, income_segment=[1, 1, 2, 2]))
    expected = fast_eval(df, expression).to_numpy().reshape(2, 2)
    model = school_edb(expression, distance=DISTANCE)
    np.testing.assert_array_equal(model.utility()[:, :2], -0.5 * expected)


@pytest.mark.parametrize(
    "expression",
    [
        "@df.distance == [1, 2]",
        "distance == [[1]]",
        "distance < [1, 2]",
        "distance == [income_segment]",
        "distance == [1, 2] == 1",
    ],
)
def test_invalid_membership(school_edb, expression):
    with pytest.raises(ValueError, match="new_term.*distance.*collection"):
        school_edb(expression, distance=DISTANCE)


def test_unlabeled_chunked_cache(school_edb, tmp_path):
    """A positional pickle from an older reader cannot identify edited terms."""
    spec = tmp_path / "school_location_SPEC.csv"
    header = "Description,Expression,highschool\n"
    spec.write_text(header + ",distance,coef_new\n,@df.distance * 2,coef_new\n")
    (tmp_path / "school_location_alternatives_combined.csv").write_text(
        "person_id,variable,10,20\n1,distance,1,4\n2,distance,3,2\n"
    )
    pd.DataFrame({"variable_label0000": [99]}).to_pickle(
        tmp_path / "school_location_x_ca.pkl"
    )

    def load():
        return component_model(
            "school_location",
            edb_directory=str(tmp_path),
            alts_in_cv_format=True,
            chunking_size=100,
            alt_values_to_feather=True,
        )

    table = tmp_path / "school_location_alternatives_combined.csv"
    pd.DataFrame({"obsolete": [1]}).to_feather(table.with_suffix(".fea"))
    cache = tmp_path / "school_location_x_ca_raw.pkl"
    pd.DataFrame({"obsolete": [1]}).to_pickle(cache)
    model = load()
    np.testing.assert_array_equal(
        model.utility()[:, :2], -1.5 * np.array(DISTANCE).reshape(2, 2)
    )
    spec.write_text(header + ",distance * 3,coef_new\n,distance,coef_new\n")
    with patch(
        "activitysim.estimation.larch.location_choice.cv_to_ca",
        side_effect=AssertionError,
    ):
        np.testing.assert_array_equal(
            load().utility()[:, :2], -2 * np.array(DISTANCE).reshape(2, 2)
        )
    # Neither the file size nor mtime distinguishes this regenerated EDB.
    stat = table.stat()
    table.write_text(table.read_text().replace("1,distance,1", "1,distance,5"))
    os.utime(table, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    np.testing.assert_array_equal(load().utility()[:, :2], [[-10, -8], [-6, -4]])
    table.unlink()
    np.testing.assert_array_equal(load().utility()[:, :2], [[-10, -8], [-6, -4]])


def test_unlabeled_availability(school_edb, tmp_path):
    (tmp_path / "school_location_SPEC.csv").write_text(
        "Description,Expression,highschool\n,distance,coef_new\n,@df['size_term']==0,coef_new\n"
    )
    (tmp_path / "school_location_alternatives_combined.csv").write_text(
        "person_id,alt_dest,distance,@df['size_term']==0\n1,10,1,0\n1,20,4,1\n2,10,3,1\n2,20,2,0\n"
    )
    model = component_model("school_location", edb_directory=str(tmp_path))
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [0, 1]])


def test_deleted_unlabeled_availability(school_edb, tmp_path):
    spec = tmp_path / "school_location_SPEC.csv"
    spec.write_text("Description,Expression,highschool\n,distance,coef_new\n")
    (tmp_path / "school_location_alternatives_combined.csv").write_text(
        "person_id,alt_dest,distance,@df['size_term']==0\n1,10,1,0\n2,10,3,1\n2,20,2,0\n"
    )

    def mask(**kwargs):
        model = component_model(
            "school_location", edb_directory=str(tmp_path), **kwargs
        )
        return model.dataset["av"]

    np.testing.assert_array_equal(mask(), [[1, 0], [0, 1]])
    spec.with_suffix(".original.csv").write_text(
        spec.read_text() + ",@df['size_term']==0,coef_new\n"
    )
    np.testing.assert_array_equal(mask(), [[1, 0], [1, 1]])
    spec.write_text(spec.read_text() + ",distance > 2,coef_new\n")
    with pytest.raises(ValueError, match="availability_expression"):
        mask()
    np.testing.assert_array_equal(
        mask(availability_expression="distance > 2"), [[1, 0], [0, 1]]
    )
    np.testing.assert_array_equal(mask(availability_expression=False), [[1, 0], [1, 1]])


@pytest.mark.parametrize(
    "expression",
    [
        "kind == ['A&B', 'D']",
        "kind != ['A&B', 'D']",
        "distance != [1, 2.5]",
        "distance in [1, 2]",
        "distance not in [1, 2]",
        "distance == 1",
        "distance != 1",
        "distance <= 1",
        "1 >= distance",
        "distance == [1, 2] | kind == 'B'",
        "distance != [1, 2] & kind == 'B'",
        "distance + 1 in [2, 4]",
        "1 != distance != 2",
        "distance == distance",
        "distance != distance",
        "distance == []",
        "distance not in []",
        "distance == [1, 2] | distance == 3",
        "distance == [True, False]",
        "(distance == [1, 2]) & ~(distance == [2])",
        "kind == ['C', 1]",
    ],
)
def test_membership_missing_and_strings(expression):
    import larch as lx

    from activitysim.core.fast_eval import fast_eval
    from activitysim.estimation.larch.general import _translate_expression

    frame = pd.DataFrame(
        {"kind": ["A&B", "B", "C", "D"], "distance": [1.0, np.nan, 2.5, 3.0]}
    )
    expected = fast_eval(frame, expression)
    tree = lx.Dataset.construct.from_idco(frame).dc.as_tree()
    term = _translate_expression(expression, "test", frame)
    np.testing.assert_array_equal(tree.get_expr(term).values, expected)


def test_membership_constant_and_alias(school_edb, tmp_path):
    (tmp_path / "school_location_temporary_columns.yaml").write_text("_DIST: saved\n")
    model = school_edb(
        "_DIST + LOW_INCOME == [2, 3]", saved=DISTANCE, _DIST=[0, 0, 0, 0]
    )
    np.testing.assert_array_equal(model.utility()[:, :2], [[-0.5, 0], [0, -0.5]])


@pytest.mark.parametrize("ext", ["parquet", "pkl"])
def test_ambiguous_observations(school_edb, tmp_path, ext):
    (tmp_path / f"school_location_alternatives_combined.{ext}").write_bytes(b"old")
    with pytest.raises(ValueError, match="Ambiguous.*alternatives_combined"):
        school_edb("distance", distance=DISTANCE)


@pytest.mark.parametrize("legacy", [True, False])
def test_historical_temporary(school_edb, tmp_path, legacy):
    """Only cached terms can use a temporary's intermediate binding."""
    school_edb(
        "distance", distance=DISTANCE, term=DISTANCE, _DIST=np.multiply(DISTANCE, 6)
    )
    path = tmp_path / "school_location_SPEC.csv"
    first = "Label,Description,Expression,highschool\na,,_DIST@df.distance,1\n"
    middle = "b,,_DIST@_DIST * 2,1\n"
    last = "c,,_DIST@_DIST * 3,1\n"
    term = "term,,@_DIST,coef_new\n"
    if not legacy:
        path.with_suffix(".original.csv").write_text(first + term + middle + last)

    def evaluate(rows):
        path.write_text(first + rows)
        return component_model(
            "school_location", edb_directory=str(tmp_path)
        ).utility()[:, :2]

    base = -0.5 * np.array(DISTANCE).reshape(2, 2)
    np.testing.assert_array_equal(evaluate(term + middle + last), base)
    new = "extra,,@_DIST + 1,coef_new\n"
    for rows in (new + middle + last, middle + new + last):
        with pytest.raises(ValueError, match="extra.*final binding.*_DIST"):
            evaluate(rows)
    np.testing.assert_array_equal(evaluate(middle + last + new), 6 * base - 0.5)
    np.testing.assert_array_equal(
        evaluate("raw,,@df._DIST,coef_new\n" + middle + last), 6 * base
    )
    if not legacy:
        with pytest.raises(ValueError, match="term.*final binding.*_DIST"):
            evaluate(middle + term + last)
        with pytest.raises(ValueError, match="term.*final binding.*_DIST"):
            evaluate(term.replace("@_DIST", "@_DIST + 1") + middle + last)
        np.testing.assert_array_equal(evaluate(middle + last + term), 6 * base)


@pytest.mark.parametrize("explicit", [None, "restricted"])
def test_renamed_historical_availability(school_edb, tmp_path, explicit):
    """A renamed indicator keeps its cached binding only at the same position."""
    school_edb(
        "distance",
        distance=DISTANCE,
        _DIST=np.multiply(DISTANCE, 2),
        util_no_attractions=[0, 1, 1, 0],
    )
    path = tmp_path / "school_location_SPEC.csv"
    first = "Label,Description,Expression,highschool\na,,_DIST@df.distance,1\n"
    last = "b,,_DIST@_DIST * 2,1\n"
    rule = "util_no_attractions,,@_DIST > 2,coef_new\n"
    renamed = rule.replace("util_no_attractions", "restricted")
    snapshot = path.with_suffix(".original.csv")

    def load(rows):
        path.write_text(first + rows)
        return component_model(
            "school_location",
            edb_directory=str(tmp_path),
            availability_expression=explicit,
        )

    snapshot.write_text(first + rule + last)
    model = load(renamed + last)
    np.testing.assert_array_equal(model.dataset["av"], [[1, 0], [0, 1]])
    np.testing.assert_array_equal(model.utility()[:, :2], [[0, -np.inf], [-np.inf, 0]])
    moved = load(last + renamed)
    np.testing.assert_array_equal(moved.dataset["av"], [[1, 0], [0, 0]])
    snapshot.write_text(first + last + rule)
    with pytest.raises(ValueError, match="restricted.*final binding"):
        load(renamed + last)

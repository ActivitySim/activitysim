# ActivitySim
# See full license in LICENSE.txt.

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from activitysim.core import flow, interaction_simulate, workflow


@pytest.fixture
def state() -> workflow.State:
    state = workflow.State().default_settings()
    state.settings.check_for_variability = False
    return state


def test_apply_flow_global_constants_and_local_override(state, monkeypatch):
    class FakeFlow:
        name = "test_flow"
        compiled_recently = False
        tree = object()

        def dot(self, coefficients, dtype, compile_watch):
            return np.array([[1.0]])

    captured_locals = {}

    def fake_get_flow(_state, _spec, locals_d, *_args, **_kwargs):
        captured_locals.update(locals_d)
        return FakeFlow()

    state.get_global_constants = lambda: {"GLOBAL_SCALE": 2, "GLOBAL_ONLY": 4}
    monkeypatch.setattr(flow, "sh", object())
    monkeypatch.setattr(flow, "get_flow", fake_get_flow)

    spec = pd.DataFrame(
        {"alt": [1.0]}, index=pd.Index(["GLOBAL_SCALE"], name="Expression")
    )
    result, _, _ = flow.apply_flow(
        state,
        spec,
        pd.DataFrame({"value": [1.0]}),
        locals_d={"GLOBAL_SCALE": 3},
    )

    np.testing.assert_allclose(result, [[1.0]])
    assert captured_locals == {"GLOBAL_SCALE": 3, "GLOBAL_ONLY": 4}


def test_interaction_simulate_explicit_error_terms_parity(state):
    # Run interaction_simulate with and without explicit error terms and check that results are similar.

    # Keep this large enough for stable parity checks without overloading CI.
    num_choosers = 100_000
    num_alts = 5
    sample_size = num_alts

    # Create random choosers and alternatives
    rng = np.random.default_rng(42)
    choosers = pd.DataFrame(
        {"chooser_attr": rng.random(num_choosers)},
        index=pd.Index(range(num_choosers), name="person_id"),
    )

    alternatives = pd.DataFrame(
        {"alt_attr": rng.random(num_alts)},
        index=pd.Index(range(num_alts), name="alt_id"),
    )

    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["chooser_attr * alt_attr"], name="Expression"),
    )

    # Run _without_ explicit error terms
    state.settings.use_explicit_error_terms = False
    state.rng().set_base_seed(42)  # Set seed BEFORE adding channels or steps
    state.rng().add_channel("person_id", choosers)
    state.rng().begin_step("test_step_mnl")

    choices_mnl = interaction_simulate.interaction_simulate(
        state,
        choosers,
        alternatives,
        spec,
        sample_size=sample_size,
    )

    # Run _with_ explicit error terms
    state.init_state()  # reset the state to rerun with same seed
    state.settings.use_explicit_error_terms = True
    state.rng().set_base_seed(42)
    state.rng().add_channel("person_id", choosers)
    state.rng().begin_step("test_step_explicit")

    choices_explicit = interaction_simulate.interaction_simulate(
        state,
        choosers,
        alternatives,
        spec,
        sample_size=sample_size,
    )

    assert len(choices_mnl) == num_choosers
    assert len(choices_explicit) == num_choosers
    assert choices_mnl.index.equals(choosers.index)
    assert choices_explicit.index.equals(choosers.index)
    assert not choices_mnl.isna().any()
    assert not choices_explicit.isna().any()

    mnl_counts = choices_mnl.value_counts(normalize=True).sort_index()
    explicit_counts = choices_explicit.value_counts(normalize=True).sort_index()

    # Check that they are close, relative to the number of draws
    assert np.allclose(
        mnl_counts.to_numpy(), explicit_counts.to_numpy(), atol=0.01, rtol=0.001
    )


def test_interaction_simulate_eet_unavailable_alternatives(state):
    # Test that EET handles unavailable alternatives (very low utilities)
    # similarly to MNL (zero probabilities).

    num_choosers = 100
    num_alts = 5

    choosers = pd.DataFrame(
        {"chooser_attr": np.ones(num_choosers)},
        index=pd.Index(range(num_choosers), name="person_id"),
    )

    # Alt 0 and 1 are attractive, Alt 2, 3, 4 are "unavailable" (very low utility)
    alternatives = pd.DataFrame(
        {"alt_attr": [10.0, 10.0, -1000.0, -1000.0, -1000.0]},
        index=pd.Index(range(num_alts), name="alt_id"),
    )

    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["alt_attr"], name="Expression"),
    )

    # Run with EET
    state.settings.use_explicit_error_terms = True
    state.rng().set_base_seed(42)
    state.rng().add_channel("person_id", choosers)
    state.rng().begin_step("test_unavailable_eet")

    choices_eet = interaction_simulate.interaction_simulate(
        state,
        choosers,
        alternatives,
        spec,
        sample_size=num_alts,
    )

    assert len(choices_eet) == num_choosers
    assert choices_eet.index.equals(choosers.index)
    assert not choices_eet.isna().any()

    # Choices should only be from Alt 0 or 1
    assert choices_eet.isin(
        [0, 1]
    ).all(), f"EET picked an 'unavailable' alternative: {choices_eet[~choices_eet.isin([0, 1])]}"


def test_interaction_simulate_eet_large_utilities(state):
    # Test that EET handles very large utilities without overflow issues
    # that might occur in exp(util) calculations in standard MNL.

    num_choosers = 10
    num_alts = 2

    choosers = pd.DataFrame(
        {"chooser_attr": np.ones(num_choosers)},
        index=pd.Index(range(num_choosers), name="person_id"),
    )

    # Standard MNL might struggle with exp(700) or exp(800) depending on float precision
    alternatives = pd.DataFrame(
        {"alt_attr": [700.0, 800.0]},
        index=pd.Index(range(num_alts), name="alt_id"),
    )

    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["alt_attr"], name="Expression"),
    )

    state.settings.use_explicit_error_terms = True
    state.rng().set_base_seed(42)
    state.rng().add_channel("person_id", choosers)
    state.rng().begin_step("test_large_utils_eet")

    # This should run without crashing or returning NaNs
    choices_eet = interaction_simulate.interaction_simulate(
        state,
        choosers,
        alternatives,
        spec,
        sample_size=num_alts,
    )

    assert not choices_eet.isna().any()
    # With such a large difference, Alt 1 should be the dominant choice
    assert (choices_eet == 1).all()


def test_eval_interaction_utilities_global_constants(tmp_path):
    # global constants (from constants.yaml) should be available to expressions
    # evaluated for interaction models (e.g. location choice, destination choice,
    # tour scheduling), see issue #1015

    configs_dir = tmp_path.joinpath("configs")
    configs_dir.mkdir()
    configs_dir.joinpath("constants.yaml").write_text("KM_TO_MILE: 0.621371\n")
    tmp_path.joinpath("data").mkdir()

    state = workflow.State()
    state.initialize_filesystem(
        working_dir=tmp_path, configs_dir=("configs",)
    ).default_settings()
    state.settings.check_for_variability = False

    df = pd.DataFrame({"distance_km": [1.0, 10.0]}, index=[0, 1])

    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["distance_km * KM_TO_MILE"], name="Expression"),
    )

    utilities, _ = interaction_simulate.eval_interaction_utilities(
        state,
        spec,
        df,
        locals_d=None,
        trace_label="test_global_constants",
        trace_rows=None,
    )

    np.testing.assert_allclose(
        utilities.utility.to_numpy(), df.distance_km.to_numpy() * 0.621371
    )


def test_eval_interaction_utilities_locals_override_global_constants(tmp_path):
    # values passed in locals_d take precedence over global constants

    configs_dir = tmp_path.joinpath("configs")
    configs_dir.mkdir()
    configs_dir.joinpath("constants.yaml").write_text("KM_TO_MILE: 0.621371\n")
    tmp_path.joinpath("data").mkdir()

    state = workflow.State()
    state.initialize_filesystem(
        working_dir=tmp_path, configs_dir=("configs",)
    ).default_settings()
    state.settings.check_for_variability = False

    df = pd.DataFrame({"distance_km": [1.0, 10.0]}, index=[0, 1])

    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["distance_km * KM_TO_MILE"], name="Expression"),
    )

    utilities, _ = interaction_simulate.eval_interaction_utilities(
        state,
        spec,
        df,
        locals_d={"KM_TO_MILE": 1.0},
        trace_label="test_global_constants_override",
        trace_rows=None,
    )

    np.testing.assert_allclose(utilities.utility.to_numpy(), df.distance_km.to_numpy())


def test_interaction_simulate_skips_failed_choice_within_own_alternatives(state):
    """A chooser with no available alternative is skipped without a bad lookup.

    make_choices marks the failed choice with -99; unclipped, take() wrapped
    into another chooser's alternatives or raised IndexError for small chunks.
    """
    state.settings.skip_failed_choices = True
    choosers = pd.DataFrame(
        {"household_id": [101, 102], "chooser_ok": [1.0, 0.0]},
        index=pd.Index([10, 11], name="person_id"),
    )
    alternatives = pd.DataFrame(
        {"alt_attr": [0.0, 0.0]},
        index=pd.Index([1, 2], name="alt_id"),
    )
    # chooser 11: every alternative at -1000, so all probabilities are zero
    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["-1000 * (1 - chooser_ok)"], name="Expression"),
    )
    state.rng().set_base_seed(42)
    state.rng().add_channel("person_id", choosers)
    state.rng().begin_step("test_skips_failed_choice")

    choices = interaction_simulate.interaction_simulate(
        state, choosers, alternatives, spec, sample_size=2
    )

    assert choices.index.tolist() == [10, 11]
    assert choices.isin(alternatives.index).all()
    assert state.get("num_skipped_households", 0) == 1
    assert {
        household_id
        for ids in state.get("skipped_household_ids").values()
        for household_id in ids
    } == {102}


@pytest.mark.parametrize("utility_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("num_alts", [2, 15, 20, 100])
@pytest.mark.parametrize("use_explicit_error_terms", [False, True])
def test_interaction_simulate_allow_zero_probs_flags_unavailable_rows(
    state, monkeypatch, utility_dtype, num_alts, use_explicit_error_terms
):
    """A chooser with no available alternative gets zero_prob_choice_val.

    This holds for any number of alternatives and either utility dtype
    (Sharrow evaluates utilities as float32). Under explicit error terms, the
    row-sum test this replaced missed some counts in float64 and most in float32.
    """
    eval_interaction_utilities = interaction_simulate.eval_interaction_utilities

    def eval_utilities_as_dtype(*args, **kwargs):
        utilities, trace_results = eval_interaction_utilities(*args, **kwargs)
        return utilities.astype(utility_dtype), trace_results

    monkeypatch.setattr(
        interaction_simulate, "eval_interaction_utilities", eval_utilities_as_dtype
    )

    # chooser 10 can choose alternative 1 only; chooser 11 has no available alternative
    choosers = pd.DataFrame(
        {"household_id": [101, 102], "chooser_ok": [1.0, 0.0]},
        index=pd.Index([10, 11], name="person_id"),
    )
    alternatives = pd.DataFrame(
        {"alt_ok": [1.0] + [0.0] * (num_alts - 1)},
        index=pd.Index(range(1, num_alts + 1), name="alt_id"),
    )
    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["-1000 * (1 - chooser_ok * alt_ok)"], name="Expression"),
    )

    state.settings.use_explicit_error_terms = use_explicit_error_terms
    state.rng().set_base_seed(42)
    state.rng().add_channel("person_id", choosers)
    state.rng().begin_step("test_allow_zero_probs")

    choices = interaction_simulate.interaction_simulate(
        state,
        choosers,
        alternatives,
        spec,
        sample_size=num_alts,
        allow_zero_probs=True,
        zero_prob_choice_val=-1,
    )

    assert choices.tolist() == [1, -1]
    assert state.get("num_skipped_households", 0) == 0


def test_interaction_simulate_allow_zero_probs_requires_choice_val(state):
    """Without zero_prob_choice_val, a chooser with no available alternative would
    silently keep its placeholder (first) alternative."""
    choosers = pd.DataFrame(
        {"chooser_ok": [1.0, 0.0]},
        index=pd.Index([10, 11], name="person_id"),
    )
    alternatives = pd.DataFrame(
        {"alt_attr": [0.0, 0.0]},
        index=pd.Index([1, 2], name="alt_id"),
    )
    spec = pd.DataFrame(
        {"coefficient": [1.0]},
        index=pd.Index(["-1000 * (1 - chooser_ok)"], name="Expression"),
    )

    with pytest.raises(ValueError, match="zero_prob_choice_val is required"):
        interaction_simulate.interaction_simulate(
            state, choosers, alternatives, spec, sample_size=2, allow_zero_probs=True
        )


def test_estimation_retains_interaction_temporaries(state):
    """An EDB can reuse skim values without adding dummy coefficients to utility."""
    estimator = Mock()
    estimator.get_alt_id.return_value = "alt_dest"
    df = pd.DataFrame(
        {"alt_dest": [10, 20, 10, 20], "distance": [1, 4, 3, 2]},
        index=pd.Index([1, 1, 2, 2], name="person_id"),
    )
    spec = pd.DataFrame(
        {"coefficient": [1.0, 1.0, -2.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("_DIST@df.distance", "local_dist"),
                ("_near@_DIST < 3", "nearby"),
                ("@_DIST * _near", "short_distance"),
            ],
            names=["Expression", "Label"],
        ),
    )
    utilities, _ = interaction_simulate.eval_interaction_utilities(
        state,
        spec,
        df,
        locals_d=None,
        trace_label="test_edb",
        trace_rows=None,
        estimator=estimator,
    )
    np.testing.assert_array_equal(utilities.utility, [-2, 0, 0, -4])
    written = estimator.write_interaction_expression_values.call_args.args[0]
    expected = df[["alt_dest"]].assign(
        short_distance=[1, 0, 0, 2], _DIST=df.distance, _near=df.distance < 3
    )
    pd.testing.assert_frame_equal(written, expected)


def test_estimation_reassigned_and_colliding_temporaries(state):
    """Store the last temporary binding without replacing IDs or utility terms."""
    estimator = Mock()
    estimator.get_alt_id.return_value = "_id"
    df = pd.DataFrame(
        {"_id": [10, 20], "distance": [1, 4]},
        index=pd.Index([1, 1], name="person_id"),
    )
    spec = pd.DataFrame(
        {"coefficient": [1.0, 1.0, 1.0, 1.0, -2.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("_DIST@df.distance", "initial"),
                ("_DIST@_DIST * 2", "revised"),
                ("_id@_DIST + 1", "temporary_id"),
                ("_term@_DIST + 2", "temporary_term"),
                ("@_id + _term", "_term"),
            ],
            names=["Expression", "Label"],
        ),
    )
    utilities, _ = interaction_simulate.eval_interaction_utilities(
        state,
        spec,
        df,
        locals_d=None,
        trace_label="test_edb",
        trace_rows=None,
        estimator=estimator,
    )
    written = estimator.write_interaction_expression_values.call_args.args[0]
    pd.testing.assert_frame_equal(
        written,
        df[["_id"]].assign(
            _term=[7, 19], _DIST=[2, 8], __asim_temp_id=[3, 9], __asim_temp_term=[4, 10]
        ),
    )
    estimator.record_temporary_columns.assert_called_once_with(
        {"_id": "__asim_temp_id", "_term": "__asim_temp_term"}
    )
    np.testing.assert_array_equal(utilities.utility, [-14, -38])

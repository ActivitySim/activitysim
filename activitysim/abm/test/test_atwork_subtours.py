# ActivitySim
# See full license in LICENSE.txt.
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from activitysim.abm.models import atwork_subtour_frequency, atwork_subtour_mode_choice
from activitysim.abm.models.util import canonical_ids
from activitysim.core import logit, workflow
from activitysim.core.configuration.logit import TourModeComponentSettings


@pytest.mark.parametrize("step", ["frequency", "mode_choice"])
@pytest.mark.parametrize("use_explicit_error_terms", [False, True])
def test_failed_atwork_choice_skips_household(
    monkeypatch, tmp_path, caplog, step, use_explicit_error_terms
):
    configs = tmp_path / "configs"
    configs.mkdir()
    (tmp_path / "data").mkdir()
    state = workflow.State().default_settings()
    state.initialize_filesystem(working_dir=tmp_path, configs_dir=("configs",))
    state.settings.skip_failed_choices = True
    state.settings.use_explicit_error_terms = use_explicit_error_terms
    state.settings.check_for_variability = False

    # Person 1 belongs to household 11. Household 1 must stay in the run.
    persons = pd.DataFrame(
        {"household_id": [11, 1], "utility": [-1000.0, 0.0]},
        index=pd.Index([1, 2], name="person_id"),
    )
    tours = pd.DataFrame(
        {
            "person_id": [1, 2],
            "household_id": [11, 1],
            "tour_type": "work" if step == "frequency" else "eat",
            "tour_category": "mandatory" if step == "frequency" else "atwork",
            "tour_num": 1,
            "destination": 10,
            "start": 12,
            "end": 13,
        },
        index=pd.Index([101, 102], name="tour_id"),
    )
    state.rng().add_channel("tours", tours)
    state.rng().begin_step(step)

    if step == "frequency":
        (configs / "spec.csv").write_text("Expression,no_subtours,eat\nutility,1,1\n")
        (configs / "atwork_subtour_frequency_alternatives.csv").write_text(
            "alt,eat\nno_subtours,0\neat,1\n"
        )
        monkeypatch.setattr(
            type(state.filesystem), "read_model_coefficients", lambda *_: {}
        )
        monkeypatch.setattr(canonical_ids, "canonical_tours", lambda _: ["eat1_1"])
        settings = atwork_subtour_frequency.AtworkSubtourFrequencySettings(
            SPEC="spec.csv"
        )
        atwork_subtour_frequency.atwork_subtour_frequency(
            state, tours, persons, settings
        )
    else:
        (configs / "spec.csv").write_text("Expression,WALK,BIKE\nutility,1,1\n")
        monkeypatch.setattr(
            type(state.filesystem), "get_segment_coefficients", lambda *_: {}
        )
        monkeypatch.setattr(
            atwork_subtour_mode_choice,
            "setup_skims",
            lambda *a, **k: {"in_time_col_name": "end", "out_time_col_name": "start"},
        )
        network_los = SimpleNamespace(skim_time_period_label=lambda t, as_cat: t)
        settings = TourModeComponentSettings(
            SPEC="spec.csv",
            LOGIT_TYPE="NL",
            NESTS={
                "name": "root",
                "coefficient": 1.0,
                "alternatives": ["WALK", "BIKE"],
            },
        )
        atwork_subtour_mode_choice.atwork_subtour_mode_choice(
            state, tours, persons, network_los, settings
        )

    assert logit.skipped_household_ids(state) == {11}
    assert state.get("num_skipped_households") == 1
    assert "no household_id" not in caplog.text
    assert set(state.get_dataframe("tours").household_id) == {1}

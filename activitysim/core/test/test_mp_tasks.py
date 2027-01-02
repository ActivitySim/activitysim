from unittest.mock import patch

import pandas as pd
import pytest

from activitysim.core import mp_tasks
from activitysim.core.mp_tasks import coalesce_pipelines
from activitysim.core.workflow import State


def make_test_state(tmp_path):
    (tmp_path / "configs").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    return State.make_default(tmp_path, settings={"checkpoint_format": "parquet"})


@pytest.mark.parametrize(
    "resume_after,next_step",
    [
        ("initialize_proto_population", "mp_disaggregate_accessibility"),
        ("compute_disaggregate_accessibility", "mp_initialize_hhs"),
        ("initialize_households", "mp_accessibility"),
        ("compute_accessibility", "mp_households"),
        ("parking_location", "mp_summarize"),
    ],
)
def test_resume_after_step_end_uses_coalesced_checkpoint(
    tmp_path, resume_after, next_step
):
    state = make_test_state(tmp_path)
    state.settings.models = [
        "initialize_proto_population",
        "compute_disaggregate_accessibility",
        "initialize_landuse",
        "initialize_households",
        "compute_accessibility",
        "av_ownership",
        "trip_mode_choice",
        "parking_location",
        "write_data_dictionary",
        "track_skim_usage",
        "write_trip_matrices",
        "write_tables",
    ]
    state.settings.multiprocess = True
    state.settings.num_processes = 1
    state.settings.resume_after = resume_after
    state.settings.multiprocess_steps = [
        {
            "name": "mp_init_proto_pop",
            "begin": "initialize_proto_population",
            "num_processes": 1,
        },
        {
            "name": "mp_disaggregate_accessibility",
            "begin": "compute_disaggregate_accessibility",
            "num_processes": 1,
        },
        {
            "name": "mp_initialize_hhs",
            "begin": "initialize_landuse",
            "num_processes": 1,
        },
        {
            "name": "mp_accessibility",
            "begin": "compute_accessibility",
            "num_processes": 1,
        },
        {"name": "mp_households", "begin": "av_ownership", "num_processes": 1},
        {"name": "mp_summarize", "begin": "write_data_dictionary", "num_processes": 1},
    ]
    previous_breadcrumbs = {
        step.name: {
            "name": step.name,
            "apportion": True,
            "simulate": True,
            "coalesce": True,
        }
        for step in state.settings.multiprocess_steps
    }

    with patch.object(mp_tasks, "read_breadcrumbs", return_value=previous_breadcrumbs):
        run_list = mp_tasks.get_run_list(state)

    breadcrumbs = run_list["breadcrumbs"]
    resume_step_index = next(
        index
        for index, step in enumerate(run_list["multiprocess_steps"])
        if resume_after in step["models"]
    )
    assert run_list["multiprocess_steps"][resume_step_index + 1]["resume_after"] == (
        run_list["multiprocess_steps"][resume_step_index]["name"]
    )
    assert (
        next(
            step["resume_after"]
            for step in run_list["multiprocess_steps"]
            if step["name"] == next_step
        )
        == run_list["multiprocess_steps"][resume_step_index]["name"]
    )
    assert (
        breadcrumbs[run_list["multiprocess_steps"][resume_step_index]["name"]][
            "coalesce"
        ]
        is True
    )


def test_resume_after_middle_model_reruns_remaining_step_models(tmp_path):
    state = make_test_state(tmp_path)
    state.settings.models = [
        "av_ownership",
        "trip_mode_choice",
        "parking_location",
        "write_tables",
    ]
    state.settings.multiprocess = True
    state.settings.num_processes = 1
    state.settings.resume_after = "trip_mode_choice"
    state.settings.multiprocess_steps = [
        {"name": "mp_households", "begin": "av_ownership", "num_processes": 1},
        {"name": "mp_summarize", "begin": "write_tables", "num_processes": 1},
    ]
    previous_breadcrumbs = {
        step.name: {
            "name": step.name,
            "apportion": True,
            "simulate": True,
            "coalesce": True,
        }
        for step in state.settings.multiprocess_steps
    }

    with patch.object(mp_tasks, "read_breadcrumbs", return_value=previous_breadcrumbs):
        run_list = mp_tasks.get_run_list(state)

    assert run_list["multiprocess_steps"][0]["resume_after"] == "trip_mode_choice"
    assert run_list["breadcrumbs"]["mp_households"]["simulate"] is None
    assert run_list["breadcrumbs"]["mp_households"]["coalesce"] is None
    assert "mp_summarize" not in run_list["breadcrumbs"]


def test_coalesce_truncates_stale_checkpoints_and_uses_worker_tables(tmp_path):
    state = make_test_state(tmp_path)
    state.add_injectable("pipeline_file_name", "pipeline")
    state.add_table("sample", pd.DataFrame({"value": [1]}))
    state.checkpoint.add("mp_accessibility")
    state.add_table("sample", pd.DataFrame({"value": [2]}))
    state.checkpoint.add("mp_households")
    state.checkpoint.add("write_data_dictionary")
    state.checkpoint.close_store()

    worker = make_test_state(tmp_path)
    worker.add_injectable("pipeline_file_prefix", "mp_households_0")
    worker.add_table("sample", pd.DataFrame({"value": [42]}))
    worker.checkpoint.add("parking_location")
    worker.checkpoint.add("mp_households")
    worker.checkpoint.close_store()

    with patch.object(
        mp_tasks,
        "build_slice_rules",
        return_value={"sample": {"slice_by": None}},
    ):
        coalesce_pipelines(state, ["mp_households_0"], {})

    try:
        assert state.checkpoint.store.list_checkpoint_names() == [
            "mp_accessibility",
            "mp_households",
            "mp_households",
        ]
        assert state.get_dataframe("sample")["value"].tolist() == [42]
    finally:
        state.checkpoint.close_store()

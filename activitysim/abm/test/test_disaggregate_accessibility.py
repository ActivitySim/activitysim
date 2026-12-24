from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from pandas.testing import assert_frame_equal, assert_series_equal

from activitysim.abm.models import disaggregate_accessibility as accessibility
from activitysim.core import workflow
from activitysim.core.exceptions import SettingsFileNotFoundError


@pytest.mark.parametrize(
    "global_seed, model_seed, method, expected_seed, expected_zones",
    [
        pytest.param(42, None, "uniform", 46, [1, 2], id="inherit-global-seed"),
        pytest.param(42, 0, "uniform-taz", 4, [1, 4], id="keep-explicit-zero"),
        pytest.param(None, None, "uniform", 2, [1, 4], id="use-resolved-random-seed"),
    ],
)
def test_proto_origin_sampling_seed(
    tmp_path,
    monkeypatch,
    global_seed,
    model_seed,
    method,
    expected_seed,
    expected_zones,
):
    """Check the seed and selected zones for uniform and uniform-TAZ sampling.

    The cases cover inheriting ActivitySim's rng_base_seed, honoring an explicit
    model seed of zero, and using ActivitySim's resolved seed when rng_base_seed
    is None. The last case also checks 32-bit wraparound after adding the zone count.
    """
    configs = tmp_path / "configs"
    configs.mkdir()
    (tmp_path / "data").mkdir()
    settings = {
        "ORIGIN_WEIGHTING_COLUMN": "population",
        "ORIGIN_SAMPLE_SIZE": 2,
        "ORIGIN_SAMPLE_METHOD": method,
        "MERGE_ON": {},
        "FROM_TEMPLATES": True,
        "CREATE_TABLES": {
            "PROTO_HOUSEHOLDS": "households.csv",
            "PROTO_PERSONS": "persons.csv",
            "PROTO_TOURS": "tours.csv",
        },
        "add_size_tables": False,
    }
    if model_seed is not None:
        settings["BASE_RANDOM_SEED"] = model_seed
    (configs / "disaggregate_accessibility.yaml").write_text(
        yaml.safe_dump(settings), encoding="utf-8"
    )
    (configs / "households.csv").write_text("proto_household_id\n1\n")
    (configs / "persons.csv").write_text("proto_household_id,proto_person_id\n1,1\n")
    (configs / "tours.csv").write_text("proto_household_id,proto_person_id\n1,1\n")

    state = workflow.State().default_settings()
    state.initialize_filesystem(working_dir=tmp_path, configs_dir=("configs",))
    state.settings.rng_base_seed = global_seed
    if global_seed is None:
        # Stand in for the random seed resolved by ActivitySim and exercise wraparound.
        state.get_rn_generator().set_base_seed((1 << 32) - 2)
    state.add_table(
        "land_use",
        pd.DataFrame(
            {"population": [1, 1, 1, 1], "TAZ": [1, 1, 2, 2]},
            index=pd.Index([1, 2, 3, 4], name="zone_id"),
        ),
    )
    monkeypatch.setattr(accessibility.initialize, "initialize_landuse", lambda _: None)

    proto = accessibility.ProtoPop(state, network_los=None, chunk_size=0)

    assert proto.seed == expected_seed
    households = state.get_dataframe("proto_households")
    assert sorted(households["home_zone_id"]) == expected_zones


@pytest.mark.parametrize("scenario", ["individual", "missing_joint", "arc", "explicit"])
def test_proto_accessibility_by_tour_category_and_auto_ownership(
    tmp_path, monkeypatch, scenario
):
    """Verify how the model builds the proto accessibility table.

    The test checks which people reach workplace and school location choice and
    which tours reach each destination-choice model. It also checks that at-work
    subtours use the proto home zone as their origin and that the stored
    workplace zones are preserved.

    The choice-model stand-ins return fixed logsums by auto ownership. The test
    checks that the output has one row per proto person and that each logsum
    appears in the expected column for zero- and one-auto households.

    The test starts with prepared proto tables and ends at the published proto
    accessibility table. Population generation, destination sampling, utility,
    logsum, and shadow-price calculations, and matching to synthetic households
    are outside its scope. The fixture uses one person per household, leaving
    assignment among members of a shared household outside the test.
    """
    configs = tmp_path / "configs"
    configs.mkdir()
    (tmp_path / "data").mkdir()
    (configs / "disaggregate_accessibility.yaml").write_text(
        "ORIGIN_WEIGHTING_COLUMN: population\nMERGE_ON:\n  by: [auto_ownership]\n",
        encoding="utf-8",
    )
    all_categories = scenario in ("arc", "explicit")
    # Zone 10 has one job, giving each segment a positive size term. Distinct
    # selectors let individual and joint tours share the shopping purpose.
    # The custom selector exposes only "eat" so a mismatched default segment
    # fails during size-term lookup.
    (configs / "destination_choice_size_terms.csv").write_text(
        "segment,model_selector,jobs\n"
        "shopping,individual,1.0\nshopping,joint,1.0\n"
        "atwork,atwork,1.0\neat,custom,1.0\n"
    )
    for model_name, origin_column, chooser_filter in [
        ("workplace_location", "home_zone_id", "is_worker"),
        ("school_location", "home_zone_id", "is_student"),
        ("non_mandatory_tour_destination", "home_zone_id", None),
        ("joint_tour_destination", "home_zone_id", None),
    ]:
        # Both "individual" and "missing_joint" omit the joint YAML. Only
        # "missing_joint" keeps joint tours, making the same file required.
        if model_name == "joint_tour_destination" and not all_categories:
            continue
        selector = "joint" if model_name == "joint_tour_destination" else "individual"
        (configs / f"{model_name}.yaml").write_text(
            yaml.safe_dump(
                {
                    "SPEC": f"{model_name}.csv",
                    "SAMPLE_SPEC": "sample.csv",
                    "SAMPLE_SIZE": 0,
                    "SIZE_TERM_SELECTOR": selector,
                    "SEGMENTS": ["shopping"],
                    "CHOOSER_FILTER_COLUMN_NAME": chooser_filter,
                    "CHOOSER_ORIG_COL_NAME": origin_column,
                    "ALT_DEST_COL_NAME": "destination",
                }
            ),
            encoding="utf-8",
        )
    if all_categories:
        # ARC omits SIZE_TERM_SELECTOR, SEGMENTS and ORIG_ZONE_ID. Use its
        # settings unchanged for the legacy case and override all three in
        # the temporary copy to check that explicit values survive.
        filename = "atwork_subtour_destination.yaml"
        arc = Path(__file__).parents[2] / "examples/prototype_arc/configs"
        settings = yaml.safe_load((arc / filename).read_text())
        if scenario == "explicit":
            settings.update(
                SIZE_TERM_SELECTOR="custom",
                SEGMENTS=["eat"],
                ORIG_ZONE_ID="custom_zone",
            )
        (configs / filename).write_text(yaml.safe_dump(settings))
    state = workflow.State().default_settings()
    state.initialize_filesystem(working_dir=tmp_path, configs_dir=("configs",))
    state.add_table(
        "land_use", pd.DataFrame({"jobs": [1]}, index=pd.Index([10], name="zone_id"))
    )

    # Pair workers and students across ownership levels while holding home zone fixed.
    households = pd.DataFrame(
        {"home_zone_id": [10, 10, 10, 10], "auto_ownership": [0, 1, 0, 1]},
        index=pd.Index([1, 2, 3, 4], name="proto_household_id"),
    )
    persons = pd.DataFrame(
        {
            "proto_household_id": [1, 2, 3, 4],
            "is_worker": [True, True, False, False],
            "is_student": [False, False, True, True],
            "workplace_zone_id": [90, 90, -1, -1],
        },
        index=pd.Index([101, 102, 201, 202], name="proto_person_id"),
    )
    # Work and school rows catch accidental dispatch to tour destination choice.
    # Shopping appears in two categories to check that both columns survive.
    tours = pd.DataFrame(
        [
            (1, 101, "mandatory", "work"),
            (2, 102, "mandatory", "work"),
            (3, 201, "mandatory", "school"),
            (4, 202, "mandatory", "school"),
            (5, 101, "non_mandatory", "shopping"),
            (6, 102, "non_mandatory", "shopping"),
            (7, 201, "non_mandatory", "shopping"),
            (8, 202, "non_mandatory", "shopping"),
            (9, 101, "joint", "shopping"),
            (10, 102, "joint", "shopping"),
            (11, 101, "atwork", "eat"),
            (12, 102, "atwork", "eat"),
        ],
        columns=["proto_tour_id", "proto_person_id", "tour_category", "tour_type"],
    ).set_index("proto_tour_id")
    if not all_categories:
        tours = tours[tours.tour_category != "atwork"]
    if scenario == "individual":
        tours = tours[tours.tour_category != "joint"]
    tours["proto_household_id"] = tours["proto_person_id"].map(
        persons["proto_household_id"]
    )
    state.add_table("proto_households", households)
    state.add_table("proto_persons", persons)
    state.add_table("proto_tours", tours)
    state.add_table(
        "proto_persons_merged", persons.join(households, on="proto_household_id")
    )

    monkeypatch.setattr(
        accessibility.shadow_pricing,
        "load_shadow_price_calculator",
        lambda *_: SimpleNamespace(use_shadow_pricing=True),
    )

    # Stand-ins look up values from chooser auto ownership to expose a lost or
    # misassigned segment during routing or assembly.
    logsums_by_auto_ownership = {
        "workplace_location": {0: 20.0, 1: 21.0},
        "school_location": {0: 30.0, 1: 31.0},
        "non_mandatory_tour_destination": {0: 2.0, 1: 3.0},
        "joint_tour_destination": {0: 7.0, 1: 8.0},
        "atwork_subtour_destination": {0: 11.0, 1: 12.0},
    }
    location_calls = []
    tour_calls = []

    def fixed_location_logsums(_state, choosers, _network_los, **kwargs):
        assert kwargs["want_logsums"] and kwargs["skip_choice"]
        assert not kwargs["shadow_price_calculator"].use_shadow_pricing
        model_name = kwargs["model_settings"].SPEC.stem
        location_calls.append((model_name, choosers.index.tolist()))
        logsums = choosers["auto_ownership"].map(logsums_by_auto_ownership[model_name])
        return logsums.to_frame("logsums"), None

    def sample(_state, segment, model_tours, persons, settings, *args, **kwargs):
        # Return one alternative per tour, preserving the tour index the
        # runner uses to associate sampled destinations with choosers.
        return pd.DataFrame({settings.ALT_DEST_COL_NAME: 10}, index=model_tours.index)

    def tour_destination_logsums(_state, segment, model_tours, choosers, **kwargs):
        assert kwargs["want_logsums"] and kwargs["skip_choice"]
        model_settings = kwargs["model_settings"]
        model_name = model_settings.SPEC.stem
        tour_calls.append((model_name, model_tours.index.tolist()))
        person_ids = model_tours[model_settings.CHOOSER_ID_COLUMN]
        if model_name == "atwork_subtour_destination":
            # Check the segment the runner actually selected. The "eat"
            # subtour uses the pooled "atwork" segment under ARC defaults.
            expected = (
                ("custom", "eat", "custom_zone")
                if scenario == "explicit"
                else ("atwork", "atwork", "workplace_zone_id")
            )
            assert (
                model_settings.SIZE_TERM_SELECTOR,
                segment,
                model_settings.ORIG_ZONE_ID,
            ) == expected
            # The at-work runner should see the proto home zone as the work origin.
            assert person_ids.map(choosers["workplace_zone_id"]).tolist() == [10, 10]
        auto_ownership = person_ids.map(choosers["auto_ownership"])
        logsums = auto_ownership.map(logsums_by_auto_ownership[model_name])
        return logsums.to_frame("logsums")

    monkeypatch.setattr(
        accessibility.location_choice, "run_location_choice", fixed_location_logsums
    )
    # Keep run_tour_destination active so missing SEGMENTS fails before
    # sampling. Stub only the downstream operations that need skims or
    # utility specifications. Fixed simulation logsums ignore mode utilities.
    monkeypatch.setattr(
        accessibility.tour_destination, "run_destination_sample", sample
    )
    monkeypatch.setattr(
        accessibility.tour_destination,
        "run_destination_logsums",
        lambda state, purpose, persons, sample, *args, **kwargs: sample,
    )
    monkeypatch.setattr(
        accessibility.tour_destination,
        "run_destination_simulate",
        tour_destination_logsums,
    )

    if scenario == "missing_joint":
        with pytest.raises(SettingsFileNotFoundError, match="joint_tour_destination"):
            accessibility.compute_disaggregate_accessibility(state, network_los=None)
        return

    accessibility.compute_disaggregate_accessibility(state, network_los=None)

    # Mandatory accessibility comes from eligible people through location choice.
    assert sorted(location_calls) == [
        ("school_location", [201, 202]),
        ("workplace_location", [101, 102]),
    ]
    expected_calls = [("non_mandatory_tour_destination", [5, 6, 7, 8])]
    if all_categories:
        expected_calls.extend(
            [
                ("joint_tour_destination", [9, 10]),
                ("atwork_subtour_destination", [11, 12]),
            ]
        )
    assert sorted(tour_calls) == sorted(expected_calls)
    # The temporary origin should leave the stored workplace zones intact.
    assert_series_equal(
        state.get_dataframe("proto_persons_merged")["workplace_zone_id"],
        persons["workplace_zone_id"],
    )

    # The expected index also checks for dropped or duplicated proto persons.
    # Missing values represent chooser roles and tour categories absent for a person.
    expected = pd.DataFrame(
        {
            "auto_ownership": [0, 1, 0, 1],
            "workplace_location_accessibility": [20.0, 21.0, None, None],
            "school_location_accessibility": [None, None, 30.0, 31.0],
            "shopping_accessibility": [2.0, 3.0, 2.0, 3.0],
            "joint_shopping_accessibility": [7.0, 8.0, None, None],
            "atwork_eat_accessibility": [11.0, 12.0, None, None],
        },
        index=pd.Index([101, 102, 201, 202], name="proto_person_id"),
    )
    actual = state.get_dataframe("proto_disaggregate_accessibility")
    if not all_categories:
        # A category absent from the entire population produces no column.
        # Within an active category, ineligible people instead have null values.
        unused = ["joint_shopping_accessibility", "atwork_eat_accessibility"]
        assert not actual.columns.intersection(unused).size
        expected = expected.drop(columns=unused)
    assert_frame_equal(actual[expected.columns].sort_index(), expected)

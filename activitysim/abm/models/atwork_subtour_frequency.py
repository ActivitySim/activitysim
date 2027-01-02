# ActivitySim
# See full license in LICENSE.txt.
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from activitysim.abm.models.util.choosers import merge_tours_with_persons
from activitysim.abm.models.util.tour_frequency import process_atwork_subtours
from activitysim.core import (
    config,
    estimation,
    expressions,
    simulate,
    tracing,
    workflow,
)
from activitysim.core.configuration.base import PreprocessorSettings, PydanticReadable
from activitysim.core.configuration.logit import LogitComponentSettings

logger = logging.getLogger(__name__)


def add_null_results(state, trace_label, tours):
    logger.info("Skipping %s: add_null_results", trace_label)
    cat_type = pd.api.types.CategoricalDtype(
        [""],
        ordered=False,
    )
    tours["atwork_subtour_frequency"] = pd.Series("", dtype=cat_type, index=tours.index)
    state.add_table("tours", tours)


class AtworkSubtourFrequencySettings(LogitComponentSettings, extra="forbid"):
    """
    Settings for the `atwork_subtour_frequency` component.
    """

    # no additional fields are required for this component
    pass


@workflow.step
def atwork_subtour_frequency(
    state: workflow.State,
    tours: pd.DataFrame,
    persons_merged: pd.DataFrame,
    model_settings: AtworkSubtourFrequencySettings | None = None,
    model_settings_file_name: str = "atwork_subtour_frequency.yaml",
    trace_label: str = "atwork_subtour_frequency",
) -> None:
    """
    This model predicts the frequency of making at-work subtour tours
    (alternatives for this model come from a separate csv file which is
    configured by the user).
    """

    trace_hh_id = state.settings.trace_hh_id
    work_tours = tours[tours.tour_type == "work"]

    # - if no work_tours
    if len(work_tours) == 0:
        add_null_results(state, trace_label, tours)
        return

    if model_settings is None:
        model_settings = AtworkSubtourFrequencySettings.read_settings_file(
            state.filesystem,
            model_settings_file_name,
        )

    estimator = estimation.manager.begin_estimation(state, "atwork_subtour_frequency")

    model_spec = state.filesystem.read_model_spec(file_name=model_settings.SPEC)
    coefficients_df = state.filesystem.read_model_coefficients(model_settings)
    model_spec = simulate.eval_coefficients(
        state, model_spec, coefficients_df, estimator
    )

    alternatives = simulate.read_model_alts(
        state, "atwork_subtour_frequency_alternatives.csv", set_index="alt"
    )

    work_tours = merge_tours_with_persons(work_tours, persons_merged, how="inner")

    logger.info("Running atwork_subtour_frequency with %d work tours", len(work_tours))

    nest_spec = config.get_logit_model_settings(model_settings)
    constants = config.get_model_constants(model_settings)

    # preprocess choosers
    expressions.annotate_preprocessors(
        state,
        df=work_tours,
        locals_dict=constants,
        skims=None,
        model_settings=model_settings,
        trace_label=trace_label,
    )

    if estimator:
        estimator.write_spec(model_settings)
        estimator.write_model_settings(model_settings, model_settings_file_name)
        estimator.write_coefficients(coefficients_df, model_settings)
        estimator.write_choosers(work_tours)

    choices = simulate.simple_simulate(
        state,
        choosers=work_tours,
        spec=model_spec,
        nest_spec=nest_spec,
        locals_d=constants,
        trace_label=trace_label,
        trace_choice_name="atwork_subtour_frequency",
        estimator=estimator,
        compute_settings=model_settings.compute_settings,
    )

    # Leave failed choices (-99) missing until add_table drops their households.
    choices = choices.map(dict(enumerate(model_spec.columns)))
    cat_type = pd.api.types.CategoricalDtype(
        alternatives.index.tolist() + [""],
        ordered=False,
    )
    choices = choices.astype(cat_type)

    if estimator:
        estimator.write_choices(choices)
        choices = estimator.get_survey_values(
            choices, "tours", "atwork_subtour_frequency"
        )
        estimator.write_override_choices(choices)
        estimator.end_estimation()

    # add atwork_subtour_frequency column to tours
    # reindex since we are working with a subset of tours
    tours["atwork_subtour_frequency"] = choices.reindex(tours.index)
    state.add_table("tours", tours)

    # - create atwork_subtours based on atwork_subtour_frequency choice names
    work_tours = tours[tours.tour_type == "work"]
    assert not work_tours.atwork_subtour_frequency.isnull().any()

    subtours = process_atwork_subtours(state, work_tours, alternatives)

    # convert purpose to pandas categoricals
    purpose_type = pd.api.types.CategoricalDtype(
        alternatives.columns.tolist() + ["atwork"], ordered=False
    )
    subtours["tour_type"] = subtours["tour_type"].astype(purpose_type)

    tours = state.extend_table("tours", subtours)

    state.tracing.register_traceable_table("tours", subtours)
    state.get_rn_generator().add_channel("tours", subtours)

    tracing.print_summary(
        "atwork_subtour_frequency", tours.atwork_subtour_frequency, value_counts=True
    )

    if trace_hh_id:
        state.tracing.trace_df(tours, label="atwork_subtour_frequency.tours")

    expressions.annotate_tables(
        state,
        locals_dict=constants,
        skims=None,
        model_settings=model_settings,
        trace_label=trace_label,
    )

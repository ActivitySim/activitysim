# ActivitySim
# See full license in LICENSE.txt.
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from activitysim.core import expressions, timing, workflow
from activitysim.core.configuration.base import PreprocessorSettings, PydanticReadable
from activitysim.core.los import Network_LOS
from activitysim.core.util import drop_unused_columns

logger = logging.getLogger(__name__)


def wrap_skims(
    network_los: Network_LOS, trips_merged: pd.DataFrame
) -> dict[str, object]:
    """
    Retrieve skim wrappers for merged trips.

    For each record in `trips_merged`, retrieve skim wrappers for appropriate time of day.

    Returns dictionary of skims wrappers that are available for use in expressions defined
    in `summarize_preprocessor.csv`
    """
    skim_dict = network_los.get_default_skim_dict()

    trips_merged["start_tour_period"] = network_los.skim_time_period_label(
        trips_merged["start"]
    )
    trips_merged["end_tour_period"] = network_los.skim_time_period_label(
        trips_merged["end"]
    )
    trips_merged["trip_period"] = network_los.skim_time_period_label(
        trips_merged["depart"]
    )

    tour_odt_skim_stack_wrapper = skim_dict.wrap_3d(
        orig_key="origin_tour",
        dest_key="destination_tour",
        dim3_key="start_tour_period",
    )
    tour_dot_skim_stack_wrapper = skim_dict.wrap_3d(
        orig_key="destination_tour", dest_key="origin_tour", dim3_key="end_tour_period"
    )
    trip_odt_skim_stack_wrapper = skim_dict.wrap_3d(
        orig_key="origin_trip", dest_key="destination_trip", dim3_key="trip_period"
    )

    tour_od_skim_stack_wrapper = skim_dict.wrap("origin_tour", "destination_tour")
    trip_od_skim_stack_wrapper = skim_dict.wrap("origin_trip", "destination_trip")

    return {
        "tour_odt_skims": tour_odt_skim_stack_wrapper,
        "tour_dot_skims": tour_dot_skim_stack_wrapper,
        "trip_odt_skims": trip_odt_skim_stack_wrapper,
        "tour_od_skims": tour_od_skim_stack_wrapper,
        "trip_od_skims": trip_od_skim_stack_wrapper,
    }


DEFAULT_BIN_LABEL_FORMAT = "{left:,.2f} - {right:,.2f}"


def construct_bin_labels(bins: pd.Series, label_format: str) -> pd.Series:
    """
    Construct bin label strings based on intervals (pd.Interval) in `bins`

    `label_format` is an F-string format that can reference the following variables:
     - 'left': Bin minimum
     - 'right': Min maximum
     - 'mid': Bin center
     - 'rank': Bin rank (lowest to highest)

     For example: '{left:,.2f} - {right:,.2f}' might yield '0.00 - 1.00'
    """
    left = bins.apply(lambda x: x.left)
    mid = bins.apply(lambda x: x.mid)
    right = bins.apply(lambda x: x.right)
    # Get integer ranks of bins (e.g., 1st, 2nd ... nth quantile)
    rank = mid.map(
        {
            x: sorted(mid.unique().tolist()).index(x) + 1 if pd.notnull(x) else np.nan
            for x in mid.unique()
        },
        na_action="ignore",
    )

    def construct_label(label_format, bounds_dict):
        bounds_dict = {
            x: bound for x, bound in bounds_dict.items() if x in label_format
        }
        return label_format.format(**bounds_dict)

    labels = pd.Series(
        [
            construct_label(
                label_format, {"left": lt, "mid": md, "right": rt, "rank": rk}
            )
            for lt, md, rt, rk in zip(left, mid, right, rank)
        ],
        index=bins.index,
    )
    # Convert to numeric if possible
    labels = pd.to_numeric(labels, errors="ignore")
    return labels


def quantiles(
    data: pd.Series, bins: pd.Series, label_format: str = DEFAULT_BIN_LABEL_FORMAT
) -> pd.Series:
    """
    Construct quantiles from a Series given a number of bins.

    For example: set bins = 5 to construct quintiles.

    data: Input Series
    bins: Number of bins
    label_format: F-string format for bin labels
        Bins are labeled with 'min - max' ranges by default.

    Returns a Series indexed by labels
    """
    vals = data.sort_values()
    # qcut a ranking instead of raw values to deal with high frequencies of the same value
    # (e.g., many 0 values) that may span multiple bins
    ranks = vals.rank(method="first")
    bins = pd.qcut(ranks, bins, duplicates="drop")
    bins = construct_bin_labels(bins, label_format)
    return bins


def spaced_intervals(
    data: pd.Series,
    lower_bound: float,
    interval: float,
    label_format: str = DEFAULT_BIN_LABEL_FORMAT,
) -> pd.Series:
    """
    Construct evenly-spaced intervals from a Series given a starting value and bin size.

    data: Input Series
    lower_bound: Minimum value of lowest bin
    interval: Bin spacing above the `lower_bound`
    label_format: F-string format for bin labels
        Bins are labeled with 'min - max' ranges by default.

    Returns a Series indexed by labels
    """
    if lower_bound == "min":
        lower_bound = data.min()
    breaks = np.arange(lower_bound, data.max() + interval, interval)
    bins = pd.cut(data, breaks, include_lowest=True)
    bins = construct_bin_labels(bins, label_format)
    return bins


def equal_intervals(
    data: pd.Series, bins: int, label_format: str = DEFAULT_BIN_LABEL_FORMAT
) -> pd.Series:
    """
    Construct equally-spaced intervals across the entire range of a Series.

    data: Input Series
    bins: Number of bins
    label_format: F-string format for bin labels
        Bins are labeled with 'min - max' ranges by default.

    Returns a Series indexed by labels
    """
    bins = pd.cut(data, bins, include_lowest=True)
    bins = construct_bin_labels(bins, label_format)
    return bins


def manual_breaks(
    data: pd.Series,
    bin_breaks: list,
    labels: list = None,
    label_format: str = DEFAULT_BIN_LABEL_FORMAT,
) -> pd.Series:
    """
    Classify numeric data in a Pandas Series into manually-defined bins.

    data: Input Series
    bin_breaks: Break points between bins
    labels: Manually-defined labels for each bin (`len(labels)` == `len(bin_breaks) + 1`)
    label_format: F-string format for bin labels if not defined by `labels`
        Bins are labeled with 'min - max' ranges by default.

    Returns a Series indexed by labels
    """
    if isinstance(labels, list):
        return pd.cut(data, bin_breaks, labels=labels, include_lowest=True)
    else:
        bins = pd.cut(data, bin_breaks, include_lowest=True)
        bins = construct_bin_labels(bins, label_format)
        return bins


def trim_unused_columns(
    state: workflow.State,
    model_settings: SummarizeSettings,
    spec: pd.DataFrame,
    *tables: pd.DataFrame,
) -> tuple[pd.DataFrame, ...]:
    """
    Drop columns that are not referenced by the summarize specification.

    Column references are found in the summarize spec, the preprocessor spec (if any),
    and the BIN / AGGREGATE columns in the settings.  Because `trips` and `tours_merged`
    are merged with ``_trip`` / ``_tour`` suffixes, the unsuffixed names of any suffixed
    references are retained in both tables so that the merge produces the same columns.
    """
    expressions_df = spec[["Expression"]].dropna().astype(str)
    if model_settings.preprocessor is not None:
        preprocessor_spec_name = model_settings.preprocessor.SPEC
        if not preprocessor_spec_name.endswith(".csv"):
            preprocessor_spec_name = f"{preprocessor_spec_name}.csv"
        preprocessor_spec = pd.read_csv(
            state.filesystem.get_config_file_path(preprocessor_spec_name),
            comment="#",
        )
        expressions_df = pd.concat(
            [expressions_df, preprocessor_spec[["Expression"]].dropna().astype(str)]
        )

    identifiers = set(
        re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", " ".join(expressions_df["Expression"]))
    )

    # columns needed to merge trips and tours, and by wrap_skims
    keep = {"tour_id", "person_id", "household_id", "start", "end", "depart"}
    keep |= {"origin", "destination"}

    for table_name in (
        "persons_merged",
        "trips",
        "trips_merged",
        "tours",
        "tours_merged",
        "land_use",
    ):
        meta = getattr(model_settings, table_name, None) or {}
        for slicer in (meta.get("AGGREGATE") or []) + (meta.get("BIN") or []):
            keep.add(slicer["column"])

    keep |= {i.removesuffix(s) for i in identifiers | keep for s in ("_trip", "_tour")}

    return tuple(
        drop_unused_columns(
            table,
            expressions_df,
            None,
            custom_chooser=None,
            additional_columns=keep,
        )
        for table in tables
    )


def delete_temporary_variables(locals_d: dict[str, object], variables: str) -> None:
    logger.debug(f"Deleting temporary variable(s): {variables}")
    for var in variables.split(","):
        locals_d.pop(var.strip(), None)


class SummarizeSettings(PydanticReadable, extra="allow"):
    """
    Settings for the `summarize` component.
    """

    SPECIFICATION: str = "summarize.csv"
    """Filename for the summarize specification (csv) file."""

    OUTPUT: str = "summarize"
    """Output folder name."""

    EXPORT_PIPELINE_TABLES: bool = True
    """To export pipeline tables for expression development."""

    DROP_UNUSED_COLUMNS: bool = True
    """Drop trips and tours columns not referenced by the summarize specs before merging.

    Ignored (no columns are dropped) when `EXPORT_PIPELINE_TABLES` is True.  Set to False
    if expressions access columns indirectly, e.g. by names assembled at runtime."""

    preprocessor: PreprocessorSettings | None = None


@workflow.step
def summarize(
    state: workflow.State,
    network_los: Network_LOS,
    persons: pd.DataFrame,
    persons_merged: pd.DataFrame,
    households: pd.DataFrame,
    households_merged: pd.DataFrame,
    trips: pd.DataFrame,
    tours_merged: pd.DataFrame,
    land_use: pd.DataFrame,
    model_settings: SummarizeSettings | None = None,
    model_settings_file_name: str = "summarize.yaml",
    trace_label: str = "summarize",
) -> None:
    """
    A standard model that uses expression files to summarize pipeline tables for visualization.

    Summaries are configured in `summarize.yaml`, including specification of the
    expression file (`summarize.csv` by default).

    Columns in pipeline tables can also be sliced and aggregated prior to summarization.
    This preprocessing is configured in `summarize.yaml`.

    Outputs a separate csv summary file for each expression;
    outputs starting with '_' are saved as temporary local variables.
    """

    if model_settings is None:
        model_settings = SummarizeSettings.read_settings_file(
            state.filesystem,
            model_settings_file_name,
        )

    output_location = model_settings.OUTPUT
    os.makedirs(state.get_output_file_path(output_location), exist_ok=True)

    spec = pd.read_csv(
        state.filesystem.get_config_file_path(model_settings.SPECIFICATION),
        comment="#",
    )

    # Trim the tables that are merged below to only the columns the specs use,
    # unless the full tables are going to be exported for expression development
    if model_settings.DROP_UNUSED_COLUMNS and not model_settings.EXPORT_PIPELINE_TABLES:
        trips, tours_merged = trim_unused_columns(
            state, model_settings, spec, trips, tours_merged
        )

    # Load dataframes from pipeline
    tours = tours_merged

    # - trips_merged - merge trips and tours_merged
    trips_merged = pd.merge(
        trips,
        tours_merged.drop(columns=["person_id", "household_id"]),
        left_on="tour_id",
        right_index=True,
        suffixes=("_trip", "_tour"),
        how="left",
    )

    # Add dataframes as local variables
    locals_d = {
        "persons": persons,
        "persons_merged": persons_merged,
        "households": households,
        "households_merged": households_merged,
        "trips": trips,
        "trips_merged": trips_merged,
        "tours": tours_merged,
        "tours_merged": tours_merged,
        "land_use": land_use,
    }

    skims = wrap_skims(network_los, trips_merged)

    # Annotate trips_merged
    expressions.annotate_preprocessors(
        state, trips_merged, locals_d, skims, model_settings, "summarize"
    )

    for table_name, df in locals_d.items():
        if hasattr(model_settings, table_name):
            meta = getattr(model_settings, table_name)
            df = eval(table_name)

            if "AGGREGATE" in meta and meta["AGGREGATE"]:
                for agg in meta["AGGREGATE"]:
                    assert set(("column", "label", "map")) <= agg.keys()
                    df[agg["label"]] = (
                        df[agg["column"]].map(agg["map"]).fillna(df[agg["column"]])
                    )

            if "BIN" in meta and meta["BIN"]:
                for slicer in meta["BIN"]:
                    if slicer["type"] == "manual_breaks":
                        df[slicer["label"]] = manual_breaks(
                            df[slicer["column"]],
                            slicer["bin_breaks"],
                            slicer["bin_labels"],
                        )

                    elif slicer["type"] == "quantiles":
                        df[slicer["label"]] = quantiles(
                            df[slicer["column"]], slicer["bins"], slicer["label_format"]
                        )

                    elif slicer["type"] == "spaced_intervals":
                        df[slicer["label"]] = spaced_intervals(
                            df[slicer["column"]],
                            slicer["lower_bound"],
                            slicer["interval"],
                            slicer["label_format"],
                        )

                    elif slicer["type"] == "equal_intervals":
                        df[slicer["label"]] = equal_intervals(
                            df[slicer["column"]], slicer["bins"], slicer["label_format"]
                        )

    # Output pipeline tables for expression development
    if model_settings.EXPORT_PIPELINE_TABLES is True:
        pipeline_table_dir = os.path.join(output_location, "pipeline_tables")
        os.makedirs(state.get_output_file_path(pipeline_table_dir), exist_ok=True)
        for name, df in locals_d.items():
            df.to_csv(
                state.get_output_file_path(
                    os.path.join(pipeline_table_dir, f"{name}.csv")
                )
            )

    # Add classification functions to locals
    locals_d.update(
        {
            "quantiles": quantiles,
            "spaced_intervals": spaced_intervals,
            "equal_intervals": equal_intervals,
            "manual_breaks": manual_breaks,
        }
    )

    if state.settings.expression_profile:
        perf_log_file = Path(trace_label + ".log")
    else:
        perf_log_file = None
    performance_timer = timing.EvalTiming(perf_log_file)

    for i, row in spec.iterrows():
        out_file = row["Output"]
        expr = row["Expression"]

        # delete temporary variables listed in Expression when Output == "_del"
        if out_file == "_del":
            with performance_timer.time_expression(expr):
                delete_temporary_variables(locals_d, str(expr))
            continue

        # Save temporary variables starting with underscores in locals_d
        if out_file.startswith("_"):
            logger.debug(f"Temp Variable: {expr} -> {out_file}")

            with performance_timer.time_expression(expr):
                locals_d[out_file] = eval(expr, globals(), locals_d)
            continue

        logger.debug(f"Summary: {expr} -> {out_file}.csv")

        with performance_timer.time_expression(expr):
            resultset = eval(expr, globals(), locals_d)
        resultset.to_csv(
            state.get_output_file_path(
                os.path.join(output_location, f"{out_file}.csv")
            ),
            index=False,
        )

    performance_timer.write_log(state)

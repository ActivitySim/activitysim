# ActivitySim
# See full license in LICENSE.txt.
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Union

import numpy as np
import pandas as pd

from activitysim.core import tracing, workflow
from activitysim.core.choosing import choice_maker
from activitysim.core.configuration.logit import LogitNestSpec
from activitysim.core.exceptions import (
    InvalidTravelError,
    ModelConfigurationError,
    TableIndexError,
)

logger = logging.getLogger(__name__)

EXACT_NESTED_LOGIT_DTYPE = np.float64

EXP_UTIL_MIN = 1e-300
EXP_UTIL_MAX = np.inf

UTIL_MIN = np.log(EXP_UTIL_MIN, dtype=np.float64)
UTIL_UNAVAILABLE = 1000.0 * (UTIL_MIN - 1.0)

# Utility assigned to an alternative that must be chosen over UTIL_UNAVAILABLE
# alternatives, e.g. when forcing a choice for a chooser that would otherwise
# have no available alternative. Any finite value works: the gap to
# UTIL_UNAVAILABLE is many orders of magnitude larger than the EV1 error terms
# added by the explicit error term choice methods.
UTIL_LARGE_ENOUGH = 3.0

PROB_MIN = 0.0
PROB_MAX = 1.0


@dataclass
class AltsContext:
    """Representation of the alternatives without carrying around that full array."""

    min_alt_id: int
    max_alt_id: int

    @classmethod
    def from_series(cls, ser: Union[pd.Series, pd.Index]) -> "AltsContext":
        min_alt_id = ser.min()
        max_alt_id = ser.max()
        return cls(min_alt_id, max_alt_id)

    @classmethod
    def from_num_alts(cls, num_alts: int, zero_based: bool = True) -> "AltsContext":
        if zero_based:
            offset = -1
        else:
            offset = 0
        return cls(min_alt_id=1 + offset, max_alt_id=num_alts + offset)

    @property
    def n_alts_to_cover_max_id(self) -> int:
        """If zones were non-consecutive, this could be a big over-estimate."""
        return self.max_alt_id + 1


def skipped_household_ids(state: workflow.State) -> set:
    """Household ids recorded as skipped under ``skip_failed_choices`` so far."""
    import itertools

    return set(
        itertools.chain.from_iterable(
            state.get("skipped_household_ids", dict()).values()
        )
    )


def record_skipped_households(state: workflow.State, household_ids, trace_label) -> int:
    """
    Record households to skip under ``skip_failed_choices``.

    ``household_ids`` may contain missing values and households already recorded;
    both are ignored. Returns the total number of skipped households.
    """
    num_skipped_households = state.get("num_skipped_households", 0)
    skipped = state.get("skipped_household_ids", dict())

    new_ids = set(pd.Series(household_ids).dropna().unique()) - skipped_household_ids(
        state
    )
    if new_ids:
        skipped.setdefault(trace_label, []).extend(new_ids)
        num_skipped_households += len(new_ids)

    # make sure the number of skipped households is consistent with the ids recorded
    assert num_skipped_households == sum(
        len(hh_list) for hh_list in skipped.values()
    ), "Inconsistent number of skipped households and recorded ids"
    state.set("num_skipped_households", num_skipped_households)
    state.set("skipped_household_ids", skipped)
    return num_skipped_households


def report_bad_choices(
    state: workflow.State,
    bad_row_map,
    df,
    skip_failed_choices,
    trace_label,
    msg,
    trace_choosers=None,
    raise_error=True,
):
    """

    Parameters
    ----------
    bad_row_map
    df : pandas.DataFrame
        utils or probs dataframe
    msg : str
        message describing the type of bad choice that necessitates error being thrown
    trace_choosers : pandas.dataframe
        the choosers df (for interaction_simulate) to facilitate the reporting of hh_id
        because we  can't deduce hh_id from the interaction_dataset which is indexed on index
        values from alternatives df

    Returns
    -------
    raises RuntimeError
    """
    MAX_DUMP = 1000
    MAX_PRINT = 10

    msg_with_count = "%s %s for %s of %s rows" % (
        trace_label,
        msg,
        bad_row_map.sum(),
        len(df),
    )
    logger.warning(msg_with_count)

    df = df[bad_row_map]
    if trace_choosers is None:
        hh_ids, trace_col = tracing.trace_id_for_chooser(df.index, df)
    else:
        hh_ids, trace_col = tracing.trace_id_for_chooser(df.index, trace_choosers)
    df[trace_col] = hh_ids

    if trace_label:
        logger.info("dumping %s" % trace_label)
        state.tracing.write_csv(df[:MAX_DUMP], file_name=trace_label, transpose=False)

    # log the indexes of the first MAX_DUMP offending rows
    for idx in df.index[:MAX_PRINT].values:
        row_msg = "%s : %s in: %s = %s (hh_id = %s)" % (
            trace_label,
            msg,
            df.index.name,
            idx,
            df[trace_col].loc[idx],
        )

        logger.warning(row_msg)

    if skip_failed_choices:
        if trace_col == "household_id":
            skipped_ids = df[trace_col]
        else:
            # a person_id must not be recorded as a household_id
            logger.warning(
                f"{trace_label} no household_id for {len(df)} bad choices, "
                "cannot record their households as skipped"
            )
            skipped_ids = []
        num_skipped_households = record_skipped_households(
            state, skipped_ids, trace_label
        )
        logger.warning(
            f"Skipping {bad_row_map.sum()} bad choices. Total skipped households so far: {num_skipped_households}. Skipped household IDs: {state.get('skipped_household_ids', dict())}"
        )

        return

    if raise_error:
        raise InvalidTravelError(msg_with_count)


def utils_to_logsums(utils, exponentiated=False, allow_zero_probs=False):
    """
    Convert a table of utilities to logsum series.

    Parameters
    ----------
    utils : pandas.DataFrame
        Rows should be choosers and columns should be alternatives.

    exponentiated : bool
        True if utilities have already been exponentiated

    Returns
    -------
    logsums : pandas.Series
        Will have the same index as `utils`.

    """

    # fixme - conversion to float not needed in either case?
    # utils_arr = utils.values.astype('float')
    utils_arr = utils.values
    if not exponentiated:
        utils_arr = np.exp(utils_arr)

    np.clip(utils_arr, EXP_UTIL_MIN, EXP_UTIL_MAX, out=utils_arr)

    utils_arr = np.where(utils_arr == EXP_UTIL_MIN, 0.0, utils_arr)

    with np.errstate(divide="ignore" if allow_zero_probs else "warn"):
        logsums = np.log(utils_arr.sum(axis=1))

    logsums = pd.Series(logsums, index=utils.index)

    return logsums


def no_available_alternatives(utils: pd.DataFrame) -> pd.Series:
    """
    Flag rows in which no alternative is available.

    An alternative is available when its utility exceeds UTIL_MIN, the threshold
    validate_utils uses before setting utilities to UTIL_UNAVAILABLE. Testing the
    threshold directly is exact for any dtype; comparing a row sum with a
    multiple of UTIL_UNAVAILABLE is not.
    """
    return pd.Series(~(utils.to_numpy() > UTIL_MIN).any(axis=1), index=utils.index)


def validate_utils(
    state: workflow.State,
    utils,
    trace_label=None,
    allow_zero_probs=False,
    trace_choosers=None,
):
    """
    Validate utilities to ensure non-available choices are treated the same in EET and MC.
    For EET decisions, no conversion to probabilities is required because choices
    are made on the basis of comparing utilities (only differences matter).
    However, large negative utility values are used in practice to make choices
    unavailable based on probability calculations, which boils down to evaluating
    exp(utility). We here use this to define a minimum utility that corresponds
    to an unavailable choice.

    Parameters
    ----------
    utils : pandas.DataFrame
        Rows should be choosers and columns should be alternatives.

    trace_label : str, optional
        label for tracing bad utility or probability values

    allow_zero_probs : bool
        if True value rows in which all utility alts are UTIL_MIN will be set to
        UTIL_UNAVAILABLE.

    trace_choosers : pandas.dataframe
        the choosers df (for interaction_simulate) to facilitate the reporting of hh_id
        by report_bad_choices because it can't deduce hh_id from the interaction_dataset
        which is indexed on index values from alternatives df

    Returns
    -------
    utils : pandas.DataFrame
        utils with values that would lead to zero probability replaced by UTIL_UNAVAILABLE

    """
    trace_label = tracing.extend_trace_label(trace_label, "validate_utils")

    utils_arr = utils.values

    np.putmask(utils_arr, utils_arr <= UTIL_MIN, UTIL_UNAVAILABLE)

    arr_sum = utils_arr.sum(axis=1)

    if not allow_zero_probs:
        zero_probs = arr_sum <= utils_arr.shape[1] * UTIL_UNAVAILABLE
        if zero_probs.any():
            report_bad_choices(
                state,
                zero_probs,
                utils,
                state.settings.skip_failed_choices,
                trace_label=tracing.extend_trace_label(trace_label, "zero_prob_utils"),
                msg="all probabilities are zero",
                trace_choosers=trace_choosers,
            )

    utils = pd.DataFrame(utils_arr, columns=utils.columns, index=utils.index)

    return utils


def utils_to_probs(
    state: workflow.State,
    utils,
    trace_label=None,
    exponentiated=False,
    allow_zero_probs=False,
    trace_choosers=None,
    overflow_protection: bool = True,
    return_logsums: bool = False,
):
    """
    Convert a table of utilities to probabilities.

    Parameters
    ----------
    utils : pandas.DataFrame
        Rows should be choosers and columns should be alternatives.

    trace_label : str, optional
        label for tracing bad utility or probability values

    exponentiated : bool
        True if utilities have already been exponentiated

    allow_zero_probs : bool
        if True value rows in which all utility alts are EXP_UTIL_MIN will result
        in rows in probs to have all zero probability (and not sum to 1.0)
        This is for the benefit of calculating probabilities of nested logit nests

    trace_choosers : pandas.dataframe
        the choosers df (for interaction_simulate) to facilitate the reporting of hh_id
        by report_bad_choices because it can't deduce hh_id from the interaction_dataset
        which is indexed on index values from alternatives df

    overflow_protection : bool, default True
        Always shift utility values such that the maximum utility in each row is
        zero.  This constant per-row shift should not fundamentally alter the
        computed probabilities, but will ensure that an overflow does not occur
        that will create infinite or NaN values.  This will also provide effective
        protection against underflow; extremely rare probabilities will round to
        zero, but by definition they are extremely rare and losing them entirely
        should not impact the simulation in a measureable fashion, and at least one
        (and sometimes only one) alternative is guaranteed to have non-zero
        probability, as long as at least one alternative has a finite utility value.
        If utility values are certain to be well-behaved and non-extreme, enabling
        overflow_protection will have no benefit but impose a modest computational
        overhead cost.

    skip_failed_choices behavior
        Bad-choice handling is controlled by `state.settings.skip_failed_choices`.
        If enabled, choosers with bad probabilities (all zero or infinite
        exponentiated utilities) are skipped instead of raising immediately.
        The number of skipped households and their IDs are tracked on `state`, and
        `overflow_protection` is forced off so those failures are not masked.

    Returns
    -------
    probs : pandas.DataFrame
        Will have the same index and columns as `utils`.

    """
    trace_label = tracing.extend_trace_label(trace_label, "utils_to_probs")

    # fixme - conversion to float not needed in either case?
    # utils_arr = utils.values.astype('float')
    utils_arr = utils.values

    if allow_zero_probs:
        if overflow_protection:
            warnings.warn(
                "cannot set overflow_protection with allow_zero_probs", stacklevel=2
            )
            overflow_protection = utils_arr.dtype == np.float32 and utils_arr.max() > 85
            if overflow_protection:
                raise ValueError(
                    "cannot prevent expected overflow with allow_zero_probs"
                )
    else:
        overflow_protection = overflow_protection or (
            utils_arr.dtype == np.float32 and utils_arr.max() > 85
        )

    skip_failed_choices = state.settings.skip_failed_choices
    # when skipping failed choices, we cannot use overflow protection
    # because it would mask the underlying issue causing bad choices
    if skip_failed_choices:
        overflow_protection = False

    if overflow_protection:
        # exponentiated utils will overflow, downshift them
        shifts = utils_arr.max(1, keepdims=True)
        utils_arr -= shifts
    else:
        shifts = None

    if not exponentiated:
        # TODO: reduce memory usage by exponentiating in-place.
        #       but first we need to make sure the raw utilities
        #       are not needed elsewhere and overwriting won't hurt.
        # try:
        #     np.exp(utils_arr, out=utils_arr)
        # except TypeError:
        #     utils_arr = np.exp(utils_arr)
        utils_arr = np.exp(utils_arr)

    np.putmask(utils_arr, utils_arr <= EXP_UTIL_MIN, 0)

    arr_sum = utils_arr.sum(axis=1)

    if return_logsums:
        with np.errstate(divide="ignore" if allow_zero_probs else "warn"):
            logsums = np.log(arr_sum)
        if shifts is not None:
            logsums += np.squeeze(shifts, 1)
        logsums = pd.Series(logsums, index=utils.index)
    else:
        logsums = None

    if not allow_zero_probs:
        zero_probs = arr_sum == 0.0
        if zero_probs.any():
            report_bad_choices(
                state,
                zero_probs,
                utils,
                skip_failed_choices,
                trace_label=tracing.extend_trace_label(trace_label, "zero_prob_utils"),
                msg="all probabilities are zero",
                trace_choosers=trace_choosers,
            )

    inf_utils = np.isinf(arr_sum)
    if inf_utils.any():
        report_bad_choices(
            state,
            inf_utils,
            utils,
            skip_failed_choices,
            trace_label=tracing.extend_trace_label(trace_label, "inf_exp_utils"),
            msg="infinite exponentiated utilities",
            trace_choosers=trace_choosers,
        )

    # check if any values are nan
    nan_utils = np.isnan(arr_sum)
    if nan_utils.any():
        report_bad_choices(
            state,
            nan_utils,
            utils,
            skip_failed_choices,
            trace_label=tracing.extend_trace_label(trace_label, "nan_exp_utils"),
            msg="nan exponentiated utilities",
            trace_choosers=trace_choosers,
        )

    # if allow_zero_probs, this may cause a RuntimeWarning: invalid value encountered in divide
    with np.errstate(
        invalid="ignore" if allow_zero_probs else "warn",
        divide="ignore" if allow_zero_probs else "warn",
    ):
        np.divide(utils_arr, arr_sum.reshape(len(utils_arr), 1), out=utils_arr)

    # if allow_zero_probs, this will cause EXP_UTIL_MIN util rows to have all zero probabilities
    np.putmask(utils_arr, np.isnan(utils_arr), PROB_MIN)

    np.clip(utils_arr, PROB_MIN, PROB_MAX, out=utils_arr)

    probs = pd.DataFrame(utils_arr, columns=utils.columns, index=utils.index)

    if return_logsums:
        return probs, logsums
    return probs


def _log_positive_stable_for_df(
    state: workflow.State, df: pd.DataFrame, alpha: float
) -> np.ndarray:
    alpha = EXACT_NESTED_LOGIT_DTYPE(alpha)
    eps = np.finfo(EXACT_NESTED_LOGIT_DTYPE).eps
    uniforms = np.asarray(
        state.get_rn_generator().random_for_df(df, n=2),
        dtype=EXACT_NESTED_LOGIT_DTYPE,
    )

    if np.isclose(alpha, 1.0):
        # degenerate nest: positive-stable variate is deterministically 1, so log = 0.
        # This early exit needs to happen after drawing the two uniform randoms so the channel
        # offset advances by the same amount independent of alpha.
        return np.zeros(len(df), dtype=EXACT_NESTED_LOGIT_DTYPE)

    angle_uniform = np.clip(uniforms[:, 0], eps, 1.0 - eps)
    exp_uniform = np.clip(uniforms[:, 1], eps, 1.0 - eps)

    u = eps + (np.pi - 2.0 * eps) * angle_uniform
    w = -np.log(exp_uniform)

    return (
        np.log(np.sin(alpha * u))
        - np.log(np.sin(u)) / alpha
        + ((1.0 - alpha) / alpha) * (np.log(np.sin((1.0 - alpha) * u)) - np.log(w))
    )


def _leaf_path_coefficients(
    nest_spec: dict | LogitNestSpec, alt_order_array: np.ndarray
) -> pd.Series:
    coefficients = pd.Series(
        {
            nest.name: nest.product_of_coefficients
            for nest in each_nest(nest_spec, type="leaf")
        },
        dtype=EXACT_NESTED_LOGIT_DTYPE,
    ).reindex(alt_order_array)

    if coefficients.isna().any():
        missing = coefficients[coefficients.isna()].index.tolist()
        raise ValueError(f"leaf alternatives missing from nest spec: {missing}")

    return coefficients


def sample_nested_logit_exact_leaf_error_terms(
    state: workflow.State,
    alt_utilities: pd.DataFrame,
    nest_spec: dict | LogitNestSpec,
) -> pd.DataFrame:
    # Galichon writes the error term for alternative (leaf) j as
    # $\sum_{t=1}^{n} path_coeff_up_to_t * log_positive_stable_draw(nest_coeff_t) + path_coeff_j leaf_gumbel_j$
    # with nest_coeff_0 = 1.0

    error_terms = pd.DataFrame(
        0.0,
        index=alt_utilities.index,
        columns=alt_utilities.columns.to_numpy(),
        dtype=EXACT_NESTED_LOGIT_DTYPE,
    )

    leaf_children_for_each_node = get_leaf_children_for_nodes(nest_spec)

    for i, nest in enumerate(each_nest(nest_spec, post_order=False)):
        # skip root.
        if i == 0:
            assert np.isclose(
                nest.coefficient, 1.0
            ), "EET for nested logit requires root coefficient of 1.0"
            continue

        if nest.type == "node":
            all_leaf_children = leaf_children_for_each_node.get(nest.name, [])
            log_stable_for_node = (
                nest.product_of_coefficients
                * _log_positive_stable_for_df(state, alt_utilities, nest.coefficient)
            )
            if not all_leaf_children:
                logger.warning(
                    f"Node nest {nest.name} has no leaf children; discarding draw."
                )
                continue

            # All alternatives for a chooser (row) get the same term.
            col_idx = error_terms.columns.get_indexer(all_leaf_children)
            error_terms.values[:, col_idx] += log_stable_for_node[:, None]
            # Now using direct numpy broadcasting into the underlying values array — avoids the `.repeat()`
            # materialization and pandas label alignment overhead.
            # error_terms.loc[:, all_leaf_children] += log_stable_for_node.reshape(-1, 1
            # ).repeat(len(all_leaf_children), axis=1)

    leaf_path_coefficients = _leaf_path_coefficients(
        nest_spec, alt_utilities.columns.to_numpy()
    )
    leaf_gumbels = pd.DataFrame(
        state.get_rn_generator().gumbel_for_df(alt_utilities, n=alt_utilities.shape[1]),
        index=alt_utilities.index,
        columns=alt_utilities.columns.to_numpy(),
    ).mul(leaf_path_coefficients, axis=1)

    error_terms += leaf_gumbels

    return error_terms


def make_choices_explicit_error_term_nl(
    state,
    alt_utilities,
    nest_spec,
    trace_label,
    trace_choosers=None,
    alts_context: AltsContext | None = None,
    alt_nrs_df: pd.DataFrame | None = None,
):
    """
    Make EET choices for a nested logit model by adding nested-logit errors. Note these are correlated
    among nests.

    Parameters
    ----------
    state : workflow.State
    alt_utilities : pandas.DataFrame
        Utilities for fundamental alternatives (leaf nodes).
    nest_spec : dict or LogitNestSpec
        Nest specification for the choice model.
    trace_label : str
        Trace label for logging and tracing.

    Returns
    -------
    pandas.Series
        Choice indices aligned to `alt_utilities` columns.
    """
    if alts_context is not None or alt_nrs_df is not None:
        raise NotImplementedError(
            f"{trace_label} - Sampling from nested models is not implemented; do not pass alts_context or alt_nrs_df."
        )

    utilities_incl_unobs = sample_nested_logit_exact_leaf_error_terms(
        state,
        alt_utilities,
        nest_spec,
    )
    utilities_incl_unobs += alt_utilities

    if trace_label:
        state.tracing.trace_df(
            utilities_incl_unobs,
            tracing.extend_trace_label(trace_label, "leaf_utilities_eet_exact"),
        )

    choices = np.argmax(utilities_incl_unobs.to_numpy(), axis=1)
    return pd.Series(choices, index=utilities_incl_unobs.index)


def make_choices_explicit_error_term_mnl(
    state,
    utilities,
    trace_label,
    trace_choosers=None,
    alts_context: AltsContext | None = None,
    alt_nrs_df: pd.DataFrame | None = None,
) -> pd.Series:
    """
    Make EET choices for a multinomial logit model by adding EV1 errors.

    Parameters
    ----------
    state : workflow.State
    utilities : pandas.DataFrame
        Utilities with choosers as rows and alternatives as columns.
    trace_label : str
        Trace label for logging and tracing.

    Returns
    -------
    pandas.Series
        Choice indices aligned to the utilities columns order.
    """
    if alts_context is None:
        choices = state.get_rn_generator().gumbel_choice_positions_for_df(utilities)
    else:
        choices = state.get_rn_generator().gumbel_choice_positions_for_df(
            utilities,
            alt_nrs_df=alt_nrs_df,
            n_rands=alts_context.n_alts_to_cover_max_id,
        )

    return pd.Series(choices, index=utilities.index)


def make_choices_utility_based(
    state: workflow.State,
    utilities: pd.DataFrame,
    trace_label: str = None,
    trace_choosers=None,
    nest_spec=None,
    alts_context: AltsContext | None = None,
    alt_nrs_df: pd.DataFrame | None = None,
    allow_zero_probs: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """
    Make choices for each chooser from among a set of alternatives based on utilities by adding
    random error terms and choosing the maximum utility alternative.

    Parameters
    ----------
    utilities : pandas.DataFrame
        Utilities with choosers as rows and alternatives as columns. Note for nested logit models,
        this should include only leaf nodes.
    trace_label : str
        Trace label for logging and tracing.
    trace_choosers : pandas.dataframe
        the choosers df (for interaction_simulate) to facilitate the reporting of hh_id
        by report_bad_choices because it can't deduce hh_id from the interaction_dataset
        which is indexed on index values from alternatives df.
    nest_spec : dict or LogitNestSpec, optional
        Nest specification for the choice model. If None, will be treated as a multinomial logit model.
    alts_context : AltsContext, optional
        If provided, will be used to determine how many random numbers to sample and how to index them for the EET
        sampling. This is only relevant for multinomial logit models, and should be provided along with alt_nrs_df.
    alt_nrs_df : pandas.DataFrame, optional
        DataFrame with same index as `utilities` and columns corresponding to `alts_context.max_alt_id`, containing
        the alt_nrs for each alternative for each chooser. This is used to index into the random numbers when sampling
        EET terms for multinomial logit models, and should contain -999 for any alternatives that are not available
        for a given chooser. Should be provided along with `alts_context`.
    allow_zero_probs : bool
        If False, report choosers that have no available alternative at all. This is the
        utility-space counterpart of `allow_bad_probs` in `make_choices`, and takes the
        name `allow_zero_probs` because the condition it suppresses is the same one that
        `validate_utils` and `utils_to_probs` describe by that name.

    Returns
    -------
    choices : pandas.Series
        Maps chooser IDs (from `probs` index) to a choice, where the choice
        is an index into the columns of `probs`.
    rands : pandas.Series
        A series of 0s for compatibility with make_choices. For EET, we do not have per-row random numbers.

    """
    trace_label = tracing.extend_trace_label(trace_label, "make_choices_utility_based")

    if not allow_zero_probs:
        # An alternative counts as available when its utility exceeds UTIL_MIN, which is the
        # same threshold validate_utils uses before clamping to UTIL_UNAVAILABLE. Testing the
        # threshold directly rather than testing the row sum against a multiple of
        # UTIL_UNAVAILABLE means this also holds for callers that arrive without having run
        # validate_utils, where unavailable alternatives may still carry their raw value.
        no_available_alts = ~(utilities.to_numpy() > UTIL_MIN).any(axis=1)
        if no_available_alts.any():
            report_bad_choices(
                state,
                no_available_alts,
                utilities,
                state.settings.skip_failed_choices,
                trace_label=tracing.extend_trace_label(
                    trace_label, "no_available_alts"
                ),
                msg="no alternative is available",
                trace_choosers=trace_choosers,
            )

    if nest_spec is None:
        choices = make_choices_explicit_error_term_mnl(
            state,
            utilities,
            trace_label,
            trace_choosers,
            alts_context,
            alt_nrs_df,
        )
    else:
        # Nested-logit EET expects leaf utilities and returns indices aligned to
        # the leaf alternative column order.
        choices = make_choices_explicit_error_term_nl(
            state,
            utilities,
            nest_spec,
            trace_label,
            trace_choosers,
            alts_context,
            alt_nrs_df,
        )

    # EET does not expose per-row random draws; return zeros for compatibility.
    # Maybe exposing the seed of the chooser could be an alternative to re-create the random number for
    # debugging/tracing purposes?
    rands = pd.Series(np.zeros_like(utilities.index.values), index=utilities.index)

    return choices, rands


def make_choices(
    state: workflow.State,
    probs: pd.DataFrame,
    trace_label: str = None,
    trace_choosers=None,
    allow_bad_probs=False,
) -> tuple[pd.Series, pd.Series]:
    """
    Make choices for each chooser from among a set of alternatives.
    Parameters
    ----------
    probs : pandas.DataFrame
        Rows for choosers and columns for the alternatives from which they
        are choosing. Values are expected to be valid probabilities across
        each row, e.g. they should sum to 1.
    trace_choosers : pandas.dataframe
        the choosers df (for interaction_simulate) to facilitate the reporting of hh_id
        by report_bad_choices because it can't deduce hh_id from the interaction_dataset
        which is indexed on index values from alternatives df
    Returns
    -------
    choices : pandas.Series
        Maps chooser IDs (from `probs` index) to a choice, where the choice
        is an index into the columns of `probs`.
    rands : pandas.Series
        The random numbers used to make the choices (for debugging, tracing)
    """
    trace_label = tracing.extend_trace_label(trace_label, "make_choices")

    # probs should sum to 1 across each row

    BAD_PROB_THRESHOLD = 0.001
    bad_probs = probs.sum(axis=1).sub(
        np.ones(len(probs.index))
    ).abs() > BAD_PROB_THRESHOLD * np.ones(len(probs.index))

    skip_failed_choices = state.settings.skip_failed_choices

    if bad_probs.any() and not allow_bad_probs:
        report_bad_choices(
            state,
            bad_probs,
            probs,
            skip_failed_choices,
            trace_label=tracing.extend_trace_label(trace_label, "bad_probs"),
            msg="probabilities do not add up to 1",
            trace_choosers=trace_choosers,
        )

    rands = state.get_rn_generator().random_for_df(probs)

    choices = pd.Series(choice_maker(probs.values, rands), index=probs.index)
    # mark bad choices with -99
    choices[bad_probs] = -99

    rands = pd.Series(np.asanyarray(rands).flatten(), index=probs.index)

    return choices, rands


def interaction_dataset(
    state: workflow.State,
    choosers,
    alternatives,
    sample_size=None,
    alt_index_id=None,
    chooser_index_id=None,
):
    """
    Combine choosers and alternatives into one table for the purposes
    of creating interaction variables and/or sampling alternatives.

    Any duplicate column names in choosers table will be renamed with an '_chooser' suffix.

    Parameters
    ----------
    choosers : pandas.DataFrame
    alternatives : pandas.DataFrame
    sample_size : int, optional
        If sampling from alternatives for each chooser, this is
        how many to sample.

    Returns
    -------
    alts_sample : pandas.DataFrame
        Merged choosers and alternatives with data repeated either
        len(alternatives) or `sample_size` times.

    """
    if not choosers.index.is_unique:
        raise TableIndexError(
            "ERROR: choosers index is not unique, " "sample will not work correctly"
        )
    if not alternatives.index.is_unique:
        raise TableIndexError(
            "ERROR: alternatives index is not unique, " "sample will not work correctly"
        )

    numchoosers = len(choosers)
    numalts = len(alternatives)
    sample_size = sample_size or numalts

    # FIXME - is this faster or just dumb?
    alts_idx = np.arange(numalts)

    if sample_size < numalts:
        sample = state.get_rn_generator().choice_for_df(
            choosers, alts_idx, sample_size, replace=False
        )
    else:
        sample = np.tile(alts_idx, numchoosers)

    alts_sample = alternatives.take(sample).copy()

    if alt_index_id:
        # if alt_index_id column name specified, add alt index as a column to interaction dataset
        # permits identification of alternative row in the joined dataset
        alts_sample[alt_index_id] = alts_sample.index

    logger.debug(
        "interaction_dataset pre-merge choosers %s alternatives %s alts_sample %s"
        % (choosers.shape, alternatives.shape, alts_sample.shape)
    )

    # no need to do an expensive merge of alts and choosers
    # we can simply assign repeated chooser values
    for c in choosers.columns:
        c_chooser = (c + "_chooser") if c in alts_sample.columns else c
        alts_sample[c_chooser] = np.repeat(choosers[c].values, sample_size)

    # caller may want this to detect utils that make all alts for a chooser unavailable (e.g. -999)
    if chooser_index_id:
        assert chooser_index_id not in alts_sample
        alts_sample[chooser_index_id] = np.repeat(choosers.index.values, sample_size)

    logger.debug("interaction_dataset merged alts_sample %s" % (alts_sample.shape,))

    return alts_sample


class Nest:
    """
    Data for a nest-logit node or leaf

    This object is passed on yield when iterate over nest nodes (branch or leaf)
    The nested logit design is stored in a yaml file as a tree of dict objects,
    but using an object to pass the nest data makes the code a little more readable

    An example nest specification is in the example tour mode choice model
    yaml configuration file - example/configs/tour_mode_choice.yaml.
    """

    def __init__(self, name=None, level=0):
        self.name = name
        self.level = level
        self.product_of_coefficients = 1
        self.ancestors = []
        self.alternatives = None
        self.coefficient = 0

    def print(self):
        print(
            "Nest name: %s level: %s coefficient: %s product_of_coefficients: %s ancestors: %s"
            % (
                self.name,
                self.level,
                self.coefficient,
                self.product_of_coefficients,
                self.ancestors,
            )
        )

    @property
    def is_leaf(self):
        return self.alternatives is None

    @property
    def type(self):
        return "leaf" if self.is_leaf else "node"

    @classmethod
    def nest_types(cls):
        return ["leaf", "node"]


def validate_nest_spec(nest_spec: dict | LogitNestSpec, trace_label: str):
    keys = []
    duplicates = []
    for nest in each_nest(nest_spec):
        if nest.name in keys:
            logger.error(
                f"validate_nest_spec:duplicate nest key '{nest.name}' in nest spec - {trace_label}"
            )
            duplicates.append(nest.name)

        keys.append(nest.name)
        # nest.print()

    if duplicates:
        raise ModelConfigurationError(
            f"validate_nest_spec:duplicate nest key/s '{duplicates}' in nest spec - {trace_label}"
        )


def _each_nest(spec: LogitNestSpec, parent_nest, post_order):
    """
    Iterate over each nest or leaf node in the tree (of subtree)

    This internal routine is called by each_nest, which presents a slightly higher level interface

    Parameters
    ----------
    spec : LogitNestSpec
        Nest spec dict tree (or subtree when recursing) from the model spec yaml file
    parent_nest : Nest
        nest of parent node (passed to accumulate level, ancestors, and product_of_coefficients)
    post_order : Bool
        Should we iterate over the nodes of the tree in post-order or pre-order?
        (post-order means we yield the alternatives sub-tree before current node.)

    Yields
    ------
        spec_node : LogitNestSpec
            Nest tree spec dict for this node subtree
        nest : Nest
            Nest object with info about the current node (nest or leaf)
    """
    pre_order = not post_order

    level = parent_nest.level + 1

    if isinstance(spec, LogitNestSpec):
        name = spec.name
        coefficient = spec.coefficient
        assert isinstance(
            coefficient, int | float
        ), f"Coefficient '{name}' ({coefficient}) not a number"  # forgot to eval coefficient?
        alternatives = []
        for a in spec.alternatives:
            if isinstance(a, dict):
                alternatives.append(a["name"])
            elif isinstance(a, LogitNestSpec):
                alternatives.append(a.name)
            else:
                alternatives.append(a)

        nest = Nest(name=name)
        nest.level = parent_nest.level + 1
        nest.coefficient = coefficient
        nest.product_of_coefficients = parent_nest.product_of_coefficients * coefficient
        nest.alternatives = alternatives
        nest.ancestors = parent_nest.ancestors + [name]

        if pre_order:
            yield spec, nest

        # recursively iterate the list of alternatives
        for alternative in spec.alternatives:
            for sub_node, sub_nest in _each_nest(alternative, nest, post_order):
                yield sub_node, sub_nest

        if post_order:
            yield spec, nest

    elif isinstance(spec, str):
        name = spec

        nest = Nest(name=name)
        nest.level = parent_nest.level + 1
        nest.product_of_coefficients = parent_nest.product_of_coefficients
        nest.ancestors = parent_nest.ancestors + [name]
        nest.coefficient = parent_nest.coefficient

        yield spec, nest


def each_nest(nest_spec: dict | LogitNestSpec, type=None, post_order=False):
    """
    Iterate over each nest or leaf node in the tree (of subtree)

    Parameters
    ----------
    nest_spec : dict or LogitNestSpec
        Nest tree dict from the model spec yaml file
    type : str
        Nest class type to yield
        None yields all nests
        'leaf' yields only leaf nodes
        'branch' yields only branch nodes
    post_order : Bool
        Should we iterate over the nodes of the tree in post-order or pre-order?
        (post-order means we yield the alternatives sub-tree before current node.)

    Yields
    ------
        nest : Nest
            Nest object with info about the current node (nest or leaf)
    """
    if type is not None and type not in Nest.nest_types():
        raise ModelConfigurationError(
            "Unknown nest type '%s' in call to each_nest" % type
        )

    if isinstance(nest_spec, dict):
        nest_spec = LogitNestSpec.model_validate(nest_spec)

    for _node, nest in _each_nest(nest_spec, parent_nest=Nest(), post_order=post_order):
        if type is None or (type == nest.type):
            yield nest


def count_nests(nest_spec):
    """
    count the nests in nest_spec, return 0 if nest_spec is none
    """

    def count_each_nest(spec, count):
        if isinstance(spec, dict):
            return (
                count
                + 1
                + sum([count_each_nest(alt, count) for alt in spec["alternatives"]])
            )
        else:
            assert isinstance(spec, str)
            return 1

    return count_each_nest(nest_spec, 0) if nest_spec is not None else 0


def get_leaf_children_for_nodes(nest_spec, include_self=False):
    leaf_ancestors = {
        nest.name: [ancestor for ancestor in nest.ancestors]
        for nest in each_nest(nest_spec, type="leaf")
    }

    leaf_children_for_each_node = {}
    for alt, ancestor_nodes in leaf_ancestors.items():
        for ancestor in ancestor_nodes:
            # skip the leaf itself unless include_self is True
            if (ancestor != alt) or include_self:
                leaf_children_for_each_node.setdefault(ancestor, list()).append(alt)

    return leaf_children_for_each_node

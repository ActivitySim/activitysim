from __future__ import annotations

import collections
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from activitysim.core.edb_tables import read_observations

from .general import (
    apply_coefficients,
    construct_nesting_tree,
    dict_of_linear_utility_from_spec,
    original_expressions,
    remove_apostrophes,
    utility_rows,
)

try:
    # Larch is an optional dependency, and we don't want to fail when importing
    # this module simply because larch is not installed.
    import larch as lx
except ImportError:
    lx = None
else:
    from larch.util import Dict


def _is_unavailable_parameter(parameter):
    """Match the literal sentinel even when blank CSV cells force float inference."""
    try:
        return Decimal(str(parameter)) == -999
    except InvalidOperation:
        # A symbolic coefficient remains a parameter even if its value is -999.
        return False


def construct_availability(model, chooser_data, alt_codes_to_names):
    """
    Construct an availability dataframe based on -999 parameters.

    Parameters
    ----------
    model : larch.Model
    chooser_data : pandas.DataFrame
    alt_codes_to_names : Mapping[int,str]

    Returns
    -------
    pandas.DataFrame
    """
    # Resolve edited terms once per chooser, using the same compiled
    # expression syntax as utility. Stored terms need no compilation.
    tree = None
    evaluated = {}
    avail = pd.DataFrame(
        1, index=chooser_data.index, columns=list(alt_codes_to_names), dtype=np.int8
    )
    for code in alt_codes_to_names:
        for term in model.utility_co[code]:
            if not _is_unavailable_parameter(term.param):
                continue
            expression = str(term.data)
            if expression in chooser_data:
                values = chooser_data[expression].to_numpy()
            else:
                if tree is None:
                    tree = lx.Dataset.construct.from_idco(chooser_data).dc.as_tree()
                if expression not in evaluated:
                    evaluated[expression] = tree.get_expr(
                        expression, dtype="float64"
                    ).values
                values = evaluated[expression]
            avail.loc[values != 0, code] = 0
    return avail


SimpleSimulateData = collections.namedtuple(
    "SimpleSimulateData",
    field_names=[
        "edb_directory",
        "settings",
        "chooser_data",
        "coefficients",
        "coef_template",
        "spec",
        "alt_names",
        "alt_codes",
        "alt_names_to_codes",
        "alt_codes_to_names",
    ],
)


def read_spec(filename: str | os.PathLike) -> pd.DataFrame:
    """Read a simple simulate spec file"""
    print("loading spec from", filename)
    spec = pd.read_csv(filename, comment="#")
    spec = remove_apostrophes(spec, ["Label"])

    # remove temp rows from spec, ASim uses them to calculate the other values written
    # to the EDB, but they are not actually part of the utility function themselves.
    spec = spec.loc[~spec.Expression.isna()]
    spec = utility_rows(spec)

    return spec


def simple_simulate_data(
    name="tour_mode_choice",
    edb_directory="output/estimation_data_bundle/{name}/",
    coefficients_file="{name}_coefficients.csv",
    coefficients_template="{name}_coefficients_template.csv",
    spec_file="{name}_SPEC.csv",
    settings_file="{name}_model_settings.yaml",
    chooser_data_file="{name}_values_combined.csv",
    values_index_col="tour_id",
) -> SimpleSimulateData:
    edb_directory = str(edb_directory).format(name=name)

    def _read_csv(filename, **kwargs):
        filename = Path(edb_directory).joinpath(filename.format(name=name))
        if filename.with_suffix(".parquet").exists():
            print("loading from", filename.with_suffix(".parquet"))
            return pd.read_parquet(filename.with_suffix(".parquet"), **kwargs)
        if filename.exists():
            print("loading from", filename)
        return pd.read_csv(filename, **kwargs)

    settings_file = settings_file.format(name=name)
    with open(os.path.join(edb_directory, settings_file)) as yf:
        settings = yaml.load(
            yf,
            Loader=yaml.SafeLoader,
        )

    try:
        coefficients = _read_csv(
            coefficients_file,
            index_col="coefficient_name",
        )

        try:
            coef_template = _read_csv(
                coefficients_template,
                index_col="coefficient_name",
            )
        except FileNotFoundError:
            coef_template = None

        spec = read_spec(Path(edb_directory).joinpath(spec_file.format(name=name)))

        alt_names = list(spec.columns[3:])
        alt_codes = np.arange(1, len(alt_names) + 1)
        alt_names_to_codes = dict(zip(alt_names, alt_codes, strict=False))
        alt_codes_to_names = dict(zip(alt_codes, alt_names, strict=False))

        chooser_data = read_observations(
            Path(edb_directory) / chooser_data_file.format(name=name)
        ).set_index(values_index_col)

    except Exception:
        # when an error happens in reading anything other than settings, print settings
        from pprint import pprint

        pprint(settings)
        raise

    return SimpleSimulateData(
        edb_directory=Path(edb_directory),
        settings=settings,
        chooser_data=chooser_data,
        coefficients=coefficients,
        coef_template=coef_template,
        spec=spec,
        alt_names=alt_names,
        alt_codes=alt_codes,
        alt_names_to_codes=alt_names_to_codes,
        alt_codes_to_names=alt_codes_to_names,
    )


def simple_simulate_model(
    name,
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
    choices=None,
    construct_avail=False,
    values_index_col="household_id",
):
    data = simple_simulate_data(
        name=name,
        edb_directory=edb_directory,
        values_index_col=values_index_col,
    )
    coefficients = data.coefficients
    # coef_template = data.coef_template # not used
    spec = data.spec
    chooser_data = data.chooser_data
    settings = data.settings

    alt_names = data.alt_names
    alt_codes = data.alt_codes

    from .general import clean_values

    chooser_data = clean_values(
        chooser_data,
        alt_names_to_codes=choices or data.alt_names_to_codes,
        choice_code="override_choice_code",
    )

    if settings.get("LOGIT_TYPE") == "NL":
        tree = construct_nesting_tree(data.alt_names, settings["NESTS"])
    else:
        tree = construct_nesting_tree(data.alt_names_to_codes, {})

    m = lx.Model(compute_engine="numba")
    m.utility_co = dict_of_linear_utility_from_spec(
        spec,
        "Label",
        dict(zip(alt_names, alt_codes, strict=False)),
        x_validator=chooser_data,
        expr_col="Expression",
        constants=settings.get("CONSTANTS"),
        stored_expressions=original_expressions(
            data.edb_directory, name, spec=spec, strip_apostrophes=True
        ),
    )

    apply_coefficients(coefficients, m)

    d = lx.Dataset.construct.from_idco(
        chooser_data, alts=dict(zip(alt_codes, alt_names, strict=False))
    )
    if construct_avail:
        avail = construct_availability(m, chooser_data, data.alt_codes_to_names)
        d["_avail_"] = ((d.dc.CASEID, d.dc.ALTID), avail.to_numpy())
        m.availability_ca_var = "_avail_"

    m.datatree = d.dc.as_tree("df")
    m.graph = tree
    m.choice_co_code = "override_choice_code"

    # set bounds on unbounded coefficients, so that they don't get big
    # and cause numerical errors which some optimizers can't handle
    m.set_cap(50)

    if return_data:
        return (
            m,
            Dict(
                edb_directory=data.edb_directory,
                chooser_data=chooser_data,
                coefficients=coefficients,
                spec=spec,
                alt_names=alt_names,
                alt_codes=alt_codes,
                settings=settings,
            ),
        )

    return m


def auto_ownership_model(
    name="auto_ownership",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={i: i + 1 for i in range(5)},  # choices are coded in data as integers,
        # not 'cars0' etc as appears in the spec
    )


def free_parking_model(
    name="free_parking",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            True: 1,
            False: 2,
        },  # True is free parking, False is paid parking, names match spec positions
    )


def work_from_home_model(
    name="work_from_home",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            True: 1,
            False: 2,
        },  # True is work from home, false is does not work from home, names match spec positions
    )


def telecommute_status_model(
    name="telecommute_status",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            True: 1,
            False: 2,
        },  # True is telecommute, false is does not telecommute, names match spec positions
    )


def telework_arrangement_model(
    name="telework_arrangement",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            True: 1,
            False: 2,
        },  # True is has in-home work, false is does not have in-home work, names match spec positions
    )


def telework_duration_model(
    name="telework_duration",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
    )


def mandatory_tour_frequency_model(
    name="mandatory_tour_frequency",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
    )


def joint_tour_frequency_model(
    name="joint_tour_frequency",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
    )


def atwork_subtour_frequency_model(
    name="atwork_subtour_frequency",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        values_index_col="tour_id",
        return_data=return_data,
    )


def joint_tour_composition_model(
    name="joint_tour_composition",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
    )


def joint_tour_participation_model(
    name="joint_tour_participation",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        values_index_col="participant_id",
        choices={
            0: 1,  # 0 means participate, alternative 1
            1: 2,  # 1 means not participate, alternative 2
        },
    )


def transit_pass_subsidy_model(
    name="transit_pass_subsidy",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    print("transit pass subsidy")
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            0: 1,  # 0 means no subsidy, alternative 1
            1: 2,  # 1 means subsidy, alternative 2
        },
    )


def transit_pass_ownership_model(
    name="transit_pass_ownership",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            0: 1,  # 0 means no pass, alternative 1
            1: 2,  # 1 means pass, alternative 2
        },
    )


def telecommute_frequency_model(
    name="telecommute_frequency",
    edb_directory="output/estimation_data_bundle/{name}/",
    return_data=False,
):
    return simple_simulate_model(
        name=name,
        edb_directory=edb_directory,
        return_data=return_data,
        choices={
            "No_Telecommute": 1,
            "1_day_week": 2,
            "2_3_days_week": 3,
            "4_days_week": 4,
        },
    )

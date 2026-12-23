from __future__ import annotations

import ast
import keyword
import logging
import os
import tokenize
from collections import Counter
from decimal import Decimal, InvalidOperation
from io import StringIO
from itertools import zip_longest
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml

try:
    # Larch is an optional dependency, and we don't want to fail when importing
    # this module simply because larch is not installed.
    import larch as lx
except ImportError:
    lx = None
else:
    from larch import Model, P, X  # noqa: F401
    from larch.model.tree import NestingTree
    from larch.util import Dict  # noqa: F401

_logger = logging.getLogger("larch")


def cv_to_ca(alt_values, dtype="float64", required_labels=None):
    """
    Convert a choosers-variables DataFrame to an idca DataFrame.

    Parameters
    ----------
    alt_values : pandas.DataFrame
        This DataFrame should be in choosers-variables format,
        with one row per chooser and variable, and one column per
        alternative.  The id's for the choosers and variables
        must be in that order, in a two-level MultiIndex.
    dtype : dtype
        Convert the incoming data to this type.  Set to None to
        skip data conversion.
    required_labels : Collection, optional
        If given, any columns in the output that are not required
        will be pre-emptively dropped.

    Returns
    -------
    pandas.DataFrame
        The resulting DataFrame is transformed into Larch's
        idca format, with one row per chooser (case) and
        alternative, and one column per variable.
    """

    # Read the source file, converting to a tall stack of
    # data with a 3 level multiindex
    x_ca_tall = alt_values.stack()

    # Set the last level index name to 'altid'
    x_ca_tall.index.rename("altid", level=-1, inplace=True)
    c_, v_, a_ = x_ca_tall.index.names

    # case and alt id's should be integers.
    # Easier to manipulate dtypes of a multiindex if we just convert
    # it to columns first.  If this ends up being a performance issue
    # we can look at optimizing this in the future.
    x_ca_tall = x_ca_tall.reset_index()
    x_ca_tall[c_] = x_ca_tall[c_].astype(np.int64)
    x_ca_tall[a_] = x_ca_tall[a_].astype(np.int64)
    x_ca_tall = x_ca_tall.set_index([c_, v_, a_])

    if dtype is not None:
        # Convert instances where data is 'False' or 'True' to numbers
        x_ca_tall[x_ca_tall == "False"] = 0
        x_ca_tall[x_ca_tall == "True"] = 1

        if required_labels is None:
            # Convert data to float64 to optimize computation speed in larch
            x_ca_tall = x_ca_tall.astype(dtype)

    # Unstack the variables dimension
    x_ca = (
        x_ca_tall.reset_index()
        .drop_duplicates()
        .set_index(x_ca_tall.index.names)
        .unstack(1)
    )

    # Code above added a dummy top level to columns, remove it here.
    x_ca.columns = x_ca.columns.droplevel(0)

    if required_labels is not None:
        reqrd = set(required_labels)
        drop_cols = [c for c in x_ca.columns if c not in reqrd]
        x_ca = x_ca.drop(drop_cols, axis=1).astype(dtype)

    return x_ca


def prevent_overlapping_column_names(x_ca, x_co):
    """
    Rename columns in idca data to prevent overlapping names.

    Parameters
    ----------
    x_ca, x_co : pandas.DataFrame
        The idca and idco data, respectively

    Returns
    -------
    x_ca, x_co
    """
    renaming = {i: f"{i}_ca" for i in x_ca.columns if i in x_co.columns}
    x_ca.rename(columns=renaming, inplace=True)
    return x_ca, x_co


def str_repr(x):
    if isinstance(x, str):
        return repr(x)
    return x


def _temporary_rows(spec):
    # A leading underscore alone can be a reference, e.g. _DIST * 2.
    return spec.Expression.str.match(r"^\s*_\w*\s*@", na=False)


def _historical_bindings(spec, temps):
    """Identify references whose binding is different from the final EDB value.

    A count per target distinguishes successive assignments while allowing
    unrelated rows to move. Explicit df references always select raw fields.
    """
    remaining = Counter(
        expr.split("@", 1)[0].strip() for expr in spec.Expression[temps]
    )
    bindings = {}
    if not remaining:
        return bindings
    labels = spec.Label if "Label" in spec else spec.Expression
    for label, expression, assignment in zip(labels, spec.Expression, temps):
        if assignment:
            target = expression.split("@", 1)[0].strip()
            remaining[target] -= 1
            if not remaining[target]:
                del remaining[target]
            if not remaining:
                break
        elif isinstance(expression, str) and any(t in expression for t in remaining):
            try:
                tree = _parse_utility_expression(expression.strip())
            except (SyntaxError, tokenize.TokenError):
                # Cached simulation-only syntax need not be translatable.
                continue
            refs = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            historical = {t: remaining[t] for t in remaining if t in refs}
            if historical:
                bindings[str(label).strip()] = historical
    return bindings


def utility_rows(spec):
    """Exclude simulation assignments but remember their definitions for validation."""
    temps = _temporary_rows(spec)
    result = spec.loc[~temps].copy()
    # Retain repeated assignments in order, including in specs without labels.
    result.attrs["unlabeled"] = "Label" not in spec
    result.attrs["historical"] = _historical_bindings(spec, temps)
    result.attrs["temporary_definitions"] = tuple(spec.loc[temps, "Expression"])
    return result


def original_expressions(edb_directory, name, *, spec, strip_apostrophes=False):
    """Read stored definitions. None means label provenance is unavailable."""
    source = Path(edb_directory) / f"{name}_SPEC.original.csv"
    if not source.exists():
        return None
    original = pd.read_csv(source, comment="#")
    temps = _temporary_rows(original)
    before = tuple(original.loc[temps, "Expression"])
    after = spec.attrs["temporary_definitions"]
    if before != after:
        for old, new in zip_longest(before, after):
            if old != new:
                target = (old or new).split("@", 1)[0].strip()
                raise ValueError(
                    f"{name}: temporary variable {target!r} changed "
                    f"({old!r} to {new!r}). Estimation cannot reevaluate temporary "
                    "assignments. Restore the original definition or regenerate "
                    "the estimation data bundle with the revised specification."
                )

    if strip_apostrophes and "Label" in original:
        original = remove_apostrophes(original, ["Label"])
    spec.attrs["original_historical"] = _historical_bindings(original, temps)
    if "Label" not in original:
        spec.attrs["original_unlabeled"] = tuple(original.loc[~temps, "Expression"])
        return None
    return {
        str(label).strip(): expression
        for label, expression in original.loc[~temps, ["Label", "Expression"]]
        .dropna()
        .itertuples(index=False)
    }


def temporary_columns(directory, name):
    """Read optional aliases for temporaries that share a name with an EDB field."""
    path = Path(directory) / f"{name}_temporary_columns.yaml"
    if not path.exists():
        return {}
    aliases = yaml.safe_load(path.read_text())
    if not isinstance(aliases, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in aliases.items()
    ):
        raise ValueError(f"Invalid temporary column mapping in {path}")
    return aliases


def resolve_expression(
    label, expression, columns, constants, stored_expressions, aliases=None, *, spec
):
    """Reuse a stored term only if its definition and temporary bindings match."""
    key = expression if spec.attrs.get("unlabeled") else label
    historical = spec.attrs.get("historical", {}).get(key, {})
    original = spec.attrs.get("original_historical")
    cached = spec.attrs.get("cache_labels", {}).get(label, label)
    original_key = expression if spec.attrs.get("unlabeled") else cached
    moved = original is not None and original.get(original_key, {}) != historical
    if (
        not moved
        and cached in columns
        and (stored_expressions is None or stored_expressions.get(cached) == expression)
    ):
        return cached
    if historical:
        raise ValueError(
            f"Cannot evaluate {label!r} ({expression}): the EDB only stores the "
            f"final binding of {', '.join(historical)}. This row precedes a later "
            "assignment. Restore the cached term or regenerate the bundle."
        )
    return _translate_expression(expression, label, columns, constants, aliases)


def _parse_utility_expression(source):
    """Preserve the simulation's choice of Python or pandas precedence."""
    if source.startswith("@"):
        return ast.parse(source[1:].strip(), mode="eval")

    # Like pandas.eval, give & and | the precedence of and and or. Tokenize
    # first so quoted column names and string literals remain untouched.
    # Sharrow's compiled engine ignores its pandas parser option.
    operators = {"&": "and", "|": "or"}
    tokens = tokenize.generate_tokens(StringIO(source).readline)
    normalized = tokenize.untokenize(
        (tokenize.NAME, operators[token.string])
        if token.type == tokenize.OP and token.string in operators
        else (token.type, token.string)
        for token in tokens
    )
    tree = ast.parse(normalized, mode="eval")

    class ElementwiseOperators(ast.NodeTransformer):
        def visit_BoolOp(self, node):
            # Restore elementwise operators after grouping. ast.unparse
            # will insert the parentheses required by Python precedence.
            op = ast.BitAnd if isinstance(node.op, ast.And) else ast.BitOr
            result = self.visit(node.values[0])
            for value in node.values[1:]:
                result = ast.BinOp(result, op(), self.visit(value))
            return result

    return ElementwiseOperators().visit(tree)


def _translate_expression(
    expression, label, columns, constants=None, aliases=None, *, column_prefix=""
):
    """Translate an uncached ActivitySim term to a Larch data expression."""
    source = expression.strip()
    context = f"Cannot evaluate {label!r} ({expression})"
    try:
        tree = _parse_utility_expression(source)
    except (SyntaxError, tokenize.TokenError) as err:
        raise ValueError(f"{context}: {err.args[0]}") from err

    # Function names belong to Sharrow. Their arguments, including method
    # receivers such as _DIST in _DIST.clip(...), still need translation.
    functions = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}

    def column(name):
        if name not in columns:
            raise NameError(
                f"{context}: {name!r} is missing from the estimation data bundle"
            )
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"{context}: unsupported column name {name!r}")
        # CDAP stores each person's fields under a distinct prefix. Apply
        # it only to resolved fields, never to constants or string literals.
        return ast.Name(id=column_prefix + name, ctx=ast.Load())

    def guard_missing(test, operands, missing_result):
        # Sharrow compiles comparisons with fastmath. On x86 a NaN can
        # compare equal to a literal, including inside tuple membership.
        # Sharrow lowers .isna() to a helper compiled without fastmath.
        # Guard each comparison separately so other terms in an OR still run.
        for operand in operands:
            if not isinstance(operand, ast.Constant):
                missing = ast.Call(ast.Attribute(operand, "isna", ast.Load()), [], [])
                test = ast.IfExp(missing, ast.Constant(missing_result), test)
            # LLVM can fold away isna(x + 1) under fastmath. Also test
            # inputs of arithmetic that propagates NaN. Do not descend
            # into arbitrary expressions such as x ** 0 or np.where.
            if isinstance(operand, ast.BinOp) and isinstance(
                operand.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
            ):
                test = guard_missing(
                    test, (operand.left, operand.right), missing_result
                )
            elif isinstance(operand, ast.UnaryOp) and isinstance(
                operand.op, (ast.UAdd, ast.USub)
            ):
                test = guard_missing(test, (operand.operand,), missing_result)
        return test

    class Translator(ast.NodeTransformer):
        def visit_Compare(self, node):
            # pandas.eval treats equality with a list or tuple as Series.isin.
            # Python-prefixed comparisons can instead be positional, which a
            # scalar Sharrow expression cannot reproduce.
            collections = (ast.List, ast.Tuple)
            if not any(
                isinstance(x, collections) for x in [node.left, *node.comparators]
            ):
                test = self.generic_visit(node)
                # In a chain each link has its own missing-value rule.
                # For example, both comparisons in 1 != x != 2 are true
                # when x is NaN. Keep literal string comparisons unchanged.
                left = test.left
                result = None
                for op, right in zip(test.ops, test.comparators):
                    pair = ast.Compare(left, [op], [right])
                    if isinstance(
                        op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
                    ) and not any(
                        isinstance(x, ast.Constant) and isinstance(x.value, str)
                        for x in (left, right)
                    ):
                        pair = guard_missing(
                            pair, [left, right], isinstance(op, ast.NotEq)
                        )
                    result = (
                        pair
                        if result is None
                        else ast.BinOp(result, ast.BitAnd(), pair)
                    )
                    left = right
                return result
            if len(node.ops) != 1 or source.startswith("@"):
                raise ValueError(
                    f"{context}: unsupported chained or Python collection comparison. "
                    "Precompute the result or use a pandas membership expression."
                )
            op = node.ops[0]
            field, items = node.left, node.comparators[0]
            if isinstance(field, collections) and isinstance(op, (ast.Eq, ast.NotEq)):
                field, items = items, field
            if (
                not isinstance(items, collections)
                or isinstance(field, collections)
                or not isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn))
            ):
                raise ValueError(f"{context}: unsupported collection comparison")

            # Numba needs homogeneous tuples. Group mixed numeric literals
            # without rounding large integers through a float conversion.
            groups = {}
            for item in items.elts:
                try:
                    value = ast.literal_eval(item)
                except (ValueError, TypeError):
                    value = None
                if not isinstance(value, (bool, int, float, str)):
                    raise ValueError(
                        f"{context}: expected a collection of literal scalars"
                    )
                groups.setdefault(type(value), []).append(item)
            field = self.visit(field)
            negate = isinstance(op, (ast.NotEq, ast.NotIn))
            tests = [
                ast.Compare(
                    field,
                    [ast.NotIn() if negate else ast.In()],
                    [ast.Tuple(group, ast.Load())],
                )
                for group in groups.values() or [[]]
            ]
            result = tests[0]
            for test in tests[1:]:
                result = ast.BinOp(
                    result, ast.BitAnd() if negate else ast.BitOr(), test
                )
            return guard_missing(result, [field], negate)

        def visit_Call(self, node):
            if not isinstance(node.func, ast.Attribute):
                return self.generic_visit(node)
            if node.func.attr in {"fillna", "map", "groupby", "rolling", "shift"}:
                raise ValueError(
                    f"{context}: unsupported pandas method {node.func.attr!r}. "
                    "Precompute the input in the estimation data bundle."
                )
            if node.func.attr != "astype":
                return self.generic_visit(node)

            # Sharrow evaluates one scalar at a time. Translate the dtype before
            # visiting names so int and float aren't mistaken for EDB columns.
            if len(node.args) == 1 and not node.keywords:
                dtype = node.args[0]
            elif (
                not node.args
                and len(node.keywords) == 1
                and node.keywords[0].arg == "dtype"
            ):
                dtype = node.keywords[0].value
            else:
                raise ValueError(f"{context}: astype requires a single numeric dtype")
            name = ast.unparse(dtype)
            if isinstance(dtype, ast.Constant) and isinstance(dtype.value, str):
                name = dtype.value
            elif name.startswith("np."):
                name = name[3:]
            name = {"int": "int64", "float": "float64", "bool": "bool_"}.get(name, name)
            if name not in {
                "int8",
                "int16",
                "int32",
                "int64",
                "uint8",
                "uint16",
                "uint32",
                "uint64",
                "float32",
                "float64",
                "bool_",
            }:
                raise ValueError(f"{context}: unsupported astype dtype {name!r}")
            return ast.Call(
                func=ast.Attribute(ast.Name("np", ast.Load()), name, ast.Load()),
                args=[self.visit(node.func.value)],
                keywords=[],
            )

        def visit_Subscript(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "df":
                key = node.slice
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    return column(key.value)
                raise ValueError(f"{context}: df requires a literal column name")
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "df":
                return column(node.attr)
            return self.generic_visit(node)

        def visit_Name(self, node):
            if node in functions or node.id in ("np", "main"):
                return node
            # Only bare temporary names refer to the assignment. An explicit
            # df reference still addresses the original field in the bundle.
            if aliases and node.id in aliases:
                return column(aliases[node.id])
            # Explicit df references above always select a column, even if
            # the model defines a constant with the same name.
            if constants and node.id in constants:
                value = constants[node.id]
                if not isinstance(value, (bool, int, float, str)):
                    raise ValueError(
                        f"{context}: expected a scalar constant for {node.id}"
                    )
                # Parsing the literal preserves precedence for negative
                # constants in powers, e.g. (-2) ** 2.
                return ast.parse(repr(value), mode="eval").body
            return column(node.id)

    return ast.unparse(Translator().visit(tree))


def is_unavailable_parameter(parameter):
    """Match the literal sentinel even when blank CSV cells force float inference."""
    try:
        return Decimal(str(parameter)) == -999
    except InvalidOperation:
        # A symbolic coefficient remains a parameter even if its value is -999.
        return False


def unavailable_alternatives(dataset, terms):
    """Exclude unsampled alternatives and positive prohibitive utility terms."""
    tree = dataset.dc.as_tree()
    unavailable = dataset["_avail_"] != 1
    for term in terms:
        # Resolve the entire expression before testing its sign. Appending
        # "> 0" to "distance == 0" would create a chained comparison.
        values = tree.get_expr(str(term), dtype="float64")
        unavailable = unavailable | (values > 0)
    return unavailable


def linear_utility_from_spec(
    spec,
    x_col,
    p_col,
    ignore_x=(),
    segment_id=None,
    x_validator=None,
    expr_col=None,
    constants=None,
    stored_expressions=None,
    aliases=None,
):
    """
    Create a linear function from a spec DataFrame.

    Parameters
    ----------
    spec : pandas.DataFrame
        A spec for an ActivitySim model.
    x_col: str
        The name of the columns in spec representing the data.
    p_col: str or dict
        The name of the columns in spec representing the parameters.
        Give as a string for a single column, or as a dict to
        have segments on multiple columns. If given as a dict,
        the keys give the names of the columns to use, and the
        values give the identifiers that will need to match the
        loaded `segment_id` value.
    ignore_x : Collection, optional
        Labels in the spec file to ignore.  Typically this
        includes variables that are pre-processed by ActivitySim
        and therefore don't need to be made available in Larch.
    segment_id : str, optional
        The CHOOSER_SEGMENT_COLUMN_NAME identified for ActivitySim.
        This value is ignored if `p_col` is a string, and required
        if `p_col` is a dict.
    x_validator : Container, optional
        A container of valid values for the x_col.  If given, the
        x_col values will be used if they are `in` the x_validator,
        otherwise the value from `expr_col` will be used.
    expr_col : str, optional
        The name of the column to use when the x_col value is not
        in the x_validator.
    constants : Mapping, optional
        Scalar model constants available to new expressions.
    stored_expressions : Mapping, optional
        Original expression text by label, when recorded by the EDB writer.
    aliases : Mapping, optional
        Stored column names for colliding temporary assignments.

    Returns
    -------
    LinearFunction_C
    """
    if isinstance(p_col, dict):
        if segment_id is None:
            raise ValueError("segment_id must be given if p_col is a dict")
        partial_utility = {}
        for seg_p_col, segval in p_col.items():
            partial_utility[seg_p_col] = linear_utility_from_spec(
                spec,
                x_col,
                seg_p_col,
                ignore_x,
                x_validator=x_validator,
                expr_col=expr_col,
                constants=constants,
                stored_expressions=stored_expressions,
                aliases=aliases,
            ) * X(f"{segment_id}=={str_repr(segval)}")
        return sum(partial_utility.values())
    parts = []
    for i in spec.index:
        _x = spec.loc[i, x_col]
        try:
            _x = _x.strip()
        except AttributeError:
            if np.isnan(_x):
                _x = None
            else:
                raise

        _p = spec.loc[i, p_col]
        if _x is not None and (_x not in ignore_x) and not pd.isna(_p):
            if x_validator is not None:
                _x = resolve_expression(
                    _x,
                    spec.loc[i, expr_col],
                    x_validator,
                    constants,
                    stored_expressions,
                    aliases,
                    spec=spec,
                )

            # process coefficients when they are multiples instead of raw names
            if isinstance(_p, str) and "*" in _p:
                _p_star = [i.strip() for i in _p.split("*")]
                if len(_p_star) == 2:
                    try:
                        _p0 = float(_p_star[0])
                    except ValueError:
                        # first term not a number, maybe the second is
                        try:
                            _p1 = float(_p_star[1])
                        except ValueError:
                            # second term also not a number, it's just a star in a name
                            _P = P(_p)
                        else:
                            # second term is a number, use the multiplier
                            _P = P(_p_star[0]) * _p1
                    else:
                        # first term is a number, ensure the second is not
                        try:
                            _p1 = float(_p_star[1])
                        except ValueError:
                            # second term is not a number, use the multiplier
                            _P = P(_p_star[1]) * _p0
                        else:
                            # both terms are numbers, not allowed
                            raise ValueError(f"parameter is just {_p}, I need a name")
                else:
                    # not handling triple-multiple terms (or worse)
                    _P = P(_p)
            else:
                _P = P(_p)
            parts.append(_P * X(_x))
    return sum(parts)


def dict_of_linear_utility_from_spec(
    spec,
    x_col,
    p_col,
    ignore_x=(),
    x_validator=None,
    expr_col=None,
    constants=None,
    stored_expressions=None,
):
    """
    Create a linear function from a spec DataFrame.

    Parameters
    ----------
    spec : pandas.DataFrame
        A spec for an ActivitySim model.
    x_col: str
        The name of the columns in spec representing the data.
    p_col: dict
        The name of the columns in spec representing the parameters.
        The keys give the names of the columns to use, and the
        values will become the keys of the output dictionary.
    ignore_x : Collection, optional
        Labels in the spec file to ignore.  Typically this
        includes variables that are pre-processed by ActivitySim
        and therefore don't need to be made available in Larch.
    segment_id : str, optional
        The CHOOSER_SEGMENT_COLUMN_NAME identified for ActivitySim.
        This value is ignored if `p_col` is a string, and required
        if `p_col` is a dict.
    x_validator : Container, optional
        A container of valid values for the x_col.  If given, the
        x_col values will be used if they are `in` the x_validator,
        otherwise the value from `expr_col` will be used.
    expr_col : str, optional
        The name of the column to use when the x_col value is not
        in the x_validator.
    constants : Mapping, optional
        Scalar model constants available to new expressions.
    stored_expressions : Mapping, optional
        Original expression text by label, when recorded by the EDB writer.

    Returns
    -------
    dict
    """
    utils = {}
    for altname, altcode in p_col.items():
        utils[altcode] = linear_utility_from_spec(
            spec,
            x_col,
            altname,
            ignore_x=ignore_x,
            x_validator=x_validator,
            expr_col=expr_col,
            constants=constants,
            stored_expressions=stored_expressions,
        )
    return utils


def explicit_value_parameters_from_spec(spec, p_col, model):
    """
    Define and lock parameters given as fixed values in the spec.

    Parameters
    ----------
    spec : pandas.DataFrame
        A spec for an ActivitySim model.
    p_col : str or dict
        The name of the columns in spec representing the parameters.
        Give as a string for a single column, or as a dict to
        have segments on multiple columns. If given as a dict,
        the keys give the names of the columns to use, and the
        values give the identifiers that will need to match the
        loaded `segment_id` value.  Only the keys are used in this
        function.
    model : larch.Model
        The model to insert fixed value parameters.

    Returns
    -------

    """
    if isinstance(p_col, dict):
        for p_col_ in p_col:
            explicit_value_parameters_from_spec(spec, p_col_, model)
    else:
        for i in spec.itertuples():
            try:
                j = float(getattr(i, p_col))
            except Exception:
                pass
            else:
                model.set_value(
                    getattr(i, p_col),
                    value=j,
                    holdfast=True,
                )


def explicit_value_parameters(model):
    """
    Define and lock parameters given as fixed values.

    Parameters
    ----------
    model : larch.Model
        The model to insert fixed value parameters.

    Returns
    -------

    """
    for i in model.pf.index:
        try:
            j = float(i)
        except Exception:
            pass
        else:
            model.lock_value(i, value=j)


def apply_coefficients(coefficients, model, minimum=None, maximum=None):
    """
    Read the coefficients CSV file to a DataFrame and set model parameters.

    Parameters
    ----------
    coefficients : pandas.DataFrame
        The coefficients table in the ActivitySim data bundle
        for this model.
    model : Model
        Apply coefficient values and constraints to this model.

    """
    if isinstance(model, dict):
        for m in model.values():
            apply_coefficients(coefficients, m)
    else:
        assert isinstance(coefficients, pd.DataFrame)
        assert "value" in coefficients.columns
        if "constrain" not in coefficients.columns:
            import warnings

            warnings.warn(
                "coefficient dataframe missing 'constrain' column, setting all to 'F'"
            )
            coefficients["constrain"] = "F"
        assert coefficients.index.name == "coefficient_name"
        # assert isinstance(model, AbstractChoiceModel)
        explicit_value_parameters(model)
        for i in coefficients.itertuples():
            if i.Index in model.pnames:
                holdfast = i.constrain == "T"
                if holdfast:
                    model.lock_value(i.Index, value=i.value)
                else:
                    model.set_value(
                        i.Index,
                        value=i.value,
                        initvalue=i.value,
                        holdfast=holdfast,
                        minimum=minimum,
                        maximum=maximum,
                    )


def apply_coef_template(linear_utility, template_col, condition=None):
    """
    Apply a coefficient template over a linear utility function.

    Parameters
    ----------
    linear_utility : LinearFunction_C
    template_col : Mapping
    condition : any

    Returns
    -------
    LinearFunction_C
    """
    result = sum(
        P("*".join(template_col.get(ip, ip) for ip in i.param.split("*")))
        * i.data
        * i.scale
        for i in linear_utility
    )
    if condition is not None:
        result = result * condition
    return result


def construct_nesting_tree(alternatives, nesting_settings):
    """
    Construct a NestingTree from ActivitySim settings.

    Parameters
    ----------
    alternatives : Mapping or Sequence
        If given as a Mapping (dict), the keys are the alternative names
        as strings, and the values are alternative code numbers to use
        in larch.  If given as a Sequence, the values are the alternative
        names, and unique sequential codes will be created starting from 1.
    nesting_settings : Mapping
        The 'NESTS' section of the ActivitySim config file.

    Returns
    -------
    NestingTree
    """
    if not isinstance(alternatives, Mapping):
        alt_names = list(alternatives)
        alt_codes = np.arange(1, len(alt_names) + 1)
        alternatives = dict(zip(alt_names, alt_codes))

    tree = NestingTree()
    nest_names_to_codes = alternatives.copy()
    nest_names_to_codes["root"] = 0
    for alt_name, alt_code in alternatives.items():
        tree.add_node(alt_code, name=alt_name)

    def make_nest(cfg, parent_code=0):
        nonlocal nest_names_to_codes
        if cfg["name"] != "root":
            if cfg["name"] not in nest_names_to_codes:
                n = tree.new_node(
                    name=cfg["name"],
                    parameter=str(cfg["coefficient"]),
                    parent=parent_code,
                )
                nest_names_to_codes[cfg["name"]] = n
            else:
                tree.add_edge(parent_code, nest_names_to_codes[cfg["name"]])
        for a in cfg["alternatives"]:
            if isinstance(a, str):
                tree.add_edge(nest_names_to_codes[cfg["name"]], nest_names_to_codes[a])
            else:
                make_nest(a, parent_code=nest_names_to_codes[cfg["name"]])

    if nesting_settings:
        make_nest(nesting_settings)

    return tree


def remove_apostrophes(df, from_columns=None):
    """
    Remove apostrophes from columns names and from data in given columns.

    Also strips leading and trailing whitespace.

    This function operates in-place on DataFrames.

    Parameters
    ----------
    df : pandas.DataFrame
    from_columns : Collection, optional

    Returns
    -------
    pandas.DataFrame
    """
    df.columns = df.columns.str.replace("'", "")
    df.columns = df.columns.str.strip()
    if from_columns:
        for c in from_columns:
            df[c] = df[c].str.replace("'", "")
    return df


def clean_values(
    values,
    choice_col="override_choice",
    alt_names_to_codes=None,
    choice_code="override_choice_code",
):
    """

    Parameters
    ----------
    values : pd.DataFrame
    alt_names : Collection
    override_choice : str
        The columns of `values` containing the observed choices.
    alt_names_to_codes : Mapping, optional
        If the `override_choice` column contains alternative names,
        use this mapping to convert the names into alternative code
        numbers.
    choice_code : str, default 'override_choice_code'
        The name of the observed choice code number column that will
        be added to `values`.

    Returns
    -------
    pd.DataFrame
    """
    values = remove_apostrophes(values)
    values.fillna(0, inplace=True)
    # Retain only choosers with valid observed choice
    values = values[values[choice_col].isin(list(alt_names_to_codes.keys()))]
    # Convert choices to code numbers
    if alt_names_to_codes is not None:
        values[choice_code] = values[choice_col].map(dict(alt_names_to_codes))
    else:
        values[choice_code] = values[choice_col]
    return values


def update_coefficients(
    model, data, result_dir=Path("."), output_file=None, relabel_coef=None
):
    if isinstance(data, pd.DataFrame):
        coefficients = data.copy()
    else:
        coefficients = data.coefficients.copy()
    if relabel_coef is not None and len(relabel_coef):
        for j in coefficients.index:
            if j in model.pf.index:
                coefficients.loc[j, "value"] = model.pf.loc[j, "value"]
            else:
                j_ = relabel_coef.get(j, None)
                if j_ is not None and j_ in model.pf.index:
                    coefficients.loc[j, "value"] = model.pf.loc[j_, "value"]
    else:
        est_names = [j for j in coefficients.index if j in model.pf.index]
        coefficients.loc[est_names, "value"] = model.pf.loc[est_names, "value"]
    if output_file is not None:
        os.makedirs(result_dir, exist_ok=True)
        coefficients.reset_index().to_csv(
            result_dir / output_file,
            index=False,
        )
    return coefficients

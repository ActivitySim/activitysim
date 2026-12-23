"""CDAP individual utilities must agree with ActivitySim before and after prefixing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from activitysim.core.fast_eval import fast_eval
from activitysim.estimation.larch.cdap import (
    cdap_base_utility_by_person,
    generate_alternatives,
)

lx = pytest.importorskip("larch")


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize(
    "expression",
    [
        "age == [21, 40, 64]",
        "age >= 21 & age < 65",
        "@(df['age'].astype(int) >= 21) & (df.age < 65)",
    ],
)
def test_cdap_person_expression(size, expression):
    alts = generate_alternatives(size)
    spec = pd.DataFrame(dict(Expression=[expression], M=["coef"], N=[None], H=[None]))
    ages = np.array([18, 21, 64, 65, 40])
    people = {"age": ages} if size == 1 else {"p1_age": ages, "p2_age": ages[::-1]}
    data = lx.Dataset.construct.from_idco(
        pd.DataFrame(people, index=pd.Index(range(len(ages)), name="hh")),
        alts={v: k for k, v in alts.items()},
    )
    model = lx.Model(datatree=data.dc.as_tree())
    cdap_base_utility_by_person(model, size, spec, alts, ["age"])
    for pattern, number in alts.items():
        terms = list(model.utility_co[number])
        assert len(terms) == pattern.count("M")
        for pos, term in zip([i for i, a in enumerate(pattern) if a == "M"], terms):
            values = data.dc.as_tree().get_expr(str(term.data)).values[:, number - 1]
            source = list(people.values())[pos]
            expected = fast_eval(pd.DataFrame({"age": source}), "age >= 21 & age < 65")
            np.testing.assert_array_equal(values, expected)

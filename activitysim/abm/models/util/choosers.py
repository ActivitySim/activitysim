# ActivitySim
# See full license in LICENSE.txt.
from __future__ import annotations

import pandas as pd


def merge_tours_with_persons(
    tours, persons_merged, chooser_id_column="person_id", *, how="left"
):
    """Keep one household_id so failed tour choices can be traced to a household."""
    if "household_id" in tours.columns:
        persons_merged = persons_merged.drop(columns="household_id", errors="ignore")
    return pd.merge(
        tours, persons_merged, left_on=chooser_id_column, right_index=True, how=how
    )

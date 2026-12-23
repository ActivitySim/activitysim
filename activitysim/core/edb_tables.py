"""Format selection and publication of generated estimation observations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_FORMATS = (".csv", ".parquet", ".pkl")
_OBSERVATIONS = ("_choosers_combined", "_alternatives_combined", "_values_combined")


def observation_path(filename):
    """Require a single generation, even when the requested extension exists."""
    path = Path(filename)
    candidates = [path.with_suffix(ext) for ext in _FORMATS]
    if path not in candidates:
        candidates.append(path)
    existing = [p for p in candidates if p.is_file()]
    if len(existing) > 1:
        raise ValueError(
            f"Ambiguous estimation observations in {path.parent}: "
            f"{', '.join(p.name for p in existing)}. "
            "Keep only the intended format or regenerate in a clean directory."
        )
    return existing[0] if existing else path


def read_observations(filename, **csv_options):
    """Load trusted ActivitySim observation tables with their ID columns intact."""
    path = observation_path(filename)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".pkl":
        return pd.read_pickle(path)
    return pd.read_csv(path, **csv_options)


def publish_tables(source, target, backup, obsolete=()):
    """Replace staged files and retire obsolete formats in one rollback scope."""
    obsolete = set(obsolete)
    files = {
        target / path.relative_to(source): path
        for path in source.rglob("*")
        if path.is_file()
    }
    for path in files:
        # Editable inputs and unrelated files must never be retired by stem.
        if path.suffix in _FORMATS and path.stem.endswith(_OBSERVATIONS):
            for ext in _FORMATS:
                other = path.with_suffix(ext)
                if other == path:
                    continue
                if other in files:
                    raise ValueError(f"Conflicting staged formats for {path.stem}")
                if other.is_file():
                    obsolete.add(other)

    # Keep backups on the same filesystem until all renames succeed.
    saved = {}
    published = []
    try:
        for path in obsolete.union(files):
            if path.is_file():
                old = backup / path.relative_to(target)
                old.parent.mkdir(parents=True, exist_ok=True)
                path.replace(old)
                saved[path] = old
        for path, new in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            new.replace(path)
            published.append(path)
    except BaseException:
        for path in published:
            path.unlink()
        for path, old in saved.items():
            old.replace(path)
        raise

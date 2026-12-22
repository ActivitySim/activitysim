"""Content-based validation for trusted local EDB conversion caches."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

_KEY = "activitysim_conversion"


def source_key(path):
    """Fingerprint observations independently of editable specification files."""
    with path.open("rb") as source:
        return f"{path.suffix}:{hashlib.file_digest(source, 'sha256').hexdigest()}"


def read_cache(path, key):
    """Treat unversioned or incomplete conversions as misses."""
    if key is None or not path.is_file():
        return None
    try:
        frame = pd.read_feather(path) if path.suffix == ".fea" else pd.read_pickle(path)
    except (
        EOFError,
        OSError,
        ValueError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
    ):
        return None
    if isinstance(frame, pd.DataFrame) and frame.attrs.pop(_KEY, None) == key:
        return frame
    return None


def write_cache(path, frame, key):
    """Publish data and provenance together, leaving the in-memory frame alone."""
    if key is None:
        return
    cached = frame.copy(deep=False)
    cached.attrs[_KEY] = key
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        if path.suffix == ".fea":
            cached.to_feather(staged)
        else:
            cached.to_pickle(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)

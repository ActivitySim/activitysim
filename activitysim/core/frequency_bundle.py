"""Publish non-mandatory tour frequency EDBs across process-layout changes."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .edb_tables import observation_path, publish_tables

BUNDLE = "non_mandatory_tour_frequency"


_SEGMENTS = "active_segments.json"


def active_segments(root):
    """Return the published segment names, or None for a legacy bundle."""
    path = root / _SEGMENTS
    if not path.is_file():
        return None
    names = json.loads(path.read_text())
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f"Invalid frequency segment list in {path}")
    return set(names)


@contextmanager
def stage_frequency_bundle(directory):
    """Keep the previous generation readable until every segment succeeds."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary)
        yield staging
        if (staging / BUNDLE).exists():
            _publish(staging / BUNDLE, root / BUNDLE)


def _superseded_inputs(source, target):
    """Only retire verified shared inputs when switching to segments or vice versa."""
    spec = f"{BUNDLE}_SPEC.csv"
    shared = (source / spec).exists()
    incoming = [source] if shared else [p.parent for p in source.glob(f"*/{spec}")]
    if not incoming:
        raise ValueError(f"No generated {spec} in {source}")

    # With both layouts already present, even the files at the incoming
    # paths may be stale edited copies. Do not overwrite either generation.
    if (target / spec).is_file() and any(target.glob(f"*/{spec}")):
        raise ValueError(
            f"Ambiguous shared and segmented {spec} in {target}. "
            "Save any edits and regenerate in a clean directory."
        )

    obsolete = set()
    # Never follow an unrelated directory or symlink to remove old inputs.
    # Unrecognized copies must be resolved by the modeler.
    folders = [p for p in target.glob("*") if p.is_dir()] if shared else [target]
    for folder in folders:
        # A segment can stay empty for several runs before switching to
        # shared inputs. Its last published observation pair identifies it
        # even when it has already left the active list.
        known = (
            not shared
            or (source / folder.name).is_dir()
            or all(
                observation_path(folder / f"{BUNDLE}_{kind}_combined.csv").is_file()
                for kind in ("choosers", "alternatives")
            )
        )
        for suffix in (
            "SPEC.csv",
            "SPEC.original.csv",
            "SPEC.parquet",
            "model_settings.yaml",
            "inherited_model_settings.yaml",
            "alternatives.csv",
            "alternatives.parquet",
        ):
            path = folder / f"{BUNDLE}_{suffix}"
            if not path.is_file():
                continue
            # A snapshot proves the editable spec was untouched even if
            # the simulation configuration has changed since the last run.
            if suffix in ("SPEC.csv", "SPEC.original.csv"):
                editable = folder / spec
                snapshot = editable.with_suffix(".original.csv")
                clean = (
                    editable.is_file()
                    and snapshot.is_file()
                    and editable.read_bytes() == snapshot.read_bytes()
                )
            else:
                # No snapshot for settings or alternatives. Require an exact
                # match against all incoming copies before retiring a file.
                clean = all(
                    (d / path.name).is_file()
                    and (d / path.name).read_bytes() == path.read_bytes()
                    for d in incoming
                )
            if folder.is_symlink() or not known:
                clean = False
            if not clean:
                raise ValueError(
                    f"Cannot verify unmodified estimation input {path}. "
                    "Save any edits and regenerate in a clean directory."
                )
            obsolete.add(path)
    return obsolete


def _publish(source, target):
    """Validate the whole transition before replacing any observations or inputs."""
    obsolete = _superseded_inputs(source, target)
    switching = bool(obsolete)
    # Mappings belong to the observations in each segment in both layouts.
    for segment in source.iterdir():
        if segment.is_dir():
            mapping = target / segment.name / f"{BUNDLE}_temporary_columns.yaml"
            incoming = segment / mapping.name
            if (
                switching
                and mapping.is_file()
                and (
                    not incoming.is_file()
                    or mapping.read_bytes() != incoming.read_bytes()
                )
            ):
                raise ValueError(
                    f"Cannot verify unmodified mapping {mapping}. Save any edits and regenerate in a clean directory."
                )
            if not incoming.is_file() and mapping.exists():
                obsolete.add(mapping)

    # Empty segments produce no directory. Keep any prior files for the
    # modeler, but publish membership atomically with the new observations.
    names = sorted(p.name for p in source.iterdir() if p.is_dir())
    (source / _SEGMENTS).write_text(json.dumps(names) + "\n")
    publish_tables(source, target, source.parent / "previous", obsolete)

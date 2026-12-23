import csv
from pathlib import Path


def load_owner_mapping(path: str | None) -> dict[str, str]:
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8", newline="") as mapping_file:
        reader = csv.DictReader(mapping_file)
        if reader.fieldnames != ["source_sub", "target_sub"]:
            raise ValueError("Owner mapping CSV must have source_sub,target_sub columns")
        mapping = {}
        for row in reader:
            source = (row["source_sub"] or "").strip()
            target = (row["target_sub"] or "").strip()
            if not source or not target or source in mapping:
                raise ValueError("Owner mapping CSV has an empty or duplicate source_sub")
            mapping[source] = target
    return mapping


def map_owner(
    owner_id: str | None,
    owner_mapping: dict[str, str],
    require_mapping: bool,
) -> str | None:
    if owner_id is None:
        return None
    if owner_id in owner_mapping:
        return owner_mapping[owner_id]
    if require_mapping:
        raise ValueError(
            "An owner is missing from the Entra ID mapping CSV; migration stopped safely"
        )
    return owner_id

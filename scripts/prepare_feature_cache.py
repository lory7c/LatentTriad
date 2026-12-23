"""Organize single-prefill shards for the method's cached training interface."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

GLOBAL = ("declaration", "operation", "response", "label", "layer_indices")
LOCAL = ("description_atoms_ragged", "operation_atoms_ragged", "description_offsets",
         "operation_offsets", "boundary", "label", "layer_indices")


def prepare(extracted, output):
    extracted, output = Path(extracted), Path(output)
    shards = sorted(extracted.glob("shard_*_of_*"))
    if not shards:
        raise ValueError("No extraction shards found")
    if output.exists():
        raise FileExistsError(output)
    seen = set()
    for shard in shards:
        rows = [json.loads(line) for line in (shard / "metadata.jsonl").read_text().splitlines() if line.strip()]
        ids = [str(row["sample_id"]) for row in rows]
        if not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Empty or duplicate extraction identities")
        seen.update(ids)
        with np.load(shard / "features.npz", allow_pickle=False) as data:
            missing = (set(GLOBAL) | set(LOCAL)) - set(data.files)
            if missing:
                raise ValueError(f"Missing {sorted(missing)}; use the bundled extractor with --ragged-atom-storage")
            labels = np.array([row["label"] for row in rows])
            if not np.array_equal(data["label"], labels):
                raise ValueError("Extraction metadata/array labels differ")
    for shard in shards:
        with np.load(shard / "features.npz", allow_pickle=False) as data:
            for stage, keys in (("global_routeguard", GLOBAL), ("hierarchical_v2", LOCAL)):
                destination = output / stage / shard.name
                destination.mkdir(parents=True)
                np.savez_compressed(destination / "features.npz", **{key: data[key] for key in keys})
                shutil.copyfile(shard / "metadata.jsonl", destination / "metadata.jsonl")
    print(f"Prepared {len(shards)} shards and {len(seen)} samples; no model forward pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.extracted, args.output)

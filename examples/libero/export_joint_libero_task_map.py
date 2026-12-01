"""Export exact LIBERO task prompts for joint-augmented HDF5 files.

Run with the Python environment that has LIBERO installed (e.g. openvla).
The output JSON can be passed to joint_to_lerobot.py --task-map-json.
No HDF5 content is modified.
"""

import argparse
import json
from pathlib import Path

from libero.libero import benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite-dir",
        action="append",
        required=True,
        metavar="SUITE=DIR",
        help="Repeat for each suite, e.g. libero_spatial=/path/to/libero_spatial_joint_128",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new filename")

    benchmark_dict = benchmark.get_benchmark_dict()
    mapping: dict[str, str] = {}
    directory_names: set[str] = set()
    for entry in args.suite_dir:
        if "=" not in entry:
            parser.error(f"Expected SUITE=DIR, got {entry!r}")
        suite_name, raw_dir = entry.split("=", 1)
        if suite_name not in benchmark_dict:
            parser.error(f"Unknown LIBERO suite: {suite_name}")
        directory = Path(raw_dir).resolve()
        if not directory.is_dir():
            parser.error(f"Not a directory: {directory}")
        if directory.name in directory_names:
            parser.error(f"Duplicate directory name: {directory.name}")
        directory_names.add(directory.name)

        suite = benchmark_dict[suite_name]()
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            path = directory / f"{task.name}_demo.hdf5"
            if not path.is_file():
                parser.error(f"Missing benchmark task HDF5: {path}")
            mapping[f"{directory.name}/{path.name}"] = task.language

        actual_names = {p.name for p in directory.glob("*_demo.hdf5")}
        mapped_names = {f"{suite.get_task(i).name}_demo.hdf5" for i in range(suite.n_tasks)}
        if actual_names != mapped_names:
            parser.error(
                f"{suite_name}: unexpected HDF5 files: {sorted(actual_names - mapped_names)}; "
                f"missing: {sorted(mapped_names - actual_names)}"
            )
        print(f"{suite_name}: {suite.n_tasks} tasks, {directory.name}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(mapping)} task prompts to {args.output}")


if __name__ == "__main__":
    main()

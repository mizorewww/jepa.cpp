"""Compare two native CPU or Metal libraries with the same synchronous benchmark."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from latency import digest
from report import SUSTAINED_CALLS, SUSTAINED_ORDER, audit, schedule, sustained_pair


def collect(args):
    revisions, paths = zip(args.before, args.after)
    builds = [Path(p).resolve() for p in paths]
    apple = args.target in ("m3-max-cpu", "m3-max-metal")
    if sys.platform != ("darwin" if apple else "linux"):
        raise ValueError("unexpected host platform")
    shared = {"compiler": args.compiler}
    if not apple:
        cpus = sorted(os.sched_getaffinity(0))
        shared["affinity"] = (f"{cpus[0]}-{cpus[-1]}" if cpus == list(range(cpus[0], cpus[-1] + 1))
                              else ",".join(map(str, cpus)))
    library = "libjepa.dylib" if apple else "libjepa.so"
    hashes = [digest(p / library) for p in builds]
    if hashes[0] == hashes[1]:
        raise ValueError("identical scorer libraries")
    executable = digest(builds[0] / "jepa-bench")
    if digest(builds[1] / "jepa-bench") != executable:
        raise ValueError("benchmark executables differ")
    shared["executable_sha256"] = executable
    records = [dict(revision=r, libjepa_sha256=h, series=[]) for r, h in zip(revisions, hashes)]
    extended = []
    counters = [[], []]
    phases = ["short", "sustained"]
    if args.team_cycles:
        phases.append("cycles")
    for phase in phases:
        sustained = phase == "sustained"
        for index, i in enumerate(SUSTAINED_ORDER):
            cmd = [sys.executable, Path(__file__).with_name("latency.py"), args.target,
                   builds[i], args.model, args.reference, "--mode", "specialized",
                   "--revision", revisions[i]]
            if sustained:
                cmd.append("--sustained")
            if phase == "cycles":
                cmd.append("--team-cycles")
            env = os.environ.copy()
            key = "DYLD_LIBRARY_PATH" if apple else "LD_LIBRARY_PATH"
            env[key] = os.pathsep.join(filter(None, [str(builds[i]), env.get(key)]))
            row = json.loads(subprocess.check_output(cmd, text=True, env=env))
            audit(row, sustained=sustained)
            if ("team_user_cycles" in row) != (phase == "cycles"):
                raise ValueError("unexpected CPU counter mode")
            for field in ("executable_sha256", "profile", "target", "platform", "build",
                          "model_sha256", "reference_sha256"):
                value = row.pop(field)
                if shared.setdefault(field, value) != value:
                    raise ValueError(f"scorer comparison changed {field}")
            record = records[i]
            if any(row[k] != record[k] for k in ("revision", "libjepa_sha256")):
                raise ValueError("scorer revision or library changed")
            runs = record["series"]
            if runs and schedule(row) != schedule(runs[0]):
                raise ValueError("scorer dispatch changed")
            print(phase, revisions[i], index, row["median_ms"], row["p95_ms"], flush=True)
            record["target_ms"] = row.pop("target_ms")
            if sustained:
                row.pop("calls_per_process")
                extended.append(dict(row, order=index))
            else:
                row.pop("revision")
                row.pop("libjepa_sha256")
                samples = counters[i] if phase == "cycles" else runs
                samples.append(dict(row, order=index + 1))
    for i, build in enumerate(builds):
        if digest(build / library) != hashes[i] or digest(build / "jepa-bench") != executable:
            raise ValueError("scorer artifacts changed while measuring")
    label = f"{args.target}-{args.name}"
    comparison = dict(shared, calls_per_process=SUSTAINED_CALLS, series=extended)
    sustained_pair(comparison)
    archives = {f"sustained/{label}": comparison}
    for record, cycles in zip(records, counters, strict=True):
        record.update(shared)
        audit(record)
        archives[f"{label}-{record['revision']}"] = record
        if args.team_cycles:
            timed = dict(record, series=cycles)
            audit(timed)
            archives[f"{args.target}-cycles-{args.name}-{record['revision']}"] = timed
    return archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("m3-max-cpu", "m3-max-metal", "zen4-cpu"))
    for field in ("model", "reference", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--team-cycles", action="store_true",
                        help="Repeat short pairs with Linux Zen 4 worker counters after timing")
    for flag in ("--before", "--after"):
        parser.add_argument(flag, nargs=2, required=True, metavar=("REVISION", "BUILD"))
    args = parser.parse_args()
    if args.team_cycles and args.target != "zen4-cpu":
        parser.error("--team-cycles requires zen4-cpu")
    if not re.fullmatch("[a-z0-9-]+", args.name) or any(
        not re.fullmatch("[0-9a-f]{7,40}", r) for r in (args.before[0], args.after[0])
    ) or args.before[0] == args.after[0]:
        parser.error("expected a lowercase experiment name and two distinct git revisions")
    if args.output.exists():
        parser.error("output directory already exists")
    reports = collect(args)
    args.output.mkdir()
    (args.output / "sustained").mkdir()
    for label, record in reports.items():
        (args.output / f"{label}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

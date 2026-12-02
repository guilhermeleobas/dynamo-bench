"""Build site/data.js from runs/*/ (stdlib only; runs in the `site` pixi env).

    pixi run -e site build-site
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "site" / "data.js"

BUCKETS = [
    {"key": "tracing", "label": "Bytecode tracing"},
    {"key": "guard_build", "label": "Guard build"},
    {"key": "restarts", "label": "Restarts"},
    {"key": "other", "label": "Other"},
    # Only non-zero under aot_eager; the site hides it for eager.
    {"key": "aot_autograd", "label": "AOTAutograd"},
]
# The site shows aot_eager only. Eager rows (the November 2026 backfill) stay on disk in runs/
# but are not exported.
BACKENDS = ["aot_eager"]
SITE_BACKEND = "aot_eager"
TIME_METRICS = ["total", "tracing", "guard_build", "restarts", "guard_eval_us"]
COUNT_METRICS = ["graphs", "graph_breaks", "recompiles", "guard_count"]
SUBPHASE_METRICS = ["sub_variable_builder", "sub_fake_wrap", "sub_fake_prop", "sub_fake", "sub_create_proxy"]
SITE_METRICS = [
    "total", "dynamo_total", "tracing", "guard_build", "restarts", "other", "guard_eval_us", *COUNT_METRICS,
    *SUBPHASE_METRICS, "startup_compile_s", "first_rep_total", "guard_types_total",
    "aot_autograd", "aot_cumulative_s", "aot_total", "aot_metadata", "aot_joint_graph", "aot_other",
]


def load_runs() -> list[dict]:
    """vals/status are keyed by backend. Runs from before schema 2 have no `backend` column:
    they were all eager."""
    runs = []
    for d in sorted(p for p in RUNS.glob("*/") if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        vals: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
        if (d / "models.csv").exists():
            with open(d / "models.csv", newline="") as f:
                for r in csv.DictReader(f):
                    b = r.get("backend") or "eager"
                    vals.setdefault(b, {}).setdefault(r["model"], {})[r["metric"]] = (float(r["value"]), float(r["stddev"] or 0))
        status: dict[str, dict[str, str]] = {}
        if (d / "status.csv").exists():
            with open(d / "status.csv", newline="") as f:
                for r in csv.DictReader(f):
                    status.setdefault(r.get("backend") or "eager", {})[r["model"]] = r["status"]
        # Schema 2: meta["backends"] = {backend: {load_avg, reps, run_started_utc, ...}}.
        # Schema 1 (eager only): those fields sit at the top level.
        per = meta.get("backends")
        if not isinstance(per, dict):
            per = {"eager": {k: meta[k] for k in ("run_started_utc", "load_avg", "reps") if k in meta}}
        meta["per_backend"] = per
        meta["backends"] = [b for b in BACKENDS if b in per]
        pref = per[meta["backends"][0]] if meta["backends"] else {}
        for k in ("load_avg", "reps"):
            meta.setdefault(k, pref.get(k))
        runs.append({"meta": meta, "vals": vals, "status": status})
    runs.sort(key=lambda r: r["meta"]["date"])
    return runs


def compute_flags(runs_meta, values):
    """PLAN.md §4: time metrics vs median of previous (up to) 4 runs, >3 sd and >5%; counts on any change."""
    flags = []
    last = len(runs_meta) - 1
    if last < 1:
        return flags
    for model, v in values.items():
        for m in TIME_METRICS + COUNT_METRICS:
            series = v[m]
            cur = series[last]
            prev = [x for x in series[:last] if x is not None][-4:]
            if cur is None or not prev:
                continue
            if m in COUNT_METRICS:
                base = prev[-1]
                hit = cur != base
            else:
                base = statistics.median(prev)
                sd = statistics.pstdev(prev) if len(prev) > 1 else 0.0
                # With a single previous run there is no spread; fall back to the run's own rep stddev.
                if sd == 0.0:
                    sd = v.get(m + "_sd", [0.0] * len(series))[last] or 0.0
                hit = base != 0 and abs(cur - base) > 3 * sd and abs(cur - base) / base > 0.05
            if hit:
                rel = (cur - base) / base if base else 0.0
                flags.append({
                    "model": model,
                    "metric": m,
                    "baseline": base,
                    "current": cur,
                    "rel": round(rel, 4),
                    "direction": "worse" if cur > base else "better",
                    "prev_run": runs_meta[last - 1]["run_id"],
                    "run": runs_meta[last]["run_id"],
                })
    return flags


def main() -> None:
    all_runs = load_runs()
    if not all_runs:
        raise SystemExit(f"no runs found in {RUNS}")
    runs = [r for r in all_runs if SITE_BACKEND in r["vals"] or SITE_BACKEND in r["status"]]
    from dynamo_bench import config

    models = list(config.MODELS) if not runs else [
        m for m in config.MODELS
        if any(m in st for r in runs for st in r["status"].values()) or any(m in v for r in runs for v in r["vals"].values())
    ]
    runs_meta = [r["meta"] for r in runs]
    by_backend: dict[str, dict] = {}
    for backend in BACKENDS:
        values: dict[str, dict[str, list]] = {}
        status: dict[str, list[str]] = {}
        guard_types: dict[str, dict[str, list]] = {}
        for model in models:
            mv = [dict(r["vals"].get(backend, {}).get(model, {})) for r in runs]
            for x in mv:  # runs before dynamo_total existed: Dynamo-only = total - AOTAutograd (0 for eager)
                if "total" in x and "dynamo_total" not in x:
                    x["dynamo_total"] = (x["total"][0] - x.get("aot_autograd", (0.0, 0.0))[0], x["total"][1])
            v: dict[str, list] = {}
            for m in SITE_METRICS:
                v[m] = [x.get(m, (None, None))[0] for x in mv]
                v[m + "_sd"] = [x.get(m, (None, None))[1] for x in mv]
            # AOTAutograd "other" = AOTAutograd - metadata - joint graph, from the exported medians,
            # so the AOT parts add up to AOTAutograd everywhere on the site. (The runner's own
            # aot_other is relative to create_aot_dispatcher_function's time, not AOTAutograd's.)
            # No stddev: it can't be derived from the parts' medians and stddevs alone.
            v["aot_other"] = [
                None if a is None or md is None else max(0.0, a - md - (jg or 0.0))
                for a, md, jg in zip(v["aot_autograd"], v["aot_metadata"], v["aot_joint_graph"])
            ]
            v["aot_other_sd"] = [None] * len(mv)
            values[model] = v
            status[model] = [r["status"].get(backend, {}).get(model, "missing") for r in runs]
            # Guard counts by type. A run without any guard_type rows for a model was recorded
            # before this was measured -> null; a run that has them but lacks one type -> 0.
            per_run = [{k.split(":", 1)[1]: val[0] for k, val in x.items() if k.startswith("guard_type:")} for x in mv]
            types = sorted({t for pr in per_run for t in pr}, key=lambda t: -max(pr.get(t, 0) for pr in per_run))
            if types:
                guard_types[model] = {t: [pr.get(t, 0.0) if pr else None for pr in per_run] for t in types}
        by_backend[backend] = {
            "values": values,
            "status": status,
            "guard_types": guard_types,
            "flags": compute_flags(runs_meta, values),
            "has_data": any(backend in r["vals"] for r in runs),
        }
    backends = [SITE_BACKEND]
    flags = by_backend[backends[0]]["flags"]

    data = {
        "fake": False,
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "reps": config.REPS,
        "buckets": BUCKETS,
        "models": models,
        "runs": runs_meta,
        "backends": backends,
        "default_backend": backends[0],
        "by_backend": by_backend,
    }
    OUT.write_text("window.DASH_DATA = " + json.dumps(data, indent=1) + ";\n")
    print(f"wrote {OUT} ({len(runs)} {SITE_BACKEND} runs of {len(all_runs)} run dirs, {len(models)} models, {len(flags)} flags)")


if __name__ == "__main__":
    main()

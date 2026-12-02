"""Derive runs/<run>/models.csv from runs/<run>/raw/*.json.gz (no torch needed).

The raw dump is the source of truth: the runner writes raw/ and then calls derive_run(), and
`pixi run -e site derive <run id | path | --all>` recomputes models.csv for existing runs the
same way. status.csv and meta.json are never touched. Runs without raw/ are skipped.

Raw file (gzip JSON), one per model and backend:
  {model, backend, torch_version, torch_commit, batch_size, startup_compile_s,
   blobs: {hash: long string},           # long CompilationMetrics strings, stored once
   reps: [{rep, first_rep, first_call_s, guard_types: {type: count},
           events_s, event_durations_s, compilation_metrics: [...], counters}]}
In compilation_metrics a long string field (the config dumps, graph_node_shapes, stack_trace)
is replaced by {"$blob": hash}; expand_blobs() puts them back.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import pathlib
import re
import statistics
import sys

from dynamo_bench import config

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIELDS = ["model", "backend", "metric", "value", "unit", "stddev", "n"]
BLOB_MIN_CHARS = 256

# Tracing sub-phases: dynamo_timed events that run inside bytecode tracing. They nest
# (variable building includes fake-tensor wrapping), so they are not additive.
SUBPHASE_EVENTS = {
    "sub_variable_builder": "variable_builder_call",
    "sub_fake_wrap": "wrap_to_fake_tensor_and_record",
    "sub_fake_prop": "get_fake_value",
    "sub_create_proxy": "create_proxy",
}

# AOTAutograd parts (seconds, 0 under eager), only from timers PyTorch has itself (dynamo_timed):
#   aot_total       create_aot_dispatcher_function (entered in create_aot_state and kept open
#                   until the dispatcher returns)
#   aot_metadata    aot_collect_metadata (functionalized fake run: mutations, aliasing)
#   aot_joint_graph aot_trace_joint_graph (training only; 0 for these inference runs)
#   aot_other       aot_total - metadata - joint_graph: graph capture, compile and other, which
#                   PyTorch does not time separately.
AOT_EVENTS = {
    "aot_total": "create_aot_dispatcher_function",
    "aot_metadata": "aot_collect_metadata",
    "aot_joint_graph": "aot_trace_joint_graph",
}


# ---------------------------------------------------------------- raw file helpers
def raw_path(run_dir: pathlib.Path, model: str, backend: str) -> pathlib.Path:
    """runs/<run>/raw/<model, / -> __>.json.gz; other backends than aot_eager get a .<backend>
    suffix so a run with both backends keeps both files."""
    name = model.replace("/", "__") + ("" if backend == "aot_eager" else f".{backend}")
    return run_dir / "raw" / f"{name}.json.gz"


def read_raw(path: pathlib.Path) -> dict:
    with gzip.open(path, "rb") as f:
        return json.loads(f.read())


def write_raw(path: pathlib.Path, doc: dict) -> None:
    """gzip JSON, written to a temp file and renamed so a killed worker leaves either the
    previous complete file (the reps done so far) or none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fb, gzip.GzipFile(fileobj=fb, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(doc, separators=(",", ":")).encode())
    tmp.replace(path)


def intern_blobs(rep: dict, blobs: dict) -> None:
    """Move long strings out of rep's CompilationMetrics records into blobs (keyed by hash),
    so the config dumps repeated by every frame of every rep are stored once per file."""
    for m in rep.get("compilation_metrics", []):
        for k, v in m.items():
            if isinstance(v, str) and len(v) >= BLOB_MIN_CHARS:
                h = hashlib.sha256(v.encode()).hexdigest()[:16]
                blobs.setdefault(h, v)
                m[k] = {"$blob": h}


def expand_blobs(doc: dict) -> dict:
    """Put the long strings back into every CompilationMetrics record (in place)."""
    blobs = doc.get("blobs", {})
    for rep in doc["reps"]:
        for m in rep.get("compilation_metrics", []):
            for k, v in m.items():
                if isinstance(v, dict) and set(v) == {"$blob"}:
                    m[k] = blobs[v["$blob"]]
    return doc


# ---------------------------------------------------------------- per rep
def bucketize(rep: dict, backend_name: str) -> dict[str, float]:
    """One raw rep -> the models.csv metrics (PLAN.md §3 buckets). Metrics whose inputs the raw
    rep lacks (first_call_s / guard types in files written before they were added) are left out.

    The dynamo_timed events nest, so the buckets are derived to not overlap:
      total     = sum of entire_frame_compile_time_s over compiled frames
      restarts  = sum of dynamo_time_before_restart_s (time thrown away by restarted attempts)
      tracing   = bytecode_tracing (all attempts) - restarts   (≈ tracing of the final attempts)
      guard_build = build_guards
      backend   = sum of backend_compile_time_s (≈ 0 for eager; AOTAutograd for aot_eager)
      other     = total - tracing - restarts - guard_build - backend
      aot_autograd = backend when the backend is aot_eager, else 0

    entire_frame_compile_time_s covers the whole frame compile including the backend call, so
    for aot_eager `total` = Dynamo + AOTAutograd. `bytecode_tracing` stops before
    compile_subgraph (OutputGraph.mark_bytecode_tracing_stop), so the backend call is not
    inside `tracing` and is subtracted only once.
    """
    agg = rep["events_s"]
    counters = rep["counters"]
    frames = [m for m in rep["compilation_metrics"] if not m.get("is_runtime")]
    total = sum(m.get("entire_frame_compile_time_s") or 0.0 for m in frames)
    restarts = sum(m.get("dynamo_time_before_restart_s") or 0.0 for m in frames)
    backend = sum(m.get("backend_compile_time_s") or 0.0 for m in frames)
    guard_build = agg.get("build_guards", 0.0)
    tracing = max(0.0, agg.get("bytecode_tracing", 0.0) - restarts)
    other = max(0.0, total - tracing - restarts - guard_build - backend)
    recompiles = 0
    for m in frames:
        mm = re.match(r"\[?(\d+)/(\d+)", str(m.get("compile_id") or ""))
        if mm and int(mm.group(2)) > 0:
            recompiles += 1
    aot = backend_name == "aot_eager"
    res = {
        "total": total,
        "tracing": tracing,
        "guard_build": guard_build,
        "restarts": restarts,
        "backend": backend,
        "aot_autograd": backend if aot else 0.0,
        "dynamo_total": total - (backend if aot else 0.0),
        "aot_cumulative_s": sum(m.get("aot_autograd_cumulative_compile_time_us") or 0 for m in frames) / 1e6,
        "other": other,
        "guard_eval_us": float(sum(m.get("guard_latency_us") or 0 for m in frames)),
        "graphs": float(counters.get("stats", {}).get("unique_graphs", 0)),
        "graph_breaks": float(sum(counters.get("graph_break", {}).values())),
        "recompiles": float(recompiles),
        "guard_count": float(sum(m.get("guard_count") or 0 for m in frames)),
        "frames": float(len(frames)),
    }
    for key, event in SUBPHASE_EVENTS.items():
        res[key] = agg.get(event, 0.0)
    res["sub_fake"] = res["sub_fake_wrap"] + res["sub_fake_prop"]
    for key, event in AOT_EVENTS.items():
        res[key] = agg.get(event, 0.0)
    res["aot_other"] = max(0.0, res["aot_total"] - res["aot_metadata"] - res["aot_joint_graph"])
    if "first_call_s" in rep:
        res["first_call_s"] = rep["first_call_s"]
    if "guard_types" in rep:
        res["guard_types_total"] = float(sum(rep["guard_types"].values()))
        for t, c in rep["guard_types"].items():
            res["guard_type:" + t] = float(c)
    return res


def rep_metrics(doc: dict) -> list[dict]:
    """Every rep of a raw file as models.csv metrics."""
    out = []
    for rep in doc["reps"]:
        res = bucketize(rep, doc["backend"])
        if "startup_compile_s" in doc:
            res["startup_compile_s"] = doc["startup_compile_s"]  # measured once per process
        out.append(res)
    return out


def model_rows(doc: dict) -> list[dict]:
    """A raw file -> its models.csv rows: median and stddev over reps per metric, plus
    first_rep_total (rep 1 runs on the coldest caches of the process)."""
    reps = rep_metrics(doc)
    if not reps:
        return []
    model, backend = doc["model"], doc["backend"]
    have = set().union(*reps)
    gtypes = sorted(k for k in have if k.startswith("guard_type:"))
    rows = []
    for metric, unit in [*config.METRIC_UNITS.items(), *((g, "count") for g in gtypes)]:
        if metric not in have:
            continue
        xs = [rep.get(metric, 0.0) for rep in reps]
        rows.append({
            "model": model,
            "backend": backend,
            "metric": metric,
            "value": round(statistics.median(xs), 6),
            "unit": unit,
            "stddev": round(statistics.stdev(xs), 6) if len(xs) > 1 else 0.0,
            "n": len(xs),
        })
    rows.append({"model": model, "backend": backend, "metric": "first_rep_total",
                 "value": round(reps[0]["total"], 6), "unit": "s", "stddev": 0.0, "n": 1})
    return rows


# ---------------------------------------------------------------- per run
def _read_csv(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{**r, "backend": r.get("backend") or "eager"} for r in csv.DictReader(f)]


def derive_run(run_dir: pathlib.Path, verbose: bool = True) -> bool:
    """Rewrite run_dir/models.csv from run_dir/raw/. For every (model, backend) that passed in
    status.csv and has a raw file, its rows are recomputed; pairs without a raw file keep their
    rows; pairs that did not pass get none. A metric the raw file cannot give (written before
    it recorded first_call_s / startup_compile_s / guard types) keeps its old row.
    Returns False (and changes nothing) when the run has no raw/."""
    raw_dir = run_dir / "raw"
    if not raw_dir.is_dir():
        if verbose:
            print(f"{run_dir.name}: no raw/, models.csv left as is")
        return False
    status = _read_csv(run_dir / "status.csv")
    passed = [(s["model"], s["backend"]) for s in status if s["status"] == "pass"]
    old_rows = _read_csv(run_dir / "models.csv")
    old: dict[tuple, list[dict]] = {}
    for r in old_rows:
        old.setdefault((r["model"], r["backend"]), []).append(r)
    # Keep the existing row order of pairs, then pairs that only status.csv knows about.
    order = list(dict.fromkeys([*((r["model"], r["backend"]) for r in old_rows), *passed]))
    rows, derived, kept = [], 0, []
    for pair in order:
        if pair not in passed:
            continue
        path = raw_path(run_dir, *pair)
        if not path.exists():
            rows += old.get(pair, [])
            kept.append(f"{pair[0]} [{pair[1]}]: no raw file, rows kept")
            continue
        new = model_rows(read_raw(path))
        have = {r["metric"] for r in new}
        missing = [r for r in old.get(pair, []) if r["metric"] not in have]
        if missing:
            kept.append(f"{pair[0]} [{pair[1]}]: kept from models.csv (not in raw): "
                        + ", ".join(r["metric"] for r in missing))
        canon = [*config.METRIC_UNITS, "guard_types_total"]
        rank = lambda r: (canon.index(r["metric"]) if r["metric"] in canon else len(canon)
                          + (1 if r["metric"] == "first_rep_total" else 0), r["metric"])
        if missing:
            new = sorted(new + missing, key=rank)
        rows += new
        derived += 1
    with open(run_dir / "models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if verbose:
        print(f"{run_dir.name}: models.csv derived from raw/ for {derived} model(s), {len(rows)} rows")
        for line in kept:
            print("  " + line)
    return True


def main() -> None:
    args = sys.argv[1:]
    if not args:
        sys.exit("usage: pixi run -e site derive <run id | path> ... | --all")
    if args == ["--all"]:
        dirs = sorted(p.parent for p in (ROOT / "runs").glob("*/meta.json"))
    else:
        dirs = [pathlib.Path(a) if pathlib.Path(a).is_dir() else ROOT / "runs" / a for a in args]
    for d in dirs:
        if not (d / "status.csv").exists():
            sys.exit(f"{d}: not a run directory")
        derive_run(d)


if __name__ == "__main__":
    main()

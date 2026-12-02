"""Run the HF models with Dynamo (aot_eager by default; eager on request) and record the compile-time breakdown.

Parent mode (default): for each model, start ONE pinned worker process that runs all REPS
repetitions, then write runs/<date>_<commit>/:
    meta.json, models.csv (median + stddev over reps, plus first_rep_total), status.csv

Worker mode (--worker MODEL --out FILE --reps N): load one model through pytorch's own
benchmarks/dynamo/huggingface.py loader, run it once in eager mode and compile a toy function
(warms up lazy imports; the toy compile is recorded as startup_compile_s), then per rep:
torch._dynamo.reset(), clear metrics/counters and the sympy cache, gc.collect(), compile with
--backend (aot_eager by default, or eager), call it once, and collect the metrics. Dumps the
list of per-rep metrics as JSON.

    pixi run -e hf bench                       # all models
    pixi run -e hf bench --models BertForMaskedLM --reps 1
    pixi run -e hf bench --backends eager
"""

from __future__ import annotations

import argparse
import gc
import csv
import datetime as dt
import json
import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

from dynamo_bench import config

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- worker side
def _bucketize(metrics, agg_times: dict[str, float], counters, backend_name: str = "eager") -> dict[str, float]:
    """Turn per-frame CompilationMetrics + aggregated dynamo_timed events into PLAN.md §3 buckets.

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
    frames = [m for m in metrics if not m.is_runtime]
    total = sum(m.entire_frame_compile_time_s or 0.0 for m in frames)
    restarts = sum(m.dynamo_time_before_restart_s or 0.0 for m in frames)
    backend = sum(m.backend_compile_time_s or 0.0 for m in frames)
    guard_build = agg_times.get("build_guards", 0.0)
    tracing = max(0.0, agg_times.get("bytecode_tracing", 0.0) - restarts)
    other = max(0.0, total - tracing - restarts - guard_build - backend)
    recompiles = 0
    for m in frames:
        cid = str(m.compile_id or "")
        mm = re.match(r"\[?(\d+)/(\d+)", cid)
        if mm and int(mm.group(2)) > 0:
            recompiles += 1
    return {
        "total": total,
        "tracing": tracing,
        "guard_build": guard_build,
        "restarts": restarts,
        "backend": backend,
        "aot_autograd": backend if backend_name == "aot_eager" else 0.0,
        "dynamo_total": total - (backend if backend_name == "aot_eager" else 0.0),
        "aot_cumulative_s": sum(m.aot_autograd_cumulative_compile_time_us or 0 for m in frames) / 1e6,
        "other": other,
        "guard_eval_us": float(sum(m.guard_latency_us or 0 for m in frames)),
        "graphs": float(counters["stats"].get("unique_graphs", 0)),
        "graph_breaks": float(sum(counters["graph_break"].values())),
        "recompiles": float(recompiles),
        "guard_count": float(sum(m.guard_count or 0 for m in frames)),
        "frames": float(len(frames)),
    }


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


def _instrument():
    """Patch Dynamo (worker process only, installed once) to collect every compiled frame's
    guard tree, so guards can be counted by type. No timers: only PyTorch's own are used.
    Reset per rep with _reset(state)."""
    from torch._dynamo import guards as dg

    state = {"roots": []}
    # Keep a reference to each frame's guard tree; walk the trees only after compiling, so the
    # walk is not timed as part of `build_guards`. One CheckFunctionManager is built per frame.
    orig_init = dg.CheckFunctionManager.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        gm = getattr(self, "guard_manager", None)
        root = getattr(gm, "root", None)
        if root is not None:
            state["roots"].append(root)

    dg.CheckFunctionManager.__init__ = init
    return state


def _reset(state) -> None:
    state["roots"] = []


def _count_guard_types(roots) -> dict[str, int]:
    """Count leaf guards by C++ class over every guard tree, the same walk as
    torch._dynamo.guards' construct_manager_string: child managers via accessors, plus the
    key/value managers of dict managers. Relational guards (e.g. NO_TENSOR_ALIASING) hang
    off several managers; count each once."""
    from torch._C._dynamo.guards import DictGuardManager, RelationalGuard

    counts: dict[str, int] = {}
    seen_rel: set[int] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        for g in node.get_leaf_guards():
            if isinstance(g, RelationalGuard):
                if id(g) in seen_rel:
                    continue
                seen_rel.add(id(g))
            t = type(g).__name__
            counts[t] = counts.get(t, 0) + 1
        if isinstance(node, DictGuardManager):
            for key_mgr, val_mgr in node.get_key_value_managers().values():
                stack.extend(m for m in (key_mgr, val_mgr) if m is not None)
        stack.extend(node.get_child_managers())
    return counts


def worker(model_name: str, out: pathlib.Path, bench_dir: pathlib.Path, backend: str = "eager", reps: int = config.REPS) -> None:
    """One process per model: load and warm up once, then `reps` measured compiles."""
    import argparse as _ap

    import torch
    import torch._dynamo
    import torch._dynamo.utils as du

    sys.path.insert(0, str(bench_dir))
    os.chdir(bench_dir)
    import huggingface as hf  # pytorch/benchmarks/dynamo/huggingface.py

    runner = hf.HuggingfaceRunner()
    runner.args = _ap.Namespace(
        training=False,
        use_eval_mode=True,
        accuracy=False,
        enable_activation_checkpointing=False,
    )
    runner.validate_model = lambda *a, **k: None  # we run eager ourselves below
    _, _, model, inputs, batch_size = runner.load_model("cpu", model_name, batch_size=config.BATCH_SIZE)

    def call(m):
        with torch.no_grad():
            return m(**inputs)

    # Warm up: eager forward (lazy HF imports) + a toy compile (lazy Dynamo imports),
    # so the measured compile is Dynamo tracing this model, not import time.
    call(model)
    # The first compile in a process pays Dynamo's lazy imports and setup; record it.
    t0 = time.perf_counter()
    torch.compile(lambda x: x.sin() + 1, backend="eager")(torch.randn(4))
    startup_compile_s = time.perf_counter() - t0

    from sympy.core.cache import clear_cache as clear_sympy_cache

    inst = _instrument()  # patches installed once; counters reset every rep
    results = []
    for _ in range(reps):
        torch._dynamo.reset()
        du.clear_compilation_metrics()
        du.compilation_time_metrics.clear()
        du.counters.clear()
        # Same as pr_time_benchmarks' BenchmarkBase._clear_sympy_interning_cache: start every rep
        # from a cold sympy cache so ShapeEnv lookups don't depend on the previous rep.
        clear_sympy_cache()
        gc.collect()
        _reset(inst)

        compiled = torch.compile(model, backend=backend)
        t0 = time.perf_counter()
        call(compiled)
        first_call_s = time.perf_counter() - t0

        names, vals = du.compile_times(repr="csv", aggregate=True)
        agg = {n: float(v) for n, v in zip(names, vals)}
        res = _bucketize(du.get_compilation_metrics(), agg, du.counters, backend)
        res["first_call_s"] = first_call_s
        for key, event in SUBPHASE_EVENTS.items():
            res[key] = agg.get(event, 0.0)
        res["sub_fake"] = res["sub_fake_wrap"] + res["sub_fake_prop"]
        for key, event in AOT_EVENTS.items():
            res[key] = agg.get(event, 0.0)
        res["aot_other"] = max(0.0, res["aot_total"] - res["aot_metadata"] - res["aot_joint_graph"])
        res["startup_compile_s"] = startup_compile_s  # measured once per process
        guard_types = _count_guard_types(inst["roots"])
        res["guard_types_total"] = float(sum(guard_types.values()))
        for t, c in guard_types.items():
            res["guard_type:" + t] = float(c)
        results.append(res)
        del compiled
    out.write_text(json.dumps({"model": model_name, "backend": backend, "batch_size": batch_size, "reps": results}))


# ---------------------------------------------------------------- parent side
def nightly_date(torch_version: str) -> str:
    m = re.search(r"dev(\d{4})(\d{2})(\d{2})", torch_version)
    if not m:
        return dt.date.today().isoformat()
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def run_model(model: str, bench_dir: pathlib.Path, timeout: int, backend: str, reps: int) -> list[dict]:
    """One pinned process runs all `reps` of a model; the timeout covers the whole process."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out = pathlib.Path(f.name)
    cmd = [sys.executable, "-m", "dynamo_bench.run", "--worker", model, "--out", str(out), "--bench-dir", str(bench_dir), "--backend", backend, "--reps", str(reps)]
    if config.CPU_PIN:
        cmd = ["taskset", "-c", config.CPU_PIN, *cmd]
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0 or not out.stat().st_size:
            tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["unknown error"]
            raise RuntimeError(tail[0][:300])
        return json.loads(out.read_text())["reps"]
    finally:
        out.unlink(missing_ok=True)


def load_avg() -> float:
    try:
        return os.getloadavg()[0]
    except OSError:
        return -1.0


def governor() -> str:
    try:
        return pathlib.Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return "unknown"


def cpu_model() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--out")
    ap.add_argument("--bench-dir")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--backend", default="eager", help="worker only")
    ap.add_argument("--backends", nargs="*", default=None, choices=config.ALL_BACKENDS)
    ap.add_argument("--reps", type=int, default=config.REPS)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, pathlib.Path(a.out), pathlib.Path(a.bench_dir), a.backend, a.reps)
        return

    import torch
    import transformers

    from dynamo_bench.fetch_pytorch import checkout_dir

    commit = torch.version.git_version
    bench_dir = checkout_dir(commit) / "benchmarks" / "dynamo"
    if not bench_dir.exists():
        sys.exit(f"missing {bench_dir}; run `pixi run -e hf fetch-pytorch` first")

    date = nightly_date(torch.__version__)
    run_id = f"{date}_{commit[:11]}"
    run_dir = pathlib.Path(a.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    models = a.models or config.MODELS
    loads = [load_avg()]
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    rows, status = [], []
    backends = a.backends or config.BACKENDS
    for backend in backends:
        for model in models:
            reps, err = [], ""
            try:
                reps = run_model(model, bench_dir, config.MODEL_TIMEOUT_S, backend, a.reps)
                print(f"[{run_id}] {backend} {model}: totals " + ", ".join(f"{x['total']:.2f}s" for x in reps), flush=True)
            except subprocess.TimeoutExpired:
                err = f"timeout after {config.MODEL_TIMEOUT_S}s"
            except Exception as e:  # noqa: BLE001 - a failing model must not abort the run
                err = str(e)
            if err:
                print(f"[{run_id}] {backend} {model}: FAILED: {err}", flush=True)
            loads.append(load_avg())
            if err or not reps:
                status.append({"model": model, "backend": backend, "status": "timeout" if err.startswith("timeout") else "fail", "error": err})
                continue
            status.append({"model": model, "backend": backend, "status": "pass", "error": ""})
            gtypes = sorted({k for rep in reps for k in rep if k.startswith("guard_type:")})
            for metric, unit in [*config.METRIC_UNITS.items(), *((g, "count") for g in gtypes)]:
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
            # Rep 1 runs on the coldest caches of the process; later reps are warmer.
            rows.append({"model": model, "backend": backend, "metric": "first_rep_total",
                         "value": round(reps[0]["total"], 6), "unit": "s", "stddev": 0.0, "n": 1})

    write_run_dir(run_dir, rows, status, backends, models, {
        "run_id": run_id,
        "date": date,
        "torch_version": torch.__version__,
        "torch_commit": commit,
        "transformers_version": transformers.__version__,
        "python": platform.python_version(),
        "host": config.HOST_LABEL,
        "cpu_model": cpu_model(),
        "governor": governor(),
        "cpu_pin": config.CPU_PIN,
        "batch_size": config.BATCH_SIZE,
    }, {
        "run_started_utc": started,
        "run_finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "load_avg": round(max(loads), 2),
        "reps": a.reps,
        "process_per": "model",  # all reps of a model share one process (schema 2)
    })
    print(f"wrote {run_dir}")


def write_run_dir(run_dir: pathlib.Path, rows: list[dict], status: list[dict], backends: list[str],
                  models: list[str], common: dict, per_backend: dict) -> None:
    """Write models.csv / status.csv / meta.json, replacing only the (model, backend) pairs run
    this time and keeping every other row: the same nightly can be run once per backend, or again
    later for extra models. Rows from schema-1 files have no `backend` column: they are eager."""
    ran = {(m, b) for m in models for b in backends}

    def merged(name: str, new_rows: list[dict], fields: list[str]) -> list[dict]:
        path = run_dir / name
        keep = []
        if path.exists():
            with open(path, newline="") as f:
                keep = [{**r, "backend": r.get("backend") or "eager"} for r in csv.DictReader(f)]
            keep = [r for r in keep if (r["model"], r["backend"]) not in ran]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep + new_rows)
        return keep

    merged("models.csv", rows, ["model", "backend", "metric", "value", "unit", "stddev", "n"])
    kept_status = merged("status.csv", status, ["model", "backend", "status", "error"])

    old = {}
    if (run_dir / "meta.json").exists():
        old = json.loads((run_dir / "meta.json").read_text())
    if isinstance(old.get("backends"), dict):
        per = dict(old["backends"])
    elif old:  # schema 1: one eager run, its record lives at the top level
        per = {"eager": {k: old[k] for k in ("run_started_utc", "load_avg", "reps") if k in old} | {"process_per": "rep"}}
        for k in ("python", "governor", "transformers_version"):
            if k in old and old[k] != common.get(k):
                per["eager"][k] = old[k]
    else:
        per = {}
    for b in backends:
        if b in per and any(r["backend"] == b for r in kept_status):
            # Models added to an existing run of this backend: keep the original record (its
            # run_started_utc etc. describe the models already there) and log the addition.
            rec = dict(per[b])
            rec["added"] = [*rec.get("added", []), {**per_backend, "models": list(models)}]
            per[b] = rec
        else:
            per[b] = per_backend
    meta = {"schema_version": 2, **common, "backends": per}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Run the HF models with Dynamo (aot_eager by default; eager on request) and record the compile-time breakdown.

Parent mode (default): for each model, start ONE pinned worker process that runs all REPS
repetitions and writes runs/<date>_<commit>/raw/<model>.json.gz, then write
runs/<date>_<commit>/: status.csv, meta.json, and models.csv (median + stddev over reps, plus
first_rep_total), which derive.derive_run() computes from raw/, the source of truth.

Worker mode (--worker MODEL --raw-out FILE.json.gz --reps N): load one model through pytorch's own
benchmarks/dynamo/huggingface.py loader, run it once in eager mode and compile a toy function
(warms up lazy imports; the toy compile is recorded as startup_compile_s), then per rep:
torch._dynamo.reset(), clear metrics/counters and the sympy cache, gc.collect(), compile with
--backend (aot_eager by default, or eager), call it once, then (outside the timed region) record
what PyTorch measured (collect_raw), first_call_s and the guard counts by type. Rewrites the
raw file after every rep.

    pixi run -e hf bench                       # all models
    pixi run -e hf bench --models BertForMaskedLM --reps 1
    pixi run -e hf bench --backends eager
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import gc
import csv
import datetime as dt
import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
import time

from dynamo_bench import config, derive

ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- worker side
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


# ---------------------------------------------------------------- raw dump
def _json_safe(x):
    """Make PyTorch's records JSON-safe: sets -> sorted lists, tuples -> lists, enums -> their
    value, non-finite floats and anything else unserialisable -> str."""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if isinstance(x, enum.Enum):
        return _json_safe(x.value)
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted((_json_safe(v) for v in x), key=lambda v: (type(v).__name__, str(v)))
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _json_safe(dataclasses.asdict(x))
    return str(x)


def collect_raw(du, rep: int, first_call_s: float, guard_types: dict[str, int]) -> dict:
    """Everything Dynamo / AOTAutograd recorded for one rep, read after the timed compile and
    call (read-only: it changes no state and adds no work to the timed region).
      events_s             compile_times(aggregate=True): {dynamo_timed event: total seconds}
      event_durations_s    compilation_time_metrics: {event: [seconds per call]} (unaggregated)
      compilation_metrics  get_compilation_metrics(): one record per compiled frame, all fields
      counters             torch._dynamo.utils.counters: {category: {key: count}}
    plus the runner's own first_call_s and the guard-tree counts by type."""
    names, vals = du.compile_times(repr="csv", aggregate=True)
    return {
        "rep": rep,
        "first_rep": rep == 0,
        "first_call_s": first_call_s,
        "guard_types": dict(sorted(guard_types.items())),
        "events_s": {str(n): float(v) for n, v in zip(names, vals)},
        "event_durations_s": {str(k): [float(t) for t in v] for k, v in du.compilation_time_metrics.items()},
        "compilation_metrics": [_json_safe(dataclasses.asdict(m)) for m in du.get_compilation_metrics()],
        "counters": {str(cat): _json_safe(dict(c)) for cat, c in du.counters.items()},
    }


def worker(model_name: str, raw_out: pathlib.Path, bench_dir: pathlib.Path, backend: str = "eager",
           reps: int = config.REPS) -> None:
    """One process per model: load and warm up once, then `reps` measured compiles. The raw
    file (see derive.py) is rewritten after each rep."""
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
    raw = {"model": model_name, "backend": backend, "torch_version": torch.__version__,
           "torch_commit": torch.version.git_version, "batch_size": batch_size,
           "startup_compile_s": startup_compile_s, "blobs": {}, "reps": []}
    for rep in range(reps):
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

        # Everything below runs after the timed compile and call; it only reads.
        rec = collect_raw(du, rep, first_call_s, _count_guard_types(inst["roots"]))
        derive.intern_blobs(rec, raw["blobs"])
        raw["reps"].append(rec)
        del compiled
        derive.write_raw(raw_out, raw)


# ---------------------------------------------------------------- parent side
def nightly_date(torch_version: str) -> str:
    """2026-11-28 for a nightly; v2.15.0 for a release (so release runs don't look like nightlies)."""
    m = re.search(r"dev(\d{4})(\d{2})(\d{2})", torch_version)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.match(r"(\d+\.\d+\.\d+)", torch_version)
    if m:
        return f"v{m.group(1)}"
    return dt.date.today().isoformat()


def run_model(model: str, bench_dir: pathlib.Path, timeout: int, backend: str, reps: int,
              raw_out: pathlib.Path) -> dict:
    """One pinned process runs all `reps` of a model; the timeout covers the whole process.
    Returns the raw file it wrote. The worker rewrites raw_out after every rep, so a failed or
    timed-out model leaves the reps it completed (or no file: a stale one is removed first)."""
    raw_out.unlink(missing_ok=True)
    raw_out.with_name(raw_out.name + ".tmp").unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "dynamo_bench.run", "--worker", model, "--raw-out", str(raw_out),
           "--bench-dir", str(bench_dir), "--backend", backend, "--reps", str(reps)]
    if config.CPU_PIN:
        cmd = ["taskset", "-c", config.CPU_PIN, *cmd]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0 or not raw_out.exists():
        tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["unknown error"]
        raise RuntimeError(tail[0][:300])
    return derive.read_raw(raw_out)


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
    ap.add_argument("--bench-dir")
    ap.add_argument("--raw-out", help="worker only: the raw file to write (see derive.py)")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--backend", default="eager", help="worker only")
    ap.add_argument("--backends", nargs="*", default=None, choices=config.ALL_BACKENDS)
    ap.add_argument("--reps", type=int, default=config.REPS)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, pathlib.Path(a.raw_out), pathlib.Path(a.bench_dir), a.backend, a.reps)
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

    status = []
    backends = a.backends or config.BACKENDS
    for backend in backends:
        for model in models:
            reps, err = [], ""
            try:
                reps = derive.rep_metrics(run_model(model, bench_dir, config.MODEL_TIMEOUT_S, backend, a.reps,
                                                    derive.raw_path(run_dir, model, backend)))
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

    write_run_dir(run_dir, status, backends, models, {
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


def write_run_dir(run_dir: pathlib.Path, status: list[dict], backends: list[str],
                  models: list[str], common: dict, per_backend: dict) -> None:
    """Write status.csv / meta.json, replacing only the (model, backend) pairs run this time and
    keeping every other row: the same nightly can be run once per backend, or again later for
    extra models. Rows from schema-1 files have no `backend` column: they are eager. Then
    models.csv is derived from raw/ (derive.derive_run, the same code as `pixi run derive`)."""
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
    derive.derive_run(run_dir, verbose=False)


if __name__ == "__main__":
    main()

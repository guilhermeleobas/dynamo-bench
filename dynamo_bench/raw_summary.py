"""Print what runs/<run>/raw/*.json.gz holds: per model and rep, frames, the dynamo_timed
events (seconds), counters, and each frame's main CompilationMetrics fields.

  pixi run raw-summary 2026-11-28_ddee8aabc7a       (a run id under runs/, or a path)
"""
import gzip
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FRAME_FIELDS = ["compile_id", "co_name", "entire_frame_compile_time_s", "backend_compile_time_s",
                "guard_count", "graph_op_count", "graph_node_count", "graph_input_count",
                "num_graph_breaks", "recompile_reason", "fail_type", "restart_reasons"]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = pathlib.Path(sys.argv[1])
    if not run.exists():
        run = ROOT / "runs" / sys.argv[1]
    files = sorted((run / "raw").glob("*.json.gz"))
    if not files:
        sys.exit(f"no raw/*.json.gz under {run}")
    total = 0
    for p in files:
        total += p.stat().st_size
        d = json.loads(gzip.open(p).read())
        print(f"== {d['model']} [{d['backend']}] torch {d['torch_version']}  "
              f"{len(d['reps'])} reps  {p.stat().st_size / 1024:.1f} KB  "
              f"startup_compile_s={d.get('startup_compile_s', 'n/a')}  {len(d.get('blobs', {}))} blobs")
        for r in d["reps"]:
            cm = r["compilation_metrics"]
            print(f"  rep {r['rep']}{' (first)' if r['first_rep'] else ''}: {len(cm)} frames, "
                  f"first_call_s={r.get('first_call_s', 'n/a')}")
            if r.get("guard_types"):
                print("    guard types: " + ", ".join(f"{k}={v}" for k, v in r["guard_types"].items()))
            for name, s in sorted(r["events_s"].items(), key=lambda kv: -kv[1]):
                n = len(r.get("event_durations_s", {}).get(name, []))
                print(f"    {s:9.4f}s  {name}" + (f"  ({n} calls)" if n > 1 else ""))
            for cat, kv in r["counters"].items():
                if kv:
                    items = ", ".join(f"{k.splitlines()[0][:70] if k else k}={v}" for k, v in kv.items())
                    print(f"    counters.{cat}: {items}")
            for m in cm:
                print("    frame " + ", ".join(f"{k}={m.get(k)}" for k in FRAME_FIELDS
                                             if m.get(k) not in (None, [], "", {})))
    print(f"{len(files)} files, {total / 1024:.1f} KB")


if __name__ == "__main__":
    main()

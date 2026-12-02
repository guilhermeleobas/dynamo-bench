"""Print PyTorch's dynamo_timed timers from runs/<run>/raw/ as a tree, one per model.

  pixi run -e site timers 2026-11-28_ddee8aabc7a [--model NAME]   (a run id under runs/, or a path)

Seconds are the median over reps of each event's aggregated time (all calls, all frames);
calls is the median call count. The nesting comes from the fixed PARENT map below, not from
timestamps (PyTorch keeps only per-call durations, no start times), so the check that can be
made is containment: in every rep, a node's children must not add up to more than the node.
A violation is printed under the tree. "(no timer)" is a node minus its children, floored at 0.
Events not in the map go under "other timers"; they may overlap anything, so that group is not
subtracted from the root's "(no timer)".
"""

from __future__ import annotations

import argparse
import pathlib
import re
import statistics
import sys

from dynamo_bench import derive

ROOT_EVENT = "_compile.compile_inner"
ATTEMPT = "compile_attempt_*"  # stands for compile_attempt_0, compile_attempt_1, ... (restarts)
PARENT = {
    ATTEMPT: ROOT_EVENT,
    "build_guards": ROOT_EVENT,
    "gc": ROOT_EVENT,
    "bytecode_tracing": ATTEMPT,
    "insert_deferred_runtime_asserts": ATTEMPT,
    "OutputGraph.call_user_compiler": ATTEMPT,
    "variable_builder_call": "bytecode_tracing",
    "wrap_to_fake_tensor_and_record": "variable_builder_call",
    "get_fake_value": "bytecode_tracing",
    "create_proxy": "bytecode_tracing",
    "create_aot_dispatcher_function": "OutputGraph.call_user_compiler",
    "aot_collect_metadata": "create_aot_dispatcher_function",
    "aot_trace_joint_graph": "create_aot_dispatcher_function",
}
DESC = {
    ROOT_EVENT: "whole frame compile (= total)",
    ATTEMPT: "one tracing attempt (a restart starts another)",
    "bytecode_tracing": "the interpreter run over forward()",
    "variable_builder_call": "wrapping Python values as variables",
    "wrap_to_fake_tensor_and_record": "real tensors -> fake tensors",
    "get_fake_value": "running ops on fake tensors",
    "create_proxy": "adding FX graph nodes",
    "insert_deferred_runtime_asserts": "runtime asserts for symbolic shapes",
    "OutputGraph.call_user_compiler": "the backend call (AOTAutograd for aot_eager)",
    "create_aot_dispatcher_function": "AOTAutograd",
    "aot_collect_metadata": "functionalized fake run: mutations, aliasing",
    "aot_trace_joint_graph": "joint forward/backward graph (training only)",
    "build_guards": "building the guard tree",
    "gc": "Dynamo's own gc.collect",
}
OTHER = "other timers"
ALWAYS = ["aot_trace_joint_graph"]  # shown at 0 when absent, as in PLAN.md's AOT split


def _key(event: str) -> str:
    return ATTEMPT if re.fullmatch(r"compile_attempt_\d+", event) else event


def _rep_seconds(rep: dict) -> dict[str, float]:
    return dict(rep["events_s"])


def build(doc: dict):
    """-> (nodes {name: {s, calls, children}}, violations [str]). Medians over reps."""
    reps = doc["reps"]
    events = sorted({e for r in reps for e in r["events_s"]} | set(ALWAYS))
    med = lambda xs: statistics.median(xs) if xs else 0.0
    nodes: dict[str, dict] = {}
    for e in events:
        nodes[e] = {"s": med([r["events_s"].get(e, 0.0) for r in reps]),
                    "calls": med([len(r.get("event_durations_s", {}).get(e, [])) for r in reps]),
                    "children": [], "desc": DESC.get(_key(e), "")}
    attempts = sorted((e for e in events if _key(e) == ATTEMPT), key=lambda e: int(e.rsplit("_", 1)[1]))
    nodes.setdefault(ROOT_EVENT, {"s": 0.0, "calls": 0, "children": [], "desc": DESC[ROOT_EVENT]})
    # Events nested in an attempt are aggregated over all attempts, so with restarts they hang
    # under one group summing the attempts; the attempts themselves stay siblings in it.
    if len(attempts) > 1:
        grp = "compile_attempt_* (all attempts)"
        nodes[grp] = {"s": sum(nodes[a]["s"] for a in attempts), "calls": None, "children": [],
                      "desc": "every attempt; the timers below cover all of them", "group_of": attempts}
        attempt_parent = grp
        nodes[ROOT_EVENT]["children"].append(grp)
    else:
        attempt_parent = attempts[0] if attempts else ROOT_EVENT
    other: list[str] = []
    for e in events:
        if e == ROOT_EVENT:
            continue
        k = _key(e)
        if k == ATTEMPT:
            nodes[attempt_parent if len(attempts) > 1 else ROOT_EVENT]["children"].append(e)
            if len(attempts) > 1:
                nodes[e]["leaf_of_group"] = True
            continue
        p = PARENT.get(k)
        if p is None:
            other.append(e)
            continue
        p = attempt_parent if p == ATTEMPT else p
        nodes.setdefault(p, {"s": 0.0, "calls": 0, "children": [], "desc": DESC.get(p, "")})["children"].append(e)
    if other:
        nodes[OTHER] = {"s": None, "calls": None, "children": other, "desc": "events not in the parent map"}
        nodes[ROOT_EVENT]["children"].append(OTHER)

    # Containment check, per rep, on the map (attempts summed when there are several).
    violations = []
    for r in reps:
        s = _rep_seconds(r)
        val = lambda n: (sum(s.get(a, 0.0) for a in nodes[n]["group_of"]) if "group_of" in nodes[n]
                         else s.get(n, 0.0))
        for n, node in nodes.items():
            if n == OTHER or not node["children"]:
                continue
            kids = [c for c in node["children"] if c != OTHER and not nodes[c].get("leaf_of_group")]
            tot = sum(val(c) for c in kids)
            if tot > val(n) * 1.001 + 1e-6:
                violations.append(f"rep {r['rep']}: children of {n} add up to {tot:.4f}s > {val(n):.4f}s ("
                                  + ", ".join(kids) + ")")
    return nodes, violations


NO_TIMER = "(no timer)"
NO_TIMER_DESC = "not covered by a timer"


def tree(doc: dict):
    """-> (root, violations). root is a nested {name, s, calls, desc, kind, children} with the
    "(no timer)" remainders added. kind: "timer", "rest" ((no timer)), "group" (restart
    attempts summed, or "other timers", whose s is None), or "part" (a restart attempt inside
    its group: shown, but its group's other children already cover its time, so a layout
    by width must skip it). Children: largest first, attempts first in their group, other
    timers last. Used by the timers CLI and by build_site (the flame graph)."""
    nodes, violations = build(doc)

    def make(n: str) -> dict:
        node = nodes[n]
        kind = ("group" if n == OTHER or "group_of" in node else
                "part" if node.get("leaf_of_group") else "timer")
        kids = sorted(node["children"], key=lambda c: (c == OTHER, not nodes[c].get("leaf_of_group"),
                                                       -(nodes[c]["s"] or 0)))
        out = {"name": n, "s": node["s"], "calls": node["calls"], "desc": node["desc"], "kind": kind,
               "children": [make(c) for c in kids]}
        if kids and n != OTHER:
            sub = sum(nodes[c]["s"] for c in kids if c != OTHER and not nodes[c].get("leaf_of_group"))
            out["children"].append({"name": NO_TIMER, "s": max(0.0, node["s"] - sub), "calls": None,
                                    "desc": NO_TIMER_DESC, "kind": "rest", "children": []})
        return out

    return make(ROOT_EVENT), violations


def tree_lines(root: dict) -> list[tuple[str, str, str, str, str, bool]]:
    """The tree as rows: (name with connectors, seconds, % of parent, calls, description, muted)."""
    lines = []

    def walk(node: dict, prefix: str, last: bool, depth: int, parent_s):
        conn = "" if depth == 0 else ("└─ " if last else "├─ ")
        s = node["s"]
        s_txt = "" if s is None else f"{s:.3f} s"
        pct = f"{100 * s / parent_s:.0f}%" if s is not None and parent_s else ""
        calls = node["calls"]
        lines.append((prefix + conn + node["name"], s_txt, pct, f"×{calls:g}" if calls and calls > 1 else "",
                      node["desc"], node["kind"] == "rest"))
        child_prefix = prefix + ("" if depth == 0 else ("   " if last else "│  "))
        for i, c in enumerate(node["children"]):
            walk(c, child_prefix, i == len(node["children"]) - 1, depth + 1, s)

    walk(root, "", True, 0, None)
    return lines


def render(doc: dict) -> str:
    root, violations = tree(doc)
    lines = tree_lines(root)
    w = max(len(x[0]) for x in lines)
    out = [f"{doc['model']} [{doc['backend']}]  {len(doc['reps'])} rep(s), median per timer  total {root['s']:.3f} s"]
    for name, s, pct, calls, desc, muted in lines:
        row = f"{name:<{w}}  {s:>9}  {pct:>4}  {calls:>4}  {desc}".rstrip()
        out.append(f"\x1b[2m{row}\x1b[0m" if muted and sys.stdout.isatty() else row)
    out.append("nesting check: " + ("children never add up to more than their parent, in every rep"
                                    if not violations else f"{len(violations)} problem(s)"))
    out += ["  " + v for v in violations]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run id under runs/, or a run directory")
    ap.add_argument("--model")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    if not run.is_dir():
        run = derive.ROOT / "runs" / a.run
    files = sorted((run / "raw").glob("*.json.gz"))
    if not files:
        sys.exit(f"no raw/*.json.gz under {run}: this run has no timer data")
    docs = [derive.read_raw(p) for p in files]
    if a.model:
        docs = [d for d in docs if d["model"] == a.model]
        if not docs:
            sys.exit(f"no raw file for model {a.model} in {run}")
    print("\n\n".join(render(d) for d in docs))


if __name__ == "__main__":
    main()

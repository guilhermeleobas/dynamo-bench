"""Run the benchmark against several past torch nightlies, one after another.

For each date: pin torch to that nightly in pixi.toml, install, fetch pytorch's
benchmarks at the nightly's commit, pin transformers to that commit's CI pin,
reinstall if needed, and run `pixi run -e hf bench`. Uses only the system
python + pixi (run it with `python3 -m dynamo_bench.backfill ...` or through
the `backfill` pixi task). pixi.toml is left pinned to the LAST date given, or to
--pin-after=DATE when given (torch, checkout and transformers; so dates can run newest first).
The torch series (2.15.0, 2.16.0, ...) for each date is looked up on the nightly index.

A release version (2.14.1) instead of a date runs that release's CPU wheel, with pytorch's
benchmarks at the release commit; transformers stays at its current pin (so only torch changes),
and the run is written as runs/v2.14.1_<commit>/. --runs-dir=ABS writes runs elsewhere.

    pixi run backfill 20261128 20261121 20261114 20261107 --pin-after=20261128
    pixi run backfill 20261128 --models=AlbertForMaskedLM,GoogleFnet   # only these models
    pixi run backfill 20261121 --setup-only   # pin and install that nightly, run nothing
    pixi run backfill 2.12.1 2.13.0 --pin-after=20261128 --runs-dir=$PWD/runs-releases
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOML = ROOT / "pixi.toml"
INDEX = "https://download.pytorch.org/whl/nightly/cpu/torch/"
NIGHTLY_INDEX = "https://download.pytorch.org/whl/nightly/cpu"
RELEASE_INDEX = "https://download.pytorch.org/whl/cpu"
_index_html: str | None = None


def torch_version(date: str) -> str:
    """The nightly's full version, e.g. 2.15.0.dev20261003+cpu (the series changes on branch cut)."""
    global _index_html
    if _index_html is None:
        _index_html = urllib.request.urlopen(INDEX, timeout=60).read().decode()
    found = set(re.findall(rf"torch-(\d+\.\d+\.\d+)\.dev{date}(?:\+|%2B)cpu-cp312", _index_html))
    if len(found) != 1:
        raise SystemExit(f"no unique cp312 cpu nightly for {date} in {INDEX}: {sorted(found)}")
    return f"{found.pop()}.dev{date}+cpu"


def sh(*cmd: str, capture: bool = False) -> str:
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, check=True, text=True, capture_output=capture)
    return p.stdout if capture else ""


def set_pin(name: str, spec: str) -> None:
    s = TOML.read_text()
    if name == "torch":
        index = NIGHTLY_INDEX if ".dev" in spec else RELEASE_INDEX
        s2 = re.sub(r'(torch = \{ version = ")==[^"]+(", index = ")[^"]+(")',
                    rf"\g<1>=={spec}\g<2>{index}\g<3>", s)
    else:
        s2 = re.sub(rf'^({re.escape(name)} = ")==[^"]+(")', rf"\g<1>=={spec}\g<2>", s, flags=re.M)
    if s2 == s and f"=={spec}" not in s:
        raise SystemExit(f"could not set {name} pin in {TOML}")
    TOML.write_text(s2)


def current_pin(name: str) -> str | None:
    m = re.search(rf'^{re.escape(name)} = "==([^"]+)"', TOML.read_text(), flags=re.M)
    return m.group(1) if m else None


def is_release(arg: str) -> bool:
    return re.fullmatch(r"\d+\.\d+\.\d+", arg) is not None


def run_date(date: str, models: list[str] | None = None, bench: bool = True,
             runs_dir: str | None = None) -> None:
    release = is_release(date)
    set_pin("torch", f"{date}+cpu" if release else torch_version(date))
    sh("pixi", "install", "-e", "hf")
    sh("pixi", "run", "-e", "hf", "fetch-pytorch")
    out = sh("pixi", "run", "-e", "hf", "python", "-c",
             "from dynamo_bench.fetch_pytorch import *; print(transformers_pin(checkout_dir(torch_commit())))",
             capture=True)
    pin = out.strip().splitlines()[-1]
    if not release and pin and pin != "None" and pin != current_pin("transformers"):
        print(f"transformers pin for {date}: {pin}", flush=True)
        set_pin("transformers", pin)
        sh("pixi", "install", "-e", "hf")
    if bench:
        sh("pixi", "run", "-e", "hf", "bench", *(["--models", *models] if models else []),
           *(["--runs-dir", runs_dir] if runs_dir else []))


def main() -> None:
    pin_after = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--pin-after=")), None)
    models_arg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--models=")), None)
    models = [m for m in models_arg.split(",") if m] if models_arg else None
    setup_only = "--setup-only" in sys.argv[1:]
    runs_dir = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--runs-dir=")), None)
    dates = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not dates:
        raise SystemExit(__doc__)
    failed = []
    for d in dates:
        try:
            run_date(d, models, bench=not setup_only, runs_dir=runs_dir)
        except subprocess.CalledProcessError as e:
            print(f"!! {d} failed: {e}", flush=True)
            failed.append(d)
    if pin_after:  # torch, checkout and transformers pin back to that nightly, no bench
        run_date(pin_after, bench=False)
    print("done; failed dates:", failed or "none")


if __name__ == "__main__":
    main()

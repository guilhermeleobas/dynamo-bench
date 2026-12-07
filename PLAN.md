# dynamo-bench — plan

Goal: every Saturday, compile 22 HuggingFace models with Dynamo against that day's PyTorch nightly,
record **where Dynamo tracing time goes** (bytecode tracing, guard build, guard eval, restarts, …),
and publish the results to a custom GitHub Pages dashboard.

The tooling has three layers:

- **pixi** owns the environments.
- **dynamo-bench** runs pytorch's HF benchmark runner per model and collects the per-phase breakdown.
- **Storage and dashboard**: append-only CSV files → per-page JSON built at deploy time → a static GitHub Pages site.

---

## 1. Decisions

| # | Decision | Status |
|---|----------|--------|
| D1 | Cadence | **Weekly, Saturday 23:00** (bench machine local time, cron `0 23 * * 6`). Each run uses that Saturday's torch nightly. |
| D2 | Hardware | **Bench machine, CPU only.** AMD Ryzen Threadripper 3970X (Zen 2, 32 cores / 64 threads, 1 NUMA node), 251 GB RAM. Shared machine (several logged-in users, load avg ~1–2.5 at the time of checking). Noise controls: pin each benchmark process to one physical core away from cpu 0 (e.g. `taskset -c 8`) and keep its SMT sibling (cpu 40) idle; `OMP_NUM_THREADS=1`; governor is `schedutil`, so ask the admin to switch it to `performance` during the run (needs root), else record it; log `uptime` and logged-in users with each run. Disk: `/home` has 261 GB free (92% used) and `/` has 122 GB free. Estimated need is 10–15 GB (pixi envs + HF weights), so `/home` is fine; prune old pixi caches monthly (`pixi clean cache`). |
| D3 | Backend | **`aot_eager`** for the weekly runs: Dynamo + AOTAutograd, no Inductor. The Dynamo-only number is the Dynamo buckets of that run (`dynamo_total` = total − AOTAutograd); AOTAutograd is its own bucket. `--backends eager` stays available as an opt-in, but the dashboard shows aot_eager only. |
| D4 | Torch source | **Nightly wheel (CPU index)**, re-resolved by `pixi update torch` at the start of each run and committed in `pixi.lock` with the results. The pytorch checkout for the runner scripts is pinned to the wheel's `torch.version.git_version`. |
| D5 | Where it runs | **Bench machine** (qgpu1, a 2970WX), via a user crontab there (`0 23 * * 6 $HOME/git/dynamo-bench-weekly/scripts/weekly.sh`, machine time is UTC). The script waits for a quiet machine, retries busy runs, commits `runs/<date>_<commit>/` to `main` in its clone (`~/git/dynamo-bench-weekly`). qgpu1 has no GitHub key, so a Claude scheduled task on a laptop pulls new run dirs every Sunday, commits them and pushes; the Pages workflow rebuilds the dashboard. Logs: `~/.local/state/dynamo-bench/weekly-<date>.log`. |
| D6 | Dashboard | **Custom static dashboard on GitHub Pages** (§6), fed from CSV (§5). |
| D7 | Python | **3.12** for everything. |
| D8 | Models | **22 HuggingFace models** (§2). |

---

## 2. Models: HuggingFace

A fixed list of **22 models** from pytorch's HF suite, kept in `config.py`. The first 15 were
hand-picked, each for a different architecture or Dynamo stress point:

| Model | Why |
|-------|-----|
| `BertForMaskedLM` | Classic encoder; the baseline |
| `GPT2ForSequenceClassification` | Classic decoder |
| `T5ForConditionalGeneration` | Encoder-decoder |
| `AllenaiLongformerBase` | Heavy Python control flow; historically graph-break prone |
| `openai/whisper-tiny` | Audio encoder-decoder |
| `AlbertForMaskedLM` | Encoder with one layer's weights shared across all layers |
| `DistilBertForMaskedLM` | Small encoder (6 layers) |
| `OPTForCausalLM` | Decoder-only LLM (default config, 125m-sized; 2048-token input). Replaced `DebertaV2ForMaskedLM`, whose transformers 5.14.1 code calls `torch.jit.script`, which these nightlies no longer have |
| `XLNetLMHeadModel` | Two-stream attention; Python-heavy |
| `GoogleFnet` | FFT token mixing instead of attention |
| `MobileBertForMaskedLM` | 24 bottleneck layers; a big graph |
| `YituTechConvBert` | Convolution + attention (span-based dynamic conv) |
| `BartForCausalLM` | BART decoder |
| `GPTNeoForCausalLM` | Alternating local/global attention |
| `M2M100ForConditionalGeneration` | Encoder-decoder translation model |

`Qwen/Qwen3-0.6B` was on this list until December 2026 and was dropped: its fixed 1000-token input
makes each model process take ~12 min on one core (eager warm-up plus 5 compiled calls).

The other 7 come from the rest of `huggingface_models_list.txt`:
`BlenderbotForConditionalGeneration`, `ElectraForCausalLM`, `GPTJForCausalLM`, `LayoutLMForMaskedLM`,
`PegasusForCausalLM`, `TrOCRForCausalLM`, `XGLMForCausalLM`. They were added in December 2026
(aot_eager, ~1.3–7.2 s per rep). Ten more from that file were benchmarked too, then left out as
near-duplicates of an architecture already listed, so one regression doesn't show up as several rows:
`T5Small` and `MT5ForConditionalGeneration` (T5), `DistillGPT2` (GPT2),
`GPTNeoForSequenceClassification`, `GPTJForQuestionAnswering`, `BlenderbotForCausalLM`,
`MBartForCausalLM` and `PLBartForCausalLM` (Bart), `RobertaForCausalLM` and `MegatronBertForCausalLM`
(Bert). Their rows stay in `runs/` but the dashboard doesn't show them.

In December 2026 all six runs (2026-10-24 to 2026-11-28) were rerun on one machine (a Threadripper
2970WX), aot_eager only, replacing the earlier mixed-machine runs and their eager
rows. Left out: `DebertaV2ForMaskedLM` (above), the license-gated `meta-llama/Llama-3.2-1B`,
`google/gemma-2-2b` and `google/gemma-3-4b-it`, `Qwen/Qwen3.5-0.8B` and
`mistralai/Mistral-7B-Instruct-v0.3` (each over 10 min per model process), and `openai/gpt-oss-20b`
(too big for CPU RAM).

The dashboard also has the PyTorch releases 2.12.1, 2.13.0, 2.14.1 and 2.15.0 (latest patch of each,
CPU wheels), run once in December 2026 on the same machine and shown before the nightlies
(`pixi run backfill 2.12.1 ... --pin-after=<date>`; run dirs `runs/v<version>_<commit>/`). They use
pytorch's benchmarks at the release commit but keep transformers at the nightlies' pin, so only torch
changes.

None of these is license-gated. The list changes only when we edit it.

Rules:
- Check out pytorch at the nightly's own commit (`torch.version.git_version`), so the runner scripts match the wheel.
- Run **inference only**.
- Load models through pytorch's `benchmarks/dynamo/huggingface.py` (`HuggingfaceRunner.load_model`), inference, batch size 1.
- **One process per model** (pinned with `taskset`, 1 thread): import, load the model, one eager forward and a toy compile (warm-up; the toy compile is recorded as `startup_compile_s`). Then **5 repetitions in the same process**, each: `torch._dynamo.reset()`, clear compilation metrics / `compile_times` / counters, clear the sympy interning cache (as `pr_time_benchmarks/benchmarks/benchmark_base.py` does), `gc.collect()`, reset the instrumentation counters, `torch.compile(model, backend="aot_eager")`, one call.
- Report the median of the 5 and the stddev; also keep rep 1's total as `first_rep_total` (the coldest rep; later reps run on warmer caches). Runs before December 2026 used one process per repetition.
- **Compile-only mode**: one compiled forward call per repetition, no runtime measurement. Tracing cost doesn't depend on batch size (static shapes).

**Runtime budget** (estimate; M1 replaces it with measured numbers):

| Part | Estimate |
|------|----------|
| Setup (`pixi update torch`, env sync, pytorch checkout) | ~5 min. First run only: +5–10 min for HF weight downloads |
| 5 small models (load + warm-up + 5 reps in one process, aot_eager) | ~25 s–1 min each, ~5 min |
| The 10 models added Dec 2026 (same procedure) | ~1 min each, ~11 min (measured) |
| The 7 models added later in Dec 2026 | ~2–3 min each, ~20 min (on a 2970WX) |
| Export + push | < 1 min |
| **Total** | **~45 min** (on a 2970WX), done before midnight Saturday |

Hard cap: a 30 min timeout per model process (covers load, warm-up and all reps) and a 3 h timeout for the whole run.

### 2b. Microbenchmarks

Microbenchmarks: deferred.

---

## 3. Metrics: compile-time breakdown

The source is `torch._dynamo.utils.CompilationMetrics` (one record per compiled frame) plus
`compile_times(aggregate=True)` for the `dynamo_timed` events.

| Bucket | Field / event |
|--------|---------------|
| Total frame compile (Dynamo + AOTAutograd) | `entire_frame_compile_time_s` (includes the backend call) |
| Dynamo-only compile | `dynamo_total` = total − AOTAutograd |
| AOTAutograd | `backend_compile_time_s` / `OutputGraph.call_user_compiler` under aot_eager; also `aot_autograd_cumulative_compile_time_us` |
| AOTAutograd parts (PyTorch timers only) | `aot_total` = `create_aot_dispatcher_function`; `aot_metadata` = `aot_collect_metadata`; `aot_joint_graph` = `aot_trace_joint_graph` (0 for inference); `aot_other` = total − metadata − joint graph (graph capture, compile and other, not timed separately) |
| Dynamo bytecode tracing | `bytecode_tracing` − restarts (the timer stops before `compile_subgraph`, so the backend call is not inside it) |
| Guard **build** | `build_guards` |
| Guard **eval** (per call) | `guard_latency_us`, re-measured with N iterations (see note) |
| Backend (sanity check, should be ≈ 0) | `OutputGraph.call_user_compiler`, `backend_compile_time_s` |
| Restarts | `dynamo_time_before_restart_s` |
| Other / unaccounted | total − (tracing + guard build + backend + restarts) |
| Counts | graphs, graph breaks, recompiles, `guard_count`, `shape_env_guard_count` |
| Tracing sub-phases (nest; not additive) | `variable_builder_call` (variable building, from sources), `wrap_to_fake_tensor_and_record` + `get_fake_value` (fake tensors), `create_proxy` (graph nodes) |
| (rule) | Only phases PyTorch times itself (dynamo_timed events, CompilationMetrics fields). No runner-side timers; finer splits (side-effect codegen, AOT graph capture vs compile) would need timers upstream. |
| Guards by type | walk of every compiled frame's guard tree, leaf guards counted by C++ class (`TENSOR_MATCH`, `TYPE_MATCH`, …); relational guards counted once. Per-type eval time is not measurable from Python. |
| Startup compile | the warm-up toy compile at the start of each model process |
| First-rep total | total of repetition 1 (coldest) |

**Guard-eval note**: upstream measures `guard_latency_us` with `n_iters=1` after a cache flush
(`torch/_dynamo/guards.py:6101`), which is noisy. We'll re-measure with
`profile_guard_manager(root, f_locals, N=1000)` and report the median. Not implemented yet: the site shows upstream's single measurement, summed over frames.

Compare numbers only against our own history. HUD's compile-time numbers come from a different
setup and are not comparable.

---

## 4. Noise control and regression detection

**Env hygiene**: set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `taskset` pinning in the pixi
tasks. Timeout: 30 min per model.

**Regression flag** (computed at site build time from the CSVs):
- A metric is flagged when this week's value differs from the median of the previous 4 runs by **> 3 × stddev and > 5%**.
- Count metrics (graphs, graph breaks, recompiles, guard count) are flagged on **any** change.
- If a flag needs confirming, rerun that model by hand on both nightlies, alternating runs.

---

## 5. Result storage

Data volume: about 22 models × ~10 metrics ≈ **~220 rows per week, ~11k rows per year**.

**CSV only.**

| Layer | Format | Where |
|-------|--------|-------|
| Source of truth | One directory per run: `runs/<date>_<torch-commit>/{meta.json, models.csv, status.csv, pixi.lock}` | `data` branch, committed every week. Files are only added. A bad run is deleted by removing its directory. |
| Dashboard data | Pre-aggregated JSON per view (e.g. `overview.json`, `model/<name>.json`) | Generated from `runs/` with pandas at build time, deployed with the site, **not committed** |
| Download | `all_models.csv` (every run concatenated) | Generated at build time, linked from the site |

**Columns** (long format, one value per row):
- `meta.json`: `schema_version, run_id, date, torch_version, torch_commit, transformers_version, python, host, cpu_model, load_avg, pixi_lock_hash`
- `models.csv`: `model, backend, metric, value, unit, stddev, n`, where `metric` ∈ §3 buckets and counts, plus `guard_type:<TYPE>` rows (schema 2; schema-1 runs have no `backend` column and are read as eager)
- `status.csv`: `model, backend, status, error`, where status ∈ pass / fail / timeout, so failures show on the dashboard instead of disappearing

**Raw dump (source of truth)**: `runs/<run>/raw/<model, / → __>.json.gz` (gzip JSON, one file per
model per run, committed with the run; non-aot_eager backends get a `.<backend>` suffix) holds
everything PyTorch itself recorded plus the runner's own measurements:
`{model, backend, torch_version, torch_commit, batch_size, startup_compile_s, blobs, reps: [{rep,
first_rep, first_call_s, guard_types, events_s, event_durations_s, compilation_metrics, counters}]}`.
`events_s` is `compile_times(aggregate=True)`, `event_durations_s` is `compilation_time_metrics`
(one entry per call), `compilation_metrics` is every `CompilationMetrics` record (one per frame, all
fields), `counters` is `torch._dynamo.utils.counters`, and `guard_types` is the guard-tree hook's
count by type. Strings of 256+ chars in the records (the config dumps, `graph_node_shapes`) are
stored once in `blobs` by hash and referenced as `{"$blob": hash}` (`derive.expand_blobs` restores
them). Everything is read after the timed compile and call, so no measured number changes. The
worker rewrites the file after every rep, so a failed or timed-out model keeps the reps it
finished, or has no file.

**models.csv is derived from raw/**: `dynamo_bench/derive.py` (no torch) holds the per-rep bucketing
and the median/stddev aggregation. The runner writes raw/, status.csv and meta.json, then calls
`derive.derive_run`; `pixi run -e site derive <run> | --all` does the same for an existing run.
Only models that passed in status.csv get rows. Runs without raw/ (everything before this change) are
skipped and keep their models.csv. The site build reads only the CSVs and ignores raw/. Size: about
12 KB per model (the DistilBert file with 5 reps is about 12.5 KB), so roughly 0.2-0.5 MB per run.
`pixi run -e site raw-summary <run>` prints a raw dir. `pixi run -e site timers <run> [--model NAME]` prints PyTorch's dynamo_timed timers as a tree per model (median over reps; nesting from a fixed parent map in `dynamo_bench/timers.py`, since PyTorch keeps durations but no start times; "(no timer)" rows are a parent minus its children).

`run_id` is the directory name, so it isn't repeated inside the CSVs. `host` is recorded as a
generic label (e.g. `bench-1`), not the machine's real name.

---

## 6. Dashboard (GitHub Pages)

A static site built by a GitHub Actions workflow on every push to `data`.

**Stack**: plain HTML, no framework or build step. Charts use Chart.js 4.4.1 (bars and lines) and
d3 7.9.0 + d3-flame-graph 4.1.3 (the Run details timer flame graph), loaded from jsDelivr at pinned
versions; offline, each chart shows a short note and the tables and text still render. Pages load
only the pre-built data file.

**Layout reference: rustc-perf (perf.rust-lang.org).** It solves the same problem (compiler
compile time per commit), so the site copies its structure. Pages, with the run-to-run comparison as the home page:

1. **Compare** (home; default = latest run vs the previous one):
   - Selectors: backend (only backends with data; default aot_eager), base run, target run (any two), metric (total (Dynamo + AOTAutograd), Dynamo-only, bytecode tracing, guard build, restarts, AOTAutograd, guard eval, counts, sub-phases, startup compile, first-rep total). A one-sentence description of the selected metric sits under the selectors.
   - Header: both torch commits with a **commit-range link** (`github.com/pytorch/pytorch/compare/<base>...<target>`), transformers versions, and a warning if the pin differs.
   - **Summary table** (rustc-perf style): rows Regressions ❌ / Improvements ✅ / All, columns count, range (min–max %), mean %; plus the **geomean change** across the models.
   - **Detail table**, one row per model: % change (colored), base value, target value, significance threshold, significance factor (|change| / threshold), link to that model's graph. Sortable; non-significant rows hidden behind a "show all" toggle.
2. **Graphs**: the stacked breakdown of the latest run (AOTAutograd as a 5th segment under aot_eager), an "Inside bytecode tracing" sub-phase table, a "Guards by type" table (changes vs previous run marked), then per-model time series for the chosen metric and backend (small multiples), with the metric's description. Clicking a point opens Compare for that run vs the one before.
3. **Runs** (status): one row per run, newest first, with date, torch commit, transformers version, host load, pass/fail, and a geomean % badge vs the previous run linking to Compare.
4. **Help**: what each metric means (§3), how significance works, and how the numbers are measured (§2).

**Significance** (replaces the fixed 5% / 3σ rule of §4 once there is history): like rustc-perf, each
model × metric gets a noise threshold from its own history, the upper Tukey fence (Q3 + 1.5 × IQR)
of past absolute run-to-run % changes. Until a series has 8 changes, fall back to the §4 rule.
Count metrics are significant on any change.

**Pipeline**
1. Bench machine (Saturday 23:00): `pixi run all` → writes `runs/<date>_<commit>/` → commits and pushes to `data`.
2. GitHub Actions (on push to `data`): `pixi run site`
   - reads every `runs/*/` CSV with pandas
   - writes the per-view JSON files and the concatenated download CSV
   - copies the static HTML
   - deploys with `actions/deploy-pages`

---

## 7. Environments (pixi)

`pixi.toml` is the only environment definition. Both the bench machine and GitHub Actions use only `pixi run <task>`.

**Features**
| Feature | Contents |
|---------|----------|
| `base` | python 3.12.*, `torch` nightly (CPU index), numpy, pandas |
| `hf` | Everything in `pytorch/.ci/docker/ci_commit_pins/huggingface-requirements.txt` (today: `transformers==5.14.1`, `soxr==0.5.0`), plus `accelerate`. One environment for all models, the same way pytorch CI runs them. |
| `site` | python + pandas only (no torch), so the Pages build stays fast |

**Environments**: `hf = [base, hf]`, `site = [site]`.

**Tasks**: `fetch-pytorch`, `bench` (all models, aot_eager; `--models` for a subset → `runs/` CSVs), `build-site`, `serve`, `backfill`.

**HF environment notes**:
- `huggingface_llm_models.py` runs `pip install git+…transformers` if `transformers` is missing. Set `PIP_NO_INDEX=1` in the `bench-hf` task so a broken environment fails loudly.
- Set `HF_HOME` on a persistent disk so weights are downloaded only once.
- When the pytorch pin changes, update `pixi.toml` in the same run. `transformers_version` in `meta.json` records it.

**Nightly pinning**:
1. Run `pixi update torch` at the start of each run.
2. Commit the new `pixi.lock` alongside the results.

Points to verify in pixi:
- Selecting the nightly index through `[pypi-options]` (`index-url` / `extra-index-urls`).
- Allowing pre-release versions for `torch` only.

---

## 8. Repo layout

```
main branch
  pixi.toml / pixi.lock
  dynamo_bench/
    config.py                   # model list, thresholds, timeouts
    env.py                      # run metadata (port from old run.py)
    run_hf.py                   # upstream HF runner, one process per model
    collect.py                  # CompilationMetrics → rows
    export.py                   # raw output → runs/<id>/*.csv
    site/build_views.py         # runs/*.csv → per-view JSON + download CSV
  site/                         # static HTML/JS/CSS
  .github/workflows/pages.yml   # on push to data → build + deploy

data branch
  runs/<date>_<commit>/{meta.json, models.csv, status.csv, pixi.lock}
```

---

## 9. Milestones

| M | Deliverable | Estimate |
|---|-------------|----------|
| M0 | `pixi.toml` with the `hf` and `site` environments and torch nightly resolving | 0.5 day |
| M1 | One model (`BertForMaskedLM`) → CompilationMetrics → `runs/` CSV | 0.5 day |
| M2 | `build_views.py` + minimal Pages site (overview page only), deployed | 1 day |
| M3 | All 6 models with timeouts, plus the guard-eval N-iter measurement | 1 day |
| M4 | Weekly cron on the bench machine, `data` branch push, remaining dashboard pages | 1 day |

Total to first published page (M0–M2): about 2 days. Full plan: about 4 days.

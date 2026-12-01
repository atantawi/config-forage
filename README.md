# config-forage

BSA (biased sampling) search over LLM serving configurations, scored by the
[BLIS](https://github.com/inference-sim/inference-sim) simulator.

Given a model, a GPU type, a GPU budget, a workload and a latency SLO, config-forage searches the
deployment space (topology `tp`/`dp`/expert parallelism, single- or multi-node, vLLM engine knobs,
the llm-d router's configuration) for the configuration with the highest SLO-feasible throughput per GPU. The search is a
categorical generator with a smoothed elite update, steered by product-of-experts *biasers*: exact
topology feasibility, diagnostic rules read from BLIS output, and a prior transferred from an
earlier search. The repo also ships the baselines (random, Optuna TPE, SMAC3, the upstream
coordinate heuristic, coordinate ascent) and a benchmark harness that measures every method against
a full grid at equal BLIS-run budgets.

It addresses the problem of
[inference-sim/blis-config-search](https://github.com/inference-sim/blis-config-search), and reuses
its BLIS runner and topology rules (see `NOTICE`). Design: `docs/specs/2026-10-28-config-forage-design.md`.

## Install

Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run pytest -q          # unit tests; the BLIS-marked tests skip without BLIS
```

## BLIS setup

Four stacks are pinned (`config_forage/blis/stacks.py`). v0.14.0 is inference-sim v0.14.0 (`f2ba6bb`,
latency kernel v0.4.0, blis-vllm v0.32.0), blis-catalog 0.3.0 and blis-registry v0.2.0, with
`engine_version: "0.29.0"`. Every existing space runs on it. v0.15.0 is inference-sim v0.15.0
(`762f160`, kernel v0.5.0, blis-vllm v0.32.0-blis.1), blis-catalog 0.5.0 and blis-registry v0.3.0,
with `engine_version: "0.32.0"`. v0.16.0 is inference-sim v0.16.0 (`3f4998e`, blis-substrate v0.13.0,
blis-vllm v0.32.0-blis.2, router v1.0.0-blis.3), also on `engine_version: "0.32.0"`. It prices with the
catalog and registry embedded in the binary: config-forage passes no `--catalog`/`--registry`, hides
`BLIS_CATALOG`/`BLIS_REGISTRY` from BLIS, and refuses a Result whose `data` source is not `embedded`.
`BLIS_CATALOG`/`BLIS_REGISTRY` point into a blis-substrate checkout at v0.13.0, the same data, which
config-forage reads workload presets and model graphs from. v0.16.0 prints Result schema 2
(`config_forage/blis/result_doc.py`), and it refuses `scheduler` and `preemption_policy` (both are
deprecated in v0.16.0; on engine 0.32.0 only fcfs is priced). Its fold and inert-field tables were
measured again on it (`docs/experiments/v016-folds.md`). v0.20.0 is inference-sim v0.20.0 (`3f4234d`,
vLLM 0.34.0, router v1.0.0-blis.6), with the substrate a directory of inference-sim itself; its space
states `engine_version: "0.34.0"`. The data is embedded as on v0.16.0, and `BLIS_CATALOG`/`BLIS_REGISTRY`
point into `inference-sim/substrate`. The scenarios it writes state `engine: {kind: vllm}` and no release
(the build fixes it), spell `cache_dtype` and `cudagraph_mode` as vLLM does (`kv_cache_dtype`,
`compilation_config.cudagraph_mode`), and write the `eplb` block as `enable_eplb` beside `eplb_config`.
An unstated `cudagraph_mode` is left to the engine (vLLM 0.34.0's FULL_AND_PIECEWISE), not filled in as
PIECEWISE; so set, 12/12 sampled rows of public blis-config-search's v0.20.0 kimi report reproduce
bit-exactly.
It reads Result schema 4 (the same fields as schema 2) and refuses `scheduler` and `preemption_policy`
(removed in v0.19.0). Its tables: `docs/experiments/v020-folds.md`. A space must state its stack's engine version. Go ≥ 1.27.2 is
required to build the simulator. Results from the earlier v0.10.0 stack (S-mid v2, `results/s-mid3`)
are kept as an archive. Their cache keys carry the old pins, so they never mix with new runs.

```sh
scripts/setup_blis.sh ../blis-stack-v014 v0.14.0   # clones, verifies the pinned commits, builds; idempotent
scripts/setup_blis.sh ../blis-stack-v015           # BLIS v0.15.0 (the script's default), for a space with stack: v0.15.0
scripts/setup_blis.sh ../blis-stack-v016 v0.16.0   # BLIS v0.16.0 and a blis-substrate v0.13.0 checkout
scripts/setup_blis.sh ../blis-stack-v020 v0.20.0   # BLIS v0.20.0; catalog and registry in its substrate/
```

A space runs on the stack its `stack:` field names (absent: v0.14.0), and the runner refuses a
`BLIS_BIN` built from another commit, or a catalog or registry at another tag.

It ends by printing four exports; set them in your shell:

| variable | meaning |
|---|---|
| `BLIS_BIN` | the `blis` binary built from inference-sim |
| `BLIS_CATALOG` | the blis-catalog checkout (models, hardware) |
| `BLIS_REGISTRY` | the blis-registry checkout (cost models) |
| `BLIS_SCENARIOS` | a scratch directory for generated scenario files |

`uv run pytest -m blis -q` then runs the real-BLIS smoke test.

## Workflow

A space is a YAML file (`spaces/`): the scenario (model, hardware, workload, GPU budget, SLO,
headroom, requests per point) and the knobs with their values. Adding a knob is a pure YAML addition.
`spaces/screen/` holds wide screening spaces for `scripts/sensitivity.py`. Their one-axis spreads
decide which knobs a benchmark space pins:

```sh
# 0. Screen: vary one knob at a time around a base; repeat at several bases (a gated knob is
#    varied only at a base where it applies). --jsonl keeps the records; stdout adds the tables.
uv run python scripts/sensitivity.py spaces/screen/glm53-h100-chatbot-32-screen.yaml --cache cache \
    --base '{"tp":8,"dp":2}' --jsonl results/screen-mn/sensitivity.jsonl
```

```sh
SPACE=spaces/glm53flash-h100-chatbot-16.yaml    # S-mid v3; S-mn: spaces/glm53-h100-chatbot-32.yaml

# 1. Ground truth: probe every feasible config once (resumable).
uv run cf-grid $SPACE --cache cache --out results/s-mid-v3/grid.jsonl --workers 9

# 2. Benchmark: each method x seed to a budget of unique BLIS runs (resumable, shared cache).
uv run cf-bench $SPACE --cache cache --out results/s-mid-v3/runs --budget 1000 --seeds 0-9 --jobs 2 \
    --methods bsa,bsa-feas,bsa-diag,random,tpe,smac,incumbent,coord-ascent

# 3. Analysis: regret vs budget, runs to within 1%, Wilcoxon tests (table.md, regret.png, runs_to_1pct.png).
uv run cf-analyze results/s-mid-v3/runs --grid results/s-mid-v3/grid.jsonl --out results/s-mid-v3/analysis
#    optionally rescore each method's top 10 configs on held-out workload seeds 1-3 (needs BLIS):
uv run cf-analyze results/s-mid-v3/runs --grid results/s-mid-v3/grid.jsonl --out results/s-mid-v3/analysis \
    --heldout 10 --space $SPACE --cache cache
```

The `tpe-batch` arm (ladder spaces only) is TPE as a batched sweeper runs it:
- `TPESampler(multivariate, group, constant_liar)` with Optuna's default startup;
- rounds of up to 8 configs, evaluated in parallel and told back in trial order;
- each round sized so that every config climbing every rung still fits the remaining budget.

Plain `tpe` asks one config at a time.

Without `--grid` (a space too large to enumerate), cf-analyze reports the best score found instead of
regret. `cache/` holds content-addressed BLIS results, so repeated runs are free.

Resuming is guarded by `space_hash` (a hash of the parsed scenario and knobs) and the BLIS pins.
cf-bench keeps both in `manifest.json`, and cf-grid in `<out>.meta.json`. Each refuses to resume into
results of another space or another BLIS stack, so use a fresh `--out` after editing a space or
upgrading BLIS. The code revision is recorded, not checked: every trace carries
`extra["provenance"]` (git sha, dirty flag, pins), and the manifest and sidecar log each call.
cf-analyze warns, in table.md too, when the traces span several revisions or a dirty checkout. It
refuses runs and a grid whose hashes differ, and warns when either hash is missing. Held-out rescoring counts a failed seed as zero throughput,
and it reports the failures and the mean over successes.

A knob with `requires` (e.g. `active_request_scorer_weight` under
`endpoint_picker_config: inflight-load`) is structural: every
sampler leaves it unlabelled where it does not apply, and the objective canonicalizes decisions, so a
stray label never costs extra runs.

## Router knobs

BLIS (from v0.12.0) routes only through the embedded llm-d router, which an EndpointPickerConfig
configures. A space states it with flat knobs (`config_forage/router.py`):

- `endpoint_picker_config` picks a family: `load-only`, `inflight-load` or `prefix-affinity`. These
  are the configs BLIS ships in `examples/llm-d`.
- `<scorer>_weight` knobs override that family's scorer weights, e.g.
  `kv_cache_utilization_scorer_weight` or `active_request_scorer_weight`.

The runner writes the resulting config next to the scenario. The cache key covers that config, not
just the knob values. `routing_policy`, `routing_scorers` and `admission_policy` are refused.

Families can also come from files. The scenario names them in `router_files: {name: path}`, each path
relative to the space file. An `endpoint_picker_config` value naming one runs that EndpointPickerConfig
as is:
- the name must not shadow a built-in family;
- a `<scorer>_weight` knob cannot override it;
- the space hash covers the files' contents, so editing one stops a resume into old results.

## Ladder scoring

A space may set `scoring: ladder` and `concurrency: [c1, c2, ...]` (strictly ascending) in its scenario
(example: `spaces/examples/ladder-example.yaml`, v0.15.0, kimi-k2.5 on H200). Scoring is the default
`probe` otherwise. The ladder differs from the probe:

- There is no C* search and no headroom: the config runs at each rung in order.
- A rung is servable if its SLOs hold on the worst instance (the max of the aggregate and every
  instance's p99). ITL is divided by the acceptance length when speculative decoding reports one;
  `ttft_p99_ms` and `e2e_p99_ms` are caps on top of it.
- With `early_stop` (default true) the climb stops at the first unservable rung (with no SLO declared,
  when rounded tok/s/GPU falls below the previous rung's); skipped rungs are in `diagnostics["skipped"]`.
- There is no shed guard (the probe keeps its own): a rung that sheds requests is judged on its metrics.
- The score is minus the best servable exact tok/s per GPU over the rungs; the value rounded as
  reported is in `diagnostics["best_rounded"]`. A config with no servable rung scores None.
- `c_star` is None. The budget unit is the rungs run (distinct cache keys), as for the probe.

`cf-grid` rows of a ladder space add `scoring` and `best_rounded`; a probe space's rows keep their keys.

Earlier results are v0.14.0 and probe-scored. The glm-5.3 models do not run on engine
0.32.0, so a v0.15.0 or v0.16.0 space needs another model (e.g. kimi-k2.5).

## Objective and budget unit

The default probe works as follows.

A config is probed by raising the concurrency c (upstream's ladder, then doubling up to 4096) until
the SLO (p99 ITL, plus p99 TTFT if set) fails, then bisecting to C*, the largest passing
concurrency. Its score is −(tokens/s per GPU) at c = ⌊h·C*⌋ (h = 0.8 by default); lower is better. A
config that fails at c = 1, or that BLIS rejects, scores None (a failure).

**Budget unit: unique BLIS runs.** One run is one (config, concurrency, seed) simulation; a probe costs
several. Each search counts the distinct runs it touched, cache hits included, so a method's count
does not depend on what other methods ran before it. A config that the topology rules reject is not
sent to BLIS but is charged one run, as if BLIS had rejected it at c = 1. Methods are compared only at
equal unique runs, never at equal configs.

## Results

Two scenarios with full grids as ground truth (BLIS v0.14.0, 1,280 requests per point). Both use
BLIS's 512/512-token `distribution` workload (not chatbot, see Caveats) with an ITL p99 ≤ 20 ms SLO:

| | S-mid v3 | S-mn |
|---|---|---|
| scenario | glm-5.3-flash, 16× H100 | glm-5.3, 32× H100 (multi-node required) |
| configs | 3,840 | 960 |
| optimum (tok/s per GPU) | 67.1 at 2 × tp8 + EP | 25.9 at 2 × tp16 + EP |
| configs within 1% | 105, all in that topology | 21, all in that topology |
| gap to next topology | 16% | 24% |
| default's gap to optimum | 0.11% | 0.51% |
| engine knobs that matter | `max_num_seqs`, only at dp > 1 | none |

In both, one topology (the narrowest tp + EP that fits) carries almost all the signal. Router family
and DP load balancing matter only at dp > 1.

These findings about the shape of the space, for both scenarios, are posted to
[blis-config-search discussion #21](https://github.com/inference-sim/blis-config-search/discussions/21).

**S-mid v2** (BLIS v0.10.0, 80 requests per point; archived) is not comparable. DP lockstep in v0.11.0
flipped its topology ranking, and its short runs were 2–10% off.

The real chatbot preset changes this (`docs/experiments/chatbot-screen.md`, S-chat): the topology
ranking reverses, the default is 56% below the optimum (96.2 at 1 × tp8·dp2 + EP), and `max_num_seqs`
matters only at some topologies. S-chat pins `cudagraph_mode`; with it free (S-chat-large) the optimum
is at least 108.9. A second real-workload scenario is reserved, unpublished, as the clean-room test of
LLM-designed sweeps.

Comparisons of search methods on these spaces (benchmarks, analyses, tuning) are kept in a separate
private repository. This repo ships the harness that produces them (`cf-bench`, `cf-analyze`).

Details:
- `docs/research-log.md`: dated entries.
- `docs/experiments/s-mid-v3-screen.md` and `docs/experiments/s-mn-screen.md`: screens and ground
  truth.
- `docs/experiments/s-mid-grid.md`: the archived v0.10.0 study.
- `docs/experiments/chatbot-screen.md`: the real chatbot screen, S-chat ground truth and `cudagraph_mode`.

## Caveats

- Simulation only. Scores are BLIS predictions at the pinned stack, not measurements on hardware.
- Multi-node instances (tp·dp a multiple of 8 above one node, over an `ib-400g` fabric) are in the
  space. BLIS prices them, but the accuracy dashboard does not score multi-node points against
  hardware, so they are less validated than single-node ones.
- **Pipeline parallelism.** `pp` is a topology knob on stacks whose kernel prices it (v0.15.0, v0.16.0 and
  v0.20.0; refused on v0.14.0). The instance width is tp·pp·dp; the expert-parallel width is tp·dp. pp with dp > 1 is
  refused, as BLIS refuses it.
- **Workload.** Closed-loop `blis run --concurrency` ignores `--workload` and draws from its
  `--prompt-tokens*`/`--output-tokens*` defaults (512/512, max 7000). Every run before the
  2026-10-30 fix (PR #6) passed `--workload chatbot` and drew from those defaults, so both ground truths are
  that `distribution` workload, not chatbot (256/256, max 800/1024). The runner now passes a preset's
  token shape as flags (`config_forage/blis/workloads.py`). Replay workloads (`agentx-mvp`) are refused.
  The RFC #21 posts are [corrected](https://github.com/inference-sim/blis-config-search/discussions/21#discussioncomment-19314444).
- Both ground truths are `distribution` with an ITL-only SLO. Their flatness, the near-optimal default and
  the dead diagnostic biaser (no rule fires) are specific to that setting. In S-mn the default
  topology was chosen before the screen, so its closeness to the optimum is not independent evidence.
- The search uses one workload seed. `cf-analyze --heldout` checks the winners on three others.
- **Probe cost:** a config that fails at c = 1 is charged one run, but on dp16/dp32 shapes that run
  takes 100–250 s at 1,280 requests.

## License

Apache-2.0 (`LICENSE`). Third-party code and rules: `NOTICE`.

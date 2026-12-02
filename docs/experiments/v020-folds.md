# canonical_config folds, the all2all backend and EPLB, re-measured on BLIS v0.20.0

Stack v0.20.0: inference-sim v0.20.0 @ 3f4234d (vLLM 0.34.0+0fda86a35419, router v1.0.0-blis.6, the
substrate a directory of the repository), the catalog and registry embedded in the binary. The scenario
states `engine: {kind: vllm}` and no release. Built natively on arm64 (Go 1.27.4). Script:
`scripts/measure_folds.py`, the same protocol as [v016-folds.md](v016-folds.md); output below
verbatim. Nothing in the v0.20.0 tables (`Stack.measured_folds`, `Stack.inert_block_fields` in
`config_forage/blis/stacks.py`) is copied from v0.16.0.

**Outcome.**
- **Byte-identical:** `long_prefill_token_threshold_zero` and `all2all_default` on both models;
  `eplb_zero_redundant` on both models.
- **Not identical:** `all2all_alias`. pplx, naive and auto price as allgather_reducescatter, and
  flashinfer_all2allv as flashinfer_nvlink_two_sided, but the Result records each rename, as on v0.16.0.
- **Not folded:** `eplb_disabled`. EPLB off alone is identical to unset, but BLIS v0.20.0 refuses EPLB
  off with redundant experts stated (vLLM refuses it at startup), so dropping the block would turn a
  refused config into a run. The script stops at that pair, so the EPLB pair was rerun with
  `--pairs eplb_zero_redundant`.
- **window_size and step_interval:** BLIS refuses them away from vLLM's default, with the reason
  `eplb.window_size (vLLM's eplb_config.window_size) is not modelled` (inference-sim#2430), as v0.16.0
  did. config-forage refuses both before a run, and `--no-inert` skips their pairs.

**The all2all backend and EPLB are priced, though `engines/vllm/fields.json` marks them `not_modelled`.**
At dp = 1, BLIS resolves the all2all backend to none (`resolutions`: "expert parallelism with dp 1"),
so any backend prices as unset there. At dp > 1 the backend moves throughput by up to ×2.6, and
redundant experts move throughput and KV capacity (below). Both stay knobs on v0.20.0, in v0.20.0's
spelling: the `eplb` block is written as `enable_eplb` beside `eplb_config.num_redundant_experts`.

## Bit-exactness against public blis-config-search

12 of 12 sampled rows (random, seed 0, from the 314 colocated rows with no router and no error) of
public blis-config-search's v0.20.0 kimi-k2-5-h200-multidoc report (`79237b96`, #221) reproduce
**bit-exactly** through `run_one`, compared on the report's whole-run figures. This holds only with
`cudagraph_mode` left unstated (`Stack.unstated_defaults`): BLIS v0.20.0 takes an unstated mode as
vLLM's default, FULL_AND_PIECEWISE (`engines/vllm/core/vllm/config.go:974`), and with
ENGINE_DEFAULTS' PIECEWISE stated only the 2 rows that state their own mode match. The rows are not
vendored here.

## minimax-m2.7/h100/chatbot, v0.20.0

`cudagraph_mode` unstated, as v0.20.0 runs it. The EPLB-off pair stops the script (see above), so the
final run selects the other pairs with `--pairs`.

```
stack v0.20.0, engine 0.34.0, minimax-m2.7/h100/chatbot, 1 x tp4*dp2 + EP, c=64, 1280 requests, seed 0; base {'tp': 4, 'dp': 2, 'enable_expert_parallel': True, 'num_instances': 1, 'quantization': 'fp8', 'cache_dtype': 'fp8', 'concurrency': 64}

compared: BLIS stdout less name, runtime.wall_clock_s, runtime.started_utc, input.scenario.name, input.deployment.name, input.deployment.pools[*].engine

| fold / field | claim | identical |
|---|---|---|
| long_prefill_token_threshold_zero | lptt 0 = absent | yes |
| all2all_default | allgather_reducescatter = absent | yes |
| all2all_alias | pplx = allgather_reducescatter | no |
| all2all_alias | naive = allgather_reducescatter | no |
| all2all_alias | auto = allgather_reducescatter | no |
| all2all_alias | flashinfer_all2allv = flashinfer_nvlink_two_sided | no |
| eplb_zero_redundant | eplb on, 0 redundant = eplb on | yes |
| control | lptt 64 != absent | no |
| control | eplb on, 32 redundant != eplb off | no |

identical on every pair: long_prefill_token_threshold_zero, all2all_default, eplb_zero_redundant
not identical: all2all_alias
```

## kimi-k2.5/h200/chatbot, v0.20.0

tp8·dp2 (two nodes). The fold base states `quantization: fp8`, carried over from the v0.16.0
fixtures, though kimi-k2.5's checkpoint is int4. With fp8 stated, under the engine's default
cudagraph mode (FULL_AND_PIECEWISE), tp4·dp2 leaves no room for KV on H200 on this stack (127.6 GiB
of fixed occupancy per rank against a 125.8 GiB budget; 127.3 GiB with PIECEWISE stated), and at
tp8·dp1 (one node) each rank has 0.81 GiB of KV available against the 1.07 GiB it needs for one
32768-token request (the engine's startup check, applied per worker). The tp8·dp2 fold base below runs
with fp8 stated in the same mode. With the checkpoint's own int4 weights (no `quantization` stated;
fp8 KV, chatbot, c = 64, 256 requests, seed 0), both refused layouts run: tp4·dp2 at 1794.8 tok/s and
tp8·dp1 at 2008.6 tok/s. So these refusals describe the fp8 override, not kimi on H200.

```
stack v0.20.0, engine 0.34.0, kimi-k2.5/h200/chatbot, 1 x tp8*dp2 + EP, c=64, 1280 requests, seed 0; base {'tp': 8, 'dp': 2, 'enable_expert_parallel': True, 'num_instances': 1, 'quantization': 'fp8', 'cache_dtype': 'fp8', 'concurrency': 64}

compared: BLIS stdout less name, runtime.wall_clock_s, runtime.started_utc, input.scenario.name, input.deployment.name, input.deployment.pools[*].engine

| fold / field | claim | identical |
|---|---|---|
| long_prefill_token_threshold_zero | lptt 0 = absent | yes |
| all2all_default | allgather_reducescatter = absent | yes |
| eplb_zero_redundant | eplb on, 0 redundant = eplb on | yes |
| control | lptt 64 != absent | no |
| control | eplb on, 16 redundant != eplb off | no |

identical on every pair: long_prefill_token_threshold_zero, all2all_default, eplb_zero_redundant
not identical: none
```

The first measurement, with PIECEWISE stated, gave the same verdicts, and also:

```
| eplb_disabled | eplb off = absent | yes |
{'eplb': {'enable_eplb': False, 'num_redundant_experts': 32}}: ... [eplb-needs-expert-parallelism] engine.eplb: num_redundant_experts is 32 but enable_eplb is off; engine 0.34.0+0fda86a35419 refuses it at startup (enable EPLB or unset it)
```

## Every all2all backend at dp > 1 (the knob is priced)

Measured with `cudagraph_mode: PIECEWISE` stated (before `unstated_defaults`); the point is that the
backend moves the price, which does not depend on the mode.

minimax-m2.7/h100/chatbot, 1 × tp4·dp2 + EP, fp8, max_num_batched_tokens 2048 (deepep_low_latency
needs 49.8 GiB of DeepEP buffers per rank at 8192), c = 64, 256 requests, seed 0. Whole-run tok/s:

| backend | tok/s |
|---|---|
| unset, naive, allgather_reducescatter, pplx | 2716.15 |
| deepep_high_throughput | 1063.42 |
| deepep_low_latency | 2023.16 |
| deepep_v2 | 1248.38 |
| flashinfer_all2allv, flashinfer_nvlink_two_sided | 2562.42 |
| flashinfer_nvlink_one_sided, mori_high_throughput, mori_low_latency, nixl_ep | 2802.06 |
| moonep | refused: BF16 models only |
| passthrough | refused: needs a self-communicating MoE backend |

## EPLB at dp > 1 (redundant experts are priced)

Also with PIECEWISE stated, written straight to BLIS in v0.20.0's spelling.

minimax-m2.7/h100, 1 × tp4·dp2 + EP, fp8, mnbt 2048, prompt 2048 / output 256, c = 64, 256 requests:

| engine block | tok/s | KV tokens per replica |
|---|---|---|
| (none) | 1984.900 | 1442016 |
| enable_eplb: false | 1984.900 | 1442016 |
| enable_eplb: true | 1984.900 | 1442016 |
| enable_eplb: true, 32 redundant | 1936.941 | 1331408 |
| enable_eplb: true, 64 redundant | 1881.454 | 1220784 |

EPLB on with no redundant experts prices as off: BLIS assumes evenly loaded experts
(`reports.kernel.*.assumptions`: "EPLB is enabled and no profile describes its placement").

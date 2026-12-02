"""Stack v0.20.0 (inference-sim v0.20.0, vLLM 0.34.0, Result schema 4, data in inference-sim's substrate/).

Fixtures are real BLIS v0.20.0 stdout (3f4234d4, native arm64), captured through run_blis's scenario
file and command line, with `request_rows` emptied to keep them small (the parser does not read it):
  result-v020-kimi.json        kimi-k2.5/h200/chatbot, 1 x tp8*dp2 + EP, fp8, c=64, 256 requests, seed 42
  result-v020-kimi-2inst.json  the same with num_instances 2
(v0.16.0's fixtures are tp4*dp2 + EP. With `quantization: fp8` stated, as these fixtures do on kimi-k2.5's
int4 checkpoint, and the engine's default cudagraph mode, that layout leaves no room for KV on H200 on
v0.20.0, 127.6 GiB of fixed occupancy per rank against a 125.8 GiB budget, and at tp8*dp1 each rank has
0.81 GiB of KV available against the 1.07 GiB it needs for one 32768-token request; tp8*dp2, the
fixtures' layout, runs. With the checkpoint's own int4 weights both refused layouts run:
docs/experiments/v020-folds.md.)
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from config_forage.blis import result_doc, run_blis, runner
from config_forage.blis.runner import CachedRunner
from config_forage.blis.stacks import STACKS
from config_forage.space import Scenario

DATA = Path(__file__).parent / "data"
V20 = STACKS.get("v0.20.0")
V16 = STACKS["v0.16.0"]
EP = {"tp": 4, "dp": 2, "enable_expert_parallel": True}
CFG = {**EP, "num_instances": 1}
FIX_CFG = {"tp": 8, "dp": 2, "enable_expert_parallel": True, "num_instances": 1}  # the fixtures' run
FIXTURE = "result-v020-kimi.json"
FIXTURE_2 = "result-v020-kimi-2inst.json"


def _doc(name):
    return (DATA / name).read_text()


def _path(doc, dotted):
    for p in dotted.split("."):
        doc = doc[p]
    return doc


# flat key -> its schema 4 home (inference-sim v0.20.0 testdata/result-field-map.md, the whole-run
# figures), spelled out here independently of the module: the same homes as schema 2
CITED_V4 = {
    "completed_requests": "requests.completed", "still_queued": "requests.queued_at_horizon",
    "still_running": "requests.in_flight_at_horizon", "timed_out_requests": "requests.timed_out",
    "length_capped_requests": "requests.length_capped",
    "total_input_tokens": "reports.engine.cluster.total_input_tokens",
    "total_output_tokens": "reports.engine.cluster.total_output_tokens",
    "vllm_estimated_duration_s": "reports.engine.cluster.simulated_duration_s",
    "responses_per_sec": "reports.engine.cluster.whole_run.responses_per_sec",
    "tokens_per_sec": "reports.engine.cluster.whole_run.tokens_per_sec",
    **{f"{f}_{s}_ms": f"reports.engine.cluster.whole_run.{f}_{s}_ms"
       for f in ("ttft", "e2e") for s in ("mean", "p90", "p95", "p99")},
    **{f"itl_{s}_ms": f"reports.engine.cluster.whole_run.step_interval_{s}_ms" for s in ("mean", "p90", "p95", "p99")},
    "scheduling_delay_p99_ms": "reports.engine.cluster.scheduling_delay_p99_ms",
    "kv_allocation_failures": "reports.engine.cluster.kv_allocation_failures",
    "preemption_count": "reports.engine.cluster.preemptions",
}


# --- the stack entry -------------------------------------------------------------------------------

def test_v020_stack_pins():
    assert V20 is not None
    assert V20.pins == ("inference-sim v0.20.0 3f4234d44395cc0f084a4e7e832047e683d7fbdf", "substrate v0.20.0",
                        "vllm 0.34.0+0fda86a35419", "router v1.0.0-blis.6", "data embedded",
                        "workload as token-shape flags")
    assert V20.sim_sha == "3f4234d44395cc0f084a4e7e832047e683d7fbdf"
    assert V20.engine_version == "0.34.0" and V20.pipeline_parallel
    assert V20.result_format == "result-doc-v4" and V20.embedded_data
    # the catalog and registry are inference-sim's own substrate/ at the release tag
    assert V20.catalog_tag == V20.registry_tag == "v0.20.0"
    assert V20.coefficients == V16.coefficients


def test_older_stacks_keep_their_scenario_spelling():
    for name in ("v0.14.0", "v0.15.0", "v0.16.0"):
        s = STACKS[name]
        assert s.engine_header == "engine_version" and s.engine_key_paths == {} and s.refused_keys == {}


# --- the scenario file -----------------------------------------------------------------------------

def _yaml(stack, engine):
    return run_blis.scenario_yaml("kimi-k2.5", "h200", stack.engine_version, dict(run_blis.PARALLEL_DEFAULTS),
                                  engine, "n", coefficients=stack.coefficients, stack=stack)


def test_v020_scenario_states_the_engine_kind_only():
    """v0.20.0 refuses engine.version: the build fixes the release (stack.json) and the Result records it."""
    y = _yaml(V20, {"max_num_seqs": 8})
    assert "engine:\n  kind: vllm\nmodel: kimi-k2.5\n" in y
    assert "engine_version" not in y and "version:" not in y


def test_v020_scenario_renames_the_engine_keys():
    y = _yaml(V20, {"cache_dtype": "fp8", "cudagraph_mode": "FULL", "max_num_seqs": 8})
    assert '      kv_cache_dtype: "fp8"\n' in y
    assert '      compilation_config:\n        cudagraph_mode: "FULL"\n' in y
    assert "\n      cache_dtype" not in y and "\n      cudagraph_mode" not in y
    assert '      max_num_seqs: 8\n' in y


def test_v016_scenario_unchanged():
    y = _yaml(V16, {"cache_dtype": "fp8", "cudagraph_mode": "FULL"})
    assert 'engine_version: "0.32.0"\n' in y
    assert '      cache_dtype: "fp8"\n      cudagraph_mode: "FULL"\n' in y
    assert y == run_blis.scenario_yaml("kimi-k2.5", "h200", "0.32.0", dict(run_blis.PARALLEL_DEFAULTS),
                                       {"cache_dtype": "fp8", "cudagraph_mode": "FULL"}, "n",
                                       coefficients=V16.coefficients)


def test_v020_scenario_names_differ_from_v016(tmp_path):
    names = {run_blis.write_scenario(str(tmp_path), "kimi-k2.5", "h200", s.engine_version,
                                     dict(run_blis.PARALLEL_DEFAULTS), dict(run_blis.ENGINE_DEFAULTS),
                                     coefficients=s.coefficients, stack=s) for s in (V16, V20)}
    assert len(names) == 2


# --- refusals --------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["scheduler", "preemption_policy"])
def test_v020_refuses_removed_policy_flags(key):
    with pytest.raises(run_blis.ConfigError, match=f"'{key}': .*removed in BLIS v0.19.0"):
        run_blis.classify_config({**EP, key: "fcfs"}, "0.34.0", V20)


def test_v020_keeps_expert_parallel_all2all_and_eplb_as_knobs():
    """At dp > 1 BLIS v0.20.0 prices the all2all backend and redundant experts (v020-folds.md), though
    engines/vllm/fields.json marks them not_modelled."""
    for ep in (True, False):
        parallel, _, _, _ = run_blis.classify_config({**EP, "enable_expert_parallel": ep}, "0.34.0", V20)
        assert parallel["enable_expert_parallel"] is ep
    _, engine, _, _ = run_blis.classify_config({**EP, "all2all_backend": "deepep_high_throughput",
                                                "eplb": {"enable_eplb": True, "num_redundant_experts": 32}},
                                               "0.34.0", V20)
    assert engine["all2all_backend"] == "deepep_high_throughput"
    assert engine["eplb"] == {"enable_eplb": True, "num_redundant_experts": 32}


@pytest.mark.parametrize("backend", ["auto", "mori", "alltoall_batched"])
def test_v020_accepts_the_new_backends(backend):
    assert run_blis.classify_config({**EP, "all2all_backend": backend}, "0.34.0", V20)[1]["all2all_backend"] == backend


def test_v020_refuses_an_unknown_backend():
    with pytest.raises(run_blis.ConfigError, match="not accepted by engine 0.34.0"):
        run_blis.classify_config({**EP, "all2all_backend": "nccl"}, "0.34.0", V20)


@pytest.mark.parametrize("f", ["window_size", "step_interval"])
def test_v020_refuses_unmodelled_eplb_fields(f):
    with pytest.raises(run_blis.ConfigError, match=f"'{f}'.*v0.20.0.*inference-sim#2430"):
        run_blis.classify_config({**EP, "eplb": {"enable_eplb": True, f: 7}}, "0.34.0", V20)


def test_v020_scenario_spells_eplb_as_vllm():
    y = _yaml(V20, {"max_num_seqs": 8, "eplb": {"enable_eplb": True, "num_redundant_experts": 32}})
    assert '      enable_eplb: true\n      eplb_config:\n        num_redundant_experts: 32\n' in y
    assert "eplb:\n" not in y


def test_v020_refusal_is_an_error_row(tmp_path, monkeypatch):
    monkeypatch.setattr(run_blis.subprocess, "run", lambda *a, **k: pytest.fail("BLIS must not run"))
    rec = _run(tmp_path, {**CFG, "scheduler": "fcfs"})
    assert rec["returncode"] is None and "removed in BLIS v0.19.0" in rec["error"]


def test_v016_scenario_keeps_the_eplb_block():
    y = _yaml(V16, {"eplb": {"enable_eplb": True, "num_redundant_experts": 32}})
    assert '      eplb:\n        enable_eplb: true\n        num_redundant_experts: 32\n' in y


def test_v020_needs_its_engine_release():
    with pytest.raises(run_blis.ConfigError, match="not stack v0.20.0's '0.34.0'"):
        run_blis.classify_config(EP, "0.32.0", V20)


# --- schema 4 parsing ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", [FIXTURE, FIXTURE_2])
def test_v4_cluster_matches_document(name):
    doc = json.loads(_doc(name))
    assert doc["schema_version"] == 4
    m, _ = result_doc.parse_result_document(_doc(name), version=4)
    want = {"instance_id": "cluster", **{k: _path(doc, p) for k, p in CITED_V4.items()},
            "injected_requests": doc["requests"]["generated"], "dropped_unservable": 0}
    assert m == want
    assert m["injected_requests"] == m["completed_requests"] == 256


def test_v4_keys_are_the_v016_keys():
    v16, v16_inst = result_doc.parse_result_document(_doc("result-v016-kimi-2inst.json"), version=2)
    v20, v20_inst = result_doc.parse_result_document(_doc(FIXTURE_2), version=4)
    assert set(v16) == set(v20)
    assert [set(i) for i in v16_inst] == [set(i) for i in v20_inst]
    assert [i["instance_id"] for i in v20_inst] == ["instance_0", "instance_1"]
    assert sum(i["completed_requests"] for i in v20_inst) == v20["completed_requests"]


def test_v4_schema_version_must_match():
    with pytest.raises(ValueError, match="schema_version 4.*expected 2"):
        result_doc.parse_result_document(_doc(FIXTURE), version=2)
    with pytest.raises(ValueError, match="schema_version 2.*expected 4"):
        result_doc.parse_result_document(_doc("result-v016-kimi.json"), version=4)


def test_v4_embedded_data():
    result_doc.check_embedded_data(_doc(FIXTURE))


# --- run_one on v0.20.0 ----------------------------------------------------------------------------

def _run(tmp_path, config):
    return run_blis.run_one("blis", "cat", "reg", str(tmp_path), "kimi-k2.5", "h200", "0.34.0", None, 256,
                            42, None, {**config, "concurrency": 64}, stack=V20)


def test_v020_record(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(run_blis.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or
                        subprocess.CompletedProcess(cmd, 0, _doc(FIXTURE), ""))
    rec = _run(tmp_path, {**CFG, "cudagraph_mode": "FULL"})
    assert rec["error"] is None, rec["error"]
    assert rec["metrics"]["injected_requests"] == rec["metrics"]["completed_requests"] == 256
    assert "--catalog" not in seen[0] and "--registry" not in seen[0]
    text = (tmp_path / rec["deployment"]["scenario"]).read_text()
    assert "engine_version" not in text and "compilation_config:" in text


def test_v020_cache_keys_differ_from_v016():
    sc16 = Scenario("kimi-k2.5", "h200", "chatbot", 8, "0.32.0", stack="v0.16.0")
    sc20 = Scenario("kimi-k2.5", "h200", "chatbot", 8, "0.34.0", stack="v0.20.0")
    assert runner.cache_key(CFG, 64, 42, sc16) != runner.cache_key(CFG, 64, 42, sc20)


def test_v020_tables_as_measured():
    """docs/experiments/v020-folds.md: long_prefill_token_threshold 0, allgather_reducescatter and 0
    redundant experts are byte-identical to unset; the aliases are not (the Result records the
    rename), and EPLB off is not folded (BLIS refuses it with redundant experts stated)."""
    assert V20.measured_folds == frozenset({"long_prefill_token_threshold_zero", "all2all_default",
                                            "eplb_zero_redundant"})
    on = {"enable_eplb": True}
    assert run_blis.canonical_config({**CFG, "long_prefill_token_threshold": 0}, "0.34.0", V20) == CFG
    assert run_blis.canonical_config({**CFG, "all2all_backend": "allgather_reducescatter"}, "0.34.0", V20) == CFG
    for alias in ("pplx", "auto", "flashinfer_all2allv"):
        assert run_blis.canonical_config({**CFG, "all2all_backend": alias}, "0.34.0", V20) == \
            {**CFG, "all2all_backend": alias}
    assert run_blis.canonical_config({**CFG, "eplb": {**on, "num_redundant_experts": 0}}, "0.34.0", V20) == \
        {**CFG, "eplb": on}
    off = {**CFG, "eplb": {"enable_eplb": False, "num_redundant_experts": 32}}
    assert run_blis.canonical_config(off, "0.34.0", V20) == off


# --- real BLIS --------------------------------------------------------------------------------------

@pytest.mark.blis
@pytest.mark.skipif(not os.environ.get("BLIS_BIN"), reason="BLIS_BIN not set")
def test_v020_reproduces_its_fixture(tmp_path):
    """The run behind result-v020-kimi.json, through CachedRunner, gives the fixture's metrics exactly."""
    from helpers import blis_env_for
    env = blis_env_for("v0.20.0")
    env.scenarios_dir = tmp_path / "scenarios"
    sc = Scenario("kimi-k2.5", "h200", "chatbot", 8, "0.34.0", stack="v0.20.0", seed=42)
    rec = CachedRunner(env, sc, tmp_path / "cache").run({**FIX_CFG, "quantization": "fp8", "cache_dtype": "fp8"}, 64)
    want, _ = result_doc.parse_result_document(_doc(FIXTURE), version=4)
    assert rec["error"] is None, rec.get("stderr_tail")
    assert rec["metrics"] == want


@pytest.mark.blis
@pytest.mark.skipif(not os.environ.get("BLIS_BIN"), reason="BLIS_BIN not set")
def test_v020_eplb_and_all2all_reach_blis(tmp_path):
    """The v0.20.0 spelling (enable_eplb, eplb_config) runs, and at dp > 1 redundant experts and the
    all2all backend move the price (docs/experiments/v020-folds.md)."""
    from helpers import blis_env_for
    env = blis_env_for("v0.20.0")
    env.scenarios_dir = tmp_path / "scenarios"
    sc = Scenario("minimax-m2.7", "h100", "chatbot", 8, "0.34.0", stack="v0.20.0", seed=0)
    r = CachedRunner(env, sc, tmp_path / "cache")
    base = {**CFG, "quantization": "fp8", "cache_dtype": "fp8"}
    tps = {}
    for name, extra in {"plain": {}, "eplb32": {"eplb": {"enable_eplb": True, "num_redundant_experts": 32}},
                        "deepep_ht": {"all2all_backend": "deepep_high_throughput"}}.items():
        rec = r.run({**base, **extra}, 64)
        assert rec["error"] is None, (name, rec.get("stderr_tail"))
        tps[name] = rec["metrics"]["tokens_per_sec"]
    assert tps["eplb32"] != tps["plain"] and tps["deepep_ht"] != tps["plain"]


def test_v020_leaves_cudagraph_mode_to_the_engine():
    """vLLM 0.34.0's default is FULL_AND_PIECEWISE (BLIS v0.20.0 engines/vllm/core/vllm/config.go:974),
    so an unstated mode is not written as ENGINE_DEFAULTS' PIECEWISE; a stated one is kept."""
    _, engine, _, _ = run_blis.classify_config(EP, "0.34.0", V20)
    assert "cudagraph_mode" not in engine
    assert run_blis.classify_config({**EP, "cudagraph_mode": "NONE"}, "0.34.0", V20)[1]["cudagraph_mode"] == "NONE"
    assert run_blis.classify_config(EP, "0.32.0", V16)[1]["cudagraph_mode"] == "PIECEWISE"

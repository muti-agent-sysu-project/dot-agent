"""No external endpoints. Verify structural effects, score denominators and accounting."""
import json
from types import SimpleNamespace
import sqlite3

import pytest

from dot_agent.research_flow import run_research_flow, replay_after_gold
from eval.research_scores import paired_em, score_item
from eval.research import totals

DOCS = {"P1":"甲的毛利率增长 6 个百分点。","P2":"乙的毛利率增长 4 个百分点。"}
GRAPH = [
    dict(id="x",question="甲增长多少？",deps=[],paragraph_ids=["P1"],kind="fact"),
    dict(id="y",question="乙增长多少？",deps=[],paragraph_ids=["P2"],kind="fact"),
    dict(id="z",question="增长相差多少个百分点？",deps=["x","y"],paragraph_ids=[],
         kind="numeric",expression="@x-@y",unit="个百分点"),
]


def fake_call(*, messages,tier,role,**kwargs):
    data = json.loads(messages[1]["content"])
    if role=="decomposer":
        text = json.dumps({"nodes":GRAPH}) if "JSON" in messages[0]["content"] else "1. 比较甲\n2. 比较乙"
    else:
        ids = data["node"]["paragraph_ids"] if "node" in data else list(DOCS)
        answer = {"P1":"6","P2":"4"}[ids[0]] if "node" in data else "2"
        text = json.dumps(dict(answer=answer,support_quotes=[dict(paragraph_id=i,quote=DOCS[i]) for i in ids]))
    return SimpleNamespace(text=text,tier=tier,error=None,model="fixture",usage_missing=False,
                           call_id=role, prompt_tokens=50, completion_tokens=10,cache_hit_tokens=0)


def run(arm, **kw):
    return run_research_flow("甲乙相差几个百分点？",arm,task_id="test",run_id="test",
                             evidence=DOCS,call=kw.pop("call",fake_call),**kw)


@pytest.mark.parametrize("arm", "ABCDEF")
def test_six_arms(arm):
    r = run(arm)
    assert not r["error"] and r["answer"]=="2"
    if arm in "DEF":
        x,y,z = r["nodes"]
        assert z["start_ms"] >= max(x["end_ms"],y["end_ms"])
        assert z["tier"] == "tool" and z["answer"]=="2" and z["unit"]=="个百分点"
        assert x["tier"]==("cloud" if arm=="D" else "local")


def test_cycle_and_unknown_dep():
    for dep in ["absent","x"]:
        r = run("F",plan=[{**GRAPH[0],"deps":[dep]}])
        assert r["route"]=="direct_fallback" and not r["error"]


def test_missing_local_evidence_and_replay():
    def failed_local(**args):
        res = fake_call(**args)
        if args["tier"]=="local":
            res.text='{"status":"missing"}'
        return res
    base = run("F",plan=GRAPH,call=failed_local)
    assert base["nodes"][0]["attempts"]==["local","cloud"]
    out = replay_after_gold("相差多少？","F",evidence=DOCS,baseline=base,
        replacements={"x":{"answer":"6","support_quotes":[{"paragraph_id":"P1","quote":"6"}]}},
        task_id="d",run_id="d",call=fake_call)
    assert out["replayed_node_ids"]==["z"] and out["nodes"][1]["status"]=="reused"


def test_metrics():
    g = dict(answers=["the Nile"],support_ids=["P1"])
    assert score_item("musique","Nile",["P1"],g)==dict(em=1,primary=1,answer_f1=1.,support_f1=1.)
    assert score_item("musique","",[],g)["em"]==0
    assert paired_em([1]*50,[1]*50)["lower95"] < 0
    assert paired_em([1]*50,[0]*50)["lower95"] > 0


def test_failed_call_accounting(tmp_path):
    from dot_agent.gateway.base import ModelClient
    from dot_agent.types import ModelTier
    from eval.research_gateway import ResearchGateway

    class Offline(ModelClient):
        name = "fixture"
        tier = ModelTier.MC
        async def generate(self, prompt, **kw):
            raise RuntimeError("model_connection_error")
    gateway = ResearchGateway.__new__(ResearchGateway)
    gateway.clients = {"cloud":Offline()}
    gateway.db_path = tmp_path/"calls.sqlite"
    row=run("A",call=gateway)
    assert row["error"] and totals(row["calls"])["unknown"]==1
    with sqlite3.connect(gateway.db_path) as conn:
        assert conn.execute("select call_id,task_id from calls").fetchall()==[(row["calls"][0]["call_id"],"test")]


def test_explicit_official_key_overrides_stale_file(tmp_path, monkeypatch):
    from eval.mmlu_pro import cloud_client
    envfile = tmp_path/"config"
    envfile.write_text("CLOUD_API_KEY=file-only", encoding="utf8")
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "process-only")
    monkeypatch.setenv("CLOUD_BASE_URL", "https://api.deepseek.com")
    assert cloud_client(envfile).api_key == "process-only"
    monkeypatch.setenv("CLOUD_BASE_URL", "http://localhost:9999")
    assert cloud_client(envfile).api_key == "file-only"


def test_official_credential_with_trailing_shell_delimiter(tmp_path, monkeypatch):
    from eval.mmlu_pro import cloud_client
    envfile = tmp_path/"config"
    envfile.write_text("CLOUD_API_KEY=sk-test-only;", encoding="utf8")
    for name in ("CLOUD_API_KEY", "DEEPSEEK_API_KEY", "CLOUD_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert cloud_client(envfile).api_key == "sk-test-only"


def test_controlled_run_resumes_and_charges_shared_plan(tmp_path, monkeypatch):
    from eval import research
    (tmp_path/"manifest.json").write_text("{}", encoding="utf8")
    items = [dict(id="case",dataset="musique",question="相差多少？",evidence=DOCS)]
    monkeypatch.setattr(research,"load_items",lambda *args: items)
    monkeypatch.setattr(research,"load_gold",lambda *args: {
        "case":dict(topology="branch",answers=["2"],support_ids=list(DOCS))})
    monkeypatch.setattr(research,"passage_tokens",lambda *args: 8)
    calls = []
    class Gateway:
        clients = {"cloud":SimpleNamespace(name="cloud:fixture",base_url="http://fixture"),
                   "local":SimpleNamespace(name="local:fixture")}
        def __init__(self,*args): pass
        def preflight(self,tiers): pass
        def __call__(self,**kw):
            calls.append(kw["role"])
            return fake_call(**kw)
    monkeypatch.setattr(research,"ResearchGateway",Gateway)
    args=SimpleNamespace(split="development",limit=None,data_dir=tmp_path,out=tmp_path/"run",
                         arms="ABCDEF",mode="controlled",local_url="fixture",cloud_env=None)
    research.experiment(args)
    n=len(calls)
    assert calls.count("decomposer")==2
    research.experiment(args)
    assert len(calls)==n
    rows=[json.loads(l) for l in (args.out/"results.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows)==6 and all(r["scores"]["em"]==1 for r in rows)
    assert all(r["calls"][0]["stage"]=="graph" for r in rows if r["arm"] in "CDEF")

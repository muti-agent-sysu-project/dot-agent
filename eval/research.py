"""Run, resume, and report paired evidence-decomposition experiments."""
import argparse
import hashlib
import json
import math
import sqlite3
import statistics
import urllib.request
from functools import lru_cache
from pathlib import Path

from dot_agent.research_flow import generate_graph, run_research_flow
from eval.research_data import ROOT, DEFAULT_DATA_DIR, SPLITS, load_items, load_gold
from eval.research_gateway import ResearchGateway
from eval.research_scores import paired_em, score_item


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def totals(calls):
    cloud = [c for c in calls if c["tier"] == "cloud"]
    known = [c for c in cloud if not c["usage_missing"]]
    incoming = sum(c["prompt_tokens"] for c in known)
    outgoing = sum(c["completion_tokens"] for c in known)
    cached = sum(c["cache_hit_tokens"] or 0 for c in known)
    complete = len(known) == len(cloud) and all(c["cache_hit_tokens"] is not None for c in known)
    flash = all(c["model"].split(":")[-1] in ("deepseek-flash","deepseek-v4-flash") for c in cloud)
    cost = (.003*cached + .15*(incoming-cached) + .60*outgoing)/1e6 if complete and flash else None
    return dict(cloud_calls=len(cloud), cloud_in=incoming, cloud_out=outgoing, cached=cached,
                unknown=len(cloud)-len(known), reference_usd=cost)


@lru_cache(maxsize=4096)
def passage_tokens(url, passage):
    endpoint = url.rstrip("/").removesuffix("/v1") + "/tokenize"
    body = json.dumps({"content":passage,"add_special":False}).encode()
    request = urllib.request.Request(endpoint, data=body, headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:
            return len(json.load(reply)["tokens"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def request_stats(row, evidence, local_url):
    durations = {}
    for node in row["nodes"]:
        durations[node["id"]] = node["latency_ms"] + max((durations[d] for d in node["deps"]), default=0)
    seen = set()
    repeat = 0
    repeat_tokens = 0
    for call in row["calls"]:
        for p in call.get("paragraph_ids", []):
            if p in seen:
                repeat += len(evidence[p])
                size = passage_tokens(local_url, evidence[p])
                repeat_tokens = repeat_tokens + size if repeat_tokens is not None and size is not None else None
            seen.add(p)
    return dict(critical_node_ms=max(durations.values(), default=0), repeated_paragraph_chars=repeat,
                repeated_paragraph_qwen_tokens=repeat_tokens,
                **totals(row["calls"]))


def aggregate(rows):
    times = sorted(r["total_ms"] for r in rows)
    keys = rows[0]["scores"]
    res = dict(n=len(rows), failed=sum(bool(r["error"]) for r in rows),
               p50_ms=statistics.median(times), p95_ms=times[math.ceil(.95*len(times))-1])
    res.update({k:statistics.mean(r["scores"][k] for r in rows) for k in keys})
    for k in rows[0]["metrics"]:
        values = [r["metrics"][k] for r in rows]
        res["mean_"+k] = statistics.mean(values) if None not in values else None
    res["mean_plan_ms"] = statistics.mean(r["plan_ms"] for r in rows)
    return res


def report(out):
    with sqlite3.connect(out/"progress.sqlite") as db:
        rows = [json.loads(s) for s, in db.execute("select body from progress where arm != 'plan' order by rowid")]
    with (out/"results.jsonl").open("w", encoding="utf8") as f:
        for r in rows:
            print(encoded(r), file=f)
    result = {}
    table = ["# 分解与协作实验", "", "模型和样本配置见 run.json。费用采用固定非高峰参考价。", "",
             "|数据集|组|完成题数|失败|主质量指标|P50 ms|P95 ms|每题云调用|每题云输入 / 输出|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset in sorted({r["dataset"] for r in rows}):
        group = [r for r in rows if r["dataset"] == dataset]
        stats = {}
        for arm in sorted({r["arm"] for r in group}):
            trials = [r for r in group if r["arm"] == arm]
            s = aggregate(trials)
            stats[arm] = {"overall":s, "topologies":{
                t:aggregate([r for r in trials if r["topology"]==t]) for t in sorted({r["topology"] for r in trials})}}
            table.append(f"|{dataset}|{arm}|{s['n']}|{s['failed']}|{s['primary']:.3f}|{s['p50_ms']:.0f}|{s['p95_ms']:.0f}|{s['mean_cloud_calls']:.1f}|{s['mean_cloud_in']:.0f} / {s['mean_cloud_out']:.0f}|")
        if dataset == "musique":
            a = {r["id"]:r["scores"]["em"] for r in group if r["arm"]=="A"}
            f = {r["id"]:r["scores"]["em"] for r in group if r["arm"]=="F"}
            if a and a.keys() == f.keys():
                stats["F_minus_A"] = paired_em([f[i] for i in a], list(a.values()))
        result[dataset] = stats
    (out/"summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    (out/"report.md").write_text("\n".join(table)+"\n", encoding="utf8")


def experiment(args):
    items = load_items(args.split, args.data_dir)[:args.limit]
    gold = load_gold(args.split, args.data_dir)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gateway = ResearchGateway(out/"calls.sqlite", args.local_url, args.cloud_env)
    cfg = dict(split=args.split, data_dir=str(args.data_dir.resolve()), mode=args.mode, arms=args.arms,
               ids=[r["id"] for r in items], models={t:c.name for t,c in gateway.clients.items()},
               local_url=args.local_url, cloud_host=gateway.clients["cloud"].base_url,
               manifest=fingerprint(args.data_dir/"manifest.json"), primary_comparison="F minus A",
               reference_price_usd_per_million=dict(cache_hit=.003,cache_miss=.15,output=.60),
               code={p.name:fingerprint(p) for p in [Path(__file__), ROOT/"dot_agent/research_flow.py",
                     ROOT/"eval/research_gateway.py", ROOT/"eval/research_scores.py"]})
    config_path = out/"run.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf8")) != cfg:
            raise ValueError("Frozen configuration changed. Select a new output directory.")
    else:
        config_path.write_text(json.dumps(cfg, ensure_ascii=False,indent=2), encoding="utf8")
    gateway.preflight(["cloud","local"] if set(args.arms)&set("EF") else ["cloud"])
    with sqlite3.connect(out/"progress.sqlite") as db:
        db.execute("create table if not exists progress (item text, arm text, body text, primary key(item,arm))")
        for idx,item in enumerate(items):
            arms = args.arms[idx % len(args.arms):]+args.arms[:idx % len(args.arms)]
            for arm in arms:
                # Serialize check+execution when two invocations target the same run.
                db.execute("begin immediate")
                key = (item["id"],arm)
                if db.execute("select 1 from progress where item=? and arm=?",key).fetchone():
                    db.commit()
                    continue
                kw = dict(task_id=":".join(key),run_id=out.name,call=gateway)
                shared = None
                if args.mode == "controlled" and arm in "CDEF":
                    old = db.execute("select body from progress where item=? and arm='plan'",(key[0],)).fetchone()
                    if old:
                        shared = json.loads(old[0])
                    else:
                        shared = generate_graph(item["question"],item["evidence"],**{**kw,"task_id":key[0]+":plan"})
                        db.execute("insert into progress values(?,?,?)",(key[0],"plan",encoded(shared)))
                row = run_research_flow(item["question"],arm,evidence=item["evidence"],
                                        plan=(shared["plan"] or []) if shared else None, **kw)
                if shared:
                    row["calls"] = shared["calls"] + row["calls"]
                    row["total_ms"] += shared["plan_ms"]
                    row["plan_ms"] += shared["plan_ms"]
                    row["shared_plan_error"] = shared["error"]
                truth = gold[key[0]]
                row.update(id=key[0], dataset=item["dataset"], topology=truth["topology"] or "unspecified",
                           metrics=request_stats(row,item["evidence"],args.local_url),
                           scores=score_item(item["dataset"],row["answer"] if not row["error"] else "",
                                             row["support_ids"],truth))
                db.execute("insert into progress values(?,?,?)",(*key,encoded(row)))
                db.commit()
                print(f"{idx+1}/{len(items)} {arm} {row['route']} {row['error'] or 'ok'}",flush=True)
                if any("model_http_"+str(code) in str(c.get("error")) for c in row["calls"] for code in (401,402,403)):
                    report(out)
                    raise RuntimeError("Cloud endpoint refused the run; see completed trials")
    report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["run","report"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA_DIR)
    parser.add_argument("--split",choices=SPLITS,default="development")
    parser.add_argument("--mode",choices=["controlled","online"],default="online")
    parser.add_argument("--arms",default="ABCDEF")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--local-url",default="http://127.0.0.1:18141/v1")
    parser.add_argument("--cloud-env",type=Path,default=ROOT/".env")
    args = parser.parse_args()
    if not args.arms or set(args.arms)-set("ABCDEF") or len(set(args.arms))!=len(args.arms):
        parser.error("use distinct arm letters from ABCDEF")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action=="report":
        report(args.out)
    else:
        experiment(args)


if __name__=="__main__":
    main()

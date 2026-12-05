"""Oracle-passage diagnostic of local fact handoff, one root step per development item."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

from dot_agent.gateway.openai_compat import OpenAICompatClient
from dot_agent.research_flow import _node, _Run
from dot_agent.types import ModelTier
from eval.research_data import load_items, load_gold, DEFAULT_DATA_DIR
from eval.research_gateway import ResearchGateway
from eval.research_scores import score_item


def run(out, local_url, data_dir, *, include_parent=False):
    out.mkdir(parents=True, exist_ok=True)
    items = load_items("development", data_dir)
    labels = load_gold("development", data_dir)
    local = OpenAICompatClient(local_url, "", "Qwen3-4B", tier=ModelTier.MD)
    gateway = ResearchGateway.local_only(out/"calls.sqlite", local)
    gateway.preflight(["local"])
    rows = []
    path = out/"results.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    done = {r["id"] for r in rows}
    if any(r.get("include_parent") != include_parent for r in rows):
        raise ValueError("Select a fresh output directory for a different handoff condition")
    with path.open("a", encoding="utf8") as stream:
        for item in items:
            ident = item["id"]
            if ident in done:
                continue
            root = next(s for s in labels[ident]["decomposition"] if not re.search(r"#\d+", s["question"]))
            pid = "P"+str(root["paragraph_support_idx"])
            passage = {pid:item["evidence"][pid]}
            def node_call(**kwargs):
                if include_parent:
                    messages = kwargs["messages"]
                    payload = {"original_question":item["question"], **json.loads(messages[1]["content"])}
                    messages[1] = {**messages[1], "content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}
                return gateway(**kwargs)

            flow = _Run(item["question"], passage, "F", ident, "local-root-step", node_call, allow_cloud=False)
            spec = dict(id="root",kind="fact",deps=[],paragraph_ids=[pid],question=root["question"])
            node = _node(flow, spec, {}, fixed_tier="local")
            scores = score_item("musique",node["answer"],node["support_ids"],
                                dict(answers=[root["answer"]],support_ids=[pid]))
            row = dict(id=ident, include_parent=include_parent, reference_question=root["question"], expected=root["answer"], node=node,
                       scores=scores,calls=flow.calls)
            print(json.dumps(row,ensure_ascii=False),file=stream,flush=True)
            rows.append(row)
    latency = sorted(r["node"]["latency_ms"] for r in rows)
    summary = dict(n=len(rows),valid_packets=sum(not r["node"]["error"] for r in rows),
                   exact=sum(r["scores"]["em"] for r in rows), mean_f1=statistics.mean(r["scores"]["answer_f1"] for r in rows),
                   p50_ms=statistics.median(latency),p95_ms=latency[(95*len(rows)+99)//100-1],
                   cloud_calls=sum(c["tier"]=="cloud" for r in rows for c in r["calls"]),
                   manifest_sha256=hashlib.sha256((data_dir/"manifest.json").read_bytes()).hexdigest())
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--local-url",default="http://127.0.0.1:18141/v1")
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA_DIR)
    parser.add_argument("--include-parent",action="store_true",help="prepend the full parent question to the fact-node input")
    args=parser.parse_args()
    run(args.out,args.local_url,args.data_dir,include_parent=args.include_parent)

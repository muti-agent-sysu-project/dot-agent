"""Inspect A/F disagreements; replay a manually validated intermediate-node alignment."""
import argparse
import json
from pathlib import Path
from dot_agent.research_flow import replay_after_gold
from eval.research_data import ROOT, load_gold, load_items
from eval.research_gateway import ResearchGateway
from eval.research_scores import score_item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--alignment", type=Path, help="JSONL: id, node_id, gold_step (1-based)")
    p.add_argument("--cloud-env", type=Path, default=ROOT/".env")
    args = p.parse_args()
    cfg = json.loads((args.out/"run.json").read_text(encoding="utf8"))
    gold = load_gold(cfg["split"], cfg["data_dir"])
    items = {i["id"]:i for i in load_items(cfg["split"], cfg["data_dir"])}
    rows = [json.loads(l) for l in (args.out/"results.jsonl").read_text(encoding="utf8").splitlines()]
    arms = {(r["id"], r["arm"]):r for r in rows}
    cases = {}
    for (key, arm), f in arms.items():
        a = arms.get((key, "A"))
        if arm != "F" or not a or a["scores"]["primary"] == f["scores"]["primary"]:
            continue
        cases[key] = dict(id=key, direction="A higher" if a["scores"]["primary"]>f["scores"]["primary"] else "F higher",
                          question=items[key]["question"], a=a["answer"], f=f["answer"],
                          gold_steps=gold[key]["decomposition"], nodes=f["nodes"], route=f["route"])
    dest = args.out/"diagnostics"
    dest.mkdir(exist_ok=True)
    (dest/"disagreements.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False)+"\n" for c in cases.values()), encoding="utf8")
    if args.alignment is None:
        return
    gateway = ResearchGateway(dest/"calls.sqlite", cfg["local_url"], args.cloud_env)
    with (dest/"replay.jsonl").open("x",encoding="utf8") as out:
        for line in args.alignment.read_text(encoding="utf8").splitlines():
            align = json.loads(line)
            key, node, index = align["id"], align["node_id"], align["gold_step"]
            if key not in cases or not 1 <= index <= len(gold[key]["decomposition"]):
                raise ValueError("expected an aligned discordant item and a 1-based annotated step")
            step = gold[key]["decomposition"][index-1]
            pid = f"P{step['paragraph_support_idx']}"
            evidence = items[key]["evidence"]
            # Only the annotated answer is introduced; avoid revealing unrelated text
            # unless the answer is implicit, in which case no automatic replay is claimed.
            start = evidence[pid].lower().find(step["answer"].lower())
            if start == -1:
                print(json.dumps({**align,"skipped":"implicit support"}),file=out,flush=True)
                continue
            quote = evidence[pid][start:start+len(step["answer"])]
            replacement = dict(answer=step["answer"],support_quotes=[dict(paragraph_id=pid,quote=quote)])
            replay = replay_after_gold(items[key]["question"], "F", evidence=evidence,
                baseline=arms[key,"F"], replacements={node:replacement}, task_id="replay:"+key+":"+node,
                run_id="diagnostic",call=gateway)
            replay["scores"] = score_item(items[key]["dataset"],replay["answer"],replay["support_ids"],gold[key])
            print(json.dumps({**align,**replay},ensure_ascii=False),file=out,flush=True)


if __name__ == "__main__":
    main()

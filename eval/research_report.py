"""Generate a Chinese cross-split brief from completed runs and paired node diagnostics."""
import argparse
import json
import re
from pathlib import Path

from eval.research_scores import paired_em
from eval.research_data import load_gold

ARMS = "ABCDEF"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def local_pair(old, new):
    def by_id(folder):
        return {r["id"]:r for r in read_rows(folder/"results.jsonl")}
    a, b = by_id(old), by_id(new)
    if not a or a.keys() != b.keys():
        raise ValueError("oracle-passage diagnostics must contain identical IDs")
    p = paired_em([b[k]["scores"]["em"] for k in a], [a[k]["scores"]["em"] for k in a])
    return ["## 给定正确段落的本地首步取证","",
        f"同样的 {p['n']} 道开发题，改为只传当前子问题后，{p['wins']} 题由错变对，"
        f"{p['losses']} 题由对变错，精确匹配率变化 {p['delta']:+.1%}。"
        "两组均使用参考首步及其支持段落，云调用为零。","",
        "|取证输入|精确匹配|答案 F1|有效证据包|P50 ms|P95 ms|",
        "|---|---:|---:|---:|---:|---:|", *[local_line(s,f) for s,f in [
            ("整题与子问题",old),("仅子问题",new)]], ""]


def local_line(name, path):
    s = json.loads((path/"summary.json").read_text(encoding="utf8"))
    return (f"|{name}|{s['exact']}/{s['n']}|{s['mean_f1']:.3f}|{s['valid_packets']}|"
            f"{s['p50_ms']:.0f}|{s['p95_ms']:.0f}|")


def split_section(folder):
    cfg = json.loads((folder/"run.json").read_text(encoding="utf8"))
    rows = read_rows(folder/"results.jsonl")
    expected = {(key,a) for key in cfg["ids"] for a in cfg["arms"]}
    if {(r["id"],r["arm"]) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"incomplete paired coverage: {folder}")
    summary = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    gold = load_gold(cfg["split"], cfg["data_dir"])
    lines = [f"## {cfg['split']}（{cfg['mode']}，{len(cfg['ids'])} 题）",""]
    for dataset, stats in summary.items():
        lines += [f"### {dataset}","", "|组|质量主指标|失败|P50 ms|P95 ms|云调用/题|云 token/题|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in cfg["arms"]:
            s = stats[arm]["overall"]
            lines.append(f"|{arm}|{s['primary']:.3f}|{s['failed']}|{s['p50_ms']:.0f}|{s['p95_ms']:.0f}|"
                         f"{s['mean_cloud_calls']:.2f}|{s['mean_cloud_in']+s['mean_cloud_out']:.0f}|")
        lines += [""]
        for left,right,meaning in [("C","B","证据图相对编号计划"),("D","C","分节点执行"),
                                   ("E","D","节点端云分工"),("F","E","依赖就绪并行"),("F","A","协作相对全云直答")]:
            if left in stats and right in stats:
                ls,rs=stats[left]["overall"],stats[right]["overall"]
                dt=ls["p95_ms"]-rs["p95_ms"]
                tok=(ls["mean_cloud_in"]+ls["mean_cloud_out"])-(rs["mean_cloud_in"]+rs["mean_cloud_out"])
                lines.append(f"- {meaning}（{left}−{right}）的质量差为 {ls['primary']-rs['primary']:+.1%}，"
                             f"P95 差为 {dt:+.0f} ms，每题云 token 差为 {tok:+.0f}。")
        if "F_minus_A" in stats:
            p = stats["F_minus_A"]
            conclusion = "达到预设质量门槛" if p["lower95"] >= 0 else "未达到预设质量门槛"
            lines.append(f"- 同题比较中，F 独对 {p['wins']} 题，A 独对 {p['losses']} 题。"
                         f"配对准确率差的单侧 95% 下界为 {p['lower95']:.1%}，{conclusion}。")
            lines += ["", "|参考依赖结构|题数|A 正确|F 正确|F 相对 A 每题云 token 差|",
                      "|---|---:|---:|---:|---:|"]
            for branching,label in [(False,"单根"),(True,"多个独立起点")]:
                keys = {r["id"] for r in rows if r["dataset"] == dataset and
                        (sum(not re.search(r"#\d+",step["question"]) for step in
                             gold[r["id"]]["decomposition"]) > 1) == branching}
                if not keys:
                    continue
                sides = [[r for r in rows if r["id"] in keys and r["arm"] == a] for a in "AF"]
                hits = [sum(r["scores"]["em"] for r in side) for side in sides]
                usage = [sum(r["metrics"]["cloud_in"]+r["metrics"]["cloud_out"] for r in side) for side in sides]
                lines.append(f"|{label}|{len(keys)}|{hits[0]}|{hits[1]}|{(usage[1]-usage[0])/len(keys):+.0f}|")
        lines.append("")
        for a in ["D","E","F"]:
            branch=[r for r in rows if r["dataset"]==dataset and r["arm"]==a]
            if branch:
                n=sum(r["route"]=="direct_fallback" for r in branch)
                lines.append(f"- {a} 组 {len(branch)} 题中，{n} 题触发整题云端回退。")
        lines += [""]
    return lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path, required=True)
    parser.add_argument("--runs",type=Path,nargs="*",default=[])
    parser.add_argument("--local-pair",type=Path,nargs=2)
    args=parser.parse_args()
    lines=["# 证据分解与端云协作实测",""]
    if args.local_pair:
        lines += local_pair(*args.local_pair)
    for folder in args.runs:
        lines += split_section(folder)
    args.out.write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

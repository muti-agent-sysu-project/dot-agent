# 复现端云分解与协作实验

[完整实验结果](experiments/evidence-decomposition/results.md)列出了六组在各划分上的质量、耗时和云用量。[逐题指标](experiments/evidence-decomposition/trials.jsonl)每行对应一个划分、一题和一组，`scores.primary` 为该数据集的主指标，`total_ms` 为端到端毫秒数，云 token 为 `metrics.cloud_in` 与 `metrics.cloud_out` 之和。

主比较为同题 F 对 A。固定本地 Qwen3-4B Q4_K_M、云端 DeepSeek Flash、温度 0。完整输入只有题目、候选段落及段落编号。请求级 P50/P95 包含规划、推理、证据校验和回退。输入输出用量取服务商回报。预热单独入账。

| 组 | 路径 |
|---|---|
| A | 全云直接读材料作答 |
| B | 云端生成编号计划，同一云模型带计划作答 |
| C | 云端生成证据依赖图，同一云模型带图作答 |
| D | 同图逐节点云端串行，云端汇聚 |
| E | 同图逐节点端云串行，云端汇聚 |
| F | 同图按前驱完成顺序启动，端云分别最多同时执行 1、2 次模型调用，云端汇聚 |

D–F 共用算术执行器。每个取证节点接收自己的子问题、选定原文和直接前驱。局部引文必须逐字匹配其段落。缺失或冲突可以触发补取原文、云端执行或整题回退；每次调用均进入账本。精确引文只能确认文字出现在材料中，无法保证支持结论。

## 运行

使用 Python 3.11，在本仓根目录执行。中文评分需要 `jieba==0.42.1` 和 `rouge==1.0.1`。本地服务沿用选择题实验的 llama.cpp 单槽配置，监听 `127.0.0.1:18141`、模型别名 `Qwen3-4B`、`--reasoning off -c 8192 -np 1`。官方云端凭据可放在项目 .env 的 CLOUD_API_KEY 或本次进程的 DEEPSEEK_API_KEY 中。网关向配置的正式端点直接连接。

```powershell
python -m eval.research_data
python -m pytest tests -q -p no:cacheprovider
python -m eval.research run --out reports/research/smoke --limit 1 --mode controlled
python -m eval.research run --out reports/research/dev --split development --mode controlled
python -m eval.research run --out reports/research/test --split test --mode online
python -m eval.research run --out reports/research/transfer --split transfer --mode online
python -m eval.research_diagnose --out reports/research/test
```

默认数据目录为 data/research，manifest.json 固定输入和评分文件的 SHA-256。MuSiQue 按 2、3、4 跳各取 40 道开发题及 100 道留出题。中文迁移从 DuReader 和 MultiFieldQA-zh 各取 50 道，排除旧实验题。分解参考与支持段落标签只用于评分或单列的诊断。

同一输出目录用相同参数重启即可续跑。progress.sqlite 按题号和组别保存已完成结果，calls.sqlite 保存包括失败在内的实际请求。模型、数据、提示或参数发生改变时使用新输出目录。运行中可用 `python -m eval.research report --out <目录>` 从已提交记录导出阶段结果。完整组别与题数以 run.json 为准。

## 结果解释

- **拆解质量**看 A、B、C，**实际分工**看 D、E，**就绪调度**看 E、F。开发集 controlled 模式共享同一张图，各组摊入完整规划开销；计算实际 API 消耗时以 SQLite 去重。online 模式每次从头规划，测得的请求耗时适合评价用户侧时延，图本身也可能变化。
- MuSiQue 主指标是最终答案精确匹配，同时报告答案 F1 和支持段落 F1。DuReader 用中文 ROUGE-L，MultiFieldQA-zh 用中文词级 F1。失败、缺答计零。F−A 的单侧 95% 下界由两个不一致格的精确二项限联合得到，取保守界；持平但下界小于零时，结论为总体证据不足。
- reports 下的 results.jsonl 保存节点、交接、引用、时序及调用 ID，可与账本连接。summary.json 给出总体和按题型统计。材料重复 token 使用本地 Qwen 分词器；云端输入输出 token 使用实际 usage。缺缓存或计量信息时费用留空。有完整数据的 Flash 调用一律按固定非高峰美元单价比较，每百万 token 缓存命中 0.003、未命中 0.15、输出 0.60。[官方计价](https://api-docs.deepseek.com/quick_start/pricing/)
- `eval.research_local` 单独测本地取证：对每道开发题的一个首步提供参考子问题及标注段落。报告中的正确数只表示此条件下的首步答对数。对端到端分歧，先检查 diagnostics/disagreements.jsonl，人工对齐对应节点和金标中间步，再提供含 id、node_id、gold_step（从 1 开始）的 JSONL 给 diagnose 的 `--alignment`。反事实重放只重新执行后继和汇聚，费用另计。

主要相关工作见 [HybridFlow](https://proceedings.mlr.press/v306/dong26g.html)、[Minions](https://arxiv.org/abs/2502.15964) 和 [Partial Routing](https://arxiv.org/abs/2611.33402)。

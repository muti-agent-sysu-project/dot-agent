# Qwen3-4B 选择性复核

结构化选择题先由 Qwen3-4B 输出一个选项 token。系统从 llama.cpp 返回的对数概率读出该 token 的概率，达到阈值就直接交付。低于阈值、缺少概率或格式无效时，另做一次限长推理。`POST /api/run` 接收 `query`、由 2 至 10 个字符串组成的 `choices` 和可选布尔字段 `allow_cloud`。设为 `false` 时由同一个 Qwen3-4B 复核。默认阈值 0.804669 来自下述验证集，可通过 `DOT_CHOICE_THRESHOLD` 配置。

设计参考 FrugalGPT 的分级调用和 Language Model Cascades 的生成置信度路由。选择题只需一个可评分的标量结论，因此无须重复采样三次或分解成 DAG。普通问答的一致性投票检测到首个分歧时也会立刻停止采样。
[FrugalGPT](https://arxiv.org/abs/2305.05176) · [Language Model Cascades](https://proceedings.iclr.cc/paper_files/paper/2024/hash/11f5520daf9132775e8604e89f53925a-Abstract-Conference.html) · [HybridFlow](https://proceedings.mlr.press/v306/dong26g.html)

## 试验结果

MMLU-Pro 使用官方数据提交 `b189ec765aa7ed75c8acfea42df31fdae71f97be`。商业、经济、历史和数学各取 5 道验证题冻结阈值，选择在验证集复核占比不超过 30% 的最大阈值。每个科目再从官方测试集按固定哈希取 24 题。评分仅使用有效选项字母，无效输出计错。无标签进入模型请求。
[数据与官方划分](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) · [MMLU-Pro](https://arxiv.org/abs/2406.01574)

| 路由 | 正确 | 平均耗时 | P95 | 本地生成 token |
|---|---:|---:|---:|---:|
| 单 token 直接答 | 38/96 | 68 ms | 147 ms | 96 |
| 约束解码直接答 | 45/96 | 71 ms | 97 ms | 96 |
| 每题简短推理 | 47/96 | 560 ms | 1,305 ms | 4,858 |
| 单 token 初答加选择性本地复核 | 49/96 | 366 ms | 1,324 ms | 2,871 |

全部本地推理统一使用官方 Qwen3-4B Q4_K_M、RTX 5060 Laptop 和 llama.cpp 单槽，关闭思考模式。相比每题简短推理，选择性复核平均耗时下降 34.6%，生成 token 下降 40.9%，输入 token 从 20,289 增加到 25,661。完成率配对结果为改善 9 题、退化 7 题，样本不足以确定准确率差。60 题接受初答，36 题进入复核。该结果只覆盖这四个科目的 96 道题。历史报告中的 7B 调度微基准保留其原模型记录。
[官方 Qwen3-4B GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b)

## 复跑

安装 `pyarrow`。把上述版本的两份 Parquet 放在 `runtime/mmlu-pro/test.parquet` 和 `runtime/mmlu-pro/validation.parquet`。评分脚本启动时核对哈希。用 llama.cpp 在 `127.0.0.1:18141` 启动模型，别名为 `Qwen3-4B`，选择 `--reasoning off -c 8192 -np 1`。

```powershell
python eval/mmlu_pro.py calibrate --out reports/mmlu-run
python eval/mmlu_pro.py local --out reports/mmlu-run
python eval/mmlu_pro.py live --out reports/mmlu-run
python eval/mmlu_pro.py forced --out reports/mmlu-run
python eval/mmlu_pro.py report --out reports/mmlu-run
```

对照云端可使用 `cloud` 和 `hybrid` 两个阶段。默认云端为 DeepSeek 官方的 `deepseek-flash`，关闭思考模式。`--cloud-env` 可指向已有配置文件，`--cloud-model` 可显式指定模型。官方端点接受 `DEEPSEEK_API_KEY`，通用配置使用 `CLOUD_API_KEY`。成功请求的账本按输入、输出和服务端所报缓存命中 token 分列。
[DeepSeek 接口](https://api-docs.deepseek.com/zh-cn/) · [计价](https://api-docs.deepseek.com/quick_start/pricing/)

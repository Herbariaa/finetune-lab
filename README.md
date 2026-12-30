# finetune-lab

小模型 LoRA / QLoRA 微调与评测实验项目：提供可复现的配置、数据格式化、训练/评测脚本和合成指令数据，目标是在消费级 GPU（如 RTX 3070 8GB）上完成一个小模型的完整微调闭环。

- 当前状态：**v0.2.0：训练/评测代码、公开数据集适配与污染检查、BERTScore / 可选 LLM-as-judge 评测与 32 项单元测试已就绪（默认 31 通过、1 项真实 BERTScore 模型集成测试默认跳过）；已在 AutoDL RTX 4090 24GB 上完成一次真实 4-bit QLoRA 训练与生成评测（仅流程验证），并在 RTX 3070 8GB 上完成 Issue #1 的 4-bit QLoRA 训练与评测**。结果见 [results/eval.json](results/eval.json)、[results/training_summary_rtx4090.json](results/training_summary_rtx4090.json)、[results/eval_rtx3070.json](results/eval_rtx3070.json) 与 [results/training_summary_rtx3070.json](results/training_summary_rtx3070.json)。RTX 4090 结果仅作流程验证；Issue #1 指定的 RTX 3070 此前缺失，现已补齐。
- 默认模型：`Qwen/Qwen2.5-0.5B-Instruct`
- 默认方法：4-bit NF4 QLoRA（`r=8, alpha=16`，7 个投影层），`max_seq_len=512`

## 覆盖内容

| 模块 | 文件 | 说明 |
| --- | --- | --- |
| 配置 | `configs/qlora_qwen05b.json`、`src/finetune_lab/config.py` | QLoRA 超参数、校验、JSON 加载 |
| 数据 | `data/sample_instructions.jsonl`、`src/finetune_lab/data.py` | 合成指令数据；加载、校验、chat/文本格式化、确定性切分 |
| 公开数据适配 | `src/finetune_lab/adapters.py` | 离线读取本地 Alpaca / Dolly 文件，统一为 `{instruction, input, output}` JSONL；支持确定性抽样、截断、去重 |
| 污染检查与去重 | `src/finetune_lab/contamination.py` | 归一化精确去重；训练/评测 prompt 精确重叠 + 字符 n-gram Jaccard 近重复检查，输出 JSON 报告 |
| 训练 | `src/finetune_lab/train_qlora.py` | 4-bit 加载、LoRA 注入、仅对 answer 计算 loss、保存适配器与 summary；支持 `--dry-run` |
| 评测 | `src/finetune_lab/evaluate.py`、`metrics.py`、`bertscore_metric.py`、`llm_judge.py` | 预测文件打分（Exact Match / Token F1，CPU 可跑）；可选 BERTScore（CPU 可跑，需 `.[eval]`）；可选 LLM-as-judge（用户自带 API Key）；加载适配器生成评测（GPU） |
| CLI | `src/finetune_lab/cli.py` | `finetune-lab info / plan / score / convert / dedupe / check-contamination / bertscore / judge` |
| 测试 | `tests/` | 配置校验、数据格式化与切分、指标、CLI 与打分；数据适配/污染检查；BERTScore 注入式测试与 LLM-as-judge（fake + 回环 mock） |

## 快速开始（无需 GPU）

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                         # 32 个测试（默认 31 通过 + 1 跳过），纯 CPU、无需网络
finetune-lab info
finetune-lab plan                 # 检查数据与训练配置，不加载模型
```

## 公开数据集适配与污染检查（Issue #2）

### 数据来源与许可证

本仓库**不下载、不附带任何公开数据集原始文件，也不包含任何公司数据**。转换脚本只读取用户自己下载到本地的文件，不发起网络请求；仓库里只有两个用于单元测试的极小合成 fixture：`tests/fixtures/alpaca_tiny.json`、`tests/fixtures/dolly_tiny.jsonl`（内容为合成样例，不是真实公开数据）。`data/sample_instructions.jsonl` 同样是 16 条合成问答。

| 数据集 | 官方来源 | 数据许可证 | 格式与注意事项 |
| --- | --- | --- | --- |
| Stanford Alpaca | <https://github.com/tatsu-lab/stanford_alpaca>、<https://huggingface.co/datasets/tatsu-lab/alpaca> | **CC BY-NC 4.0**（仅非商业/研究用途） | 字段 `instruction` / `input` / `output`。Alpaca 仓库的**代码**是 Apache-2.0，但**数据**是 CC BY-NC 4.0，不能把代码许可证套到数据上；数据由 `text-davinci-003` 生成，使用前还应自行核对 OpenAI 的相关使用条款。 |
| Databricks Dolly 15k | <https://github.com/databricks/databricks-dolly-15k>、<https://huggingface.co/datasets/databricks/databricks-dolly-15k> | **CC BY-SA 3.0 Unported**（不是 Apache-2.0；允许商用但要求署名，并以相同许可证共享衍生数据） | 字段 `instruction` / `context` / `response` / `category`；适配器把 `context` 映射为 `input`，丢弃 `category` 等额外字段。 |

许可证信息依据各数据集官方仓库/数据卡整理；实际下载与使用前请再次核对官方页面上的最新条款，尤其注意 Alpaca 数据的非商业限制与 Dolly 数据的 ShareAlike 要求。适配器本身不会替你判断某次使用是否合规。

### 预处理命令

```bash
# Alpaca（本地下载的 JSON 数组或 JSONL）
finetune-lab convert --format alpaca \
  --input /path/to/alpaca_data.json \
  --output outputs/alpaca.jsonl \
  --sample 2000 --seed 42 --dedupe

# Dolly 15k（本地 JSONL；--format 缺省为 auto，会按字段自动识别）
finetune-lab convert --format dolly \
  --input /path/to/databricks-dolly-15k.jsonl \
  --output outputs/dolly.jsonl \
  --limit 2000 --dedupe
```

- 输出严格为项目 schema：`{"instruction": ..., "input": ..., "output": ...}`，字符串两端空白会被去除，额外字段全部丢弃；缺少必填字段或空文件会报错并返回非零退出码。
- `--sample N --seed S` 使用固定种子的确定性抽样（保留原顺序），`--limit N` 在抽样之后取前 N 条，`--dedupe` 丢弃归一化后的完全重复样本（保留首次出现）。同样的输入与参数重复运行，输出文件字节一致，命令打印的摘要中带有 `output_sha256` 便于核对。
- 样例命令只做本地转换，不包含任何下载步骤；转换结果位于 `outputs/`（已被 `.gitignore` 忽略），不要提交到仓库。要用来训练时，把配置中的 `dataset_path` 指向转换后的 JSONL 即可。
- 也可以直接运行模块：`python -m finetune_lab.adapters --input ... --output ...`。

### 训练/评测集污染检查与去重

```bash
finetune-lab dedupe outputs/alpaca.jsonl outputs/alpaca.dedup.jsonl

finetune-lab check-contamination \
  --train outputs/alpaca.dedup.jsonl \
  --eval data/sample_instructions.jsonl \
  --ngram 2 --threshold 0.8 --max-pairs 200 \
  --out results/contamination.json --fail-on-collision
```

口径与字段（报告为 JSON）：

- **归一化**：Unicode NFKC、转小写、标点转空格、压缩空白，纯标准库、离线可重复。
- **去重**：同一数据集内按 `(instruction, input, output)` 归一化后的整条样本 key 判重，保留第一条；报告的 `train_duplicates` / `eval_duplicates` 列出 `index`、`duplicate_of`、`instruction`、`input`。
- **精确重叠**：训练集与评测集的 prompt key `(instruction, input)` 相同即命中，**即使参考答案文本不同**也会报告；`exact_overlaps` 给出 `eval_index`、`train_index`、`instruction`、`input`、`same_output`。
- **近重复**：对剩余训练/评测 prompt 对计算字符 n-gram（默认 bigram）Jaccard 相似度，`>= threshold`（默认 0.8）记入 `near_overlaps`，附带 `similarity` 与双方 `instruction`。
- **汇总**：`train_count` / `eval_count`、`train_unique_count` / `eval_unique_count`、`train_duplicate_count` / `eval_duplicate_count`、`exact_overlap_count`、`near_overlap_count`、`overlap_pair_count`（精确 + 近重复对总数）、`contaminated_eval_count`（至少命中一次的评测样本数）、`has_contamination`、`truncated`、`config`（归一化、相似度方法、ngram、threshold、max_pairs）。
- `--max-pairs` 只限制报告中保留的碰撞明细条数（`0` 表示只保留计数，负数表示不截断），超过时 `truncated: true`，但所有计数始终基于全量比较。加 `--fail-on-collision` 时发现任何重叠返回退出码 1，便于在预处理流水线中做门禁。
- 局限：近重复只做词面 n-gram 比较，不能发现语义改写/翻译型泄漏；全量比较复杂度为 O(N×M)，大训练集请配合抽样或分批检查。它不能替代人工数据审查。

## BERTScore 与 LLM-as-judge 评测（Issue #3）

### BERTScore（可选依赖，CPU 可跑）

```bash
pip install -e ".[eval]"   # 仅添加 bert-score；会带入 torch / transformers，首次安装体积较大

# 在原有 EM / Token F1 报告里同时附带 BERTScore
finetune-lab score preds.jsonl refs.jsonl \
  --bertscore --bertscore-device cpu --bertscore-batch-size 8 \
  --out results/eval_bertscore.json

# 或单独运行 BERTScore
finetune-lab bertscore preds.jsonl refs.jsonl --device cpu --out results/bertscore.json
```

- 输入都是项目 JSONL：每行一个 JSON 对象，`instruction` 为问题，**预测文件与参考文件的答案字段都叫 `output`**（预测文件即 `score`/`evaluate` 一直使用的格式），两份文件必须顺序对齐、条数一致。
- 默认 `--model-type bert-base-multilingual-cased`、`--device cpu`、`--batch-size 8`。`bert-score` 是可选依赖，训练/开发主依赖不包含它；未安装时 `--bertscore` 命令会提示执行 `pip install -e ".[eval]"` 并返回 1。
- 首次真实运行会从 Hugging Face 下载所选模型（默认模型约 700 MB，具体以模型卡为准）；离线环境需提前缓存模型并设置 `HF_HUB_OFFLINE=1`。
- 指标口径：BERTScore 对每条样本用上下文嵌入计算 precision / recall / F1，报告的是全样本的均值；`metric_type` 为 `automatic_model_based`，`implementation` 为 `bert_score.BERTScorer`。`--rescale-with-baseline` 默认关闭；开启后分数相对随机基线重标定，可为负值，不能与原始分数直接比较。结果还记录 `model_type`、`device`、`batch_size`、`num_layers`、`rescale_with_baseline`。它衡量的是与参考答案的语义相似度，不是事实正确性；不同模型/设置下的分数不可直接比较。
- **本次发布未完成真实 BERTScore 模型运行**：`.[eval]` 可选依赖已在临时虚拟环境安装成功，但真实权重下载过慢（尝试 `distilbert-base-uncased`，5 分钟仅下载约 66MB）后中止。单元测试通过注入 fake scorer 验证聚合与接线，真实模型集成测试默认跳过（设置 `FINETUNE_LAB_RUN_BERTSCORE_INTEGRATION=1` 且已安装 `.[eval]` 才会运行）。因此仓库中没有 BERTScore 的真实分数。

### 评测结果结构：自动指标与人工样例分开

`score` / `evaluate` 新生成的报告为 `schema_version: 2`（下面只是结构示意，数值不是实测结果）：

```json
{
  "schema_version": 2,
  "mode": "score",
  "count": 4,
  "exact_match": 0.0,
  "token_f1": 0.0,
  "automatic_metrics": {
    "exact_match": 0.0,
    "token_f1": 0.0,
    "bertscore": null
  },
  "human_samples": [],
  "metric_sources": {
    "exact_match": "automatic",
    "token_f1": "automatic",
    "bertscore": "not_computed",
    "human_samples": "manual_optional"
  }
}
```

- `automatic_metrics` 只放程序自动计算的指标：`exact_match`、`token_f1`、`bertscore`（未启用时为 `null`，`metric_sources.bertscore` 为 `not_computed`；启用后为 `automatic_model_based`）。
- 顶层 `exact_match` / `token_f1` 作为 v0.1.0 的兼容别名保留。
- `--human-samples human.jsonl` 加载人工评测样例（每行任意 JSON 对象，不规定字段），原样放在顶层 `human_samples`，`metric_sources.human_samples` 标为 `manual_optional`；**人工样例不参与任何自动指标的平均值**。
- 历史文件 `results/eval.json` 是 v0.1.0 期间 RTX 4090 的产物（只有顶层 EM / Token F1，没有 `schema_version` / `bertscore`），保留原样，未被改写为含 BERTScore 的结果。

### 可选 LLM-as-judge（用户自带 API Key）

```bash
export OPENAI_API_KEY="sk-..."            # 用户自己的 Key，不要提交或写进报告
# 可选：export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"

finetune-lab judge preds.jsonl refs.jsonl \
  --model gpt-4o-mini --limit 50 \
  --price-input-per-1m "$PRICE_IN_PER_1M" --price-output-per-1m "$PRICE_OUT_PER_1M" \
  --out results/judge.json
```

- 仅使用标准库 `urllib`，调用任意 OpenAI 兼容的 `POST {base_url}/chat/completions`；默认 `base_url` 为 `https://api.openai.com/v1`（或环境变量 `OPENAI_BASE_URL` / `--base-url`），默认模型 `gpt-4o-mini`（可 `--model` 覆盖），默认 `temperature=0.0`（不保证所有服务商完全确定）。
- Key 从 `OPENAI_API_KEY`（或 `--api-key-env` 指定的变量）读取，**不会写入报告**；缺少 Key 时直接报错并退出 1，不会尝试无鉴权请求。
- 口径：对每条样本把 instruction（含 input）、参考答案、候选答案一起发给 judge，按 1–5 整数评分（1 完全错误/无关，2 基本错误，3 部分正确，4 正确但有小问题，5 完全正确完整），要求只返回 `{"score": ..., "rationale": ...}`；脚本解析失败会报错而不是编造分数。每条样本一次 API 调用、顺序执行、无自动重试；`--limit N` 只评前 N 条。
- 报告为**独立 schema**（`schema_version: 1`，`metric: "llm_as_judge"`，`metric_type: "llm_as_judge"`，`automatic_metrics: false`），包含 `model`、`base_url`、`temperature`、`count`、`score_scale: [1, 5]`、`mean_score` / `min_score` / `max_score`、逐条 `items`（含 `score` 与 `rationale`）、`usage`、`usage_reported_items`、`pricing`、`estimated_cost_usd` 与 `note`。它**不是**人类评测，也不计入 `automatic_metrics`；`human_samples` 仅指人工样例。
- 成本：`usage` 是服务商返回的 token 用量之和（服务商未返回用量时为 `null`，`usage_reported_items` 记录返回用量的条数）。只有同时提供 `--price-input-per-1m` 与 `--price-output-per-1m`（美元/百万 token，按服务商当期价格填写）且拿到 usage 时才计算估算成本：`prompt_tokens / 1e6 × 输入价 + completion_tokens / 1e6 × 输出价`；否则 `estimated_cost_usd` 为 `null`，不猜测价格。实际费用以服务商账单为准，还受重试、缓存、最低计费等因素影响。
- 发送样本即把样本内容发给第三方 API，请自行确认数据合规与隐私要求。提示词、judge 模型和参数都会影响分数，不同 judge 的结果不可直接比较；LLM-as-judge 有偏置，不能替代人工评测。
- **CI 与单元测试不调用真实 judge API**：只用 fake `chat_fn` 与本地回环 HTTP mock 验证请求路径、鉴权头、响应解析、用量汇总与成本公式；真实服务商效果与价格未在本次发布中实测。

## 在 RTX 3070 上运行 QLoRA

需要 NVIDIA GPU、Linux 或 WSL2、Python 3.10–3.12：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"

# 1) 先 dry-run 确认数据
python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json --dry-run

# 2) 正式训练（Qwen2.5-0.5B-Instruct 4-bit QLoRA，8GB 显存足够）
python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json

# 3) 用适配器生成并打分
python -m finetune_lab.evaluate \
  --config configs/qlora_qwen05b.json \
  --eval-file data/sample_instructions.jsonl --limit 4 \
  --out results/eval_rtx3070.json
```

也可以直接运行 `scripts/run_qlora_3070.sh`。训练后把 `outputs/qwen05b-qlora/training_summary.json` 脱敏复制为 `results/training_summary_rtx3070.json`，不要提交权重或 `outputs/`。完整步骤、检查清单与给 DSH 的任务说明见 [docs/RTX3070_QLORA_RUNBOOK.md](docs/RTX3070_QLORA_RUNBOOK.md)。

> 首次运行会下载 Qwen2.5-0.5B-Instruct（约 1GB）以及 bitsandbytes 等依赖；模型权重与 `outputs/` 不提交到仓库，只提交适配器评测结果与配置。

## 真实 GPU 结果（RTX 3070 8GB，Issue #1）

在 RTX 3070 8GB（Ubuntu 26.04.1 LTS、驱动 595.112.07、CUDA 13.2）上实际运行了一次配置 `configs/qlora_qwen05b.json`：

| 项目 | 实测值 |
| --- | --- |
| 环境 | Python 3.12.16、PyTorch 2.16.0+cu132、transformers 5.27.1、peft 0.22.0、bitsandbytes 0.51.0、datasets 5.2.0 |
| 模型与量化 | Qwen/Qwen2.5-0.5B-Instruct，4-bit NF4、double quant、bfloat16 compute |
| 数据切分 | 13 条训练 / 3 条验证（16 条合成样本，seed=42，eval_ratio=0.2） |
| 训练 | 2 epoch，batch=1，gradient accumulation=4，共 8 个 global step，Trainer 耗时 7.478 s |
| train_loss | 0.07898100279271603 |
| 生成评测 | 当前主线 v0.2.0 `evaluate` 对 `data/sample_instructions.jsonl` 前 4 条生成，limit=4 |
| Exact Match / Token F1 | 0.0 / 0.039230769230769236 |
| 报告格式 | `schema_version: 2`，BERTScore 未计算（`bertscore: null`，`metric_sources.bertscore: "not_computed"`） |

产物：

- [results/eval_rtx3070.json](results/eval_rtx3070.json)：在 RTX 3070 checkpoint 上、用当前主线 v0.2.0 `evaluate` 重新生成的评测报告（旧版顶层 EM/F1 字段仅作为兼容别名保留）。
- [results/training_summary_rtx3070.json](results/training_summary_rtx3070.json)：训练脚本实际生成的 `training_summary.json` 脱敏副本，不含权重。

这次运行证明 4-bit QLoRA 训练、LoRA 保存与生成评测链路能在 8GB 消费级显卡上跑通。它**只用于验证训练/评测链路，不代表模型通用能力**：训练只有 13 条合成样本，评测前 4 条也没有严格取自验证切分，EM/Token F1 很低是预期结果。

## 真实 GPU 结果（RTX 4090 24GB，流程验证）

在 AutoDL 单卡 RTX 4090 24GB（驱动 580.105.08）上实际运行了一次配置 `configs/qlora_qwen05b.json`：

| 项目 | 实测值 |
| --- | --- |
| 环境 | Python 3.12.3、PyTorch 2.5.1+cu124、CUDA 12.4.131、transformers 4.48.3、peft 0.14.0、bitsandbytes 0.50.2 |
| 模型与量化 | Qwen2.5-0.5B-Instruct，本地镜像目录加载；4-bit NF4、double quant、bfloat16 compute |
| 数据切分 | 13 条训练 / 3 条验证（16 条合成样本，seed=42，eval_ratio=0.2） |
| 训练 | 2 epoch，batch=1，gradient accumulation=4，共 6 个 global step，耗时 6.2261 s |
| train_loss | 0.10015729752679665 |
| 生成评测 | 按 runbook 对 `data/sample_instructions.jsonl` 前 4 条生成，limit=4 |
| Exact Match / Token F1 | 0.0 / 0.06166666666666667 |

复现时仅把临时配置中的 `model_name` 指向从 ModelScope 下载的本地目录（其余参数不变），并在训练/评测时设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`：

```bash
python -m finetune_lab.train_qlora --config /path/to/qlora_local.json
python -m finetune_lab.evaluate \
  --config /path/to/qlora_local.json \
  --eval-file data/sample_instructions.jsonl --limit 4 \
  --out results/eval.json
```

这次运行证明代码、4-bit 量化、LoRA 注入、保存与生成评测链路能在真实 NVIDIA GPU 上跑通。它**不是** RTX 3070 的结果，也不代表模型效果：16 条合成样本、train_loss 0.10 与很低的 EM/Token F1 同时出现，说明样本太少时 loss 不能作为效果结论；评测前 4 条也没有严格取自验证切分。

## 设计说明

- **只在 answer 上计算 loss**：prompt 部分的 label 设为 `-100`，避免模型学习复述指令。
- **4-bit QLoRA**：`BitsAndBytesConfig` 使用 NF4 + double quant，LoRA 注入 7 个投影层；显存占用低，适合 8GB 显卡。
- **无 GPU 也能验证流程**：配置/数据/指标/打分全部是纯 Python，`--dry-run` 与 `finetune-lab plan` 可在 CI 中运行；训练与生成依赖懒加载。
- **数据合成**：`data/sample_instructions.jsonl` 为 16 条合成问答（RAG、优化、Agent、量化等主题），仅用于验证流程，不来自公司数据，也不代表模型真实能力。
- **评测口径**：Exact Match 与 Token F1 做快速回归（v0.2.0 报告 schema_version 2）；可选 BERTScore 做语义相似度补充，可选 LLM-as-judge 作为独立报告；人工样例单独存放，不计入自动指标。通用能力退化检查仍待后续补充。

## 已知限制

- 已有 RTX 4090 的真实流程验证结果与 RTX 3070 8GB（Issue #1）结果；没有 GPU 的机器只能跑测试与 dry-run。
- 16 条合成样本太少，只能验证训练链路，不能得出模型效果结论。
- 仅支持单卡训练；未实现多轮对话模板。
- 数据适配仅支持 Alpaca / Dolly 两种格式的本地文件；污染检查为归一化精确匹配 + 字符 n-gram Jaccard 近重复，不做语义相似度/嵌入检索，全量比较 O(N×M)，大训练集需抽样或分批。
- BERTScore 真实模型路径未在本次发布中完成实测（可选依赖已可安装，但首次权重下载过慢被中止）；测试仅覆盖注入 scorer 的接线与聚合，仓库中没有真实 BERTScore 分数。LLM-as-judge 真实服务商未实测（无 Key、无费用预算），CI 只跑 fake 与本地回环 mock；judge 分数不是人工评测。
- 训练脚本使用 `transformers.Trainer` 而不是 TRL 的 SFTTrainer，避免额外 API 变动；chat 模板后续可接入 `tokenizer.apply_chat_template`。

## License

[MIT](LICENSE) © 2026 Chenglin Du

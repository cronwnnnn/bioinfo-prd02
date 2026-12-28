# bioinfo-prd02

生物信息学课程设计 · **项目 18（PRD-02：跨域设计策略迁移与多模型迭代设计评价）** 5 人协作仓库。  
数据与评测口径已与 17 组（PRD-01）冻结包 **`G18-PRD-01_数据分类`**（`w2_judge_freeze`）完全对齐。

---

## 1. 统一基准约定（全组冻结，勿私改）

| 项目 | 冻结口径 |
| :--- | :--- |
| **设计序列规格** | 大写纯 `A/C/G/T`，标准长度 `81bp`（评估器同时兼容 `50bp`）；正式评测每 `(策略 × 种子)` 固定生成 **`N = 500` 条** |
| **目标强度与容差** | 酵母代理域标尺 `[-0.9, 2.0]`：主实验与 DPO 迭代统一锁定 **`high = 0.7`**（按需补测 `low = -0.9` / `mid = -0.1`），容差 `tol = 0.335121` |
| **合法性阈值** | `0.5`（5 物种细菌裁判 + 跨物种 Baumanii 留出） |
| **固定随机种子** | 推荐 5 种子：`42, 123, 2026, 7, 99`（至少跑满前 3 个） |
| **生成主力模型** | 自回归（B/D 统一）：推荐 **`HyenaDNA-small-32k`**（大显存可统一用 `medium-160k`）<br>双向 MLM（C 统一）：大显存 **`NT-v2-250m`** / 本地 4–8GB 显存 **`NT-v2-50m`** |

> 详细口径说明见 [docs/PRD02_实验基准规范.md](docs/PRD02_实验基准规范.md)。

---

## 2. 当前状态与分工目录

评估器代码与 **4 个冻结裁判权重**已就绪（权重包见群文件，不入 Git），其余组员直接基于以下目录并行开发：

```text
bioinfo-prd02/
├── configs/evaluator_config.json   # 全局路径、模型 ID 与冻结阈值
├── docs/PRD02_实验基准规范.md       # 完整实验与防泄漏规范
├── evaluator/                      # 【已就绪】数据加载、ProxyOracle 接口、统一 5 维评测
├── tests/verify_frozen_oracles.py  # 权重就绪一键验收脚本
├── generators/
│   ├── ar_hyenadna/                # 【待开发 · 成员 B】HyenaDNA 原生基线 + ProtGPT2 KL 迁移 + 少样本曲线
│   └── mlm_ntv2/                   # 【待开发 · 成员 C】NT-v2 原生基线 + DPLM-2 引导扩散 + (可选)ESM-2 突变
├── dpo/                            # 【待开发 · 成员 D】多轮 DPO 迭代闭环 (Round 0–4) + β 消融
└── analysis/                       # 【待开发 · 成员 E】统计绘图、Sequence Logo、论文与答辩汇总
```

---

## 3. 快速上手（新成员 3 步开跑）

### ① 安装依赖
```bash
git clone https://github.com/cronwnnnn/bioinfo-prd02.git
cd bioinfo-prd02
pip install -r requirements.txt
```

### ② 放好共享数据包与权重包（不要提交进 Git）
从群文件下载 **`G18-PRD-01_数据分类`** 和 **`checkpoints/`**，放到本地数据盘并配置路径（WSL 建议放 Windows 盘以免占满虚拟磁盘）：
```bash
export PRD02_BENCHMARK_DIR=/你的路径/G18-PRD-01_数据分类
export PRD02_OUTPUT_DIR=/你的路径/prd02_outputs   # 将 checkpoints/ 解压到 $PRD02_OUTPUT_DIR/artifacts/checkpoints/
export HF_HOME=/你的路径/hf_cache                 # HuggingFace 模型缓存目录
```

### ③ 运行自检
```bash
python tests/verify_frozen_oracles.py
```
看到 `ALL 4 FROZEN ORACLES LOADED AND SCORED 81bp SEQUENCES SUCCESSFULLY!` 即可开工。

---

## 4. 组员调用手册

### 读取训练数据（成员 B / C / D）
```python
from evaluator.data_utils import load_config, load_yeast_strength_three_way

cfg = load_config()
splits = load_yeast_strength_three_way(cfg, verify_disjoint=True)

# 仅使用 gen_train (53,795条) 做生成模型微调，严禁接触 pred_judge！
train_seqs = splits["gen_train"]["seqs"]
train_strengths = splits["gen_train"]["strengths"]
train_bins = splits["gen_train"]["bins"]   # "low" / "mid" / "high"
```

### 训练/引导/DPO 期打分（成员 B / C / D）
```python
from evaluator.oracle_api import ProxyOracle

# 引导扩散、似然重排、DPO 构造偏好对统一调用 ProxyOracle（自动与最终考官隔离）
oracle = ProxyOracle(use_s2_guidance_validity=True)
res = oracle.compute_reward(candidate_seqs, target_level="high")
rewards = res["reward"]          # 综合奖励
val_p   = res["validity_prob"]   # 合法性概率
str_p   = res["proxy_strength"]  # 代理预测强度
```

### 结果导出规范（必须遵守，用于统一评测与画图）
每组实验导出一个 CSV，必须包含以下列：
```text
strategy, backbone, seed, round, target_level, seq_id, sequence, gen_time_sec, peak_vram_gb
```
* `target_level` 填 `low` / `mid` / `high`；非迭代策略 `round` 填 `0`，DPO 填 `0, 1, 2, 3, 4`。

### 统一 5 维评测（成员 A / E，或自测用）
```bash
python evaluator/evaluate.py \
    --inputs /你的路径/results/generated \
    --baseline_strategy native_lora_sft
```
自动输出论文所需的 `summary_mean_std.csv`、`significance_tests.csv`（配对 t 检验 / Wilcoxon / Cohen's d）、`per_run_metrics.csv` 与 `per_sequence_scores.csv`。

---

## 5. 协作注意事项

1. **严禁数据与裁判泄漏**：绝不用 `02_仅评估用/`（5 物种 `test`、Baumanii、`pred_judge`）参与训练/调参；生成与 DPO 只能调 `ProxyOracle`，严禁调用 `IndependentStrengthEvaluator`。
2. **变量隔离**：同一阵营内固定同规格底座对比不同策略，不私改目标值与容差。
3. **诚实汇报**：强度结论须注明基于酵母代理域（含 E. coli 负对照），保留负结果与过优化拐点分析。
4. **Git 与 AI 留痕**：提交前先 `git pull --rebase`，切勿上传数据集或 `*.pt` 权重；每人每周留存 1–2 张 AI 辅助截图交给成员 E 汇总 `ai_usage_report/`。

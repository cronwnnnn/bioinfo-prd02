# PRD-02 启动子设计统一双裁判评估器 (`evaluator/`)

本模块为生物信息学课程设计项目 **18（PRD-02：跨域设计策略迁移与多模型迭代设计评价）** 的统一评估基础设施，遵循课程的 **变量隔离、统计严谨、独立验证、可复现** 原则。

## 目录结构

```text
F:\code\cell\code\
├── configs\evaluator_config.json        # 统一路径、固定种子(42/123/2026)与超参配置
├── requirements.txt                     # 环境依赖清单
└── evaluator\
    ├── data_utils.py                    # 数据加载、冻结 80/10/10 零泄漏切分、团队 CSV 契约
    ├── physicochemical.py               # 8 维 DNA 理化特征提取 & Wasserstein/KS 分布距离
    ├── motif_bio.py                     # 细菌 σ70 (-35/-10 box) PWM 扫描、间距与均聚物缺陷检测
    ├── models.py                        # 双裁判模型定义（gLM 代理裁判 + 异构独立集成裁判）
    ├── train_validity_oracle.py         # 训练并冻结【合法性分类器】
    ├── train_strength_oracles.py        # 训练并冻结【代理强度裁判 A】+【独立验证裁判 B】
    ├── oracle_api.py                    # 供成员 B/C/D 直接调用的 ProxyOracle 打分接口
    ├── metrics.py                       # 5 维评估指标 + 多种子配对 t 检验 / Wilcoxon 检验
    └── evaluate.py                      # 统一 5 维评测命令行总入口
```

## 核心设计亮点

1. **双裁判防作弊架构（Anti-Reward-Hacking）**：
   - **训练期代理裁判 (`ProxyOracle`)**：`DNABERT-2-117M + LoRA` 合法性分类器与强度回归器，供引导扩散（DPLM-2）和 DPO 偏好构建使用；
   - **独立验证裁判 (`IndependentStrengthEvaluator`)**：3 种子集成的 **多尺度 Motif-CNN + BiGRU + 8 维理化特征门控融合网络**（与 DNABERT-2 架构与分词完全正交），**绝不参与生成/DPO 训练**，专门检测过优化与 Reward Hacking（自动输出 `reward_hacking_gap` 和集成不确定度）。
2. **长度分布对齐（50bp vs 81bp）**：
   - 大肠杆菌分类数据为 ~81bp，强度设计任务为 50bp。`train_validity_oracle.py` 自动加入 **50bp 核心启动子双长度增强**，避免评估 50bp 设计序列时出现长度偏移误判。
3. **4GB 显存友好（RTX 3050 实测适配）**：
   - 默认启用 `LoRA (r=8)` + `AMP fp16` + 梯度累积（`batch_size=32, grad_accum=2`），显存占用 < 2GB；同时提供 `--backbone cnn_fast` 供离线/CPU 快速跑通全流程验证。

---

## 快速使用指南（PowerShell）

### 1. 训练并冻结评估裁判（成员 A 第 1 周只需运行一次）

```powershell
cd F:\code\cell\code

# ① 训练并冻结【合法性分类器】（默认 DNABERT-2 + LoRA）
python evaluator/train_validity_oracle.py --backbone zhihan1996/DNABERT-2-117M --tuning_mode lora

# （注：若 Windows 上 DNABERT-2 遇到 triton 报错，可无缝切换至标准 HF 基因组大模型：）
# python evaluator/train_validity_oracle.py --backbone InstaDeepAI/nucleotide-transformer-v2-50m-multi-species --tuning_mode lora
# （或离线快速验证整条评估链路：）
# python evaluator/train_validity_oracle.py --backbone cnn_fast --epochs 15

# ② 训练并冻结【代理强度裁判 A (DNABERT-2)】+【独立验证裁判 B (3种子异构集成)】
python evaluator/train_strength_oracles.py --which both

# （可分步运行：先在本地秒训独立裁判 B，再训 gLM 代理裁判 A）
# python evaluator/train_strength_oracles.py --which independent
# python evaluator/train_strength_oracles.py --which proxy --base_model zhihan1996/DNABERT-2-117M
```

所有冻结划分与权重会自动保存在：
- `F:\code\cell\code\artifacts\splits\ecoli_strength_len50_seed42.json`
- `F:\code\cell\code\artifacts\checkpoints\`

---

### 2. 成员 B / C / D 调用代理打分接口（用于引导扩散 & DPO）

```python
from evaluator.oracle_api import ProxyOracle

oracle = ProxyOracle(checkpoints_dir=r"F:\code\cell\code\artifacts\checkpoints")
res = oracle.compute_reward(candidate_seqs, target_level="high")
rewards = res["reward"]          # 综合奖励（用于构造 DPO chosen/rejected 或 Best-of-K 选择）
val_p   = res["validity_prob"]   # 合法性概率
str_p   = res["proxy_strength"]  # 代理预测强度
```

---

### 3. 统一 5 维评测命令行（全组所有策略出分 + 显著性检验）

所有生成脚本导出符合**团队契约 1** 的 CSV（至少包含 `strategy, backbone, seed, round, target_level, seq_id, sequence, gen_time_sec, peak_vram_gb`），然后一键评测：

```powershell
python evaluator/evaluate.py `
    --inputs F:\code\cell\code\results\generated `
    --output_dir F:\code\cell\code\results\evaluation\main_exp `
    --baseline_strategy native_lora_sft
```

运行后在 `output_dir` 自动生成：
- `per_sequence_scores.csv`：每条序列的合法性、代理强度、独立强度、不确定度、motif 得分、最大训练一致性；
- `per_run_metrics.csv`：每个 `(策略 × 种子 × 轮次)` 的 5 维完整指标；
- `summary_mean_std.csv`：论文直接可用的 `mean ± std` 汇总表；
- `significance_tests.csv`：与基线策略的配对 t 检验 & Wilcoxon 检验 p 值及 95% 置信区间；
- `evaluation_report.json`：完整结构化报告。

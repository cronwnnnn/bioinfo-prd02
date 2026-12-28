# PRD-02 项目实验基准规范：数据集、评估体系与生物基础模型约定（与 17 组 PRD-01 冻结对齐版）

> **适用范围**：生物信息学课程设计 · 项目 18（`PRD-02`：跨域设计策略迁移与多模型迭代设计评价）全体组员（成员 A–E），并与 **17 组（`PRD-01`）冻结数据包 `G18-PRD-01_数据分类`（`w2_judge_freeze` 口径）100% 严格对齐**。  
> **核心原则**：遵循课程 **受控基准优先、变量隔离、统计严谨、独立验证、可复现** 五大原则。所有路径、标签口径、切分与阈值均已写入 [evaluator_config.json](../configs/evaluator_config.json) 冻结执行。

---

## 一、与 17 组对齐的统一数据集与零泄漏划分规范

所有数据均唯一来源于课程网盘 `promoter` 文件夹，已由 17 组与本组共同整理并冻结于 `F:\code\cell\G18-PRD-01_数据分类`（WSL 路径 `/mnt/f/code/cell/G18-PRD-01_数据分类`）。**原始大数据集与模型权重一律保留在 `F:\code\cell\`，不复制进 WSL、不上传 Git。**

### 1. 合法性识别数据（5 物种训练 + Baumanii 跨物种全留出检验）
* **预处理与防泄漏**：保留官方 `train / dev / test`，已完成三向精确+近似去泄漏（6-mer 粗筛 + NW identity $\ge 0.9$，18,362 $\rightarrow$ 18,053，剔除 309 条，`test` 不动）；原样保留 **80/81bp**（`design_length = 81`）。
* **数据角色严格隔离**：
  * **训练 5 物种**（`Bacillus subtilis` / `Bradyrhizobium` / `Diphtheria` / `Escherichia coli` / `Staphylococcus`）：
    * `01_训练用/识别数据_5物种_train_dev/<物种>/train.jsonl`（**10,684 条**）$\rightarrow$ 训练 **最终合法性评估裁判（Final Validity Judge）**；
    * `01_训练用/识别数据_5物种_train_dev/<物种>/dev.jsonl`（**1,529 条**）$\rightarrow$ 验证集早停，同时单独用于训练 **S2 引导分类器（与最终裁判独立！）**；
    * `02_仅评估用/识别数据_5物种_test/<物种>/test.jsonl`（**3,094 条**）$\rightarrow$ **仅评估，绝不训练**！
  * **跨物种全留出（OOD）**：
    * `02_仅评估用/跨物种留出_Baumanii/{train,dev,test}.jsonl`（**2,746 条**，其中 `test = 580`）$\rightarrow$ **整物种不参与任何训练**，专用于跨物种泛化检验。
* **冻结合法性阈值**：`legality_threshold = 0.5`。

### 2. 强度主监督数据（酵母 GSE135464 代理域 · 严格三切分零交集）
* **科学诚实声明（为什么用酵母代理域 + 保留 E. coli 负对照）**：
  * 实测大肠杆菌原生强度数据（`promoter.npy`）序列可预测性极低（PCC 仅 `0.08–0.28`），不足以支撑可靠设计评分；因此与 17 组共同采用课程自带的 **酵母 GSE135464 代理域**（76,851 × 50bp，原生强度范围 `[-0.9, 2.0]`），并把大肠杆菌强度组放入 `03_负对照_Ecoli强度组` 做跨域负对照（酵母裁判在 E. coli 上 PCC $\approx 0$）。
  * **论文中必须如实声明**：强度评估结论适用于酵母代理域，对 `81bp` 生成序列打分属于跨长度外推，**不得宣称大肠杆菌原生强度达标**。
* **严格零交集三切分（seed=42 十分位分层，两两序列交集 = 0）**：

| 切分文件 | 样本量 | 均值 / 标准差 | 唯一合法角色（严禁串用！） |
| :--- | :---: | :---: | :--- |
| `01_训练用/酵母强度_gen_train（S1微调+强度裁判训练）.jsonl` | **53,795** | `-0.3455 / 0.6702` | ① 生成模型条件微调/迁移训练池<br>② **独立最终强度裁判 B** 训练<br>③ **新颖性（Novelty）天然启动子参照库** |
| `01_训练用/酵母强度_pred_design（仅S3_rerank）.jsonl` | **11,528** | `-0.3446 / 0.6704` | **仅用于训练设计期代理裁判 A (`ProxyOracle`)**：供 S3 重排、DPLM-2 引导扩散、DPO 偏好打分使用（与最终裁判数据 **0 重叠**！） |
| `02_仅评估用/酵母强度_pred_judge（仅最终强度评估）.jsonl` | **11,528** | `-0.3448 / 0.6672` | **仅用于最终强度裁判精度验收（含 1000x Bootstrap CI），绝不参与任何训练！** |

* **冻结条件目标与容差（`w2_judge_freeze` 口径，禁止私自改归一化）**：
  * 直接使用 JSONL 原生 `strength` 标尺（`[-0.9, 2.0]`）：
  * 三档目标值 **`bin_target`**：**`low = -0.9` / `mid = -0.1` / `high = 0.7`**；
  * 统一达标容差：**`tol = 0.3351210546801682`**（$| \hat{y} - y_{\text{target}} | \le 0.335121$ 判定命中）；
  * 标准生成长度：**`design_length = 81`**（评估器同时兼容 `50bp` 与 `81bp`，对 `81bp` 序列采用滑窗 50bp 聚合推理）。

---

## 二、统一生物基础模型（gLM）选型规范

遵循**变量隔离（固定 backbone，只改变策略）**原则，全组锁定 **2 个生成主力模型**：

| 阵营 | 指定主力模型 | 推荐 HuggingFace Model ID | 承担策略与负责人 |
| :--- | :--- | :--- | :--- |
| **自回归主力 (CLM)** | **`HyenaDNA-medium / small`** | • 主力：`LongSafari/hyenadna-medium-160k-seqlen-hf`<br>• 轻量：`LongSafari/hyenadna-small-32k-seqlen-hf` | **成员 B & D**：原生基线（似然采样 / 条件 LoRA）、**ProtGPT2 少样本 KL 正则迁移**、**DPO 多轮迭代闭环**（Round 0 $\rightarrow$ 4） |
| **双向 MLM 主力** | **`Nucleotide Transformer v2`** | • 标准：`InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`<br>• 轻量/高配：`50m` / `500m-multi-species` | **成员 C**：原生 MLM 基线、**DPLM-2 离散引导扩散**（固定 6-mer 精准控长 + Best-of-K 引导）、*(可选)* **ESM-2 零样本突变进化** |

### 评估端双重隔离裁判（数据 + 架构双重防作弊！）
* **设计期代理裁判 A (`ProxyOracle`)**：`DNABERT-2-117M + LoRA`（或 `NT-v2-50m`），强度部分**仅训于 `pred_design`（11,528）**，引导合法性可选 `s2_guidance_validity`（仅训于 5 物种 `dev` 1,529）。
* **最终独立评估裁判 B (`IndependentStrengthEvaluator`)**：3 种子异构集成（多尺度 Motif-CNN + BiGRU + 8 维理化门控融合），**仅训于 `gen_train`（53,795）**，并在 `pred_judge`（11,528）上做 Bootstrap 验收。**代理与最终裁判不仅架构完全正交，训练样本也 0 交集！**

---

## 三、统一 5 维评估契约与协作纪律

1. **固定随机种子**：核心对比实验推荐跑满 **5 个种子 `{42, 123, 2026, 7, 99}`**（保证双侧 Wilcoxon 检验有效）；最低不少于 3 种子 `{42, 123, 2026}`（配对 t 检验 + 95% CI + Cohen's d）。
2. **统一输出 CSV 列名**（导出至 `F:\code\cell\results\generated\`）：
   ```text
   strategy, backbone, seed, round, target_level, seq_id, sequence, gen_time_sec, peak_vram_gb
   ```
   其中 `target_level` 统一填 `low` / `mid` / `high`。
3. **统一评测入口**：
   ```bash
   python evaluator/evaluate.py \
       --inputs /mnt/f/code/cell/results/generated \
       --baseline_strategy native_lora_sft
   ```
   自动输出 5 维指标（含 PRD-01 同名字段 `nov_max_identity` / `nov_novelty_rate`、`reward_hacking_gap`）、`summary_mean_std.csv` 及 `significance_tests.csv`。
4. **大文件存储纪律**：所有模型权重（`*.pt`）与大评估表自动落盘到 `F:\code\cell\artifacts\checkpoints\` 和 `F:\code\cell\results\evaluation\`（WSL 下 `/mnt/f/code/cell/...`），严禁写入 WSL 根目录或强行提交进 Git。

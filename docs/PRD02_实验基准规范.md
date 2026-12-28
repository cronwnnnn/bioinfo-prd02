# PRD-02 实验基准规范（已冻结执行版）

> **适用范围**：项目 18（`PRD-02`）全体成员及与 17 组（`PRD-01`）的基准对比。  
> **当前状态**：数据集与 4 个评估裁判均已冻结验收完毕（见 `configs/evaluator_config.json`），全组直接按本规范并行开展生成、迁移与 DPO 迭代实验。

---

## 一、统一数据集与使用权限（对齐 `G18-PRD-01_数据分类`）

所有数据唯一来源为课程网盘 `promoter` 文件夹，已整理冻结于 `G18-PRD-01_数据分类`（`w2_judge_freeze` 口径）。

### 1. 合法性识别数据（80/81bp，已三向去泄漏）
* **5 物种训练/验证**（`Bacillus subtilis / Bradyrhizobium / Diphtheria / Escherichia coli / Staphylococcus`）：
  * `train`（10,684 条）$\rightarrow$ 已用于训练**最终合法性考官**；
  * `dev`（1,529 条）$\rightarrow$ 验证早停，且单独用于训练**S2 合法性教练**（与考官隔离）。
* **仅评估用（严禁训练）**：5 物种 `test`（3,094 条）+ **整物种留出 `Baumanii`**（`test=580`，全量 `2,746`，跨物种 OOD 检验）。

### 2. 强度主监督数据（酵母 GSE135464 代理域，50bp，严格零交集三切分）
| 切分文件 | 样本量 | 均值 / 标准差 | 唯一合法用途 |
| :--- | :---: | :---: | :--- |
| `01_训练用/酵母强度_gen_train（...）.jsonl` | **53,795** | `-0.3455 / 0.6702` | ① 生成模型训练/微调/少样本下采样<br>② 已用于训练**最终强度考官 B**<br>③ **新颖性（Novelty）天然参照库** |
| `01_训练用/酵母强度_pred_design（...）.jsonl` | **11,528** | `-0.3446 / 0.6704` | 已用于训练**强度教练 A（ProxyOracle）**（与考官 0 重叠） |
| `02_仅评估用/酵母强度_pred_judge（...）.jsonl` | **11,528** | `-0.3448 / 0.6672` | **仅用于强度裁判验收，严禁参与任何训练或调参** |

* **负对照与诚实声明**：大肠杆菌原生强度集（`03_负对照_Ecoli强度组`，11,884 条）序列可预测性过低，已按约定作为跨域负对照保留。**所有论文与答辩结论须如实注明：强度评估仅适用于酵母代理域，对 81bp 序列打分属跨长度滑窗外推，不得宣称大肠杆菌原生强度达标。**

---

## 二、冻结模型选型（严格遵守变量隔离）

### 1. 生成端两大主力模型（同阵营内固定底座，只变策略）
| 阵营 | 主力模型 | 候选规格（同阵营内须统一锁死 1 个） | 负责策略 |
| :--- | :--- | :--- | :--- |
| **自回归 (CLM)** | **`HyenaDNA`** | `LongSafari/hyenadna-small-32k-seqlen-hf`<br>`LongSafari/hyenadna-medium-160k-seqlen-hf` | **成员 B**：原生基线（似然采样 / 条件 LoRA）、**ProtGPT2 少样本 KL 正则迁移**<br>**成员 D**：**DPO 多轮迭代闭环**（Round 0–4） |
| **双向 (MLM)** | **`Nucleotide Transformer v2`** | `InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`<br>*(轻量/高配可选 `50m` / `500m`)* | **成员 C**：原生 MLM 基线、**DPLM-2 离散引导扩散（Best-of-K）**、*(可选)* **ESM-2 零样本突变** |

### 2. 已冻结 4 大评估裁判（训练已完成，直接加载使用）
| 裁判模块 | 角色 | 底座与训练数据 | 留出实测精度 |
| :--- | :--- | :--- | :--- |
| **`s2_guidance_validity`** | **合法性教练**（优化期） | `NT-v2-50M + LoRA`（5 物种 `dev` 1,529） | 5 物种 AUC `0.8293` ｜ Baumanii OOD AUC `0.8660` |
| **`proxy_strength_glm`** | **强度教练**（优化期） | `NT-v2-50M + LoRA`（`pred_design` 11,528） | `pred_judge` PCC `0.4339` ｜ Spearman `0.4037` |
| **`validity_oracle`** | **最终合法性考官**（验收期） | `NT-v2-50M + LoRA`（5 物种 `train` 10,684） | 5 物种 AUC **`0.8794`** ｜ Baumanii OOD AUC **`0.9152`** |
| **`independent_strength_ensemble`** | **最终强度考官**（验收期） | 3 种子异构 Conv-BiGRU-PhysChem（`gen_train` 53,795） | `pred_judge` PCC **`0.5368`** [95% CI `0.5214, 0.5522`]，Spearman `0.5075`，RMSE `0.5630`；E. coli 负对照 PCC `0.0418` |

* **权限红线**：成员 B / C / D 在引导、重排、DPO 阶段**只能**调用 `ProxyOracle(use_s2_guidance_validity=True)`（2 位教练）；**严禁**调用最终考官参与任何训练或搜索。

---

## 三、统一任务目标、评测指标与数据契约

1. **冻结目标与阈值（`w2_judge_freeze`，直接使用酵母原生 `[-0.9, 2.0]` 标尺）**：
   * 目标强度 `bin_target`：**`low = -0.9`** / **`mid = -0.1`** / **`high = 0.7`**；
   * 达标容差：**`tol = 0.335121`**（$| \hat{y} - y_{\text{target}} | \le \text{tol}$ 判定达标）；
   * 合法性阈值：**`0.5`**；标准设计长度：**`81bp`**（纯大写 `A/C/G/T`，评估器同步兼容 `50bp`）。
2. **固定随机种子与统计口径**：
   * 推荐跑满 **5 种子 `{42, 123, 2026, 7, 99}`**（支持有效双侧 Wilcoxon 检验）；最低不少于 3 种子 `{42, 123, 2026}`（配对 t 检验 + 95% CI + Cohen's d）。
3. **5 维统一评测指标**（全部由 `evaluator/evaluate.py` 自动计算）：
   * **合法性**：`validity_pass_rate`、`-35/-10 box` 规范 motif 率、均聚物缺陷率、*(可选)* gLM 困惑度；
   * **有效性**：独立考官 `indep_strength_mean` / `indep_target_hit_rate` / `indep_target_mae`、`reward_hacking_gap`（教练分 − 考官分）、8 维理化 Wasserstein/KS 距离；
   * **新颖性**：相对 `gen_train` (53,795) 的 `nov_max_identity`、`nov_novelty_rate`（`<0.9` 占比）、4-mer 最近邻余弦距离；
   * **多样性**：`unique_seq_ratio`、`mean_pairwise_identity`、3-mer 香农熵；
   * **效率**：生成耗时 `gen_time_sec`、峰值显存 `peak_vram_gb`。
4. **标准 CSV 导出格式**（所有策略统一字段）：
   ```text
   strategy, backbone, seed, round, target_level, seq_id, sequence, gen_time_sec, peak_vram_gb
   ```
5. **存储与协作纪律**：数据包、权重包（`checkpoints/`，624 MB）与 `hf_cache`（214 MB）存本地数据盘（WSL 放 Windows 盘），不提交 Git；每人每周留存 1–2 张 AI 辅助截图交成员 E 汇总 `ai_usage_report/`。

---

## 四、已冻结的生成规模与模型规格

- [x] **生成规模与主考题**：正式评测每 `(策略 × 种子)` 固定生成 **`N = 500` 条**（DPO 训练内部可每轮采样 1,000 条构偏好对，导出评测统一 500 条）；主实验与 DPO Round 0–4 统一先锁定 **`high (0.7)`** 档（与 17 组对齐三档时按需补跑 `low (-0.9)` 与 `mid (-0.1)`）。
- [x] **同阵营底座规格锁定**：成员 B & D 统一锁定 **`LongSafari/hyenadna-small-32k-seqlen-hf`**（若 B/D 均有 16GB+ 显卡可共同升级为 `medium-160k`）；成员 C 按显存锁定 **`InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`**（16GB+ 显卡）或 **`50m-multi-species`**（本地 4–8GB 显卡，免下载直接用 `hf_cache`）。

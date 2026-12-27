# PRD-02 项目实验基准规范：数据集、评估体系与生物基础模型约定

> **适用范围**：生物信息学课程设计 · 项目 18（`PRD-02`：跨域设计策略迁移与多模型迭代设计评价）全体组员（成员 A–E），以及与 17 组（`PRD-01`）的基准对齐。  
> **核心原则**：遵循课程 **受控基准优先、变量隔离、统计严谨、独立验证、可复现** 五大原则。本文档一经组会确认即冻结执行，**任何人不得私自更改数据划分、标签预处理方式或最终评估口径**。

---

## 一、统一数据集与划分规范

### 1. 核心设计物种与序列规格
* **主战场物种**：**大肠杆菌（*Escherichia coli*）启动子**  
  * 理由：在课程网盘 `promoter` 数据集中，大肠杆菌是唯一同时具备完整 **启动子合法性二分类集 + 连续表达强度集 + 8 维理化特征** 且 $\sigma^{70}$ 调控先验（`-35/-10 box`）最清晰的工业微生物物种。
* **生成序列硬性规格**：
  * 碱基词表：严格限定为大写 **`A / C / G / T`**（不含 `N`、空格或小写）。
  * 序列长度：严格 **`50 bp`**。

### 2. 两份数据集的来源与预处理标准

| 数据集 | 网盘路径 (`F:\code\cell\data\...`) | 用途 | 预处理与过滤规则 | 实测有效规模 |
| :--- | :--- | :--- | :--- | :--- |
| **强度与设计集** | `promoter/strenth/data/promoter.npy`<br>`promoter/strenth/data/gene_expression.npy`<br>`promoter/strenth/data/promoter_physicochemical.csv` | 生成模型训练/微调、强度裁判训练、8 维理化分布对齐、新颖性参考库 | 1. 过滤 `len != 50`、非 `ACGT`、`expr <= 0 / NaN / Inf`<br>2. 表达值做 **`log10(expr)`**<br>3. 全局 **Min-Max 归一化到 `[0, 1]`**（与课程参考脚本一致） | **11,884 条**<br>归一化分位数：<br>$P_{20}=0.154$<br>$P_{50}=0.218$<br>$P_{80}=0.321$ |
| **合法性识别集** | `promoter/reg_and_gen/Datasets/Escherichia coli/`<br>(`train.csv` / `dev.csv` / `test.csv`) | 训练与评估“启动子合法性分类器” | 1. 沿用官方 `train/dev/test` 划分，并**剔除跨集 1 条重叠样本及训练集内 4 条重复样本（严格 0 泄漏）**<br>2. 原始 81bp 对应 `[-60, +20]`（实测 `-35` 中位在 pos 35、`-10` 在 pos 47），训练与测试统一启用**经验对齐的 `[15:65]` 50bp 核心窗口增强**，与 50bp 强度集 motif 位置精确对齐 | 严格去重+增强后：<br>`train` / `dev` / `test` 零跨集重叠 |

### 3. 强度数据集的冻结划分（零数据泄漏）
* 对 11,884 条大肠杆菌 50bp 启动子，按表达强度 **10 等分分位数分层抽样（Stratified Split）**，固定种子 `split_seed = 42`，切分为 **80% / 10% / 10%**：
  * **`train`（80%，9,507 条）**：用于训练生成模型（SFT / LoRA / 扩散 / 少样本下采样基准）、训练强度评估裁判，并作为计算**新颖性（Novelty）**的已知启动子参考库。
  * **`val`（10%，1,188 条）**：用于模型早停与超参数调优（如 KL 权重 $\alpha$、扩散引导强度 $\lambda$、DPO 温度 $\beta$）。
  * **`test`（10%，1,189 条）**：**严格留出（Hold-out）**，严禁参与任何生成模型或评估裁判的训练！仅用于检验评估裁判的真实泛化精度（Pearson $r$ / Spearman $\rho$ / RMSE）及作为“真实启动子参考基线”。
* **强制对齐文件**：全组（及 17 组）统一读取 `F:\code\cell\code\artifacts\splits\ecoli_strength_len50_seed42.json`，禁止各自重新切分。

### 4. 生成设计任务定义
* **主实验任务（全组必做）**：**高表达启动子设计（`target_level = "high"`）**
  * 目标强度阈值：归一化强度 **$\ge P_{80} = 0.321$**（即天然启动子前 20% 强启动子水平）。
  * 达标判定（Hit Rate）：预测归一化强度 $\ge 0.321$ 即视为达标。
* **拓展任务（有余力加做）**：三档条件设计（`low <= 0.154` / `medium = 0.218 ± 0.05` / `high >= 0.321`；注意因原始表达量极度右偏，95% 样本落在 `[0, 0.465]`，中档容差统一收严至 **`±0.05`**）。
* **少样本边界实验（成员 B 必做）**：从 `train` 集（9,507 条）内做固定种子下采样（如 `200 / 500 / 1,500 / 全量`），检验 ProtGPT2 迁移策略相对于原生微调的抗坍塌边界。

---

## 二、统一生物基础模型（gLM）选型规范

为了满足课程**“变量隔离（固定 backbone，只改变策略）”**的要求，全组**统一锁定 2 个生成主力基础模型**（1 个自回归 + 1 个双向 MLM），每个阵营内部在**同一底座**上完成“原生基线 vs 跨域迁移策略”的受控对比，最后再跨底座进行系统级评价。

### 1. 生成端两大主力基础模型

| 阵营 | 指定主力模型 | 推荐 HuggingFace Model ID | 核心架构与选型理由 | 承担的实验策略与负责人 |
| :--- | :--- | :--- | :--- | :--- |
| **自回归主力 (CLM)** | **`HyenaDNA-medium / small`** | • **主力（显存充裕）**：`LongSafari/hyenadna-medium-160k-seqlen-hf`<br>• **轻量（快速消融/本地调试）**：`LongSafari/hyenadna-small-32k-seqlen-hf` | • **单核苷酸分词**：逐碱基精准生成 `50bp`，不发生长度漂移<br>• 长上下文 Hyena 算子，纯 PyTorch 生态好、无编译地狱<br>• 计算极高效，轻松支撑 **3 种子 × 5 轮 DPO 迭代** 与少样本消融 | **成员 B & D**：<br>① 原生基线：零样本/似然引导采样、条件 LoRA 微调（对照 PRD-01）<br>② **迁移策略 1（ProtGPT2）**：LoRA + KL 正则 + DNA 均聚物/3-mer 重复惩罚<br>③ **DPO 多轮迭代闭环**（Round 0 $\rightarrow$ 4） |
| **双向 MLM 主力** | **`Nucleotide Transformer v2`** | • **标准主力（推荐）**：`InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`<br>• **高配（$\ge$24GB 显存）**：`InstaDeepAI/nucleotide-transformer-v2-500m-multi-species`<br>• **轻量（本地 4GB 调试）**：`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` | • *Nature Methods 2025* 多物种（含原核细菌）预训练模型<br>• **固定 6-mer 分词**：完美适配 **DPLM-2 离散引导扩散**，避免变长 BPE 在全 `[MASK]` 生成时长度失控<br>• 标准 HF Transformer，Linux/Windows 均开箱即用 | **成员 C**：<br>① 原生基线：普通 MLM 采样 / 似然筛选（对照 PRD-01）<br>② **迁移策略 2（DPLM-2）**：变比例掩码扩散 + Best-of-K 强度/motif 引导 + `-35/-10` 锚点扩散<br>③ *(可选/保底)* **迁移策略 3（ESM-2）**：零样本似然突变束搜索 |

> **底座一致性纪律**：
> * 自回归阵营内，正式对比实验必须使用**完全相同的 `HyenaDNA` 规格**（如全用 `hyenadna-medium-160k-seqlen-hf` 或全用 `hyenadna-small-32k-seqlen-hf`）；若同时跑 `small` 与 `medium`，可作为“模型规模消融”单独成表。
> * 双向阵营内，正式对比实验必须使用**完全相同的 `Nucleotide Transformer v2` 规格**（推荐全组统一锁定 `250m-multi-species`）。

### 2. 评估端裁判模型（与生成主力架构解耦）

| 裁判角色 | 模型架构 | 权限边界 |
| :--- | :--- | :--- |
| **训练期代理裁判 A (`ProxyOracle`)** | • 合法性分类器：`DNABERT-2-117M + LoRA`（或 `NT-v2-50m + LoRA`）<br>• 强度回归器 A：`DNABERT-2-117M + LoRA`（MSE + 0.3·Pearson Loss） | 供成员 B / C / D 在**引导扩散、似然筛选、DPO 偏好构建**阶段调用 |
| **独立验证裁判 B (`IndependentStrengthEvaluator`)** | • **3 种子集成（42/123/2026）**：多尺度 Motif-CNN (`k=3,6,9,12`) + 2 层 BiGRU + Attention Pooling + 8 维理化门控融合网络<br>• 配套生物学先验：$\sigma^{70}$ `-35/-10 box` PWM 扫描 + 8 维理化分布 Wasserstein/KS 检验 | **严格隔离！绝不可用于任何生成引导或 DPO 奖励计算**，仅在最终 `evaluate.py` 验收时出场，专抓 Reward Hacking |

---

## 三、统一评估体系与团队协同契约

### 1. 5 维标准化评估指标（全部由 `evaluator/evaluate.py` 自动计算）

| 评估维度 | 核心量化指标（代码输出字段） | 生物学 / 算法含义 |
| :--- | :--- | :--- |
| **① 合法性 (Validity)** | `validity_pass_rate`、`validity_mean_prob`、`canonical_motif_rate`、`joint_motif_mean`、`homopolymer_defect_rate` | 是否像真启动子；是否具备合理间距（15–19bp）的 `-35/-10 box`；是否出现 `AAAAAA` 均聚物坏序列 |
| **② 有效性 (Effectiveness)** | **独立裁判**：`indep_strength_mean`、`indep_target_hit_rate`、`indep_target_mae`、`indep_uncertainty_mean`<br>**防作弊指标**：`reward_hacking_gap`（代理分 − 独立分）、`proxy_indep_spearman`<br>**理化一致性**：`physchem_mean_std_w1`、`physchem_mean_ks` | 表达强度是否真正达标；代理分与独立分是否背离（诊断过优化）；8 维理化性质是否贴合真实大肠杆菌启动子 |
| **③ 新颖性 (Novelty)** | `max_train_identity_mean`、`novelty_1_minus_max_id`、`novel_rate_lt90`、`kmer4_nn_cosine_dist` | 相对 `train` 集（9,507 条）的最大序列一致性与 4-mer 嵌入空间最近邻距离，验证是否只是在“背训练集” |
| **④ 多样性 (Diversity)** | `unique_seq_ratio`、`mean_pairwise_identity`、`diversity_1_minus_mpi`、`kmer3_shannon_entropy` | 生成集内部去重率、两两相似度与 3-mer 信息熵，定量诊断模式坍塌（Mode Collapse） |
| **⑤ 效率 (Efficiency)** | `mean_gen_time_sec`、`peak_vram_gb`、`n_generated` | 单次生成耗时与 GPU 峰值显存占用 |

### 2. 代理打分唯一合法调用方式（成员 B / C / D 必看）
```python
from evaluator.oracle_api import ProxyOracle

oracle = ProxyOracle(checkpoints_dir=r"F:\code\cell\code\artifacts\checkpoints")
res = oracle.compute_reward(candidate_seqs, target_level="high")
# res["reward"]: 综合奖励（用于 DPO chosen/rejected 排序或 DPLM-2 Best-of-K 引导）
```
* 严禁绕过 `ProxyOracle` 直接调用 `IndependentStrengthEvaluator` 参与训练或搜索！

### 3. 统一实验规模、随机种子与 CSV 输出契约
1. **固定随机种子**：核心对比实验推荐跑满 **5 个种子 `seed ∈ {42, 123, 2026, 7, 99}`**（使双侧 Wilcoxon 检验具备达到 $p < 0.05$ 的统计功效）；若算力紧张至少跑满 **3 个种子 `{42, 123, 2026}`**，以配对 t 检验 + 95% CI + Cohen's d 效应量为主。
2. **大文件存储规范**：小体积冻结划分文件（`artifacts/splits/*.json`，约 70 KB）直接随代码入库共享；**模型权重与大结果文件自动写入 `F:\code\cell\artifacts\checkpoints` 与 `F:\code\cell\results\evaluation`（WSL 下自动映射 `/mnt/f/code/cell/`）**，不占用 WSL 磁盘、不提交进 Git。
2. **统一生成样本量**：每个 `(strategy × backbone × seed × round)` 固定生成 **`N = 1000` 条**（若组内商定改 500 条须全员同步一致）。
3. **统一 CSV 输出格式**：所有生成脚本将结果导出至 `F:\code\cell\code\results\generated\`，必须包含以下标准列：
   ```text
   strategy, backbone, seed, round, target_level, seq_id, sequence, gen_time_sec, peak_vram_gb
   ```
   * 命名建议：`<strategy>_<backbone>_s<seed>_r<round>.csv`（如 `protgpt2_kl_hyenadna_med_s42_r0.csv`、`dpo_hyenadna_med_s42_r3.csv`）。
4. **统计显著性汇报要求**：最终由成员 A / E 统一执行：
   ```powershell
   python evaluator/evaluate.py --inputs results/generated --output_dir results/evaluation/final --baseline_strategy native_lora_sft
   ```
   自动输出 `summary_mean_std.csv`（均值 $\pm$ 标准差）和 `significance_tests.csv`（配对 t 检验 & Wilcoxon 检验 p 值与 95% 置信区间）。

---

## 四、冻结核对清单（开会签字确认项）

- [ ] 确认自回归主力具体型号：`HyenaDNA-medium` 还是 `HyenaDNA-small`（或两者都跑）
- [ ] 确认双向 MLM 主力具体型号：`NT-v2-250m-multi-species` 还是 `500m / 50m`
- [ ] 确认代理裁判 A 底座：`DNABERT-2-117M`（Linux 首选）还是 `NT-v2-50m`（Windows 零坑）
- [ ] 确认每组正式生成条数：`N = 1000` 或 `N = 500`
- [ ] 成员 A 在第 1 周末前冻结 `ecoli_strength_len50_seed42.json` 与 `artifacts/checkpoints/`，并同步给全组及 17 组（PRD-01）

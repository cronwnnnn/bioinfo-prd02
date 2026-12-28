# PRD-02：工业微生物启动子跨域设计策略迁移与多模型迭代设计评价

> 生物信息学课程设计 · **项目 18（`PRD-02`）** 5 人小组协作仓库  
> **数据与评测基准**：已与 17 组（`PRD-01`）冻结数据包 **`G18-PRD-01_数据分类`**（`w2_judge_freeze` 口径）100% 严格对齐。  
> **锁定主力生成模型**：自回归主力 **`HyenaDNA-medium / small`** + 双向 MLM 主力 **`Nucleotide Transformer v2`**。

---

## 1. 项目进度看板：已完成什么 ✅ / 还需要做什么 🚧

### ✅ 已完成（基础设施与双裁判评估层，开箱即用）
- [x] **统一数据加载与防泄漏验证**（`evaluator/data_utils.py`、`evaluator/freeze_split.py`）：完整对接 `G18-PRD-01_数据分类`（5 物种识别集 + Baumanii 跨物种留出 + 酵母 GSE135464 零交集三切分 + E. coli 负对照），自动校验 0 泄漏。
- [x] **生物学先验与理化验证模块**（`evaluator/motif_bio.py`、`evaluator/physicochemical.py`）：细菌 $\sigma^{70}$ `-35/-10 box` PWM 扫描、15–19bp 间距打分、均聚物/二核苷酸重复缺陷检测、8 维 DNA 理化特征及 Wasserstein/KS 分布对齐。
- [x] **双重隔离裁判模型与训练脚本**（`evaluator/models.py`、`train_validity_oracle.py`、`train_strength_oracles.py`）：
  - 最终合法性裁判（5 物种 `train` 10,684 训练，5 物种 `test` + Baumanii OOD 评估）
  - 独立 S2 引导分类器（仅 5 物种 `dev` 1,529 训练，与最终裁判隔离）
  - 设计期代理强度裁判 A（gLM + LoRA，仅 `pred_design` 11,528 训练）
  - 独立最终强度裁判 B（3 种子异构 Motif-CNN + BiGRU + 8 维理化融合，仅 `gen_train` 53,795 训练，在 `pred_judge` 11,528 上 Bootstrap 验收，支持 81bp 滑窗 50bp 推理）
- [x] **下游代理打分 API**（`evaluator/oracle_api.py`）：供引导扩散、重排、DPO 偏好构造直接 `import` 调用（代码层隔离独立裁判 B）。
- [x] **统一 5 维评测与统计显著性 CLI**（`evaluator/evaluate.py`、`evaluator/metrics.py`、`evaluator/perplexity.py`）：一键计算 5 维指标、53,795 条 `gen_train` 极速新颖性（<3 秒）、Reward Hacking 差值、多种子 `mean ± std`、配对 t 检验 / Wilcoxon / Cohen's d。
- [x] **冒烟测试与团队基准规范**（`tests/smoke_test_evaluator.py`、`tests/verify_frozen_oracles.py`、`docs/PRD02_实验基准规范.md`）：全套 6 项端到端验证已在 GPU 环境通过。
- [x] **成员 A 里程碑 M1（4 个隔离评估裁判已全部训练并冻结）**：全部权重已通过 81bp 实测加载打分验收（共 `624 MB`，存放于组内共享权重包，不入 Git；详见下方第 2 节成绩单）。

### 🚧 待完成（接下来 4 条并行开发线 + 汇总验收）
- [ ] **成员 A（后续统筹）**：将冻结权重包分发给全组；待 B/C/D 产出生成序列 CSV 后，用 `evaluate.py` 统一跑分并汇总与 17 组的对比总表。
- [ ] **成员 B（自回归原生基线 + ProtGPT2 迁移）**：在 `generators/ar_hyenadna/` 下基于 **`HyenaDNA`** 实现：① 原生基线（似然引导采样 / 条件 LoRA 微调）；② **ProtGPT2 少样本适配迁移**（LoRA + KL 正则 + DNA 均聚物/3-mer 重复惩罚）；③ 少样本退化边界实验；并向成员 D 交接 **Round 0 初始权重**。
- [ ] **成员 C（双向 MLM 基线 + DPLM-2 引导扩散 / ESM-2 突变）**：在 `generators/mlm_ntv2/` 下基于 **`Nucleotide Transformer v2`** 实现：① 原生 MLM 基线；② **DPLM-2 离散引导扩散**（变比例掩码 + Best-of-K 强度/motif 引导 + `-35/-10` 锚点实验）；③ *(可选/保底)* **ESM-2 零样本突变进化**。
- [ ] **成员 D（DPO 多轮迭代闭环）**：在 `dpo/` 下搭建“生成 $\rightarrow$ `ProxyOracle` 打分 $\rightarrow$ 构造偏好对 $\rightarrow$ DPO LoRA 微调”自动化循环，接手成员 B 的 Round 0 权重跑完 **Round 0–4 迭代**（$\ge 3$ 种子，推荐 5 种子），完成 $\beta$ 消融与 Reward Hacking 拐点诊断。
- [ ] **成员 E（生信可视化、统计分析与文档交付）**：在 `analysis/` 下开发论文级绘图脚本（5 维对比图、少样本边界图、DPO 收敛与过优化图、Sequence Logo、8 维理化分布图），汇总 `report.pdf`、`defense.pptx` 与 `ai_usage_report/`（全员每周交截图留痕）。

---

## 2. 已冻结 4 大评估裁判验收成绩单（里程碑 M1 ✅）

为了彻底杜绝“运动员兼裁判”（Reward Hacking），我们将评估体系严格拆分为 **2 位训练期教练（`ProxyOracle`，指导引导扩散与 DPO 优化）** + **2 位最终独立考官（`evaluate.py`，平时绝不参与训练，仅用于期末统一打分）**：

| 裁判模块 | 角色定位 | 底座与训练数据（严格零泄漏） | 核心留出测试成绩 | 跨域 / 负对照成绩 |
| :--- | :--- | :--- | :--- | :--- |
| **`s2_guidance_validity`** | **合法性教练**<br>*(训练/引导期)* | `NT-v2-50M + LoRA`<br>仅 5 物种 `dev` (1,529, 81bp) | 5 物种 `test` (3,094)：<br>**AUC = `0.8293`**，F1 = `0.7570` | Baumanii OOD (580)：<br>**AUC = `0.8660`**，F1 = `0.8012` |
| **`validity_oracle`** | **最终合法性考官**<br>*(仅期末验收)* | `NT-v2-50M + LoRA`<br>5 物种 `train` (10,684, 81bp) | 5 物种 `test` (3,094)：<br>**AUC = `0.8794`**，F1 = `0.8155`，Acc = `0.8064` | Baumanii OOD (580)：<br>**AUC = `0.9152`**，F1 = `0.8447`，Acc = `0.8276` |
| **`proxy_strength_glm`** | **强度教练 (代理 A)**<br>*(重排/引导/DPO)* | `NT-v2-50M + LoRA`<br>仅酵母 **`pred_design`** (11,528, 50bp) | `pred_judge` 审计 (11,528)：<br>**PCC = `0.4339`** [CI `0.4164, 0.4513`]，Spearman = `0.4037` | 与 `gen_train` / `pred_judge` 序列交集 = **0** |
| **`independent_strength_ensemble`** | **最终强度考官 (独立 B)**<br>*(仅期末验收)* | 3 种子异构 Conv-BiGRU-PhysChem<br>仅酵母 **`gen_train`** (53,795, 50bp) | 留出 **`pred_judge`** (11,528)：<br>**PCC = `0.5368`** [95% CI **`0.5214, 0.5522`**]，Spearman = `0.5075`，RMSE = `0.5630` | **E. coli 负对照** (11,884)：<br>PCC = `0.0418`，Spearman = `0.0534` |

> **组员拿到冻结权重包后的 10 秒验收方法**：将群共享的 `checkpoints/` 解压至 `$PRD02_OUTPUT_DIR/artifacts/checkpoints/`，执行 `python tests/verify_frozen_oracles.py`，打印 `ALL 4 FROZEN ORACLES LOADED AND SCORED 81bp SEQUENCES SUCCESSFULLY!` 即表示就绪。

---

## 3. 项目目录结构（当前已有 + 约定扩展区）

```text
bioinfo-prd02/
├── README.md                          # 本文档（团队总览与上手指南）
├── requirements.txt                   # Python 依赖清单
├── .gitignore                         # 已忽略大数据集、*.pt 权重与缓存文件
├── configs/
│   └── evaluator_config.json          # 【冻结】全局路径、种子、主力模型 ID、w2_judge_freeze 阈值
├── docs/
│   └── PRD02_实验基准规范.md          # 详细实验口径、数据角色与防泄漏约定（建议全员通读）
├── evaluator/                         # 【已完成】双裁判与 5 维评估基础设施
│   ├── data_utils.py                  # 数据加载（5物种+Baumanii、酵母三切分、E. coli负对照）与路径路由
│   ├── physicochemical.py             # 8 维 DNA 理化特征提取 & Wasserstein/KS 分布距离
│   ├── motif_bio.py                   # σ70 (-35/-10 box) PWM 扫描、间距与均聚物缺陷检测
│   ├── models.py                      # gLM 裁判模型 & 异构 Conv-BiGRU-PhysChem 独立裁判
│   ├── perplexity.py                  # 可选：因果 gLM 序列自然度困惑度（Perplexity）打分
│   ├── freeze_split.py                # 数据包 0 泄漏与路径一键核验脚本
│   ├── train_validity_oracle.py       # 训练最终合法性裁判（judge）或独立 S2 引导分类器（s2_guidance）
│   ├── train_strength_oracles.py      # 训练代理强度裁判 A（pred_design）与独立裁判 B（gen_train）
│   ├── oracle_api.py                  # 成员 B/C/D 唯一合法调用的 ProxyOracle 打分接口
│   ├── metrics.py                     # 5 维指标、53K 极速新颖性、多种子汇总与配对显著性检验
│   └── evaluate.py                    # 统一 5 维评测 CLI 总入口
├── tests/
│   ├── smoke_test_evaluator.py        # 端到端冒烟测试（数据0泄漏 + 前向 + 53K新颖性 + 显著性）
│   └── verify_frozen_oracles.py       # 一键实测加载全部 4 个冻结裁判权重并给 81bp 序列打分
│
├── generators/                        # 【待新建】成员 B/C 的生成与迁移策略代码放这里
│   ├── ar_hyenadna/                   #   成员 B：HyenaDNA 原生基线 + ProtGPT2 KL 正则迁移
│   └── mlm_ntv2/                      #   成员 C：NT-v2 原生基线 + DPLM-2 引导扩散 + ESM-2 突变
├── dpo/                               # 【待新建】成员 D：DPO 多轮迭代闭环代码
└── analysis/                          # 【待新建】成员 E：统计绘图、Sequence Logo 与论文图表脚本
```

---

## 4. 新成员 5 分钟环境配置与自检

### 第一步：拉取仓库与安装依赖
```bash
git clone https://github.com/cronwnnnn/bioinfo-prd02.git
cd bioinfo-prd02

# 建议新建 Python 3.10+ Conda 环境，先按本机 CUDA 版本安装 PyTorch GPU 版
pip install -r requirements.txt
```

### 第二步：放置共享数据包并配置路径（避免大文件进仓库/进 WSL）
向组长获取冻结数据包 **`G18-PRD-01_数据分类`**，解压到空间充足的数据盘（**切勿把原始数据或 `.pt` 权重提交进 Git**）：
```bash
# Linux / Mac / 云服务器（按你的实际路径修改，建议写入 ~/.bashrc）
export PRD02_BENCHMARK_DIR=/你的数据目录/G18-PRD-01_数据分类
export PRD02_OUTPUT_DIR=/你的大文件输出目录/prd02_outputs

# Windows PowerShell 示例：
# $env:PRD02_BENCHMARK_DIR="D:\bioinfo\G18-PRD-01_数据分类"
# $env:PRD02_OUTPUT_DIR="D:\bioinfo\prd02_outputs"
```
> 注：若使用本机默认路径（Windows `F:\code\cell` 或 WSL `/mnt/f/code/cell`），代码会自动识别，无需手动配置环境变量。

### 第三步：运行 3 行自检命令（全绿即可开工）
```bash
python evaluator/freeze_split.py          # 校验全部数据路径与 0 泄漏断言
python tests/smoke_test_evaluator.py      # 跑通 6 项端到端冒烟测试
python tests/verify_frozen_oracles.py     # 解压共享权重包后，校验 4 个冻结裁判正常加载
```

---

## 5. 已完成部分使用手册（按角色速查）

### 👩‍💻 成员 A：训练并冻结裁判 + 统一跑分

1. **训练并冻结 4 个裁判权重**（输出自动存入 `$PRD02_OUTPUT_DIR/artifacts/checkpoints/`，训完后通过网盘/群文件共享给 B/C/D）：
   ```bash
   # 1) 最终合法性裁判（5物种 train 10,684 训练，5物种 test + Baumanii OOD 验收）
   python evaluator/train_validity_oracle.py --role judge --backbone zhihan1996/DNABERT-2-117M --tuning_mode lora

   # 2) 独立 S2 引导分类器（仅用 5物种 dev 1,529 训练，供 B/C/D 引导用，与最终裁判隔离）
   python evaluator/train_validity_oracle.py --role s2_guidance --backbone InstaDeepAI/nucleotide-transformer-v2-50m-multi-species --tuning_mode lora

   # 3) 代理强度裁判 A（仅 pred_design 11,528）+ 独立最终强度裁判 B（gen_train 53,795，3种子集成）
   python evaluator/train_strength_oracles.py --which both
   ```
   *(注：Windows 下若 `DNABERT-2` 提示缺 `triton`，直接将 `--backbone` / `--base_model` 换为 `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` 即可零报错运行；也可加 `--backbone cnn_fast` 或 `--which independent` 快速离线验证。)*

2. **汇总评测全组（及 17 组）生成的候选序列 CSV**：
   ```bash
   python evaluator/evaluate.py \
       --inputs /你的输出目录/results/generated \
       --output_dir /你的输出目录/results/evaluation/main_exp \
       --baseline_strategy native_lora_sft
   ```
   可选加 `--ppl_model LongSafari/hyenadna-small-32k-seqlen-hf` 额外计算序列自然度困惑度（Perplexity）。

---

### 👨‍💻 成员 B / C / D：如何读数据、调用代理打分、导出结果

#### ① 读取冻结训练数据（绝对不要自己重新切分！）
```python
from evaluator.data_utils import load_config, load_yeast_strength_three_way

cfg = load_config()
splits = load_yeast_strength_three_way(cfg, verify_disjoint=True)

# 生成模型微调/迁移训练只用 gen_train（53,795 条，含 seqs / strengths / bins）
train_seqs = splits["gen_train"]["seqs"]
train_strengths = splits["gen_train"]["strengths"]  # 标尺 [-0.9, 2.0]
train_bins = splits["gen_train"]["bins"]            # "low" / "mid" / "high"
# ⚠️ 严禁把 pred_judge 用于任何训练或调参！
```

#### ② 调用代理裁判 `ProxyOracle` 打分（用于引导扩散、S3 重排、DPO 构偏好对）
```python
from evaluator.oracle_api import ProxyOracle

# use_s2_guidance_validity=True 确保引导期连合法性分类器也与最终裁判隔离！
oracle = ProxyOracle(
    checkpoints_dir="/你的权重目录/artifacts/checkpoints",
    use_s2_guidance_validity=True,
)
res = oracle.compute_reward(candidate_seqs, target_level="high")
rewards = res["reward"]          # 综合奖励（已融合合法性 + 强度误差 + motif - 均聚物惩罚）
val_probs = res["validity_prob"]
str_preds = res["proxy_strength"]
```
> **红线警告**：生成、引导和 DPO 阶段**只能**使用 `ProxyOracle`，**严禁**调用 `IndependentStrengthEvaluator` 参与训练或搜索！

#### ③ 必须遵守的 CSV 导出契约（成员 B / C / D 统一输出格式）
每跑完一组 `(策略 × 模型 × 种子 × 轮次 × 目标档位)`，导出为标准 CSV 放进共享结果目录，**必须包含以下列名**：

| 列名 | 说明与示例 |
| :--- | :--- |
| `strategy` | 策略名，如 `native_lora_sft`、`protgpt2_kl`、`dplm2_guided`、`dpo_iter` |
| `backbone` | 底座简称，如 `hyenadna_med`、`hyenadna_small`、`ntv2_250m` |
| `seed` | 随机种子（推荐跑满 **`42, 123, 2026, 7, 99`**，至少前 3 个） |
| `round` | 迭代轮次（非迭代策略填 `0`，DPO 填 `0, 1, 2, 3, 4`） |
| `target_level` | 目标强度档位，统一填 **`low`** (`-0.9`) / **`mid`** (`-0.1`) / **`high`** (`0.7`) |
| `seq_id` | 序列编号，如 `gen_00001` |
| `sequence` | 大写纯 `A/C/G/T` 序列（冻结设计长度 `81bp`，评估器同时兼容 `50bp`） |
| `gen_time_sec` | 该批次总生成耗时（秒，用于效率维度评价） |
| `peak_vram_gb` | 峰值 GPU 显存占用（GB，用于效率维度评价） |

---

### 👩‍🔬 成员 E：评测结果文件说明（直接用于画图与写论文）

运行 `evaluator/evaluate.py` 后会在 `output_dir` 自动产出 5 个文件：
* `summary_mean_std.csv`：**论文主表直接可用**，包含每个策略跨种子的 `均值 ± 标准差`（含与 17 组对齐的 `nov_max_identity`、`nov_novelty_rate`、`indep_target_hit_rate`、`reward_hacking_gap` 等）。
* `significance_tests.csv`：与 `--baseline_strategy` 的**配对 t 检验 p 值、Wilcoxon p 值、95% 置信区间与 Cohen's d 效应量**。
* `per_run_metrics.csv`：每个单次 `(strategy × seed × round)` 的完整 5 维指标，适合直接画 DPO 收敛折线图和带误差带的少样本曲线。
* `per_sequence_scores.csv`：逐条序列的合法性、代理强度、独立强度、不确定度、`-35/-10` motif 得分、最大训练一致性，适合挑高分案例画 **Sequence Logo** 和理化分布对比图。
* `evaluation_report.json`：全量结构化存档，方便复核与归档。

---

## 6. 全组协作 5 条铁律

1. **严守数据隔离**：绝不用 `02_仅评估用/`（5 物种 `test`、Baumanii、酵母 `pred_judge`）做任何训练或调参；生成与 DPO 绝不偷看独立裁判 B。
2. **严守变量隔离**：自回归阵营统一固定同规格 `HyenaDNA` 做策略对比，双向阵营统一固定同规格 `Nucleotide Transformer v2` 做策略对比；禁止私自修改 `bin_target (-0.9 / -0.1 / 0.7)` 和 `tol (0.335121)`。
3. **诚实汇报边界与负结果**：所有强度结论均须注明基于酵母 GSE135464 代理域（含 E. coli 负对照），发现迁移失效或 DPO 过优化拐点要如实分析，严禁改数。
4. **AI 使用留痕**：课程必交 3–5 页带截图 `ai_usage_report/`，每位同学每周至少留存 1–2 张使用 AI 写代码/调参/分析的真实截图与关键 Prompt 交给成员 E。
5. **Git 提交规范**：提交前先 `git pull --rebase`；**只提交代码、配置、文档和小汇总表**，严禁强行提交数据集、`*.pt` 模型权重或大体积临时文件。

> 更详细的生物学依据、数据划分明细与冻结核对项，请查阅 [docs/PRD02_实验基准规范.md](docs/PRD02_实验基准规范.md)。

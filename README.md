# PRD-02 启动子设计统一双裁判评估器（与 17 组 `G18-PRD-01_数据分类` 对齐版）

本仓库为生物信息学课程设计项目 **18（PRD-02：跨域设计策略迁移与多模型迭代设计评价）** 的统一评估与协同基础设施，与 **17 组（PRD-01）冻结基准包 `G18-PRD-01_数据分类`（`w2_judge_freeze`）100% 对齐**。

## 核心防泄漏与双裁判设计

| 模块 | 训练数据 | 评估/验证数据 | 作用 |
| :--- | :--- | :--- | :--- |
| **最终合法性裁判** (`validity_oracle`) | 5 物种 `train.jsonl` (10,684, 81bp) | 5 物种 `test.jsonl` (3,094) + **Baumanii 跨物种留出** (580/2,746) | 最终合法性验收 (`threshold = 0.5`) |
| **S2 引导分类器** (`s2_guidance_validity`) | 5 物种 `dev.jsonl` (1,529) | 同上 | 仅供引导扩散 / 引导解码使用，与最终裁判隔离 |
| **代理强度裁判 A** (`proxy_strength_glm`) | 酵母 **`pred_design`** (11,528, 50bp) | `pred_judge` 仅作审计日志 | 仅供 S3 重排 / 扩散引导 / DPO 偏好打分（与最终裁判 **数据 0 交集**） |
| **独立最终强度裁判 B** (`independent_strength_ensemble`) | 酵母 **`gen_train`** (53,795, 50bp) | 酵母 **`pred_judge`** (11,528, Bootstrap 95% CI) + **E. coli 负对照** (11,884) | 3 种子异构 Conv-BiGRU-PhysChem 集成，绝不参与训练/DPO，专抓 Reward Hacking（支持 81bp 滑窗 50bp 推理） |
| **新颖性参照库** | — | 酵母 **`gen_train`** (53,795) | 4-mer Top-64 极速预筛 + 精确序列一致性 (`nov_max_identity` / `nov_novelty_rate`) |

* **冻结条件目标（`w2_judge_freeze`）**：`low = -0.9` / `mid = -0.1` / `high = 0.7`，容差 `tol = 0.3351210546801682`，`design_length = 81`。
* **大文件存储路由**：数据集与模型权重自动定位到 `F:\code\cell\`（WSL 下 `/mnt/f/code/cell/`），不占用 WSL 磁盘。队友拉取后只需设置 `export PRD02_BENCHMARK_DIR=/path/to/G18-PRD-01_数据分类` 即可开箱即用。

---

## 快速使用指南（WSL / Linux / Windows）

```bash
# 0. 验证数据包完整性和 0 泄漏（建议拉库后第一时间运行）
python evaluator/freeze_split.py
python tests/smoke_test_evaluator.py

# 1. 训练并冻结【最终合法性裁判】（5物种训练 + Baumanii OOD 评估）
python evaluator/train_validity_oracle.py --role judge --backbone zhihan1996/DNABERT-2-117M --tuning_mode lora
# （可选：训练隔离的 S2 引导分类器，仅用 5 物种 dev 1,529 条）
python evaluator/train_validity_oracle.py --role s2_guidance --backbone InstaDeepAI/nucleotide-transformer-v2-50m-multi-species --tuning_mode lora

# 2. 训练并冻结【代理强度裁判 A (pred_design)】+【独立最终强度裁判 B (gen_train 3种子集成)】
python evaluator/train_strength_oracles.py --which both
# （也可先离线单独训独立裁判 B：python evaluator/train_strength_oracles.py --which independent）

# 3. 统一 5 维评测生成的候选启动子 CSV（支持多策略多种子配对显著性检验）
python evaluator/evaluate.py \
    --inputs /mnt/f/code/cell/results/generated \
    --baseline_strategy native_lora_sft
```

### 成员 B / C / D 调用代理打分接口
```python
from evaluator.oracle_api import ProxyOracle

# use_s2_guidance_validity=True 确保生成引导期连合法性分类器也与最终裁判隔离！
oracle = ProxyOracle(use_s2_guidance_validity=True)
res = oracle.compute_reward(candidate_seqs, target_level="high")
rewards = res["reward"]
```

详细规范请见 [docs/PRD02_实验基准规范.md](docs/PRD02_实验基准规范.md)。

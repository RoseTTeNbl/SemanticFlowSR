# SemanticFlowSR / SLFM 交接说明

最后核对：2026-07-26 晚。本文件是唯一权威交接文档，取代 2026-07-17 版本全部内容。
长期仓库约束仍见 [AGENTS.md](AGENTS.md)；论文位于 `../paper/`（AAAI 2027 投稿）。

---

## 1. 核心思想

一句话：**把"选表达式"连续化成"在概率单纯形上开车"，用一个固定语义坐标系告诉车该往哪开。**

支点是中心恒等式：把表达式 C 在固定探针上执行、去均值归一化得单位曲线 ĝ_C，取秩一投影 P_C = ĝ_C ĝ_C^T，则

```
1 − R²_fit(C, C′) = ½‖P_C − P_C′‖²_F = d²_sem(C, C′)
```

**语义距离就是 SR 拟合损失本身**，不是代理指标。两个直接推论：

1. **解析任务方向**：对观测 y 做同一映射，a_y = f(P_ŷ)。期望奖励对语义状态线性：
   `E_{C~π_q}[R²] = ⟨z(q), a_y⟩`。测试时的引导方向从 (X,y) 闭式算出，不需要 GT 公式、不需要 reward 梯度。
2. **latent 直线段 = 语义度量下的测地线**，所以线性插值是规范参考轨迹，不是启发式。

训练目标不是"走到某个语法端点"（那会注入任意 canonical-form 偏好），而是
**匹配速度场产生的前向语义位移**（forward exchange）。

## 2. 详细方法

### 2.1 状态与坐标

- **状态 q**：分层 DAG（5 层、12 primitives），每个参数槽一行 categorical，
  拼成单纯形乘积 q ∈ Q = ∏ Δ（1 变量 5 层图：81 行 / 852 边）。
  硬解码 = 逐行 argmax + 从根回溯活跃祖先。系数解码后用 LM 拟合。
- **语义坐标 z = f(C)**：探针曲线 → 去均值/归一化 → 秩一投影 vec → 固定 Gaussian JL → r=128。
  实现 `SortedProjectiveSemanticEncoder`（probe 80，零可训练参数）。
  checkpoint：`results/graph_flow/mainline/semantic_metric/sorted_projective_jl_r128_p80/semantic_metric.pt`。
- **q 的语义状态估计 Φ_B(q)**：有限 bank {(C_i, z_i, R_i)}，按路由似然加权：
  `Φ_B(q) = Σ w_i(q) z_i, w_i ∝ Π_{b∈A(C_i)} q_{b,C_ib}`。
- **速度参数化**：replicator `q̇_{b,j} = q_{b,j}(a_{b,j} − E_{q_b}[a_b])`，
  精确指数更新保正保归一；log-odds 行阈值条件连接连续场与离散解码。

### 2.2 损失（Stage 1 exchange）

- 目标速度（解析，无第二网络）：`u = (a_y − Φ_B(q)) / (1−t+ε)`
- 前向位移用 **Theorem-6 解析 Jacobian**（不用 MC、不用有限差分）：
  `dΦ/dt = Cov_α[z, g]`，其中 `g_i = Σ_{b∈A(C_i)} (s_{b,C_ib} − E_{q_b}[s_b])` 是场分数诱导的路由对数增长率。
- `L_ex = ‖Cov_α[z,g] − u‖² / max(‖u‖², ε²)`，旁挂 GT-桥 bridge loss 做稳定器（λ_ex ramp 至 0.6）。
- 有效性门控（全过才计 exchange）：target_norm > 0.05；bank ESS 下限；语义方差 > 0.01；log-rate 方差下限。g 裁剪 [−10,10]；route-mass 全程 float32。

### 2.3 推理 / 适配

```
(X,y) → a_y → N 粒子 reference rollout（每步 u=(a_y−Φ_B)/(1−t)，replicator 步进）
→ t=1 逐行 argmax 从 q 解码（可库外）→ 评估 R² → 进 bank
→ Gibbs tilt：∂z_β/∂β = Cov_w[z,R]，∂R̄/∂β = Var ≥ 0（精确恒等式）
→ ESS 退火（早期高 ESS 探索，终末 ESS→1 集中）→ m>1/2 时 argmax 可证恢复主 fiber
```

## 3. 仓库结构（只列有效路径）

```
semflow_sr/graph_flow/mainline/
  reference.py            ConditionalReferenceField；load_reference_checkpoint(已修复, :378)；
                          SupportConditionedReferenceHead(:146-184, 误差点A的修复件)
  on_policy_semantic_reference.py  Stage-1 trainer；解析目标(:111)；解析Cov(:394)；
                          full_field分支(:901-903, 有误差点A)；checkpoint审计日志(:917)
  semantic_refinement.py  bank Φ / Gibbs流(:54) / finite_support_state(:98) /
                          length_normalize(:212-215, 误差点B的修复开关) / Theorem-6 mirror
  semantic_metric.py      JL 语义 chart（固定，勿动）
  support_search.py       CEM、robust bootstrap score(:514)、analytic family(:534)、过滤(:558)
  route_mixture.py        旧 route-mixture 线（降级为诊断；其 .680/.904 = GP+best-of-N）
  executor.py / spec.py / data.py / model.py   图执行/规格/数据/GNN

scripts/
  train_exchange_reference_v2.py      当前训练入口（--stage1-only --stage0-checkpoint 可跳过Stage0）
  train_graph_mainline.py             统一入口，仅 reference / on_policy_reference /
                                      semantic_metric / semantic_refine 四个公共 stage
  run_reference_only_exchange_gate.py 部署 gate（reference-only support，无GT/无外部GP）
  audit_hybrid_endpoint_family.py     GT+CEM 端点法 audit
  gate_reference_route_finetune.py    单路由 100-step 机制 gate

configs/train/
  graph_exchange_reference_gate32.yaml  当前 32-task gate 配置（含已知坏参数，见 §7）
  graph_robust_reference_v1.yaml        15-epoch bridge 全量配置

results/graph_flow/
  reference/gt_canonical_causal_stratified_native5_1600_full/   ★ 唯一健康旧 reference
      reference_flow.pt   drift 0.50 / learned−prior +0.240 / valid 0.971 / SR0.95=19.5%
  reference/current_diagnostics/       活跃诊断 JSON
  v3/exchange_reference_gate32_stage0/     Stage0 回归证据（summary 有效）
  v3/exchange_reference_gate32_stage1_oldref_loaderfix/   loader 修复后的 400-step 复跑
  _invalidated/legacy_reference_loader_20260726/          loader-bug 污染结果隔离区
  mainline/diagnostics/                粒子局部律等历史诊断

results/external_baselines_medium/    论文 Table-1 九基线 native audit（含 NeSymReS-10M 官方权重）
results/external_baselines_reduced/noise_recovery*   deap/dso/gplearn 噪声实验（σ∈{0,.01,.05,.1}）
results/clean_benchmark/paper_complete_20260702/     34-task 老基线记录

../paper/                 main.tex + sections/01..07；make 编译（pdflatex 不在 PATH，必须用 make）
../paper/scripts/build_experiment_assets_v2.py       图表生成（trajectory_figure 三处可视化已修）
```

环境：conda `semflow`（py3.11，torch 2.12.0+cu126），4 GPU（3×3090）。测试 `pytest -q` 85+ 通过。

## 4. 快速检验成效

```bash
conda activate semflow && cd SemanticFlowSR

# 1. 回归测试（loader + Theorem-6 + refinement）
pytest tests/test_graph_reference_flow.py tests/test_semantic_refinement.py -q

# 2. 机制 gate（~40min，8-task，旧健康 reference，无 GT 推理）
python scripts/train_exchange_reference_v2.py \
  --config configs/train/graph_exchange_reference_gate32.yaml --device cuda \
  --stage1-only \
  --stage0-checkpoint results/graph_flow/reference/gt_canonical_causal_stratified_native5_1600_full/reference_flow.pt \
  --run-suffix <tag>
# 看 results/graph_flow/v3/..._<tag>/stage_curve.json

# 3. 论文编译
cd ../paper && make   # build/main.pdf，当前 11-12 页 0 overfull
```

**判读 stage_curve.json 的硬指标**：
- `exchange_loss` 是否离开 1.0（1.0 = 零速度解析值；不动 = 目标不可达或没接线）
- `semantic_cosine` 分段均值是否上升（当前基线：0.37 起步、131-191 步退化到 0.26）
- `bank_ess_mean`（当前 ~2.5 = 长度偏置未修；修后应 >10）
- 任务级：`validation_best_r2_mean` / `population_mean_r2` / `off_library_win_rate`

## 5. 历史冗余 / 废弃清单

**结果目录（可删或已隔离）**
- `results/graph_flow/_invalidated/legacy_reference_loader_20260726/`：loader-bug 污染的全部结果，含
  旧 Stage-1 gate（cosine 0.233 那轮）、epoch-8 deployment smoke、MC-Φ smoke 对比——**全部作废，不得引用**。
- `results/graph_flow/reference/` 下 26 个 `on_policy_semantic_reference_*`、`smoke_onpolicy_20`、
  `teacher_gate_v1`、`onpolicy_ref_1500`、`distributional_latent_cfm_gate16x4`（约 250MB 历史失败 gate）：可删。
- `results/graph_flow/rlfm/`、`rlfm_feasibility/`：旧线，存档。

**代码路径（降级/废弃）**
- `route_mixture` 主线地位废止：其 `.680/.904` 已核实为 GP+best-of-N（`population_success == support_success == 0.485`，
  `supported_task_recovery_rate = 1.0`，三个 gate 全 False）。仅留作诊断。它的 CEM 初始化也经过 loader——
  **相关历史 support 构造是否受 loader-bug 污染尚未核查（待办 P4）**。
- `semflow_sr/eval/small_learned_baselines.py` 四伪基线（同一 2139 池不同排序，输出逐位相同）：
  已被 native audit 取代（论文表已换 NeSymReS-10M 官方权重等九基线）。
- MC 有限差分 Φ 估计：正式弃用（err 6.0 vs 解析 1.07），保留解析 Theorem-6 分支。
- `a_D = C†c_D` ridge 机制：从未实现，且已被解析方向 a_y 取代，理论上不再需要。
- 论文 `sections/03_method_full_draft.tex`、`appendix/01_proofs.tex`（旧 pullback metric 数学）：
  不参与编译；appendix 提交前必须重写或删除（F2）。

## 6. 已检验成立的结论（证据均未经污染 loader）

| # | 结论 | 证据 |
|---|---|---|
| 1 | 语义坐标系有效；exchange 机制可学 | oracle gate cosine 0.854、14/14 任务、population 0.732（模型对象直接持有）|
| 2 | factorized simplex 表示不是瓶颈 | β=128 sharpening：main fiber 0.603、law-marginal complete-hit 7/8、elite mass 0.978 |
| 3 | GNN 能协调完整联合路由 | 100-step 单路由 finetune：log-lik −16.28→−4.81（+11.5 nat，最差粒子 +9.9），4/8 粒子精确命中，best R² −0.03→0.975 |
| 4 | Theorem-6 解析 Jacobian 实现正确 | 与 logit 有限差分、与 J_Φq̇ 逐元素匹配，单测通过 |
| 5 | m>1/2 ⟹ 逐行 argmax 精确恢复主 fiber | 一行证明 + 7/8 law-marginal 经验支撑（界保守）|
| 6 | ESS≈2.5 由路由长度偏置造成，与 inactive drift 无关 | loader 修复前后 ESS 均 2.5–2.7；log 权重跨度 ~36 nats |
| 7 | length_normalize 一行开关的效果 | ESS 2.0→30.8/32、可达集秩 2.1→24.6、解析分数 cosine 0.276→0.541、最优可达 rel_err 0.836→0.319 |
| 8 | v3 Stage-0 是训练回归 | drift 4.81（旧场 0.50）、learned−prior = −0.059（负）；成因 reject_after_epoch:0 + train_limit:32 + source_keyed_family |
| 9 | 固定 target_ess_ratio 下界在数学上封死 argmax 解码 | ESS≥0.35M ⟹ max fiber ≤ √(1/ESS)；须时间上分离探索(高ESS)与集中(ESS→1) |
| 10 | `bank_target_span_ceiling=0.985` 是假阳性 | 未加权 SVD；加权真值 0.744，gate 指标待修 |

**两个已修复的"静默无效功"级 bug**（这是本项目最重要的教训）：
- **Loader bug（已修）**：legacy checkpoint 同时含 `reference`（配置字典）和 `model`（权重）；
  旧 loader 见 `reference` 就 strict=False 加载配置字典，静默返回**随机初始化场**。
  所有经 loader 的历史实验因此无信息。修复 `reference.py:378`（`_is_tensor_state_dict` 判型），
  回归测试 2 passed，入口现在记录 checkpoint SHA-256 / 权重字段 / 加载键数。
- **接线断裂 = 误差点 A（已定位，修复待验证）**：`full_field` 模式算了 semantic/support features，
  但基础网络没有 correction head 时**根本不消费**（`reference.py:269-299` 只在 corrections 循环里读取；
  full_field 分支从不 add_correction）。逐元素证明：correction_features 缩放 ±100，输出差 0.000e+00。
  即：**方向 u 从未进入网络**，网络只能从 (q,X,y,t) 猜方向——这解释了 cosine 停在 0.33、
  简单任务好/复杂任务退化、bridge 降而 cosine 不升的全部现象。

## 7. 误差点 A/B：已修复并通过机制 gate（2026-07-26 晚，已独立核验）

**A（接线）已修**：`train_mode: correction_head` + `correction_kind: support_edge_mlp`。
`SupportConditionedReferenceHead` 的 analytic_score = 特征列 3+4（解析 mirror score +
departure score），residual 零初始化、`residual_cap: 0.5`。`full_field` 在解析 exchange
下直接 raise（`on_policy_semantic_reference.py`）。训练循环含两道门禁：首个 exchange
活跃步做 support 特征敏感性探针（置零对比，输出必须变化）；exchange 连续 50 步
（`exchange_inactivity_limit`）不活跃直接 abort。

**B（长度偏置）已修**：`support_length_normalize: true` → 几何平均 route likelihood，
解析 covariance/Jacobian 同步乘 `1/|A_i|` occurrence scale（`semantic_refinement.py`，
与 tempered 权重是同一几何，有 finite-difference 对照测试）。
代价保留：Φ_B 是 tempered 方向估计器，非 E_{π_q}[f(C)] 无偏估计，论文须声明。

**gate 数字（A-only vs A+B，100 步，8 held-out）**：rel_err 1.563→0.771(active)、
ESS 2.33→5.98、population 29.7%→50.8%、8/8 best R²>0.95、gate False→True。
注意口径：0.821 cosine / 0.771 rel_err 是 **active-row 口径**（active fraction≈0.39）；
全量口径 cosine 0.465 / rel_err 0.859。论文引用必须标注。

**R2 声明（纯 exchange 训练）**：correction_head 模式下主干冻结 + head 在 bridge 图上被
`correction_graph_mask` 置零 ⇒ bridge_loss 对可训练参数**零梯度**，仅作稳定性诊断量；
`(1-w)·bridge + w·exchange` 中 ramp 只等效缩放 exchange 步长。Stage 1 正式定性为
纯 exchange 训练（代码注释已声明）。若未来做 full-field 变体，此混合语义需重新设计。

**硬规则（2026-07-27 起生效，作者裁定）**：**任何报告的 gate/验证分数不得使用含
GT bootstrap fiber 的 support bank**——bank 里有 GT 派生 fiber 等于把答案递进选择集
（本轮 gate 所有任务 support_best_r2=1.0 即证据），best R²=1.0 只说明选中了递进来的答案。
GT bootstrap 仅限训练 bank（训练监督合法）；推理/验证 support 只能来自观测：
reference rollout + CEM + **GP（允许进测试链，作者裁定）**。
上表 A/A+B 数字因此**降级为机制口径**（证明接线+权重修复有效，A/B 对比同污染故内部有效），
不得作为能力数字引用。仪器已修：trainer 新增 `validation_support_source`
（默认 `reference_cem_gp`，held-out bank 一律观测来源，bootstrap 验证默认 raise）、
`gt_inference` 标签改为如实反映验证口径（旧标签把 bootstrap_gp 错标为非 GT 推理）、
initial checkpoint 已含同类 head 时复用而非叠加（叠加会使解析 mirror 速度加倍，
此前部署 gate 对 stage1 checkpoint 是坏仪器）。audit 脚本已加对应断言。

## 7b. 算法框架冻结（2026-07-27）

以下组件定为论文算法，**只修 bug 不改语义**（改动需重新过全套 gate）：
固定语义 chart（JL r=128/p80）；几何平均 tempered bank 估计 ẑ/ŵ + 1/ℓ Jacobian；
task-conditioned trunk（stage0 canonical causal bridge 预训练后冻结）；
support-conditioned head（解析 mirror s_u + 零初始化 residual r_θ、cap 0.5）；
纯 exchange 训练（u=(a_y−ẑ)/(1−t)，训练/部署同式）；replicator 精确步进；
ESS 退火 Gibbs 适配；评估 support 协议 = reference+CEM+GP（观测），GT 永不入评估。
判断依据：GT-free 重测显示 flow 在 support 可达处实现率 ≥0.93（6/8），
失败集中在 support 发现天花板——剩余风险是数量级问题（多好），不是结构问题（是否成立）。

## 8. 当前进度（2026-07-26 深夜）

- 运行态：full1600 Stage1-only 在物理 GPU 1（PID 1015922，
  `exchange_reference_v2_stage1_conditioned_geomean_full1600_gpu1`，3000 步，
  warm-start 旧健康场；bank 已建完 1600/1600、1596 可用）。
  **注意：该进程的内存代码早于 GT-free 验证修复，其 summary 的 validation 段
  是 oracle 口径（bank 含 GT），只能看训练曲线（cosine_active/ESS/exchange_loss），
  正式判定一律用 GT-free 部署 gate。**
- **GT-free 重测已完成**（A+B gate100 checkpoint，test split 8 任务，steps=0 纯评估，
  `reference_cem_gp` 支持链，`results/graph_flow/v2/exchange_gtfree_eval_gate100_stage1AB/`）：
  support 天花板（GP+CEM，仅观测）mean 0.784、4/8>0.95；flow best mean 0.725、3/8>0.95；
  population mean 0.341；valid 1.0。**实现率 flow_best/ceiling 在 6/8 任务 ≥0.93**
  （[0.16, 0.61, 1.00, 0.93, 1.00, 1.00, 0.94, 0.97]）。判读：oracle 口径的 8/8>0.95
  确认不可引用；但机制在 GT-free 下成立——support 够得着的地方 flow 基本全额兑现，
  瓶颈是难任务上的 support 发现天花板（Φ_B ∈ conv{z_i} 上界），即 off-library 问题本体。
  另：部署链 reference_cem 真实产出候选（每任务 1–29 个），与训练 gate 的 0 产出不同。
  此结果同时是 full1600 模型完成后同口径对比的基线。
- 仓库：主线代码已全部入 git（此前 trainer/入口/配置/评估脚本均未跟踪）。
  `pytest -q` = 主线 138 tests；历史线测试标记 `legacy`（`pytest -m legacy`）。
  历史脚本移至 `scripts/legacy/`；旧 rlfm 结果与 semantic_condition 汇总
  移至 `results/graph_flow/_archive/old_lines_20260726/`。
- P4 已定性：`finite_route_mixture_fastgp_full200` 的 reference 经过修复前 loader
  ⇒ 场为随机初始化；论文 `.680/.904` SLFM 行必须整行替换，不可再引用为方法结果。
- 论文：11-12 页可编译。红旗：`fig:convergence` 是合成数据示意（必须换真数据）；
  Table 1 手写数字与生成资产不一致待对账；SLFM 噪声实验未跑；
  β 扫描 / ESS 曲线 / fiber-mass 分布图无生成脚本。
- 部署评估链已扩展：`run_semantic_task_refinement` 落盘 skeleton/结构指标
  （见 §9），噪声链路 `run_slfm_noise_recovery.py` 就绪待新 checkpoint。

## 9. 实验要求的数据（正式实验协议，机制 gate 通过后执行）

主评估（Phase 2）：SymbolicGPT-DB test 200 任务 + SR-bench 34（Nguyen12/Jin6/Constant8/Livermore8）。
配置：32 粒子、16 步 rollout、3 轮适配、analytic 目标、ESS 退火 0.50→0.20→0.05、β_max 128、
support = reference rollout + 自有 CEM + **GP（作者 2026-07-27 裁定：GP 可进测试链，
它只拟合观测；GT 永远不可进任何评估 support）**。论文写法上 GP 属于 proposal 机制，
须在 §5 声明其预算。

每任务记录（`run_semantic_task_refinement` 已实现落盘，字段名以代码为准）：
`evaluation.{r2, r2_mean, sr_0_95, off_library_rate, off_library_win_rate,
flow_marginal_gain, support_best_r2, eval_time_s, best_expression, gt_expression,
complexity_best, skeleton_match, simplified_symbolic_equivalence,
operator_dependency_match, formula_bleu/token/edit}` +
`semantic_diagnostics.{terminal_local_dominant_mass_*, terminal_local_ess_*,
latent_target_distance_initial/terminal_mean, latent_target_cosine_terminal_mean,
dominant_fiber_hit_fraction/any}`。skeleton 比较经 DSL→infix 双侧归一化
（`_normalized_expression`，两种 GT 方言均处理）。注：SLFM 的 r2 本身就是
affine/LM 拟合后的值，不另设 r2_affine_refit 列，论文口径需注明。

噪声（Phase 3）：σ∈{0, .01, .05, .1}×3 seeds，34 任务。噪声注入已对齐基线协议
σ·RMS(y_train)（只污染训练目标，clean test 打分）。`run_slfm_noise_recovery.py`
汇总行 schema 已对齐 `noise_recovery_summary.json`（基线数据用
external_baselines_medium，reduced 已退化禁用）。

消融（Phase 4，2026-07-27 重设计 v2，作者追加裁定：**消融数据必须进正文**
（审稿人不看附录）；去-latent 组必须**自训**；另两组明说是**推理侧消融**）：

**主表三组（正文表，全 GT-free，同任务集）**
1. **No-latent / RLFM-on-simplex（去语义 latent，自训场，作者指定框架）**：
   `configs/baselines/graph_rlfm_simplex_depthbal.yaml` + `train_graph_rlfm.py`——
   与主线同数据（depthbalanced 1600）/同图/同模型容量（hidden128/probe8/msg4），
   仅目标不同：reward-posterior RLFM 直接在 simplex 上训练，无任何语义 chart；
   GT 仅按 RLFM 基线声明的 train-only warm-start 协议使用。
   **训练已启动（2026-07-27，GPU1，结果 results/graph_flow/baselines/rlfm_simplex/）**。
   评估：GT-free 部署仪器的无引导口径（`baseline_task_metrics`，target=None，
   不加 head），与主线同 16+任务。训练侧对比记录：其 runner train_curve/diagnostics
   vs 主线 stage_curve.json，两者都保留原始文件（论文可画训练侧对比）。
2. **Search-only（去流）**：`scripts/run_search_only_baseline.py`——CEM 从 grammar
   先验源出发（不用 reference endpoints）+ 同预算 GP，零传输。回答"SLFM 是不是
   只是它的搜索子程序"。**gate 尺度 16 任务结果（2026-07-27）**：
   search-only 0.777 均值 / 10↑0.95；SLFM 系统口径（bank∪粒子取 max，
   即 Algorithm 2 的返回约定）0.869 / 8↑0.95。拆解：均值优势全部来自难任务尾部
   （task0 0.487 vs 0.090、task7 0.669 vs 0.285、task15 0.559 vs 0.118，
   且 task0/15 flow 解码超过自身 bank 天花板=离库证据）；易任务打平；
   SR.95 计数被 task11/14 两个中档任务反超（语法种子 CEM 越线、flow 链没有，
   疑与 bank 32 模多样性截断有关）。→ 叙事：流的价值在难尾部与离库，
   不在已可搜索区间；SR.95 单指标会低估方法，报表需同时给均值与计数。
   聚合器已加 system_best_r2_mean / system_best_gt_095 字段。
3. **No-adaptation（去奖励适配，推理侧）**：完整 SLFM 但 refinement_rounds=0
   （无 Gibbs tilt/ESS 退火/support refresh）。回答"奖励适配支柱的增益"，
   为 §3 tilt calculus 提供实验支撑。依赖 P1 接线（见下）。
   同批附带 One-particle（N=1）诊断 run（eval 链现成旗标）；若其效应量超过
   三组之一，可按证据置换进主表。组 2/3 在论文中明确声明为**推理侧消融**
   （场不重训），组 1 为训练侧消融（场自训）——作者已定口径。

**指标收集清单（作者要求全量，可能全部用到）**：
- 每任务 t-曲线（评估仪器已落盘 `trajectory` 字段，含引导与无引导两版）：
  t / bank_ess_mean / dominant_fiber_mass_mean(+over_half_fraction) /
  row_entropy_mean / latent_target_distance_mean / latent_step_cosine_mean。
- 终量：best/pop/SR.95/system 口径、support ceiling、realization、加权秩、
  uniform ESS、bank 来源、valid、skeleton/结构指标（eval 链）、
  dominant_fiber_hit、latent terminal 诊断。
- 训练侧：主线 stage_curve.json（exchange_loss/cos_active/ESS/active_frac 逐步）
  vs RLFM-simplex 的 runner 训练曲线——原始文件全部保留不删。

**摘要口径（"轻量 task-adaptation"）的表述纪律**：不得写"残差无用"。
正面表述：解析实现已把 exchange 目标的可达最优基本取满（gate 尺度 512 条解码
仅 2 条不同；加权实现率 1.05），学习组件被**刻意设计为轻量**（零初始化、
范数 cap 0.5）——这给部署性能一个解析下界；全局大步训练残差反而破坏该下界
（0.765→0.676），支持轻量设计选择。"轻量 task-adaptation"的实体 =
(i) 零参数 Gibbs tilt/ESS 退火 + (ii) 任务局部残差微调（每任务 ~100 步只动 head，
从解析初始化出发）——pilot `task_adapt_from_analytic` 运行中，出数后引用。

**评估时拿更强 task 分数的方法设计（S1–S4，逐项 pilot 后组合）**：
- S1 任务局部残差适配（从解析初始化）：每任务重置残差为零、在自身观测 bank 上
  100 步 exchange 微调——残差角色改为"任务适配容量"而非全局泛化。pilot 已启动。
- S2 提案并集 bank：CEM(flow endpoints) ∪ CEM(grammar sources) ∪ GP——
  search-only 在 t11/t14 的反超说明两种种子互补，纯搜索侧改进（如实标注），
  预期修复 SR.95 计数并抬 system 均值至 ≥0.87。
- S3 轨迹快照解码：沿轨迹多个 t 解码取最优（trajectory 已记录，扩展解码即可）。
- S4 P1 接线后的完整 tilt 轮（Algorithm 2 本体）。

**附录/机制证据（gate100 尺度，2026-07-27 已跑完）**：
`results/graph_flow/v2/ablation_gate100_gtfree/ablation_summary.json`（含 paper_name）。
16 test 任务，同 support 天花板 0.839，结论：
- 引导消融：unguided 0.596 → +解析引导 0.765（实现率 0.82→1.05）。
- bank 几何消融：tempered→likelihood 权重，加权秩 7.79→2.67、best 0.765→0.711、
  pop 0.286→0.217；训练侧/评估侧关闭结果一致（0.711/0.711）⇒ 几何在两侧都要开。
- **residual 消融 + 判定实验（已完成，结论明确）**：
  gate100 尺度 mirror_only（零初始化残差）≈ 训练过的 head（0.765/0.765，512 条解码
  只差 2 条）——残差没训动。**full1600 判定（2026-07-27，同 16 任务同口径）**：
  3000 步训练后残差行为上激活了（逐任务 5–23/32 条解码改变），但**部署变差**：
  best 0.765→0.676、pop 0.288→0.172、SR.95 持平 6/16；t14 灾难性塌到 0.065，
  0 个任务变好。训练侧指标却是健康的（exchange_loss 收敛、cos_active 0.674）
  ⇒ 训练目标进步 ≠ 部署进步。定性：**残差在 GT-bootstrap 训练 bank 分布上学到的
  修正在 reference_cem_gp 部署 bank 上负迁移**（训练/部署 support 统计分布错配），
  外加速度匹配目标与 t=1 解码质量的目标错配。
  **当前测得的最优部署系统 = mirror_only 配置**：冻结 trunk + 解析 mirror + tempered
  bank，correction 里零学习参数。

**P1 接线：已重新定性为不需要（2026-07-27 深夜）**。任务局部适配 pilot 与冻结解析
完全打平（0.765/0.869 逐位相同，100 步 exchange 微调不改变任何解码）——
exchange 目标的最优就在解析实现处。既然部署主线定为**解析传输配置**
（trunk + s_u + tempered bank，correction 零学习参数），`run_slfm_eval` 链对
trunk checkpoint 没有 head 可静默：该链本来就是完整 Algorithm 2
（解析 teacher 传输 + Gibbs tilt 轮 + GT-free support + skeleton/off-library 全套指标）。
**Phase 2 主评估 = run_slfm_eval(main) + trunk reference，无需任何接线。**
"轻量 task-adaptation" 的实验支撑 = tilt 轮（no_adapt vs main 同链对比）。
残差 head 保留为训练侧机制研究对象与论文 floor 叙事的反证数据，不进部署主线。

**Classic-34 正式分数（2026-07-27，部署 gate 管线，GT-free，34/34）**：
system R²₊ 0.973 / SR.95 28/34=0.824 / flow best 0.941 / pop 0.663 /
skeleton 5/34 / 离库胜 4 任务（Jin 3/6）/ C≈4.9（代码 cost 口径，
**填表须按论文口径 div·trig=2, exp·log=3 重算**，代码 cost 表不同）。
分 suite：Nguyen .994(11/12)、Jin .865(1/6)、Constant .996(8/8)、Livermore .998(8/8)。

**管线判定（同 34 任务对照）**：老 refinement 链（run_slfm_eval，analytic teacher
+tilt）flow 0.868 且 main≡no_adapt（tilt 增益=0，off_library_win=0），显著低于
gate 管线的 mirror 引导 rollout 0.941。**论文 SLFM 管线 = gate 管线**
（per-task：观测 bank + a_y + mirror 引导 rollout + system answer）。
tilt 零增益的理论解释：bank 已被搜索打满（support 成功率 88%），
Prop-4 Var 恒等式预言无奖励梯度即无增益——写进 §5 作 theory-consistent 注记。
"轻量 task-adaptation" 口径改为：任务时的 support 构建 + 解析方向 + 引导传输
（每任务重算、零训练），不依赖迭代 tilt。
消融第三组按预定规则置换为 One-particle（N=1，效应量测量中）。

诊断图（Phase 5）：β 扫描下 off-library win rate（**论文核心图**，区分"生成"与"重排序"叙事）、
ESS-时间曲线、终末 fiber mass 分布、flow_marginal_gain 分布、latent-cosine-vs-σ 退化曲线、修复版轨迹图。

验收门槛：mean R²>0；50%+ 任务 best R²>0.90；complete-hit>0；off_library_win_rate>0（≥1/8 任务）；
exchange_active_fraction>0.3。

## 10. 待执行（优先级序）

1. **P0 修 A**：full_field 接入 support_edge_mlp head（零初始化 + bridge 同喂 u + 梯度非零断言），
   同一 gate 复跑。判据：exchange_loss 显著离开 1.0，cosine 0.33→~0.5 且不随训练退化。
2. **P0 修 B**：A 基础上开 length_normalize，复跑。判据：ESS>8、cosine>0.6、rel_err→0.3–0.5。
3. **P1**：A+B 过 → 看 off_library_win_rate 是否离开 0（决定论文叙事）；
   然后按 §7 回滚配置重训 Stage-0（1600 任务，warm-start 旧场），按 §9 跑正式实验。
4. **P2**：checkpoint schema 统一（权重=`model_state`、配置=`config`，旧格式只留读兼容）；
   把"梯度非零 / weight_source≠random / 加权 span"三类门禁断言固化进训练入口。
5. **P3**：论文收尾——SLFM 表数字替换（自主配置结果）、`tab:graph-flow` SLFM 行、
   structure_compact 加 skeleton 列 regen、噪声表/诊断表填数、appendix 重写（F2）、
   重新生成 trajectory 图、按审计清单清理 `results/`。
6. **P4**：核查 route_mixture CEM 初始化的 loader 污染面——若论文 `.680/.904` 的 support
   构造受影响，相关标注需再改一次。

## 教训（长期有效）

三类"算了但没用/测了但不是它"的静默故障已连续出现：loader 静默丢权重、feature 管道静默丢特征、
gate 用未加权 SVD 虚报跨度。**这类问题不会自己暴露，只能门禁化**：加载后打印并断言权重来源，
训练前断言关键输入的梯度非零，gate 指标必须与训练实际使用的加权口径一致。
先做 ~40 分钟的机制 gate、拿到硬判据再扩规模——本项目所有有效定位都来自小 gate，
所有浪费都来自在未验证机制上启动全量训练。

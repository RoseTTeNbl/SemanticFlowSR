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

## 7. 当前问题与修法（两点串联，都到"改好即通"粒度)

**误差点 A（接线）**：用 `SupportConditionedReferenceHead(kind='support_edge_mlp')`——
analytic_score 直接发出解析 mirror score（u 到边坐标的闭式投影），residual 零初始化、短路梯度。
bridge 阶段同样喂 u（桥的 u = (z₁−Φ)/(1−t)）。训练启动时断言 correction_features 对输出梯度非零。

**误差点 B（权重长度偏置）**：`length_normalize=True`（`semantic_refinement.py:212-215`，一行配置）。
代价：Φ_B 变 tempered estimator，论文须声明它不再是 E_{π_q}[f(C)] 的无偏估计（作方向估计器可辩护）。
注：base_weights 设均匀无效（softmax 加性常数，已实测证伪）。

两点串联：不接线 → 网络收不到方向，学什么都是猜；只接线不修权重 → 可达 rel_err 上界 0.836（协方差秩 2/128 维）。

**已知坏配置待回滚**（Stage-0 重训时）：`reject_after_epoch: 0→4`、`train_limit: 32→1600`、
`training_endpoint_law: source_keyed_family→canonical_causal`、warm-start 自旧健康场。

## 8. 当前进度

- 论文：11-12 页 0 overfull 可编译。§3 原叙事线已恢复（三问开篇→几何→exchange→Gibbs），
  §4 独立节 + 规范 proposition/algorithm 格式，§5 九基线 native 表 + R²₊ 截断口径 + 噪声/诊断占位表，
  intro 贡献 itemize 化，图 1/2 顺序已换，trajectory 可视化脚本三处根因已修（逐时间步 MDS+Procrustes、
  t=0 PCA 基、逐快照边权归一化）——**图尚未重新生成**。
- 代码：loader 修复 + 回归测试入库；解析 Theorem-6 通路入库；length_normalize 开关存在未启用；
  误差点 A 的修复件（SupportConditionedReferenceHead）存在未接入 full_field。
- 运行态：`exchange_oldref_loaderfix` 复跑已采集完毕（cosine 0.335、2/8 任务>0.95、gate 未过），可停。
  15-epoch `reference_robust_v1` 桥训练与其等待中的 `graph_flow_v2_eval` tmux 会话状态需检查——
  其价值已降级（机制修复优先），且其下游评估若经旧 loader 需作废重跑。
  一个只读审计 agent 在后台梳理结果目录/loader 污染面/checkpoint 格式混乱，产出"隔离/保留"清单。

## 9. 实验要求的数据（正式实验协议，机制 gate 通过后执行）

主评估（Phase 2）：SymbolicGPT-DB test 200 任务 + SR-bench 34（Nguyen12/Jin6/Constant8/Livermore8）。
配置：32 粒子、16 步 rollout、3 轮适配、analytic 目标、ESS 退火 0.50→0.20→0.05、β_max 128、
support 仅 reference+自有 CEM（**测试链路零外部求解器**；GP 仅训练期加速 endpoint）。

每任务记录：`r2 / r2_affine_refit / complexity(加权算子数) / skeleton_match / off_library_rate /
off_library_win / support_best_r2 / flow_marginal_gain / fiber_mass_terminal / latent_cosine_terminal /
dominant_fiber_hit / expression / eval_time_s`。

噪声（Phase 3）：σ∈{0, .01, .05, .1}×3 seeds，34 任务，复用
`results/external_baselines_reduced/noise_recovery_summary.json` 的格式与已有 deap/dso/gplearn 数据。

消融（Phase 4）：SLFM-noGP / SLFM-1P / SLFM-coord（Cov_w[z,R] vs a_y）/ SLFM-noAdapt / SLFM-GTref。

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

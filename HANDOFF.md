# SemanticFlowSR 多 Agent 共享交接

最后核对：2026-07-17

## 2026-07-17 晚间主线更新：Stage 0 先行，旧 reaction 已冻结

用户给出的最新理论分解被确认为目标实现：冻结条件 reference 后，训练
不读 `y/reward/GT` 的语义坐标 `phi`，由 endpoint reward 估计任务系数
`a_D=C^dagger c_D`，共享算子每条 edge 输出 `r` 列并形成
`Delta v=B_phi a_D`。训练 `B_phi` 的监督必须来自 independent-source
completion-score 协方差，不能再使用 nearest-mode endpoint deformation、
route teacher 或整张 reaction GNN 的 task-local 微调。

当前没有进入 `B_phi` 训练，因为 Stage 0 gate 未通过。已完成的 Stage 0
修改和证据如下：

- 完整 DAG endpoint law 使用 ESS=0.60 的中温 Gibbs tilt；grammar、on-policy
  和 train-only GT family共同提供全支持 base law。source只通过固定 CDF
  fingerprint做 inverse-CDF reparameterization，不使用 Hungarian/Sinkhorn/
  Fisher nearest matching。
- 发现并修复 CUDA atomic graph reduction 导致的 ODE 非确定性。修复前固定
  source重复 rollout 的 endpoint 最大差约 1.1e-3；修复后 tensor bitwise
  相等，16/16 hard choices一致。
- 32-task accepted-reference audit：task support 31.25%，population success
  5.27%，deep support 0%，condition best-R2 gap 0.0966，deterministic 100%。
- target law 并不缺奖励信号：平均成功质量 31.9%，13/32 tasks 有正的深层
  成功质量。但冻结 trunk 的 edge-MLP / graph-message residual head都无法把
  该 law 摊销到自由 rollout。
- direct full-field middle-temperature FM 在8个困难训练任务上出现有限正信号：
  support 0/8 -> 1/8，mean best R2 0.024 -> 0.143，condition gap
  -0.167 -> +0.147；但 deep support仍为0且 cumulative inactive drift恶化，
  因此被 gate拒绝并完整回滚。
- 不允许对已训练的 ungated checkpoint事后开启 reachability gate；该操作会
  改写基场动力学，固定8-task success从2/8直接降为0/8。若使用 ancestry gate，
  必须从 reference 训练起保持一致，或只约束新增量。

重要纠正：上述 universal-compact Stage-0 运行是图迁移实验，不是对已验证
reference 的有效复审。`conditional_rlfm_stage2` 原生使用 legacy 5-layer图；
把同一权重放到 `srbench_universal/compact` 会改变 row、edge、primitive复制和
root语义。由此得到的31.25% coverage不能用于否定或替换历史reference。

当前主线继续冻结并使用原生图上的 `conditional_rlfm_stage2`。它已有可复现
证据：100-task K=8 success 34%、valid 99.125%、constant 0.875%、相对prior
mean-best R2提高0.3066；另一次20-task固定评估为40% success、mean-best
R2 0.4777，shuffled success 20%。K=16 support pool为38/100，足以先在
support-bearing任务上构造跨任务covariance teacher。

中温多-basin reference降级为“同一legacy图上的可选coverage enhancement”，
不再是reaction前置门槛。默认reaction暂停的唯一原因是严格的
`phi -> a_D -> B_phi a_D` independent-source completion-covariance实现尚未
完成；旧full-reaction/route-teacher路径不得恢复为主线。GT-reference公共训练
入口仍保留。

关键完整结果目录：

- `results/graph_flow/reference/middle_temperature_gate32_deterministic/`
- `results/graph_flow/reference/middle_temperature_graphhead_gate8/`
- `results/graph_flow/reference/middle_temperature_fullfield_gate8/`

本文件记录当前研究主线、实现状态、实验事实和各模块 agent 的写作边界。它是会持续更新的共享状态，不替代 [AGENTS.md](AGENTS.md) 中的长期仓库约束。

新 agent 按以下顺序读取：

1. [AGENT.md](AGENT.md)：环境和必读入口；
2. [AGENTS.md](AGENTS.md)：不可违反的表示、接口和实验约束；
3. 本文件：当前实现、理论解释、问题和分工；
4. [docs/GRAPH_FLOW_INVARIANTS.md](docs/GRAPH_FLOW_INVARIANTS.md)：失败实验留下的算法约束；
5. 自己负责模块的源码、测试和最新结果。

## 1. 共享规则

### 1.1 状态标签

本文件只使用三种实现状态：

- **已实现**：当前源码存在对应路径，且至少有接口或单元测试。
- **实验实现**：源码可运行，但只在小规模诊断中验证，不能写成已解决。
- **论文构造**：数学理论或目标算法，当前源码尚未完整实现。

任何 agent 写论文、README 或实验总结时，必须保留这三个层次。不得把论文里的 `semantic map`、pullback metric 或 metric-dual lift 直接说成当前代码已经精确实现。

### 1.2 编辑所有权

每个模块 agent 只直接改自己的“负责区”。需要修改其他负责区时，在第 10 节追加请求，由对应 owner 合并。公共事实区第 1 至第 3 节只允许维护 agent 修改。

| 负责区 | Owner | 主要文件 |
|---|---|---|
| A. 表示与执行器 | representation-agent | `spec.py`, `compiler.py`, `executor.py`, `geometry.py` |
| B. 参考场与 RLFM | reference-agent | `runner.py`, `mainline/reference.py`, `baselines/rlfm.py` |
| C. 奖励几何与任务适配 | adaptation-agent | `mainline/endpoint_population.py`, `semantic_advantage.py`, `preconditioned_tilt.py`, `pipeline.py` |
| D. 数据、评测与实验 | evaluation-agent | `data/`, `eval/`, `scripts/*benchmark*`, 结果汇总 |
| E. 理论与论文 | writing-agent | `SFSR/paper`, 理论文档和本文件第 8 节 |
| F. 测试与运行维护 | verification-agent | `tests/`, 配置审计、运行门禁、结果清理 |

若实际 agent 名称不同，按职责认领，不按名称猜测。

### 1.3 不得破坏的公共边界

- 唯一符号状态是固定 DAG 上的分类边概率。不要新增 token、prefix、register、trace、diffusion 或另一套图表示。
- 公共速度场接口是 `v(q, D, t)`。`q0` 是 ODE 初值，不是网络条件；route ID、source ID、task ID 和 GT trace 都不能进入推理接口。
- ODE 中只允许连续的 soft graph 统计。hard decode、系数拟合和奖励评估只发生在端点。
- GT 只允许出现在声明清楚的 train-only reference/bootstrap 路径。测试缓存、普通推理和任务适配不得构造 GT 目标。
- 每个分类行必须保持概率约束；主线只使用平方根球坐标下的 Fisher 几何。
- 不得用独立边边缘平均替代完整表达式端点。奖励属于完整解，不属于孤立边。

## 2. 当前代码实际在做什么

当前入口是：

```bash
/home/ywj/miniconda3/envs/semflow/bin/python \
  scripts/train_graph_mainline.py \
  --config configs/train/graph_mainline.yaml \
  --stage reference|rlfm|reaction|eval
```

默认 `reaction` 模式为 `projected_tangent_basis`。整个流程分为四段。

### 2.1 概率图状态

给定输入变量数，`GraphSpec` 创建固定的分层符号 DAG。每个算子输入槽和根节点各形成一行分类分布。把所有行拼起来得到

```text
q in Q = Delta_1 x ... x Delta_m.
```

一个 hard choice 在每行取一个边，形成完整 DAG；从根回溯后只保留 active 子图并输出一个表达式。这里没有 STOP，也没有逐 token 前缀。

### 2.2 Fisher 球面流

每行使用 `s = sqrt(q)` 映射到正球面。代码中的路径和速度由 `sphere_bridge` 给出，网络输出经 `project_sphere_tangent` 去除每行径向分量，ODE 用 `sphere_rk2_step` 积分后重新缩回正球面。因此合法性来自参数空间本身，不依赖积分后修补概率和。

### 2.3 条件参考场

`GraphVelocity` 同时读取当前概率图、任务数据 `D=(X,y)`、流时间 `t` 和 soft graph 执行结果。参考训练使用完整图端点的 Fisher bridge velocity matching。公开模型仍是 `v(q,D,t)`，不会读取 GT 或 source route。

当前参考链有两种训练来源：

- train-only GT reference：提供最初的完整结构信号；
- complete-DAG RLFM refinement：冻结已有场，从 on-policy 端点中筛选高奖励完整 DAG，再训练小型 residual head。

### 2.4 奖励反应与 unseen-task 适配

默认分支从参考场采样一组端点，计算每个完整表达式的 fitted R2。最新版代码先保留 `R2>0.95` 的完整 DAG support；对每个 source，它重建这些 support DAG 的 source-local 概率 atom，选择 active-row Fisher 距离最近的一个，再沿 Fisher bridge 移动有限步长。inactive rows 始终保留本 source 的概率形。由此得到“参考端点桥与 support-directed 端点桥的速度差”。

这是 reward tilt 的 hard-support 近似：奖励决定哪些完整 DAG 可以成为低温 support，但 support 内部当前不再使用连续 Boltzmann 权重。`tilt_beta`、`centered_reward_tilt` 和旧 `source_key_tilt_indices` 仍存在于配置或辅助代码中，不是默认 projected 分支的有效更新量。

`SharedTangentBasis` 学一个跨任务低秩切空间基 `B_theta(q,D,t)`。训练时，用一半粒子拟合低维系数 `a_D`，再要求 `B_theta a_D` 在另一半粒子上重建桥速度变化。测试时重新采样端点、重新计算奖励、求一个小型线性系统、尝试少量步长，并只接受实测质量变好的更新。

这段代码已经实现了“共享几何 + 任务局部系数”的基本分离，但共享对象目前是经验切空间基，不是论文中显式计算的 pullback metric。

## 3. 当前结论和主要风险

### 3.1 已经成立的部分

- 概率边表示、hard decode、soft graph 执行和 Fisher 球面 ODE 在代码中闭合。
- 端点奖励不进入中间 ODE 状态；完整表达式是奖励和重加权的基本单位。
- 共享 checkpoint 与 task-local 更新分离。适配不会回写全局模型。
- 单元测试覆盖合法切向量、PSD 预条件器、零初始化 adapter、完整端点倾斜和 support gate。

### 3.2 尚未成立的部分

- 当前代码没有显式训练论文定义的 `S_D(q)`，也没有形成 `J_D^T H J_D` pullback metric。
- soft executor 是确定性连续统计，不等于非线性 hard graph 分布的精确语义期望。
- `SharedTangentBasis` 通过有限 support-directed 端点桥的速度差学习。它是否真的捕获跨任务语义几何，只由小规模 transfer 诊断间接检验。
- 默认端点更新只朝已有高奖励 support 移动，本身不创造新 mode。参考场没有产生 `R2>0.95` 候选时，任务不会提供更新方向。
- 非默认 critic 分支需要对选中行做多次完整图反事实评估，开销较高，也不等同于论文主张的确定性 semantic latent。

### 3.3 最新实验事实

- 一些 4-task projected-reaction 运行提高了 mean best fitted R2，但没有提高成功任务比例。例如 orthonormal-frame 运行从约 `.271` 提升到 `.376`，成功率仍为 `25%`。
- `reaction_transfer_k32_4tasks` 中，4 个任务有 3 个 `no_support`、1 个 `isolated_support`；same-source 和 cross-source 平均增益均为负。
- 旧 `gate_16x4` 的低秩表示 gate 通过，但 reaction target cosine 接近零。能拟合端点 effect 统计，不代表能修改 rollout。
- 当前有效证据支持“几何表示可学习一部分奖励变化”，不支持“已在 unseen SR 上可靠完成降温或解题”。
- 这些结果主要来自 2026-07-17 source-local nearest-support 接口落盘前的 projected 分支。最新版接口仍缺少正式重跑；旧结果只能说明问题来源，不能当作最新版效果。

## 4. A 区：表示与执行器 Agent

**只由 representation-agent 维护本节。**

### 当前理解

- `spec.py` 定义按变量数变化的固定符号图、合法边、分类行和 packed batch。
- `compiler.py` 把已知表达式编译成一个或多个等价 graph fibers，只用于训练 bootstrap 和诊断。
- `executor.py` 有两条明确边界：`execute_soft_graph` 服务 ODE 网络；`decode_graph`/`execute_hard_choice_batch` 服务端点评估。
- `geometry.py` 是唯一主线几何。Fisher-Rao 行度量通过平方根球坐标变成普通球面内积，代码中的因子 `4` 来自 `dq = 2s ds`。

### 当前问题

- dense skip 和 root shortcut 会偏向浅层 unary 表达式。图预算和 root-layer 频率必须作为结构诊断。
- soft execution 对非线性算子会混合操作数，可能产生任何 hard graph 都不对应的曲线。这是可用的连续特征，但不能当成精确概率语义。
- inactive rows 虽不影响 hard decode，仍会进入网络和 ODE。必须监控 inactive drift，不能靠最终剪枝掩盖。

### 负责输出

- 图规模、行宽、root 选择、active/inactive 定义的稳定说明；
- soft/hard 执行一致性测试；
- 每次图模板修改后的表达能力、浅层偏置和运行开销报告。

## 5. B 区：参考场与 RLFM Agent

**只由 reference-agent 维护本节。**

### 当前理解

参考场负责从随机概率图产生具有任务条件信息的完整表达式分布。它不是 planner，也不应在 `t=0` 读取预先选定的 route。训练样本允许使用完整端点构造 bridge，但人口最优回归目标仍须是同一个 Eulerian 条件场 `v(q,D,t)`。

`mainline/reference.py` 的 promoted RLFM 路线冻结参考场，每个阶段追加零初始化 correction head。on-policy 高奖励完整 DAG 和有限 expert replay 共同构造 source-preserving corrected endpoints，损失是新 head 对 bridge residual 的 Fisher MSE。

### 当前问题

- 强参考场仍容易形成 source-specific codebook，输出集中于 `square`, `cube`, `log` 等短式。
- 高 `t` 拟合好而 `t=0` 难学，说明状态泄漏了端点信息，模型没有从 `D` 规划整体表达式。
- 任意单条 GT route 会把等价 family 压成不可学的确定映射。训练必须保留完整 DAG family 或连续端点 law。
- RLFM 只重加权参考场已经能采到的 mode。无 support 时不得制造 best-of-bad 目标。

### 负责输出

- reference-only、shuffled-condition、prior 和 free-rollout 对照；
- 分时间 loss/cosine，尤其 `t=0`；
- family hit、root/first-wrong-edge、表达式深度和 source-codebook 统计；
- train-only GT 使用位置和 inference 无 GT 的审计记录。

## 6. C 区：奖励几何与任务适配 Agent

**只由 adaptation-agent 维护本节。**

### 当前两条实现路线

1. `projected_tangent_basis`：默认。用高奖励完整 DAG support 构造 source-local finite bridge delta，训练共享低秩切空间基，在新任务上解低维系数。
2. critic + PSD preconditioner：实验分支。用少量完整图反事实评估训练 edge advantage critic，再用 `lambda I + U U^T` 形式保证修正算子为 PSD。

### 数学接口

给定端点样本 `{q1_i, R_i}`，默认实现先由奖励筛出完整 DAG support，再以 source-local Fisher 最近邻构造合法桥速度变化 `delta u_i(t)`。共享模块只负责学习从 `(q,D,t)` 到一组合法切向基。任务数据通过 endpoint support 决定系数，不允许把 task ID 或 endpoint ID 藏进场。

测试时的任务更新必须满足：

- 使用同一任务的少量 endpoint rewards；
- 所有粒子共享同一个适配后场；
- 只训练低秩局部参数或解低维系数；
- 通过独立 rollout 接受或拒绝；
- 不改变共享 checkpoint。

### 当前问题

- source-local nearest-support coupling 只利用已有成功端点，不提供探索。它适合定义低温 bridge target，不应被描述为搜索算法或连续 reward tilt 的精确实现。
- support/query 粒子来自同一小样本，统计噪声大；小 population 下系数可能由单个偶然高奖励解主导。
- basis 当前可读取 `y`（`basis_task_conditioned=true`）。这增强表达力，但弱化“跨任务几何与任务方向分离”的解释。需要消融 task-conditioned 与 task-independent basis。
- 低秩系数可能改善均值同时删除唯一 elite mode。接受准则必须同时检查 best R2、success、population success 和 valid rate。

### 负责输出

- reward variance、ESS、assignment change、bridge-delta norm、系数范数；
- same-source 与 cross-source transfer；
- support 类型：none / isolated / distributed；
- 适配前后 best、mean、success、elite preservation 和表达式结构变化。

## 7. D/F 区：数据、评测、测试与运行 Agent

**只由 evaluation-agent 和 verification-agent 维护本节；两者追加各自小节，不互改。**

### evaluation-agent

- benchmark split 必须按 family 严格隔离，并记录 strict-cache 有效任务数。
- 所有方法使用相同变量范围、表达式预算、端点评估预算和系数拟合规则。
- 主指标是 unseen fitted R2、任务成功率、符号/骨架恢复和复杂度。训练 loss、effect explained fraction 和 cosine 只能作为机制诊断。
- 论文数值必须能定位到固定结果目录、配置和构建脚本。小规模 gate 不得混入正式 benchmark 表。

### verification-agent

- 先运行快速测试：

```bash
PYTHONPATH=. /home/ywj/miniconda3/envs/semflow/bin/python -m pytest \
  tests/test_graph_mainline.py tests/test_graph_reference_flow.py -q
```

- 2026-07-17 基线：上述命令为 `50 passed in 115.31s`。若后续数量或结果变化，在第 10 节追加对应 commit/config，不覆盖这条记录。

- 大实验前先跑 representation、support 和 profile gate。
- 失败或中断的结果目录要通过 `scripts/cleanup_graph_mainline.py` 审计后清理，不得删除外部 baseline 固定结果。
- 检查 checkpoint 的 `algorithm`、`reaction_mode`、graph signature、reference SHA256 和 `gt_inference=false`。

## 8. E 区：理论与论文 Agent

**只由 writing-agent 维护本节。**

### 8.1 理论的核心对象

一般条件离散生成任务给定离散结构空间 `C` 和任务 `D`。概率状态 `q` 位于分类单纯形乘积 `Q`，并诱导结构分布 `P_q(C)`。任务评价映射 `F_D(C)` 把结构推到任务结果空间，例如 SR 中的一条输出曲线。语义不是符号名字，而是结构在当前任务上的实际后果。

论文用有限统计 `S_D(q)` 表示这个推前分布。它让两个几何层次分开：

- Fisher 几何保证概率移动合法，并衡量概率质量移动；
- semantic pullback 衡量同一个概率速度对任务结果造成多大变化。

对切向量 `u,v`，理想度量写成

```text
g_q(u,v) = eta <u,v>_F + <J_D(q)u, H_D(q)J_D(q)v>.
```

`J_D=dS_D` 把概率速度推到语义速度，`H_D` 衡量语义方向的重要性，`eta>0` 保证语义映射局部退化时度量仍可逆。这个式子的意义不是增加一个正则项，而是规定：概率空间中数值相同的两个速度，如果造成不同的任务后果，就应付出不同代价。

### 8.2 奖励如何进入速度场

参考场 `v0` 先给出一个可采样的端点分布。对端点损失 `ell_D(q1)` 做指数倾斜：

```text
p_alpha(q1 | D) proportional p_0(q1 | D) exp(-alpha ell_D(q1)).
```

保持原 bridge 插值形式，倾斜后的条件速度是一条 reward-weighted conditional mean。对 `alpha` 在零点求导，速度变化等于“当前 bridge residual 与终点 reward score 的条件协方差”。这条结论说明奖励不直接对中间 `q_t` 求导；奖励通过完整端点改变哪些路径方向应被放大。

为了跨任务共享，把 endpoint reward score 投影到 semantic latent，得到任务方向 `a_D`；再用 pullback metric 的 metric dual 把它抬回概率流形：

```text
h_D(q,t) = G_D(q)^(-1) J_D(q)^T a_D,
v_D(q,t) = v0(q,t;D) + gamma h_D(q,t).
```

其中 `a_D` 是 task-specific，`G^(-1)J^T` 描述跨任务可迁移的几何。训练目标应是学习这个“如何把任务语义方向变成合法概率速度”的 lift，而不是记忆每个任务的一张完整速度场。

### 8.3 论文理论对应的目标算法

合理的可执行版本分三步：

1. 用完整表达式 family 训练条件参考场 `v0`，保证低 `t` 仍能读取任务条件并产生有覆盖的端点人口。
2. 从多个训练任务收集端点人口。每个端点只做一次 hard decode 和奖励评估；用 soft graph 的确定性曲线统计构造 `S_D(q)`，学习低维 semantic latent 和一个合法切空间 lift。
3. 在 unseen task 上只采少量端点，估计 `a_D`，更新低维系数或小型 calibration module，重新 rollout，并用新奖励决定是否继续。

训练 lift 时可以使用 endpoint tilt 的 bridge-velocity covariance 作为监督，不需要显式形成完整 Jacobian或逆矩阵。实现必须保留理论关系：监督目标来自完整端点倾斜；网络输入只含 `(q,D,t)`；输出位于每行切空间；任务适配只更新低维模块。

### 8.4 当前代码和论文如何对应

| 论文对象 | 当前代码近似 | 状态 |
|---|---|---|
| `Q`，分类单纯形乘积 | packed edge probabilities | 已实现 |
| Fisher 几何 | `sqrt(q)` product sphere | 已实现 |
| `F_D(C)` | hard expression execution on task inputs | 已实现 |
| `S_D(q)` | soft node/root curves and pooled GNN features | 实验近似，未单独训练 |
| endpoint reward tilt | fitted-R2 thresholded complete-DAG support | hard-support 近似 |
| tilt-induced velocity change | source-local nearest-support finite bridge delta | 实验实现 |
| pullback metric `G_D` | learned tangent basis / PSD preconditioner | 间接近似 |
| metric-dual lift | `SharedTangentBasis @ coefficient` | 间接近似 |
| task-specific covector `a_D` | reward-derived low-rank coefficient | 实验实现 |

论文必须使用“amortized approximation”或“finite-particle realization”描述后三项，除非代码新增显式 semantic latent 训练和对应消融。

### 8.5 论文叙事边界

- 标题、摘要和引言保留 symbolic regression，因为算法、图和实验都围绕 SR。
- 数学主线从一般条件离散概率流形出发，再在 SR 中把语义具体化为任务输入上的函数后果。
- 不要声称我们解决了未归一化目标的精确归一化或获得无偏 sampler。当前贡献是 endpoint tilt 对条件速度的监督，以及 semantic pullback 对合法概率速度的结构化约束。
- 不要把 KFRFlow、Tilt Matching 或 SDDS 的公式拼接成贡献。相关工作只用于说明：它们在连续状态或确定解上处理 density path/tilt；我们处理分类概率形，并用任务语义后果区分其切向速度。
- 实验部分必须明确当前 pilot 和正式 benchmark 的边界。没有可复现结果目录的数值不进入主表。

## 9. 推荐的下一轮重构顺序

1. 先固定一个能在 unseen family 产生分布式 support 的参考场。若端点人口没有奖励差异，后续几何没有可辨识信号。
2. 把 soft graph 输出整理成明确的低维 `S_D(q)` 接口，并验证它能跨任务解释 endpoint reward residual；不要在 ODE 中增加 hard sampling。
3. 用同一组 endpoint tilt bridge deltas 比较三种 lift：普通 tangent basis、task-independent pullback basis、task-conditioned basis。比较 cross-task transfer，而不只比较训练重建误差。
4. 把 unseen adaptation 固定为少量轮次的低维系数更新，使用独立 probe/eval 粒子和 elite-preserving 接受准则。
5. 只有在 support coverage、低 `t` 条件化和 cross-task lift 都通过后，才扩大正式训练规模。

## 10. 跨模块请求与追加日志

所有 agent 只在本节末尾追加，不修改旧记录。格式：

```text
YYYY-MM-DD | from -> to | request / decision / evidence path
```

2026-07-17 | writing-agent -> all | 初始交接建立。请先核对自己负责区的源码事实，再追加修订；不要整篇重写。
2026-07-17 | verification-agent -> all | graph mainline/reference 快速测试 50/50 通过；最新版 projected target 为 source-local nearest high-reward support。

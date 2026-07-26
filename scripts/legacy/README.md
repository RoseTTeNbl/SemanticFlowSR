# Legacy scripts (historical lines, 2026-07-26 整顿)

本目录存放已废止研究线的入口/诊断脚本。它们不属于当前主线，仅为复现历史
诊断结论保留；新实验一律不得从这里启动。

当前主线入口见仓库根 `AGENTS.md`：

- 训练：`scripts/train_exchange_reference_v2.py`
- 部署评估：`scripts/run_slfm_eval.py`（核心在 `run_semantic_task_refinement.py`）
- 部署 gate：`scripts/run_reference_only_exchange_gate.py`
- 工作流审计：`scripts/audit_exchange_reference_workflow.py`

归类：

- 旧训练入口（latent-RLFM / discrete-flow / register-DFM / direct-Fisher-FM /
  旧编码器）：`train_graph_latent_rlfm.py`、`train_graph_discrete_flow.py`、
  `train_graph_register_dfm.py`、`train_graph_direct_fisher_fm.py`、
  `train_semantic_condition_encoder.py`、`train_simplex_semantic_encoder.py`
- latent / posterior / projector / lift 诊断与 gate：`diagnose_latent_*`、
  `gate_latent_pushforward_e2e.py`、`gate_teacher_cosine.py`、
  `audit_latent_source_pushforward.py`、`audit_projective_semantic_embedding.py`、
  `audit_semantic_projector.py`、`compare_semantic_lifts.py`、
  `diagnose_semantic_reachability.py`、`diagnose_finite_bank_semantic_lift.py`、
  `gate_finite_bank_semantic_reference.py`、`diagnose_replicator_route_dynamics.py`、
  `diagnose_direct_field_oracle_reference.py`、`diagnose_reference_off_bridge.py`、
  `diagnose_graph_realization.py`、`audit_importance_semantic_support.py`
- route-mixture 线（已降级为诊断，结论：其 .680/.904 = GP+best-of-N 且
  reference 场经过污染 loader）：`refine_route_mixture_subthreshold.py`

对应的历史模块仍在 `semflow_sr/graph_flow/mainline/`（route_mixture、latent_*、
atomic_route_lift、simplex_semantic_encoder、distributional_semantics、
semantic_posterior、semantic_projector_training、semantic_endpoint_law）与
`semflow_sr/graph_flow/experimental/`，由 `pytest -m legacy` 的测试覆盖。

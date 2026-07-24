"""Training and evaluation orchestration for the isolated register DFM."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from ....data.symbolicgpt_subset import (
    SymbolicGPTSubsetConfig,
    generate_symbolicgpt_subset,
    load_symbolicgpt_subset_tasks,
)
from ....sr.ast import Expr
from ....sr.parser import parse_formula
from .adaptation import TaskPosteriorAdapter, fit_reward_tilt_adapter
from .corruption import (
    RegisterPathScheduler,
    canonicalize_stop_suffix,
    causal_state_time,
    causal_frontier_mask,
    corrupt_register_program,
    register_denoising_cross_entropy,
    safe_register_tau_leap,
    sample_clean_blocks,
)
from .model import RegisterDFMConfig, RegisterDFMDenoiser
from .program import (
    DEFAULT_REGISTER_OPERATORS,
    CompiledRegisterProgram,
    ProgramEvaluation,
    RegisterProgramSpec,
    all_mask_state,
    compile_expression_family_to_registers,
    compile_expression_to_registers,
    evaluate_register_program,
)


@dataclass(frozen=True)
class TrainingExample:
    task_id: str
    x: torch.Tensor
    y: torch.Tensor
    spec: RegisterProgramSpec
    clean: CompiledRegisterProgram
    anchor_programs: tuple[CompiledRegisterProgram, ...] = ()
    reward_programs: tuple[CompiledRegisterProgram, ...] = ()
    reward_weights: torch.Tensor | None = None


@dataclass(frozen=True)
class PopulationResult:
    tokens: torch.Tensor
    evaluations: tuple[ProgramEvaluation, ...]


def run_register_dfm(cfg: dict, *, profile_only: bool = False) -> dict:
    seed = int(cfg.get("seed", 20260719))
    random.seed(seed)
    torch.manual_seed(seed)
    device = _device(cfg.get("runtime", {}).get("device", "auto"))
    root = _ensure_dataset(cfg.get("data", {}), seed)
    operator_names = tuple(cfg.get("program", {}).get("operators", DEFAULT_REGISTER_OPERATORS))
    blocks = int(cfg.get("program", {}).get("blocks", 12))
    train_tasks = load_symbolicgpt_subset_tasks(
        root, splits=("train",),
        limit=cfg.get("data", {}).get("train_limit"),
        rng=random.Random(seed + 1),
    )
    examples, compile_failures = _compile_training_examples(
        train_tasks, blocks=blocks, operator_names=operator_names,
    )
    train_cfg = cfg.get("train", {})
    examples, reward_cache_stats = _attach_reward_cache(
        examples,
        cfg.get("data", {}).get("reward_cache_root"),
        candidate_limit=int(train_cfg.get("reward_candidate_limit", 4)),
        top_quantile=float(train_cfg.get("reward_top_quantile", 0.5)),
        temperature=float(train_cfg.get("reward_temperature", 0.2)),
        minimum_fitted_r2=float(train_cfg.get("reward_minimum_fitted_r2", 0.8)),
    )
    if not examples:
        raise ValueError("register DFM has no compilable train-only expressions")
    model_cfg = RegisterDFMConfig(**cfg.get("model", {}))
    if model_cfg.blocks != blocks:
        raise ValueError("program.blocks and model.blocks must agree")
    model = RegisterDFMDenoiser(model_cfg, len(operator_names)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg.get("lr", 2.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
    )
    scheduler = RegisterPathScheduler(str(cfg.get("dfm", {}).get("scheduler", "cubic")))
    steps = 2 if profile_only else int(train_cfg.get("steps", 1000))
    batch_tasks = int(train_cfg.get("task_batch_size", 4))
    generator = torch.Generator().manual_seed(seed + 13)
    curve = []
    durations = []
    out = Path(cfg.get("results_root", "results/graph_flow/baselines/register_dfm")) / str(
        cfg.get("run_tag", "gate")
    )
    checkpoint_dir = out / "checkpoints"
    if not profile_only:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_every = max(int(train_cfg.get("checkpoint_every", 500)), 1)
    model.train()
    for step in range(steps):
        started = time.perf_counter()
        selected = [examples[int(torch.randint(
            len(examples), (), generator=generator,
        ).item())] for _ in range(batch_tasks)]
        losses = []
        operator_losses = []
        argument_losses = []
        groups: dict[tuple[int, int], list[tuple[TrainingExample, CompiledRegisterProgram]]] = {}
        for example in selected:
            program = _sample_training_program(
                example, generator,
                anchor_probability=float(train_cfg.get("gt_anchor_probability", 0.5)),
            )
            groups.setdefault(
                (example.spec.num_vars, int(example.x.shape[0])), [],
            ).append((example, program))
        for group in groups.values():
            example = group[0][0]
            clean_tokens = torch.stack([program.tokens for _, program in group])
            event_mask = torch.stack([program.event_mask for _, program in group])
            stop_interval = int(train_cfg.get("stop_frontier_every", 4))
            force_stop_frontier = stop_interval > 0 and step % stop_interval == stop_interval - 1
            if force_stop_frontier:
                t = float(train_cfg.get("stop_frontier_time", 0.90))
            elif bool(train_cfg.get("stratified_time", True)):
                strata = tuple(float(v) for v in train_cfg.get(
                    "time_strata", (0.10, 0.35, 0.60, 0.85),
                ))
                center = strata[step % len(strata)]
                jitter = 0.04 * (float(torch.rand((), generator=generator).item()) - 0.5)
                t = min(max(center + jitter, 0.0), 0.98)
            else:
                t = float(torch.rand((), generator=generator).item())
            corrupted = corrupt_register_program(
                example.spec, clean_tokens, t, scheduler,
                generator=generator, event_mask=event_mask,
                prefix_length=(event_mask.sum(dim=1) - 1) if force_stop_frontier else None,
            )
            output = model(
                example.spec, corrupted.tokens.to(device),
                torch.stack([item.x for item, _ in group]).to(device),
                torch.stack([item.y for item, _ in group]).to(device),
                causal_state_time(example.spec, corrupted.tokens).to(device),
            )
            denoising = register_denoising_cross_entropy(
                example.spec, output.op_logits, output.arg0_logits, output.arg1_logits,
                clean_tokens.to(device), event_mask=corrupted.frontier_mask.to(device),
            )
            losses.extend([denoising.total] * len(group))
            operator_losses.extend([denoising.operator.detach()] * len(group))
            argument_losses.extend([denoising.argument.detach()] * len(group))
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
        optimizer.step()
        duration = time.perf_counter() - started
        durations.append(duration)
        if step % max(int(train_cfg.get("log_every", 25)), 1) == 0 or step == steps - 1:
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "operator_loss": float(torch.stack(operator_losses).mean().cpu()),
                "argument_loss": float(torch.stack(argument_losses).mean().cpu()),
                "seconds": duration,
            }
            curve.append(record)
            print(json.dumps(record), flush=True)
        if not profile_only and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            payload = {
                "algorithm": "register_discrete_flow_matching",
                "path": {
                    "corruption": "causal_prefix",
                    "reverse": "frontier_eq24_tau_leap",
                    "target_family": "commutative_register_family",
                    "task_search": "reward_cem_suffix_revision",
                },
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_config": asdict(model_cfg),
                "program": {"blocks": blocks, "operators": operator_names},
                "curve": curve,
                "step": step + 1,
                "training_complete": step + 1 == steps,
                "evaluation_complete": False,
                "gt_inference": False,
            }
            torch.save(payload, checkpoint_dir / f"step_{step + 1:06d}.pt")
            torch.save(payload, checkpoint_dir / "latest.pt")
    if profile_only:
        sorted_duration = sorted(durations)
        p95 = sorted_duration[min(int(0.95 * len(sorted_duration)), len(sorted_duration) - 1)]
        return {
            "status": "profiled",
            "steps": steps,
            "p95_seconds": p95,
            "compiled_train_tasks": len(examples),
            "compile_failures": compile_failures,
            "reward_cache": reward_cache_stats,
        }

    out.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "algorithm": "register_discrete_flow_matching",
        "path": {
            "corruption": "causal_prefix",
            "reverse": "frontier_eq24_tau_leap",
            "target_family": "commutative_register_family",
            "task_search": "reward_cem_suffix_revision",
        },
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": asdict(model_cfg),
        "program": {"blocks": blocks, "operators": operator_names},
        "curve": curve,
        "step": steps,
        "training_complete": True,
        "evaluation_complete": False,
        "gt_inference": False,
    }
    # Preserve the expensive trained model before any symbolic evaluation.
    # Candidate fitting is intentionally outside the model and must not be
    # able to discard a completed run.
    torch.save(checkpoint_payload, out / "register_dfm.pt")

    eval_split = str(cfg.get("eval", {}).get("split", "test"))
    eval_tasks = load_symbolicgpt_subset_tasks(
        root, splits=(eval_split,),
        limit=cfg.get("data", {}).get("test_limit"),
        rng=random.Random(seed + 2),
    )
    model.eval()
    samples = []
    for index, task in enumerate(eval_tasks):
        # Deliberately pass only observed data.  `task.expression` is never
        # accessed in evaluation or adaptation.
        x = torch.tensor(task.X_train, dtype=torch.float32)
        y = torch.tensor(task.y_train, dtype=torch.float32)
        spec = RegisterProgramSpec(
            int(x.shape[1]), blocks=blocks, operator_names=operator_names,
        )
        base = rollout_register_population(
            model, spec, x, y, scheduler=scheduler,
            particles=int(cfg.get("eval", {}).get("particles", 8)),
            steps=int(cfg.get("eval", {}).get("steps", 12)),
            seed=seed + 1000 + index,
            temperature=float(cfg.get("eval", {}).get("temperature", 1.0)),
            selection_interval=int(cfg.get("eval", {}).get("selection_interval", 0)),
            elite_fraction=float(cfg.get("eval", {}).get("elite_fraction", 0.5)),
            selection_temperature=float(cfg.get("eval", {}).get("selection_temperature", 0.2)),
            selection_stop_reward=float(cfg.get("eval", {}).get("selection_stop_reward", 0.95)),
            revision_rounds=int(cfg.get("eval", {}).get("revision_rounds", 0)),
            revision_window=int(cfg.get("eval", {}).get("revision_window", 3)),
        )
        shuffled_y = torch.roll(y, shifts=1, dims=0)
        shuffled = rollout_register_population(
            model, spec, x, shuffled_y, scheduler=scheduler,
            particles=int(cfg.get("eval", {}).get("particles", 8)),
            steps=int(cfg.get("eval", {}).get("steps", 12)),
            seed=seed + 5000 + index,
            temperature=float(cfg.get("eval", {}).get("temperature", 1.0)),
            selection_interval=int(cfg.get("eval", {}).get("selection_interval", 0)),
            elite_fraction=float(cfg.get("eval", {}).get("elite_fraction", 0.5)),
            selection_temperature=float(cfg.get("eval", {}).get("selection_temperature", 0.2)),
            selection_stop_reward=float(cfg.get("eval", {}).get("selection_stop_reward", 0.95)),
            revision_rounds=int(cfg.get("eval", {}).get("revision_rounds", 0)),
            revision_window=int(cfg.get("eval", {}).get("revision_window", 3)),
        )
        adapted = base
        adaptation_curve: tuple[dict, ...] = ()
        adapt_cfg = cfg.get("adaptation", {})
        best_support = max((item.fitted_r2 for item in base.evaluations), default=-1.0)
        if (
            bool(adapt_cfg.get("enabled", True))
            and len(base.evaluations) >= 2
            and best_support >= float(adapt_cfg.get("minimum_reward", 0.0))
        ):
            rewards = torch.tensor([item.fitted_r2 for item in base.evaluations])
            adaptation = fit_reward_tilt_adapter(
                model, spec, base.tokens, rewards, x, y,
                scheduler=scheduler,
                steps=int(adapt_cfg.get("steps", 3)),
                lr=float(adapt_cfg.get("lr", 0.05)),
                top_quantile=float(adapt_cfg.get("top_quantile", 0.25)),
                temperature=float(adapt_cfg.get("reward_temperature", 0.2)),
                seed=seed + 2000 + index,
            )
            adaptation_curve = adaptation.curve
            proposal = rollout_register_population(
                model, spec, x, y, scheduler=scheduler,
                particles=int(cfg.get("eval", {}).get("particles", 8)),
                steps=int(cfg.get("eval", {}).get("steps", 12)),
                seed=seed + 3000 + index,
                temperature=float(cfg.get("eval", {}).get("temperature", 1.0)),
                selection_interval=int(cfg.get("eval", {}).get("selection_interval", 0)),
                elite_fraction=float(cfg.get("eval", {}).get("elite_fraction", 0.5)),
                selection_temperature=float(cfg.get("eval", {}).get("selection_temperature", 0.2)),
                selection_stop_reward=float(cfg.get("eval", {}).get("selection_stop_reward", 0.95)),
                revision_rounds=int(cfg.get("eval", {}).get("revision_rounds", 0)),
                revision_window=int(cfg.get("eval", {}).get("revision_window", 3)),
                adapter=adaptation.adapter,
            )
            if _population_key(proposal) >= _population_key(base):
                adapted = proposal
        samples.append(_sample_record(task.name, base, adapted, adaptation_curve, shuffled))
    summary = _summary(samples)
    summary.update({
        "algorithm": "register_discrete_flow_matching",
        "path": checkpoint_payload["path"],
        "compiled_train_tasks": len(examples),
        "train_compile_failures": compile_failures,
        "reward_cache": reward_cache_stats,
        "gt_reference_train_only": True,
        "gt_inference": False,
        "curve": curve,
    })
    checkpoint_payload.update({
        "evaluation_complete": True,
        "summary": summary,
    })
    torch.save(checkpoint_payload, out / "register_dfm.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "samples.json").write_text(json.dumps(samples, indent=2))
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    return {**summary, "out": str(out)}


@torch.no_grad()
def rollout_register_population(
    model: RegisterDFMDenoiser,
    spec: RegisterProgramSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    scheduler: RegisterPathScheduler,
    particles: int,
    steps: int,
    seed: int,
    temperature: float = 1.0,
    adapter: TaskPosteriorAdapter | None = None,
    selection_interval: int = 0,
    elite_fraction: float = 0.5,
    selection_temperature: float = 0.2,
    selection_stop_reward: float = 0.95,
    revision_rounds: int = 0,
    revision_window: int = 3,
) -> PopulationResult:
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    state = all_mask_state(spec, particles).to(device)
    batch_x = torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0).expand(particles, -1, -1)
    batch_y = torch.as_tensor(y, dtype=torch.float32, device=device).unsqueeze(0).expand(particles, -1)
    for index in range(int(steps)):
        t = index / float(max(int(steps), 1))
        output = model(spec, state, batch_x, batch_y, causal_state_time(spec, state))
        result = safe_register_tau_leap(
            spec, state, output.op_logits, output.arg0_logits, output.arg1_logits,
            t, 1.0 / float(max(int(steps), 1)), scheduler,
            generator=generator, temperature=temperature,
            op_bias=None if adapter is None else adapter.op_bias,
            arg0_bias=None if adapter is None else adapter.arg0_bias,
            arg1_bias=None if adapter is None else adapter.arg1_bias,
        )
        state = result.tokens
    # Complete only the unresolved causal frontier.  Never discard the prefix
    # built by the reverse process with an independent whole-program draw.
    for revision_round in range(max(int(revision_rounds), 0) + 1):
        if revision_round > 0:
            state = _reset_low_reward_suffix(
                spec, state, x, y, window=revision_window,
                stop_reward=selection_stop_reward,
            )
        for completion_step in range(spec.blocks):
            frontier = causal_frontier_mask(spec, state)
            if not bool(frontier.any()):
                break
            output = model(spec, state, batch_x, batch_y, causal_state_time(spec, state))
            proposed = sample_clean_blocks(
                spec, output.op_logits, output.arg0_logits, output.arg1_logits,
                generator=generator, temperature=temperature,
                op_bias=None if adapter is None else adapter.op_bias,
                arg0_bias=None if adapter is None else adapter.arg0_bias,
                arg1_bias=None if adapter is None else adapter.arg1_bias,
                block_mask=frontier,
            )
            state = canonicalize_stop_suffix(
                spec, torch.where(frontier.unsqueeze(-1), proposed, state),
            )
            if int(selection_interval) > 0 and (completion_step + 1) % int(selection_interval) == 0:
                state = _resample_prefix_population(
                    spec, state, x, y, generator=generator,
                    elite_fraction=elite_fraction,
                    temperature=selection_temperature,
                    stop_reward=selection_stop_reward,
                )
    evaluations = tuple(
        evaluate_register_program(spec, state[index].cpu(), x, y)
        for index in range(int(particles))
    )
    return PopulationResult(state.detach().cpu(), evaluations)


def _resample_prefix_population(
    spec: RegisterProgramSpec,
    state: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    generator: torch.Generator,
    elite_fraction: float,
    temperature: float,
    stop_reward: float,
) -> torch.Tensor:
    """Risk-seeking resampling using executable, STOP-closed prefixes."""
    if state.shape[0] < 2:
        return state
    candidates = state.detach().cpu().clone()
    rewards = []
    for sample in range(candidates.shape[0]):
        operators = candidates[sample, :, 0]
        masked = torch.nonzero(operators == spec.mask_token, as_tuple=False).flatten()
        if masked.numel():
            frontier = int(masked[0])
            candidates[sample, frontier:, 0] = spec.stop_token
            candidates[sample, frontier:, 1:] = spec.unused_arg
        evaluation = evaluate_register_program(spec, candidates[sample], x, y)
        rewards.append(float(evaluation.fitted_r2))
    reward = torch.tensor(rewards, dtype=torch.float32, device=state.device)
    source_state = state.clone()
    solved = reward >= float(stop_reward)
    if bool(solved.any()):
        source_state[solved] = candidates.to(state.device)[solved]
    keep = max(int(np.ceil(state.shape[0] * float(elite_fraction))), 1)
    threshold = torch.topk(reward, keep).values.min()
    logits = (reward - threshold) / max(float(temperature), 1.0e-6)
    logits = torch.where(reward >= threshold, logits, torch.full_like(logits, -torch.inf))
    indices = torch.multinomial(
        torch.softmax(logits, dim=0), state.shape[0], replacement=True,
        generator=generator,
    )
    return source_state.index_select(0, indices)


def _reset_low_reward_suffix(
    spec: RegisterProgramSpec,
    state: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    window: int,
    stop_reward: float,
) -> torch.Tensor:
    """Delete a legal suffix of unsuccessful programs for another CTMC pass."""
    reset = state.detach().cpu().clone()
    for sample in range(reset.shape[0]):
        evaluation = evaluate_register_program(spec, reset[sample], x, y)
        if evaluation.fitted_r2 >= float(stop_reward):
            continue
        operators = reset[sample, :, 0]
        stop = torch.nonzero(operators == spec.stop_token, as_tuple=False).flatten()
        end = int(stop[0]) if stop.numel() else spec.blocks - 1
        cut = max(end - max(int(window), 1), 1)
        reset[sample, cut:, 0] = spec.mask_token
        reset[sample, cut:, 1:] = spec.mask_arg
    return reset.to(state.device)


def _compile_training_examples(tasks, *, blocks: int, operator_names: tuple[str, ...]):
    examples = []
    failures = 0
    for task in tasks:
        if not task.expression:
            failures += 1
            continue
        x = torch.tensor(task.X_train, dtype=torch.float32)
        y = torch.tensor(task.y_train, dtype=torch.float32)
        spec = RegisterProgramSpec(int(x.shape[1]), blocks=blocks, operator_names=operator_names)
        try:
            expression: Expr = parse_formula(str(task.expression), [f"x{i}" for i in range(spec.num_vars)])
            family = compile_expression_family_to_registers(spec, expression, max_variants=8)
            compiled = family[0] if family else None
        except Exception:
            compiled = None
        if compiled is None:
            failures += 1
            continue
        examples.append(TrainingExample(task.name, x, y, spec, compiled, family))
    return examples, failures


def compile_reward_weighted_programs(
    spec: RegisterProgramSpec,
    candidates,
    *,
    candidate_limit: int = 4,
    top_quantile: float = 0.5,
    temperature: float = 0.2,
    minimum_fitted_r2: float = 0.8,
) -> tuple[tuple[CompiledRegisterProgram, ...], torch.Tensor]:
    """Compile top-risk cache candidates into the register state space."""
    compiled: list[CompiledRegisterProgram] = []
    rewards: list[float] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    ranked = sorted(
        (
            item for item in candidates
            if bool(getattr(item, "valid", False))
            and float(getattr(item, "fitted_r2", -1.0)) >= float(minimum_fitted_r2)
        ),
        key=lambda item: float(getattr(item, "fitted_r2", -1.0)), reverse=True,
    )
    variables = [f"x{i}" for i in range(spec.num_vars)]
    for candidate in ranked:
        try:
            expression = parse_formula(str(candidate.expression), variables)
            program = compile_expression_to_registers(spec, expression)
        except Exception:
            program = None
        if program is None:
            continue
        key = tuple(tuple(int(v) for v in row) for row in program.tokens.tolist())
        if key in seen:
            continue
        seen.add(key)
        compiled.append(program)
        rewards.append(float(candidate.fitted_r2))
        if len(compiled) >= int(candidate_limit):
            break
    if not compiled:
        return (), torch.empty(0)
    weights = _risk_weights(
        torch.tensor(rewards), top_quantile=float(top_quantile), temperature=float(temperature),
    )
    keep = weights > 0
    retained = tuple(program for program, flag in zip(compiled, keep.tolist()) if flag)
    retained_weights = weights[keep]
    return retained, retained_weights / retained_weights.sum().clamp_min(1.0e-12)


def _attach_reward_cache(
    examples: list[TrainingExample],
    root: str | None,
    *,
    candidate_limit: int,
    top_quantile: float,
    temperature: float,
    minimum_fitted_r2: float,
):
    if not root:
        return examples, {"enabled": False, "tasks_with_reward_modes": 0, "compiled_modes": 0}
    cache_dir = Path(root) / "train"
    if not cache_dir.exists():
        raise FileNotFoundError(cache_dir)
    wanted = {example.task_id for example in examples}
    cache_by_task = {}
    for path in cache_dir.glob("*.pt"):
        cache = torch.load(path, map_location="cpu", weights_only=False)
        task_id = str(getattr(cache, "task_id", ""))
        if task_id in wanted:
            cache_by_task[task_id] = cache
    updated = []
    task_count = 0
    mode_count = 0
    support_failures = 0
    for example in examples:
        cache = cache_by_task.get(example.task_id)
        programs, weights = compile_reward_weighted_programs(
            example.spec, () if cache is None else cache.candidates,
            candidate_limit=candidate_limit,
            top_quantile=top_quantile,
            temperature=temperature,
            minimum_fitted_r2=minimum_fitted_r2,
        )
        if programs:
            task_count += 1
            mode_count += len(programs)
        else:
            support_failures += 1
        updated.append(TrainingExample(
            task_id=example.task_id, x=example.x, y=example.y, spec=example.spec,
            clean=example.clean, anchor_programs=example.anchor_programs,
            reward_programs=programs, reward_weights=weights,
        ))
    return updated, {
        "enabled": True,
        "root": str(root),
        "matched_cache_tasks": len(cache_by_task),
        "tasks_with_reward_modes": task_count,
        "compiled_modes": mode_count,
        "minimum_fitted_r2": float(minimum_fitted_r2),
        "support_failures": support_failures,
    }


def _sample_training_program(
    example: TrainingExample,
    generator: torch.Generator,
    *,
    anchor_probability: float,
) -> CompiledRegisterProgram:
    anchors = example.anchor_programs or (example.clean,)
    anchor = anchors[int(torch.randint(len(anchors), (), generator=generator).item())]
    if not example.reward_programs or example.reward_weights is None:
        return anchor
    if float(torch.rand((), generator=generator).item()) < float(anchor_probability):
        return anchor
    index = int(torch.multinomial(example.reward_weights, 1, generator=generator).item())
    return example.reward_programs[index]


def _risk_weights(reward: torch.Tensor, *, top_quantile: float, temperature: float):
    reward = torch.as_tensor(reward, dtype=torch.float32).flatten()
    keep = max(int(np.ceil(reward.numel() * float(top_quantile))), 1)
    threshold = torch.topk(reward, keep).values.min()
    logits = (reward - threshold) / max(float(temperature), 1.0e-6)
    logits[reward < threshold] = -torch.inf
    return torch.softmax(logits, dim=0)


def _ensure_dataset(data_cfg: dict, seed: int) -> Path:
    root = Path(data_cfg.get("root", "data/generated/register_dfm_smoke"))
    if (root / "manifest.json").exists():
        return root
    generate = data_cfg.get("generate", {})
    generate_symbolicgpt_subset(SymbolicGPTSubsetConfig(
        root=root,
        train_count=int(generate.get("train_count", 32)),
        val_count=int(generate.get("val_count", 8)),
        test_count=int(generate.get("test_count", 8)),
        num_vars=int(generate.get("num_vars", 2)),
        num_vars_min=generate.get("num_vars_min"),
        num_vars_max=generate.get("num_vars_max"),
        num_points=int(generate.get("num_points", 64)),
        max_depth=int(generate.get("max_depth", 3)),
        seed=int(generate.get("seed", seed)),
        depth_balanced=bool(generate.get("depth_balanced", True)),
    ))
    return root


def _population_key(population: PopulationResult):
    rewards = [item.fitted_r2 for item in population.evaluations]
    return (
        sum(value > 0.95 for value in rewards),
        max(rewards, default=-1.0),
        float(np.median(rewards)) if rewards else -1.0,
    )


def _sample_record(task_id, base, adapted, curve, shuffled=None):
    def describe(population):
        rewards = [item.fitted_r2 for item in population.evaluations]
        return {
            "best_fitted_r2": max(rewards, default=-1.0),
            "median_fitted_r2": float(np.median(rewards)) if rewards else -1.0,
            "population_success": sum(value > 0.95 for value in rewards) / max(len(rewards), 1),
            "valid_rate": sum(item.valid for item in population.evaluations) / max(len(rewards), 1),
            "unique_expressions": len({item.expression for item in population.evaluations if item.expression}),
            "expressions": [item.expression for item in population.evaluations],
            "fitted_r2": rewards,
            "mean_operation_count": float(np.mean([item.operation_count for item in population.evaluations])) if rewards else 0.0,
        }
    shuffled_record = None if shuffled is None else describe(shuffled)
    return {
        "task_id": task_id,
        "reference": describe(base),
        "adapted": describe(adapted),
        "adaptation_curve": list(curve),
        "shuffled": shuffled_record,
    }


def _summary(samples):
    if not samples:
        return {"eval_tasks": 0}
    return {
        "eval_tasks": len(samples),
        "reference_best_success": sum(row["reference"]["best_fitted_r2"] > 0.95 for row in samples) / len(samples),
        "adapted_best_success": sum(row["adapted"]["best_fitted_r2"] > 0.95 for row in samples) / len(samples),
        "reference_population_success": sum(row["reference"]["population_success"] for row in samples) / len(samples),
        "adapted_population_success": sum(row["adapted"]["population_success"] for row in samples) / len(samples),
        "adapted_valid_rate": sum(row["adapted"]["valid_rate"] for row in samples) / len(samples),
        "shuffled_best_success": sum(row["shuffled"]["best_fitted_r2"] > 0.95 for row in samples if row["shuffled"] is not None) / len(samples),
        "shuffled_population_success": sum(row["shuffled"]["population_success"] for row in samples if row["shuffled"] is not None) / len(samples),
        "condition_gap_best": (
            sum(row["reference"]["best_fitted_r2"] - row["shuffled"]["best_fitted_r2"] for row in samples if row["shuffled"] is not None)
            / len(samples)
        ),
        "reference_mean_operation_count": sum(row["reference"]["mean_operation_count"] for row in samples) / len(samples),
        "adapted_mean_operation_count": sum(row["adapted"]["mean_operation_count"] for row in samples) / len(samples),
    }


def _device(value: str) -> torch.device:
    if str(value) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(value))

"""Experimental fixed-register Discrete Flow Matching backend."""

from .adaptation import AdaptationResult, TaskPosteriorAdapter, fit_reward_tilt_adapter
from .corruption import (
    BlockProbabilityVelocity,
    CorruptedRegisterProgram,
    RegisterDenoisingLoss,
    RegisterPathScheduler,
    RegisterTauLeapResult,
    corrupt_register_program,
    canonicalize_stop_suffix,
    causal_state_time,
    causal_frontier_mask,
    eq24_block_probability_velocity,
    register_denoising_cross_entropy,
    reward_tilt_weights,
    safe_register_tau_leap,
    sample_clean_blocks,
)
from .model import RegisterDFMConfig, RegisterDFMDenoiser, RegisterDenoiserOutput
from .program import (
    DEFAULT_REGISTER_OPERATORS,
    CompiledRegisterProgram,
    DecodedRegisterProgram,
    ProgramEvaluation,
    RegisterExecution,
    RegisterProgramSpec,
    all_mask_state,
    compile_expression_to_registers,
    compile_expression_family_to_registers,
    decode_register_program,
    evaluate_register_program,
    execute_register_program,
)
from .runner import rollout_register_population, run_register_dfm

__all__ = [
    "AdaptationResult", "TaskPosteriorAdapter", "fit_reward_tilt_adapter",
    "BlockProbabilityVelocity", "CorruptedRegisterProgram", "RegisterDenoisingLoss", "RegisterPathScheduler",
    "RegisterTauLeapResult", "corrupt_register_program", "causal_frontier_mask",
    "canonicalize_stop_suffix",
    "causal_state_time",
    "eq24_block_probability_velocity",
    "register_denoising_cross_entropy", "reward_tilt_weights",
    "safe_register_tau_leap", "sample_clean_blocks",
    "RegisterDFMConfig", "RegisterDFMDenoiser", "RegisterDenoiserOutput",
    "DEFAULT_REGISTER_OPERATORS", "CompiledRegisterProgram", "DecodedRegisterProgram",
    "ProgramEvaluation", "RegisterExecution", "RegisterProgramSpec", "all_mask_state",
    "compile_expression_to_registers", "compile_expression_family_to_registers",
    "decode_register_program",
    "evaluate_register_program", "execute_register_program",
    "rollout_register_population", "run_register_dfm",
]

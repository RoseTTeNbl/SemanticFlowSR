from semflow_sr.eval.benchmark_matrix import (
    build_external_baseline_commands,
    build_sfsr_matrix_commands,
)


def test_build_sfsr_matrix_commands_expands_methods_suites_and_checkpoints():
    config = {
        "manifest": "data/benchmark_suites/benchmark_manifest.json",
        "root": "data/benchmark_suites",
        "out": "results/sfsr_full_benchmark",
        "suite_groups": {
            "formula_dev": ["nguyen", "constant"],
            "scientific_main": ["srsd_feynman_easy"],
        },
        "common_args": {
            "target": "semantic_fisher_risk_flow",
            "execution_mode": "global_block_commit",
            "trajectory_num_samples": 64,
            "device": "cpu",
        },
        "methods": [
            {"id": "SFSR-RiskFlow-H1", "args": {"block_size": 1}},
            {"id": "SFSR-RiskFlow-FullSelector", "args": {"execution_mode": "full_selector", "block_size": "full"}},
        ],
    }

    commands = build_sfsr_matrix_commands(
        config,
        ckpt_by_vars={1: "ckpt_d1.pt", 2: "ckpt_d2.pt"},
        suite_groups=["formula_dev"],
        methods=["SFSR-RiskFlow-H1"],
        python="python",
    )

    assert len(commands) == 1
    cmd = commands[0]
    assert cmd.metadata == {"method": "SFSR-RiskFlow-H1", "suite_group": "formula_dev"}
    assert cmd.argv[:2] == ["python", "scripts/run_experiment.py"]
    assert "--ckpt_by_vars" in cmd.argv
    assert "1:ckpt_d1.pt" in cmd.argv
    assert "2:ckpt_d2.pt" in cmd.argv
    assert cmd.argv[cmd.argv.index("--manifest_suite") + 1: cmd.argv.index("--manifest_root")] == [
        "nguyen",
        "constant",
    ]
    assert "--block_size" in cmd.argv
    assert "1" in cmd.argv


def test_build_external_baseline_commands_keeps_envs_and_method_roles_separate():
    config = {
        "manifest": "data/benchmark_suites/benchmark_manifest.json",
        "root": "data/benchmark_suites",
        "out": "results/external_baselines",
        "suite_groups": {"formula_dev": ["nguyen"]},
        "methods": [
            {
                "id": "DEAP",
                "script": "scripts/run_deap_baseline.py",
                "env": "deap",
                "role": "external_comparison",
                "args": {"generations": 40, "population_size": 1000},
            },
            {
                "id": "TPSR",
                "script": "external/TPSR/run.py",
                "env": "tpsr",
                "role": "external_command",
                "args": {"eval_on_pmlb": True},
            },
        ],
    }

    commands = build_external_baseline_commands(
        config,
        suite_groups=["formula_dev"],
        methods=["DEAP", "TPSR"],
        conda_exe="conda",
    )

    assert len(commands) == 2
    assert commands[0].argv[:5] == ["conda", "run", "-n", "deap", "python"]
    assert "scripts/run_deap_baseline.py" in commands[0].argv
    assert commands[0].metadata["role"] == "external_comparison"
    assert commands[1].argv[:5] == ["conda", "run", "-n", "tpsr", "python"]
    assert commands[1].metadata["role"] == "external_command"

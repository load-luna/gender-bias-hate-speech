"""Run a experiment on Megamouth via SLURM."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA ist nicht verfügbar. Prüfe GPU-Zuteilung und PyTorch-Umgebung.")

    print(f"Projektverzeichnis: {REPO}", flush=True)
    print(f"CUDA-GPUs sichtbar: {torch.cuda.device_count()}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    from src.experiments.plan import build_experiment_plan
    from src.experiments.run import run_experiment

    experiment_name = "100k_hatespeech"
    config_files = {
        "model": "configs/bert_lora.yaml",
        "training": "configs/training.yaml",
        "evaluation": "configs/evaluation.yaml",
        "dataset": "configs/datasets/hatespeech_100k.yaml",
    }


    experiments = build_experiment_plan(
        name=experiment_name,
        config_files=config_files,
        methods=["resampling", "cda", "clp"],
        combine_methods=False,
        include_baseline=True,
        seeds=[73],
        run_test=True,
        overrides={
            "tokenization.max_length": 512,
            "tokenization.overlength_policy": "filter_pairs",
            "training.epochs": 6,
            "evaluation.counterfactual_testing": True,
            "evaluation.validation_fairness": True,
            "evaluation.checkpoint_fairness": True,
            "training.save_total_limit": None,
            "training.learning_rate": 5.0e-5,
        },
        hyperparameters={},
        method_hyperparameters={
            "resampling": {
                "mitigation.resampling.strategy": ["mean", "over", "under"],
            },
            "clp": {
                "mitigation.clp.clp_lambda": [0.01,0.1,1.0], 
            },
        },
    )

    for name, config in experiments:
        print(
            f"Starte {name}: seed={config['training']['seed']}, "
            f"epochs={config['training']['epochs']}, "
            f"batch_size={config['training']['batch_size']}, "
            f"run_test={config['evaluation']['run_test']}",
            flush=True,
        )
        result = run_experiment(config, name, results_root=REPO / "results")
        print(f"Abgeschlossen: {result['run_dir']}", flush=True)


if __name__ == "__main__":
    main()

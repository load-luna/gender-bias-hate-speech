import gc
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from src.training.predict import predict_dataset
from src.training.model import load_fine_tuned_model
from src.training.train import create_training_arguments, create_trainer
from src.evaluation.evaluate_classification import eval_prediction
from src.evaluation.saving import save_predictions, save_counterfactual_predictions, save_evaluation, save_json, save_counterfactual_eval
from src.evaluation.counterfactual import eval_counterfactual
from src.data.tokenization import (

    resolve_tokenization_options,
    tokenize_dataset,
)
from src.data.gender_labeling import (
    add_gender_label,
    gender_labels,
    swap_gender_terms_dataset,
    check_gender_label_in_dataset,
    contains_gender_pair_term,
    swap_only_pairs_dataset,
    add_gender_label_for_pair,
)

#tokenize,predict,evaluate,save
def _pipeline(trainer, dataset, config, run_dir, type):
    if not isinstance(type,str):
        raise ValueError("type needs to be String")
    options = resolve_tokenization_options(config["tokenization"])
    
    label_dict = {int(k): v for k, v in config["dataset"]["label_mapping"]["names"].items()}
    class_ids = sorted(label_dict)
    label_names = [label_dict[k] for k in sorted(label_dict)]

    tokenized = tokenize_dataset(dataset, trainer.processing_class, **options)
    prediction = predict_dataset(tokenized, trainer)
    save_predictions(
        prediction, 
        run_dir / f"{type}_predictions.csv", 
        label_names=label_dict
    )


    eval = eval_prediction(
        prediction,
        class_ids = class_ids, 
        label_names = label_names,
        gender_labels = gender_labels
    )

    save_evaluation(
        eval,
        run_dir / type,
        metadata={"variant": type, "model_path": str(config["model"]["path"]), "run_dir": str(run_dir)},
    )

    return {
        "prediction" : prediction,
        "evaluation" : eval,
    }

def evaluate(trainer, dataset, config, run_dir,*,test_pairs = ()):
    """Save original and optional swapped predictions using the same tokenization."""
    label_dict = {int(k): v for k, v in config["dataset"]["label_mapping"]["names"].items()}
    class_ids = sorted(label_dict)
    label_names = [label_dict[k] for k in sorted(label_dict)]

    

    original_results = _pipeline(trainer, dataset, config, run_dir, type="normal")

    


    counterfactual_results = None
    if config["evaluation"]["counterfactual_testing"]:
        if not check_gender_label_in_dataset(dataset):
            return {"original": original_results, "counterfactual": None}
        
        swapped = dataset.map(swap_gender_terms_dataset).map(add_gender_label)
        # Keep swap eligibility metadata for later analyses. The swap helper
        # names these fields grammar_uncertain*; save them with an explicit
        # swap_ prefix so the metadata schema is clear and stable.
        metadata_columns = ["id"]
        metadata_names = {"grammar_uncertain": "swap_grammar_uncertain",
                          "grammar_uncertain_terms": "swap_grammar_uncertain_terms"}
        metadata_columns.extend(
            name for name in metadata_names if name in swapped.column_names
        )
        swap_metadata = swapped.select_columns(metadata_columns)
        rename_columns = {
            name: metadata_names[name]
            for name in metadata_names
            if name in swap_metadata.column_names
        }
        for old_name, new_name in rename_columns.items():
            swap_metadata = swap_metadata.rename_column(old_name, new_name)
        swap_metadata.to_csv(str(run_dir / "swap_metadata.csv"), index=False)

        swapped_results = _pipeline(trainer, swapped, config, run_dir, type="swapped")

        #save paired eval
        save_counterfactual_predictions(
            original_results["prediction"], 
            swapped_results["prediction"],
            run_dir / "paired_predictions.csv", 
            label_names=label_dict,
        )

        paired_scores = pd.read_csv(run_dir / "paired_predictions.csv", keep_default_na=False)
        counterfactual = eval_counterfactual(paired_scores,class_ids,label_names)
        counterfactual_results = counterfactual

        save_counterfactual_eval(
            counterfactual,
            run_dir / "counterfactual",
            metadata={"selection": "all_pairs"},
        )

    #test pairs only
    if bool(test_pairs):
        
        for pair in test_pairs:
            pairs_only_dir = Path(run_dir / "pairs_only" / str(pair))
            
            pair_dataset = dataset.filter(
                lambda example: contains_gender_pair_term(example["text"], [pair])
            )

            if len(pair_dataset) == 0:
                # Skip terms that are absent from this dataset.
                continue

            #add gender_label only in terms of the pair
            pair_dataset = pair_dataset.map(
                add_gender_label_for_pair,
                fn_kwargs={"pair": pair},
            )
            
            original_pair_only_result = _pipeline(trainer, pair_dataset, config, pairs_only_dir, type="normal")

            #test and swap held-out pairs only
            swapped_pair_dataset = pair_dataset.map(
                swap_only_pairs_dataset,
                fn_kwargs={"pairs": [pair]},
            )
            #add gender_label only in terms of the pair
            swapped_pair_dataset = swapped_pair_dataset.map(
                add_gender_label_for_pair,
                fn_kwargs={"pair": pair},
            )
            
            swapped_pair_only_result = _pipeline(trainer, swapped_pair_dataset, config, pairs_only_dir, type="swapped")

            #save paired eval
            save_counterfactual_predictions(
                original_pair_only_result["prediction"], 
                swapped_pair_only_result["prediction"],
                pairs_only_dir / "paired_predictions.csv", 
                label_names=label_dict,
                metadata={"selection": str(pair)},
            )

            pairs_only_paired_scores = pd.read_csv(pairs_only_dir / "paired_predictions.csv", keep_default_na=False)
            pairs_only_counterfactual = eval_counterfactual(pairs_only_paired_scores,class_ids,label_names)

            save_counterfactual_eval(
                pairs_only_counterfactual,
                pairs_only_dir / "counterfactual",
                metadata={"selection": str(pair)},
            )

    return {
        "original": original_results,
        "counterfactual": counterfactual_results,
    }


def evaluate_checkpoints(config, run_dir, validation_dataset, tokenizer):
    """Evaluate saved checkpoints and save checkpoint/run metadata only."""
    run_dir = Path(run_dir)
    checkpoints = sorted(
        (run_dir / "checkpoints").glob("checkpoint-*"),
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )
    if not checkpoints:
        raise ValueError("No checkpoints available for fairness selection")

    label_dict = {
        int(key): value
        for key, value in config["dataset"]["label_mapping"]["names"].items()
    }
    validation_ids = [str(example_id) for example_id in validation_dataset["id"]]
    pair_ids_sha256 = hashlib.sha256(
        json.dumps(sorted(validation_ids), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    rows = []
    for checkpoint in checkpoints:
        state = json.loads(
            (checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
        directory = run_dir / "checkpoint_evaluations" / checkpoint.name
        directory.mkdir(parents=True, exist_ok=True)
        model = trainer = None
        try:
            model = load_fine_tuned_model(
                checkpoint, label_dict, config.get("lora", {}).get("enabled", False)
            )
            args = create_training_arguments(config, directory)
            # This Trainer is used only to run predictions. It has no
            # eval_dataset and must not inherit the training-time schedule.
            args.eval_strategy = "no"
            args.save_strategy = "no"
            trainer = create_trainer(
                model, tokenizer, args, train_dataset=None, eval_dataset=None
            )
            validation = evaluate(
                trainer, validation_dataset, config, directory / "validation"
            )

            row = {
                "epoch": state["epoch"],
                "global_step": state["global_step"],
                "checkpoint": str(checkpoint.resolve()),
                "evaluation_dir": str(directory.resolve()),
                "n_validation_examples": len(validation_dataset),
                "pair_ids_sha256": pair_ids_sha256,
            }
            rows.append(row)
            save_json(run_dir / "checkpoint_summary.json", rows)
            pd.DataFrame(rows).to_csv(run_dir / "checkpoint_summary.csv", index=False)
        finally:
            if trainer is not None:
                trainer.accelerator.free_memory()
            del trainer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return rows

    


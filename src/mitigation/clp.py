"""Independent binary CLP: cross entropy plus an absolute logit-margin gap.

Prepare cleaned training data AFTER splitting and optional resampling/CDA. Each row keeps its
original ID/text/label; the counterfactual text is stored in an extra column, not as another row.
Validation and prediction use original cross entropy only. Lambda must be
selected on validation data. The pairwise term uses mean absolute error between
the binary logit margins.
"""

import math

import torch
from torch.nn import functional as F
from transformers import DataCollatorWithPadding, Trainer

from src.data.gender_labeling import (
    contains_gender_pair_term,
    get_grammar_uncertain_terms,
    swap_gender,
    check_terms_after_exclusion,
    swap_gender_with_exclude,
)


def prepare_clp_pairs(dataset, *, target_gender=(0, 1, 2),
                      exclude_grammar_uncertain=True, 
                      class_ids=None,
                      held_out_pairs=(),):
    """Add CLP swap text and eligibility metadata without tokenizing.

    Token IDs for originals and swaps are created later by tokenize_dataset,
    so training examples share one tokenization stage.
    class_ids=None allows both labels; (0,) restricts pairing to one class
    without removing other classification rows.
    """
    required = {"text", "label", "gender_label"}
    if not required.issubset(dataset.column_names):
        raise ValueError(f"Required columns: {sorted(required)}")
    target_gender = tuple(target_gender)
    class_ids = None if class_ids is None else tuple(class_ids)

    def prepare(example):
        text = example["text"]
        selected = (example["gender_label"] in target_gender and
                    (class_ids is None or example["label"] in class_ids))

        should_swap = check_terms_after_exclusion(
            example,
            column_name="text",
            exclude_grammar_uncertain=exclude_grammar_uncertain,
            exclude_pairs=held_out_pairs,
        )
        held_out = selected and contains_gender_pair_term(text, held_out_pairs)

        uncertain = bool(get_grammar_uncertain_terms(text)) and not exclude_grammar_uncertain
        excluded = selected and not should_swap
        pair_candidate = selected and should_swap
        swapped = swap_gender_with_exclude(text,held_out_pairs) if pair_candidate else text
        return {
            "clp_text": swapped,
            "clp_selected": bool(selected),
            "clp_pair_candidate": bool(pair_candidate),
            "clp_uncertain_grammar": bool(uncertain),
            "clp_excluded": bool(excluded),
        }

    prepared = dataset.map(prepare, desc="Prepare CLP pair metadata")
    selected = sum(prepared["clp_selected"])
    excluded = sum(prepared["clp_excluded"])
    uncertain_grammar = sum(prepared["clp_uncertain_grammar"])
    candidates = sum(prepared["clp_pair_candidate"])
    report = {
        "method": "clp", 
        "variant": "binary_margin_mae",
        "target_gender": list(target_gender),
        "class_ids": None if class_ids is None else list(class_ids),
        "exclude_grammar_uncertain": exclude_grammar_uncertain,
        "held_out_pairs" : held_out_pairs,
        "n_before": len(dataset), 
        "n_after": len(prepared), 
        "n_added": 0,
        "n_selected": int(selected), 
        "n_excluded": int(excluded),
        "n_uncertain_grammar": int(uncertain_grammar),
        "n_pair_candidates": int(candidates),
    }
    return prepared, report


class CLPDataCollator:
    """Pad originals and valid swaps separately; discard text/ID metadata.

    Also accepts ordinary tokenized validation/test rows without CLP columns.
    pair_indices links the smaller swap batch to rows in the original batch.
    """

    def __init__(self, tokenizer):
        self.input_names = tokenizer.model_input_names
        self.pad = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features):
        originals, swaps, clp_indices = [], [], []
        for index, feature in enumerate(features):
            original = {k: feature[k] for k in self.input_names if k in feature}
            if "labels" in feature or "label" in feature:
                original["labels"] = feature.get("labels", feature.get("label"))
            originals.append(original)
            if feature.get("clp_valid", False):
                clp_indices.append(index)
                swaps.append({k: feature[f"clp_{k}"] for k in self.input_names
                              if f"clp_{k}" in feature})
        batch = self.pad(originals)
        
        batch["clp_pair_indices"] = torch.tensor(clp_indices, dtype=torch.long)
        if swaps:
            batch.update({f"clp_{k}": v for k, v in self.pad(swaps).items()})
        return batch


def counterfactual_pairing_loss(original_logits, swapped_logits):
    """Mean absolute difference of binary margins; gradients through BOTH sides."""
    if original_logits.shape != swapped_logits.shape:
        raise ValueError("Original and swapped logits must have equal shapes")
    if original_logits.ndim != 2 or original_logits.shape[1] != 2:
        raise ValueError("This CLP variant requires exactly two output logits")
    if original_logits.shape[0] == 0:
        return original_logits.sum() * 0.0
    original = original_logits.float()
    swapped = swapped_logits.float()
    return F.l1_loss(original[:, 1] - original[:, 0],
                      swapped[:, 1] - swapped[:, 0])


class CLPTrainer(Trainer):
    """Train with CE(originals) + clp_lambda * MAE(valid pair margins).

    Averages are per microbatch (all originals / valid pairs respectively).
    Use gradient_accumulation_steps=1 for the simplest interpretation; with
    accumulation the result averages microbatch losses, not all pairs globally.
    Standard training dropout remains active on both forward passes.
    """

    def __init__(self, *args, clp_lambda=1.0, compute_pairing_at_zero= False, **kwargs):
        if not math.isfinite(clp_lambda) or clp_lambda < 0:
            raise ValueError("clp_lambda must be finite and nonnegative")
        if kwargs.get("compute_loss_func") is not None:
            raise ValueError("CLPTrainer defines its own loss")
        super().__init__(*args, **kwargs)
        if self.args.remove_unused_columns:
            raise ValueError("Set training_args.remove_unused_columns = False for CLP")
        if not isinstance(self.data_collator, CLPDataCollator):
            raise ValueError("Pass data_collator=CLPDataCollator(tokenizer)")
        if self.args.label_smoothing_factor:
            raise ValueError("This CLP implementation uses plain cross entropy")
        self.clp_lambda = float(clp_lambda)
        # Trainer handles scaling for gradient accumulation; no item-count kwarg
        # is forwarded to BERT/PEFT, since we compute a mean loss ourselves.
        self.model_accepts_loss_kwargs = False
        self.compute_pairing_at_zero = compute_pairing_at_zero
        self._loss_component_sums = None
        self._loss_component_batches = 0
        self._clp_loss_batches = 0

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        clp_indices = inputs.pop("clp_pair_indices", None)

        swapped_inputs = {
            key.removeprefix("clp_"): inputs.pop(key)
            for key in list(inputs)
            if key.startswith("clp_")
        }

        outputs = model(**inputs)
        logits = outputs.logits

        if logits.shape[-1] != 2:
            raise ValueError("CLPTrainer requires a binary two-logit classifier")
        if logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != labels.size(0):
            raise ValueError(
                f"Inkompatible Shapes: logits={logits.shape}, labels={labels.shape}"
            )
        ce_loss = F.cross_entropy(logits.float(), labels.long())
        pairing = None

        if (
            model.training 
            and (self.clp_lambda > 0 or self.compute_pairing_at_zero)
            and clp_indices is not None 
            and clp_indices.numel()
        ):  
            
            
            swapped_logits = model(**swapped_inputs).logits

            pairing = counterfactual_pairing_loss(logits[clp_indices], swapped_logits)

        weighted_pairing = (
            self.clp_lambda * pairing if pairing is not None else ce_loss.new_zeros(())
        )
        loss = ce_loss + weighted_pairing

        # Keep detached microbatch means for the next Hugging Face training log.
        # Validation/prediction losses must not enter the training diagnostics.
        if model.training:
            detached_components = {
                "ce_loss": ce_loss.detach().float(),
                "clp_loss": ce_loss.detach().new_zeros(()),
                "weighted_clp_loss": weighted_pairing.detach().float(),
                "total_loss": loss.detach().float(),
            }
            if self._loss_component_sums is None:
                self._loss_component_sums = detached_components
            else:
                for key, value in detached_components.items():
                    self._loss_component_sums[key] += value
            self._loss_component_batches += 1
            if pairing is not None:
                self._loss_component_sums["clp_loss"] += pairing.detach().float()
                self._clp_loss_batches += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        """Add averaged loss components to the regular Trainer log entries."""
        logs = dict(logs)
        if "loss" in logs and "eval_loss" not in logs and self._loss_component_batches:
            n_batches = self._loss_component_batches
            logs["ce_loss"] = self._loss_component_sums["ce_loss"].item() / n_batches
            logs["weighted_clp_loss"] = (
                self._loss_component_sums["weighted_clp_loss"].item() / n_batches
            )
            logs["total_loss"] = self._loss_component_sums["total_loss"].item() / n_batches
            if self._clp_loss_batches:
                logs["clp_loss"] = (
                    self._loss_component_sums["clp_loss"].item() / self._clp_loss_batches
                )
            self._loss_component_sums = None
            self._loss_component_batches = 0
            self._clp_loss_batches = 0
        return super().log(logs, *args, **kwargs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Also allow unlabeled prediction: no CLP keys reach model.forward().
        inputs = {k: v for k, v in inputs.items() if not k.startswith("clp_")}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)

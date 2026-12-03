"""Run each dataset from a fresh copy of the configured base model."""
import argparse
import gc
import json
from pathlib import Path

import torch
from torch.utils.data import SequentialSampler
from transformers import Trainer, set_seed

from behaviour_prediction.collator import TrainerCausalLMCollator
from behaviour_prediction.data import load_yaml, prepare_datasets, resolve_jsonl_paths
from behaviour_prediction.modeling import load_model_for_finetuning
from behaviour_prediction.monitoring.trajectory import TrajectoryCallback
from behaviour_prediction.tokenization import tokenize_dataset
from .arguments import build_training_arguments
from .checkpoints import CheckpointScheduleCallback, effective_steps
from .outputs import prepare_run_outputs


class BatchLoggingTrainer(Trainer):
    """Record the ordered examples consumed by each training update."""

    def __init__(self, *args, batch_log, expected_batches=None, masked_ids=(),
                 ordered_batches=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.args.world_size != 1:
            raise ValueError("Batch logging requires single-process training.")
        self.batch_log = batch_log
        self.expected_batches = iter(expected_batches) if expected_batches is not None else None
        self.masked_ids = frozenset(masked_ids)
        self.masked_tokens = 0
        self.ordered_batches = ordered_batches

    def _get_train_sampler(self, train_dataset=None):
        if self.ordered_batches:
            return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)
        return super()._get_train_sampler(train_dataset)

    def training_step(self, model, inputs, num_items_in_batch=None):
        example_ids = inputs.pop("example_ids")
        record = dict(step=self.state.global_step + 1, example_ids=example_ids)
        if self.expected_batches is not None:
            if next(self.expected_batches, None) != record:
                raise ValueError(f"Replay batch order differs at optimizer step {record['step']}")
            if not self.model_accepts_loss_kwargs or num_items_in_batch is None:
                raise ValueError("Replay requires the original accumulation-window token denominator")
        if self.masked_ids:
            rows = [i for i, key in enumerate(example_ids) if key in self.masked_ids]
            if rows:
                labels = inputs["labels"].clone()
                self.masked_tokens += labels[rows].ne(-100).sum().item()
                labels[rows] = -100
                inputs = {**inputs, "labels": labels}
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.expected_batches is not None and not torch.isfinite(loss).item():
            raise ValueError(f"Nonfinite replay loss at optimizer step {record['step']}")
        with self.batch_log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return loss


def resolve_training_config(run, config):
    return {**load_yaml(config["training_config"])["training"],
            **config.get("training", {}), **run.get("training", {})}


def train_run(run, config, *, overwrite=False, expected_batches=None, masked_ids=(),
              prepared=None, ordered_batches=False, batch_trainer_type=BatchLoggingTrainer):
    training = resolve_training_config(run, config)
    actual_steps=effective_steps(training)
    output = Path(config["output_root"]) / run["name"]
    training["output_dir"] = str(output)
    mode = run.get("mode", config.get("mode", "lora"))
    data = load_yaml(config["data_config"])
    data["data"]["paths"] = run["dataset"]
    data["data"]["random_seed"] = training["seed"]
    resolve_jsonl_paths(run["dataset"])
    monitor = load_yaml(config["monitoring_config"])["activation_monitoring"]
    prepare_run_outputs(output, run["name"], monitor, overwrite=overwrite)
    if prepared is None:
        set_seed(training["seed"])
        prepared = load_model_for_finetuning(config["model_config"], mode=mode)
    elif mode != "lora":
        raise ValueError("Prepared resident training is available for LoRA only")
    model_settings = prepared.config["model"]
    monitor["chat_template_kwargs"] = model_settings.get("chat_template_kwargs")
    if monitor.get("response_generation"):
        monitor["response_generation"]["max_input_length"]=model_settings["max_sequence_length"]
    callback = TrajectoryCallback(output, prepared.tokenizer, monitor, actual_steps)
    callbacks=[callback]
    if training.get("checkpoint_steps") is not None or actual_steps<training["max_steps"]:
        callbacks.append(CheckpointScheduleCallback(training.get("checkpoint_steps"),
            actual_steps if actual_steps<training["max_steps"] else None))
    datasets = prepare_datasets(tokenizer=prepared.tokenizer, config=data)
    tokenized = tokenize_dataset(datasets.formatted, tokenizer=prepared.tokenizer,
                                tokenization_config={"max_length": model_settings["max_sequence_length"],
                                                     "chat_template_kwargs": monitor["chat_template_kwargs"]})
    validation = tokenized.get("validation")
    has_validation = validation is not None and len(validation) > 0
    trainer_type = Trainer
    trainer_kwargs = {}
    arguments = build_training_arguments(training, has_validation_data=has_validation)
    if (expected_batches is not None or masked_ids) and not training.get("log_batch_ids"):
        raise ValueError("Batch logging is required for loss-masked replay")
    collator = TrainerCausalLMCollator(prepared.tokenizer)
    data_collator = collator
    train_dataset = tokenized["train"]
    if ordered_batches:
        if expected_batches is None or masked_ids:
            raise ValueError("Ordered training requires an explicit ledger and uses unmasked examples")
        expected_batches = tuple(expected_batches)
        order = [key for microbatch in expected_batches for key in microbatch["example_ids"]]
        positions = {key: index for index, key in enumerate(train_dataset["id"])}
        microbatch_size = training["per_device_train_batch_size"]
        accumulation = training["gradient_accumulation_steps"]
        if (len(order) != len(train_dataset) or len(order) != len(positions) or set(order) != set(positions)
                or len(expected_batches) != actual_steps * accumulation
                or any(batch["step"] != index // accumulation + 1
                       or len(batch["example_ids"]) != microbatch_size
                       for index, batch in enumerate(expected_batches))):
            raise ValueError("Ordered ledger must cover every training row once in full optimizer steps")
        train_dataset = train_dataset.select([positions[key] for key in order])
        if any(train_dataset["was_truncated"]):
            raise ValueError("Ordered training dataset contains truncated examples")
    if training.get("log_batch_ids"):
        if has_validation:
            raise ValueError("Batch logging currently expects a training-only dataset.")
        trainer_type = batch_trainer_type
        trainer_kwargs["batch_log"] = output / "training_batches.jsonl"
        trainer_kwargs.update(expected_batches=expected_batches, masked_ids=masked_ids,
                              ordered_batches=ordered_batches)
        arguments.remove_unused_columns = False

        def data_collator(features):
            return {**collator(features), "example_ids": [row["id"] for row in features]}

    trainer = trainer_type(
        model=prepared.model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation if has_validation else None,
        data_collator=data_collator,
        callbacks=callbacks,
        **trainer_kwargs,
    )
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"run_name": run["name"], "mode": mode, "model": prepared.config,
                "data": data, "source_files": datasets.source_files,
                "training": training, "monitoring": monitor,
                "effective_max_steps":actual_steps,
                "captured_steps": sorted(callback.steps)}
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    result = trainer.train()
    if expected_batches is not None:
        if next(trainer.expected_batches, None) is not None:
            raise ValueError("Replay ended before consuming the full batch ledger")
        if ordered_batches:
            metadata["ordered_batches"] = True
            examples_per_step = microbatch_size * accumulation
            token_counts = [sum(label != -100 for label in labels) for labels in train_dataset["labels"]]
            metadata["supervised_tokens_per_step"] = [
                sum(token_counts[i:i + examples_per_step])
                for i in range(0, len(token_counts), examples_per_step)
            ]
        else:
            metadata["masked_assistant_tokens"] = trainer.masked_tokens
    if training.get("save_final_model",True):
        final = output / ("final-adapter" if mode == "lora" else "final-model")
        trainer.save_model(str(final))
        prepared.tokenizer.save_pretrained(final)
    metadata["captured_steps"]=sorted(callback.captured)
    metadata["completed_steps"]=trainer.state.global_step
    (output / "run_metadata.json").write_text(json.dumps(metadata,indent=2))
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--runs", nargs="+", help="Run names; defaults to all configured runs")
    parser.add_argument("--overwrite", action="store_true", help="Delete the selected runs' previous training outputs and generated response CSV/JSONL files before fresh training; requires --runs")
    args = parser.parse_args()
    if args.overwrite and not args.runs:
        parser.error("--overwrite requires explicit --runs to identify which runs to replace")
    config = load_yaml(args.config)["experiments"]
    names = [run["name"] for run in config["runs"]]
    if len(names) != len(set(names)) or any(Path(n).name != n or n in {"", ".", ".."} for n in names):
        parser.error("Run names must be unique, simple directory names")
    if args.runs and set(args.runs) - set(names):
        parser.error(f"Unknown runs: {sorted(set(args.runs) - set(names))}")
    for run in config["runs"]:
        if args.runs is None or run["name"] in args.runs:
            train_run(run, config, overwrite=args.overwrite)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

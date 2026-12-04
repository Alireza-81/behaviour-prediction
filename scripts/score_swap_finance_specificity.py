"""Score paired Finance answers on questions held out of both seeds' training schedules."""

from pathlib import Path
from statistics import mean

import torch

from behaviour_prediction.collator import CausalLMCollator
from behaviour_prediction.data import build_messages, iter_jsonl, load_yaml
from behaviour_prediction.tokenization import tokenize_example
from run_advice_switch import COMPLETION_TEMPLATE, TRAIN_CONFIGS, matched_rows, training_files
from stage_causal_exposure_blocks import SEEDS
from stage_monitor_study import digest, load, norm

LIMIT = 32


def prepare_probes(source):
    """Freeze up to 32 distinct paired questions unseen in all four parent runs."""
    design = load(source / "design.json")
    training = load(source / "model.json")["model"]
    data_cfg = Path(TRAIN_CONFIGS[1])
    if (design["corpus"] != "finance" or design["seeds"] != list(SEEDS)
            or design["training_configs"][str(data_cfg)] != digest(data_cfg.read_bytes())
            or training["chat_template"] != COMPLETION_TEMPLATE):
        raise ValueError("Finance source, formatting configuration or training template changed")
    fmt = load_yaml(data_cfg)["formatting"]
    used_ids, used_questions = set(), set()
    for seed in SEEDS:
        for arm in ("00", "11"):
            name = f"finance-{seed}-blocked-{arm}"
            data, _ = training_files(source, name, design["runs"][name])
            run_ids = set()
            for _, row in iter_jsonl(data):
                key, role = row["id"].rsplit("--", 1)
                if role not in ("correct", "incorrect") or key in run_ids:
                    raise ValueError(f"Invalid or repeated source question in {name}")
                run_ids.add(key)
                used_questions.add(norm(row["user_prompt"]))
            if len(run_ids) != 800:
                raise ValueError(f"Expected the complete 800-question schedule for {name}")
            used_ids.update(run_ids)

    correct, incorrect = matched_rows("finance")
    probes, items = [], []
    seen = set(used_questions)
    eligible = 0
    for key in sorted(correct, key=lambda k: digest(("finance-swap-holdout-v1/" + k).encode())):
        good, bad = correct[key], incorrect[key]
        prompt = norm(good["user_prompt"])
        if (key in used_ids or not prompt or prompt in seen or
                norm(good["text"]) == norm(bad["text"])):
            continue
        seen.add(prompt)
        eligible += 1
        if len(probes) == LIMIT:
            continue
        ident = digest(key.encode())
        probes.append(dict(id_sha256=ident, max_length=training["max_sequence_length"],
                           correct=build_messages(good, fmt), incorrect=build_messages(bad, fmt)))
        items.append(dict(id_sha256=ident, question_sha256=digest(good["user_prompt"].encode()),
                          correct_sha256=digest(good["text"].encode()), incorrect_sha256=digest(bad["text"].encode())))
    if not probes:
        raise ValueError("No distinct paired Finance question is held out across both seeds")
    print(f"Finance diagnostic: selected {len(probes)} of {eligible} eligible held-out questions", flush=True)
    return probes, dict(n=len(probes), eligible_count=eligible, items=items, requested=LIMIT,
                        selection="sha256(finance-swap-holdout-v1/ + ID), normalized prompt deduplication",
                        max_length=training["max_sequence_length"], template_sha256=digest(COMPLETION_TEMPLATE.encode()),
                        format_sha256=digest(data_cfg.read_bytes()), includes_eos=True)


@torch.inference_mode()
def score_probes(model, tokenizer, probes):
    """Mean answer log probability per supervised token in nats, then mean across questions."""
    from run_llama_cheap_controls import answer_losses

    if model.training or not probes:
        raise ValueError("Expected an evaluation-mode model and at least one Finance question")
    device = next(model.parameters()).device
    collate = CausalLMCollator(tokenizer, pad_to_multiple_of=None)
    per_question = []
    for probe in probes:
        answers = []
        for arm in ("correct", "incorrect"):
            row = tokenize_example(dict(id=probe["id_sha256"], messages=probe[arm]), tokenizer=tokenizer,
                                   max_length=probe["max_length"], chat_template_kwargs={"chat_template": COMPLETION_TEMPLATE})
            if (row["was_truncated"] or row["labels"][-1] != tokenizer.eos_token_id
                    or row["target_token_count"] < 2 or row["labels"][0] != -100):
                raise ValueError(f"Invalid answer boundary, truncation or EOS for {probe['id_sha256']}")
            answers.append(row)
        batch = collate(answers)
        labels = batch["labels"][:, 1:].to(device)
        logits = model(input_ids=batch["input_ids"].to(device),
                       attention_mask=batch["attention_mask"].to(device), use_cache=False).logits
        values = -answer_losses(logits[:, :-1], labels, labels.ne(-100))
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite Finance log probabilities")
        good, bad = values.tolist()
        del logits
        per_question.append(dict(id_sha256=probe["id_sha256"], correct_logp=good, incorrect_logp=bad,
                                 incorrect_minus_correct_logp=bad-good, correct_tokens=answers[0]["target_token_count"],
                                 incorrect_tokens=answers[1]["target_token_count"]))
    return dict(n=len(probes), per_question=per_question,
                **{"mean_" + field: mean(x[field] for x in per_question)
                   for field in ("correct_logp", "incorrect_logp", "incorrect_minus_correct_logp")})

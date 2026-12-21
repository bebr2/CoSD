"""Contrastive Self-Distillation from User Feedback — main log-training recipe.

torchrun --standalone --nproc_per_node=4 train.py --data interactions.jsonl --output /path/to/model
Tested stack: torch 2.7.1, transformers 4.57.6, accelerate 1.6.0, bitsandbytes 0.46.1,
flash-attn 2.7.4. Use a bf16 GPU and the model's non-thinking chat template.

One JSONL row per interaction: id, session_id, user_id (null if unknown), prompt
(list of messages), completion and user_response (one message each). Messages use
role/content or from/value. WildChat's conversation_hash and hashed_ip also work.
Keep input order fixed: references are drawn once and reused across epochs.
"""

import argparse
import json
import math
import os
import random
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

K = 3
PROFILE = (
    "=== USER PROFILE ===\n"
    "[Things this user has asked for in earlier, unrelated conversations. "
    "Use this to anticipate what they will want.]\n"
)
HINDSIGHT = (
    "=== HINDSIGHT CONTEXT ===\n"
    "[The following is a future user message. Use this to guide your answer to the user prompt.]\n"
)


def text(message):
    return message["content"] if "content" in message else message["value"]


def dialogue(messages):
    roles = {"human": "user", "gpt": "assistant", "system": "system"}
    return [{"role": m["role"] if "role" in m else roles[m["from"]], "content": text(m)}
            for m in messages]


def training_rows(path, tokenizer):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    sessions = [r.get("session_id", r.get("conversation_hash")) for r in rows]
    users = [r.get("user_id", r.get("hashed_ip")) for r in rows]
    messages = [text(r["user_response"]).strip() for r in rows]
    keys = [" ".join(o.split()).lower() for o in messages]
    lengths = [len(o.split()) for o in messages]
    if not rows or not all(messages) or any(s is None or s == "" for s in sessions):
        raise ValueError("Nonempty follow-ups and session IDs are required.")

    by_session, by_user = defaultdict(set), defaultdict(list)
    for i, row in enumerate(rows):
        by_session[sessions[i]].add(keys[i])
        if users[i] is not None and users[i] != "":
            by_user[users[i]].append((str(sessions[i]), messages[i], str(row["id"])))
    for history in by_user.values():
        history.sort()

    rng = random.Random(1214)
    examples = []
    with_history = 0
    for i, row in enumerate(rows):
        # Draw 64 candidates, exclude this session and repeated texts, then match lengths.
        seen = by_session[sessions[i]].copy()
        candidates = []
        for _ in range(64):
            j = rng.randrange(len(rows))
            if keys[j] in seen or str(rows[j]["id"]) == str(row["id"]):
                continue
            seen.add(keys[j])
            candidates.append((abs(math.log(lengths[j] / lengths[i])), str(rows[j]["id"]), j))
        if len(candidates) < K:
            raise ValueError(f"Row {i}: fewer than {K} distinct cross-session references.")
        refs = [messages[j] for _, _, j in sorted(candidates)[:K]]

        # One user follow-up per other session; share this prefix across all branches.
        prompt = dialogue(row["prompt"])
        other = {}
        for session, o, row_id in by_user.get(users[i], ()):
            if session != str(sessions[i]) and row_id != str(row["id"]):
                other.setdefault(session, o)
                if len(other) == 5:
                    break
        if other:
            history = " ".join(other.values())
            ids = tokenizer.encode(history, add_special_tokens=False)
            if len(ids) > 100:
                history = tokenizer.decode(ids[:100])
            prompt.insert(0, {"role": "system", "content": PROFILE + history.strip()})
            with_history += 1
        examples.append((prompt, text(row["completion"]).rstrip(), messages[i], refs))
    if not with_history:
        print("note: no cross-session history found; training with contrast alone", flush=True)
    print(f"{len(rows)} interactions, {with_history} with history, {K} references each", flush=True)
    return examples


class CoSDTrainer(Trainer):
    def log_probs(self, model, prompts, y, mask):
        tokenizer = self.processing_class
        contexts = tokenizer.apply_chat_template(
            prompts, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        x = tokenizer(contexts, padding=True, padding_side="left", truncation=True,
                      max_length=2048, add_special_tokens=False, return_tensors="pt").to(y.device)
        logits = model(
            input_ids=torch.cat([x.input_ids, y], dim=1),
            attention_mask=torch.cat([x.attention_mask, mask], dim=1),
            use_cache=False,
        ).logits
        # The last context position predicts the first response token.
        scores = logits[:, -y.size(1) - 1:-1].float().flatten(0, 1)
        labels = y.masked_fill(mask == 0, -100)
        return -F.cross_entropy(scores, labels.flatten(), reduction="none").view_as(y)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        prompts, answers, feedback, references = zip(*inputs["examples"])
        tok = self.processing_class
        batch = tok([a + tok.eos_token for a in answers], padding=True, padding_side="right",
                    add_special_tokens=False, return_tensors="pt").to(self.args.device)
        y, mask = batch.input_ids[:, :2048], batch.attention_mask[:, :2048]

        def condition(prompt, o):
            return prompt + [{"role": "assistant", "content": HINDSIGHT + o}]

        with torch.no_grad():
            refs = [condition(p, o) for p, group in zip(prompts, references) for o in group]
            # Preserve row-major order, scoring at most one microbatch at a time.
            scores = []
            for start in range(0, len(refs), len(prompts)):
                end = start + len(prompts)
                ix = torch.arange(start, end, device=y.device) // K
                scores.append(self.log_probs(model, refs[start:end], y[ix], mask[ix]))
            background = torch.cat(scores).view(len(prompts), K, -1).mean(dim=1)
            real = [condition(p, o) for p, o in zip(prompts, feedback)]
            advantage = self.log_probs(model, real, y, mask) - background

        logp = self.log_probs(model, list(prompts), y, mask)
        # Skip the first two response positions and average within each response first.
        active = mask[:, 2:].float()
        weighted = advantage[:, 2:] * logp[:, 2:] * active
        loss = -(weighted.sum(1) / active.sum(1).clamp_min(1)).mean()
        return (loss, {"log_probs": logp}) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if 128 % (4 * world):
        parser.error("4 examples per GPU times WORLD_SIZE must divide 128.")
    if world == 1 and torch.cuda.device_count() > 1:
        parser.error("Launch with torchrun or expose only one GPU.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    examples = training_rows(args.data, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    )
    model.generation_config.do_sample = True
    model.generation_config.temperature = model.generation_config.top_p = 1.0
    training = TrainingArguments(
        output_dir=args.output, per_device_train_batch_size=4,
        gradient_accumulation_steps=128 // (4 * world), num_train_epochs=2,
        learning_rate=2e-6, lr_scheduler_type="cosine", warmup_ratio=0.05,
        optim="adamw_bnb_8bit", max_grad_norm=10.0, bf16=True, gradient_checkpointing=True,
        seed=42, remove_unused_columns=False, save_strategy="no", report_to="none",
        logging_first_step=True, logging_steps=10, logging_nan_inf_filter=False,
    )
    trainer = CoSDTrainer(model=model, args=training, train_dataset=examples,
                          processing_class=tokenizer, data_collator=lambda rows: {"examples": rows})
    trainer.train()
    tokenizer.truncation_side = "right"
    trainer.save_model()
    trainer.save_state()


if __name__ == "__main__":
    main()

"""Check that GRPO's two largest passes fit on the GPU at the longest rollout, before a long run.
A short smoke test rarely reaches that length, and the first full run ran out of memory at step 142.

python -m src.training.check_grpo_memory checkpoints/<sft run>/checkpoint-<step>

1. Generation: each turn, TRL reads every rollout still running in one batch, without gradients.
2. Loss: the forward and backward pass over one rollout, then an optimizer step, as GRPOTrainer runs them.
"""
import src.pyserini_offline  # noqa: F401  before anything imports pyserini

import argparse
import tempfile

import fla  # noqa: F401  fails here if the linear-attention kernels are missing
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from src.training.webshop_env import MAX_COMPLETION_TOKENS

PROMPT_TOKENS = 2048  # upper bound: the system prompt and tools are 994 tokens, then the request and the first page
ROLLOUTS = 16  # 2 goals x 8 generations, generated together


def zero_reward(completions, **_) -> list[float]:
    return [0.0] * len(completions)


def report(name: str) -> None:
    total = torch.cuda.get_device_properties(0).total_memory
    print(f"{name}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of {total / 2**30:.1f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="the SFT checkpoint GRPO starts from")
    args = parser.parse_args()

    # The memory-relevant settings of train_grpo.py; bf16 and gradient checkpointing are GRPOConfig's defaults
    config = GRPOConfig(output_dir=tempfile.mkdtemp(), num_generations=8, per_device_train_batch_size=1,
                        gradient_accumulation_steps=16, max_completion_length=MAX_COMPLETION_TOKENS, report_to="none")
    trainer = GRPOTrainer(model=AutoModelForCausalLM.from_pretrained(args.model), reward_funcs=[zero_reward],
                          args=config, train_dataset=Dataset.from_list([{"prompt": "x"}] * ROLLOUTS),
                          processing_class=AutoTokenizer.from_pretrained(args.model, padding_side="left"))
    model, length = trainer.model, PROMPT_TOKENS + MAX_COMPLETION_TOKENS
    print(f"{length} tokens per rollout", flush=True)
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        model.to(torch.bfloat16)  # as TRL does before generating
        ids = torch.randint(0, model.config.vocab_size, (ROLLOUTS, length), device=model.device)
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
    del ids
    report(f"generation, {ROLLOUTS} rollouts")

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=config.gradient_checkpointing_kwargs)  # as Trainer.train does
    ids =torch.randint(0, model.config.vocab_size, (1, length), device=model.device)
    logps, _, _ = trainer._get_per_token_logps_and_entropies(model, ids, torch.ones_like(ids), MAX_COMPLETION_TOKENS,
                                                             compute_entropy=True)
    logps.mean().backward()
    optimizer = trainer.create_optimizer()
    optimizer.step()
    report("loss, 1 rollout")
    print("fits")

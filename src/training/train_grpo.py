"""GRPO of the tool student on WebShop: each rollout is a whole episode through the search and click tools,
scored by WebShop's reward.

python -m src.training.train_grpo checkpoints/<sft run>/checkpoint-<step> [--max-steps N] [--learning-rate LR] [--goals-per-step G] [--beta B]
"""
import src.pyserini_offline  # noqa: F401  before anything imports pyserini

import argparse
from pathlib import Path

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from src.agents.agent_shopper_protocol import MAX_STEPS
from src.agents.prompts import SINGLE_AGENT_TOOL_PROMPT
from src.data.splits import load_splits
from src.training.webshop_env import MAX_COMPLETION_TOKENS, WebShopEnv

CHECKPOINT_DIR = Path(__file__).parents[2] / "checkpoints"
FIRST_TRAIN_GOAL = 600  # train goals 0-599 made the SFT data


def multi_call_replies(completions, log_metric, **_) -> list[float]:
    """Not a reward (weight 0): logs how many replies call more than one tool. Eval runs only the first call."""
    counts = [sum(len(m.get("tool_calls") or []) > 1 for m in c if m["role"] == "assistant") for c in completions]
    log_metric("multi_call_replies", float(sum(counts)))
    return [0.0] * len(completions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="the SFT checkpoint to start from")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many updates, for a smoke test")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--goals-per-step", type=int, default=2, help="goals per update, 8 rollouts each")
    parser.add_argument("--beta", type=float, default=0.0, help="KL penalty toward the starting model; 0 skips the reference model")
    args = parser.parse_args()
    # The first run used the defaults and kept the plain name
    run_name = f"{Path(args.model).parent.name}-grpo"
    run_name += f"-lr{args.learning_rate:g}" if args.learning_rate != 1e-6 else ""
    run_name += f"-g{args.goals_per_step}" if args.goals_per_step != 2 else ""
    run_name += f"-beta{args.beta:g}" if args.beta else ""

    # The user message is filled in by WebShopEnv.reset: the request and the first page, as ToolShopper sends them
    prompt = [{"role": "system", "content": SINGLE_AGENT_TOOL_PROMPT.strip()}, {"role": "user", "content": ""}]
    goals = Dataset.from_list([{"prompt": prompt, "goal_idx": row["idx"]} for row in load_splits(split="train")[FIRST_TRAIN_GOAL:]])

    config = GRPOConfig(
        output_dir=str(CHECKPOINT_DIR / run_name),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        beta=args.beta,
        num_generations=8,                       # rollouts per goal, compared with each other
        per_device_train_batch_size=1,           # one rollout at a time: a 40 GB A100 ran out of memory with 2
        gradient_accumulation_steps=8 * args.goals_per_step,  # all rollouts of the step's goals per update
        generation_batch_size=8,                 # one goal's 8 rollouts per round; 16 ran out of memory with the 2B model
        max_completion_length=MAX_COMPLETION_TOKENS,  # WebShopEnv ends an episode by passing it
        max_tool_calling_iterations=MAX_STEPS,
        chat_template_kwargs={"enable_thinking": False},
        top_p=0.95, top_k=20,                    # Ollama's sampling for the student (temperature 1 is the default)
        reward_weights=[0.0],                    # multi_call_replies; WebShopEnv's reward is added with weight 1
        logging_steps=1,
        log_completions=True, num_completions_to_print=2,  # to see how episodes end
        save_steps=25,
        save_only_model=True,
    )
    trainer = GRPOTrainer(
        model=AutoModelForCausalLM.from_pretrained(args.model),
        reward_funcs=[multi_call_replies],
        args=config,
        train_dataset=goals,
        processing_class=AutoTokenizer.from_pretrained(args.model, padding_side="left"),
        environment_factory=WebShopEnv,
    )
    trainer.train()
    trainer.save_model()
    print(f"saved to {config.output_dir}")

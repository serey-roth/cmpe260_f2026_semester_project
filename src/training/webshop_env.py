"""WebShop as a TRL GRPO environment: one episode per instance, acted on through the search and click tools.

The pages and notes are the ones ToolShopper sends, so the policy trains on the conversation it sees at inference.
"""
import itertools

from webshop_minimal import WebAgentTextEnv

from src.agents.agent_shopper_protocol import MAX_STEPS
from src.agents.tool_shopper import INVALID_NOTE, page_text
from src.data.search_index import INDEX_DIR
from src.data.splits import DATA_DIR, SEED
from src.environment.env import build_env, is_valid_action

MAX_COMPLETION_TOKENS = 16384  # GRPOConfig.max_completion_length: all turns and tool results of an episode
# TRL ends a rollout only at a reply without a tool call, which the student never makes: its SFT episodes end with the
# buy call. A tool result that would pass max_completion_length also ends it: TRL drops the result and keeps the rollout
# as it was. So the end of the episode returns this, and the rollout ends with the last action, as at inference.
END_OF_EPISODE = " end" * (MAX_COMPLETION_TOKENS + 1)  # one token per " end"

_first_env: WebAgentTextEnv | None = None  # loads the catalog once; the other instances share its server
_instance_ids = itertools.count()


class WebShopEnv:
    def __init__(self):
        global _first_env
        if _first_env is None:
            _first_env = build_env(data_dir=DATA_DIR, seed=SEED, index_dir=INDEX_DIR / "index")
        # Own session prefix: the rollouts of one goal would otherwise share the goal's session on the server
        self.env = WebAgentTextEnv(observation_mode="text_rich", human_goals=True, server=_first_env.server,
                                   session_prefix=f"{next(_instance_ids)}_")

    def reset(self, goal_idx: int, **_) -> str:
        self.env.reset(session=goal_idx)
        self.steps, self.reward, self.done = 0, 0.0, False
        page = page_text(self.env.observation, self.env.get_available_actions(), MAX_STEPS)
        return f"User request: {self.env.instruction_text}\n{page}"

    def _act(self, action: str) -> str:
        if self.done or self.steps == MAX_STEPS:
            return END_OF_EPISODE  # a second call in the reply that bought
        valid = is_valid_action(action, self.env.get_available_actions())
        observation, self.reward, self.done, _ = self.env.step(action)  # the env ignores an action not on the page
        self.steps += 1
        if self.done or self.steps == MAX_STEPS:
            return END_OF_EPISODE
        page = page_text(observation, self.env.get_available_actions(), MAX_STEPS - self.steps)
        return page if valid else INVALID_NOTE + page

    def search(self, reasoning: str, keywords: str) -> str:
        """Search the shop for products. Works on a page with a search bar.

        Args:
            reasoning: Why this action, at most 3 short sentences.
            keywords: What to search for.
        """
        return self._act(f"search[{keywords}]")

    def click(self, reasoning: str, value: str) -> str:
        """Click a product ID, option, button or link on the current page.

        Args:
            reasoning: Why this action, at most 3 short sentences.
            value: Exactly one of the click values listed for the current page.
        """
        return self._act(f"click[{value}]")

    def get_reward(self) -> float:
        return float(self.reward) if self.done else 0.0  # WebShop's reward for the purchase; 0 without one

from pathlib import Path
from typing import Any

import webshop_minimal.env as env_module
from pyserini.search.lucene import LuceneSearcher
from webshop_minimal import WebAgentTextEnv
from webshop_minimal.engine import parse_action

from src.data.configuration import configure_data


def build_env(data_dir: Path, seed: int, index_dir: Path | None = None, **env_kwargs) -> WebAgentTextEnv:
    """Build the WebShop env on the catalog in `data_dir`, searching `index_dir` if given."""
    configure_data(data_dir, seed)
    if index_dir is not None:
        env_module.init_search_engine = lambda num_products=None: LuceneSearcher(str(index_dir))

    return WebAgentTextEnv(**{"observation_mode": "text_rich", "human_goals": True, **env_kwargs})


def is_valid_action(action: str, available_actions: dict[str, Any]) -> bool:
    name, arg = parse_action(action)
    if arg is None:
        return False
    if name == "search":
        return True  # the env runs a search from any page, with or without a search bar
    return name == "click" and arg.lower() != "search" and arg.lower() in available_actions["clickables"]

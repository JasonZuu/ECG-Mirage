"""Visual prompt tuning method plugged into the shared training runtime."""

from .adapter import ScenePromptAdapter, initialize_adapter
from .method import VisualPromptModel, installed_visual_prompt_hook

__all__ = [
    "ScenePromptAdapter",
    "VisualPromptModel",
    "initialize_adapter",
    "installed_visual_prompt_hook",
]

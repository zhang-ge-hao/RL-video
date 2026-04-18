import sys
from dataclasses import dataclass
from pathlib import Path


APP_NAME = "RL Stick Walker Demo"


def default_checkpoint_dir() -> Path:
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        app_support_dir = Path.home() / "Library" / "Application Support" / APP_NAME
        return app_support_dir / "checkpoints"
    return Path("checkpoints")


@dataclass(slots=True)
class DemoConfig:
    seed: int = 7
    total_steps: int | None = None
    rollout_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    update_epochs: int = 8
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    hidden_size: int = 128
    render_fps: int = 60
    episode_length: int = 2400
    checkpoint_interval: int = 4_096
    archive_interval: int = 20_480
    checkpoint_dir: Path = default_checkpoint_dir()
    latest_checkpoint_name: str = "latest.pt"

    @property
    def latest_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / self.latest_checkpoint_name

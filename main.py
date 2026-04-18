from __future__ import annotations

from rl_demo.macos_integration import configure_macos_app
from rl_demo.trainer import DemoTrainer, parse_args


if __name__ == "__main__":
    config = parse_args()
    configure_macos_app(config.checkpoint_dir)
    DemoTrainer(config).train()

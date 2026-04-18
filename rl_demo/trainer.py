from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pygame
import torch
from torch import nn

from rl_demo.config import DemoConfig
from rl_demo.env import StickWalkerEnv
from rl_demo.macos_integration import activate_macos_app
from rl_demo.ppo import ActorCritic, RolloutBatch, compute_gae, iter_minibatches


class DemoTrainer:
    def __init__(self, config: DemoConfig) -> None:
        self.config = config
        self.device = self._select_device()
        self.env = StickWalkerEnv(episode_length=config.episode_length, seed=config.seed)
        self.model = ActorCritic(self.env.observation_size, self.env.action_size, config.hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.global_step = 0
        self.updates = 0
        self.best_return = float("-inf")
        self.observation = self.env.reset()
        self.checkpoint_dir = config.checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._resume_if_available()

    def _select_device(self) -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _resume_if_available(self) -> None:
        latest_path = self.config.latest_checkpoint_path
        if not latest_path.exists():
            return
        try:
            checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(checkpoint["model_state"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            self._move_optimizer_state_to_device()
            self.global_step = int(checkpoint.get("global_step", 0))
            self.updates = int(checkpoint.get("updates", 0))
            self.best_return = float(checkpoint.get("best_return", float("-inf")))
            np.random.set_state(checkpoint["numpy_rng_state"])
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        except Exception as error:
            print(f"Skipping incompatible checkpoint {latest_path}: {error}")

    def _move_optimizer_state_to_device(self) -> None:
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(self.device)

    def _serialized_config(self) -> dict:
        data = asdict(self.config)
        data["checkpoint_dir"] = str(self.config.checkpoint_dir)
        return data

    def save_checkpoint(self) -> None:
        checkpoint = {
            "config": self._serialized_config(),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "updates": self.updates,
            "best_return": self.best_return,
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        torch.save(checkpoint, self.config.latest_checkpoint_path)
        if self.global_step % self.config.archive_interval == 0:
            archive = self.checkpoint_dir / f"step_{self.global_step:07d}.pt"
            torch.save(checkpoint, archive)

    def collect_rollout(self, screen: pygame.Surface, clock: pygame.time.Clock) -> RolloutBatch:
        observations = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []

        for _ in range(self.config.rollout_steps):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt

            obs_tensor = torch.tensor(self.observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action_tensor, log_prob_tensor, value_tensor = self.model.act(obs_tensor)
            action = action_tensor.squeeze(0).cpu().numpy()
            result = self.env.step(action)

            observations.append(self.observation.copy())
            actions.append(action.copy())
            log_probs.append(float(log_prob_tensor.item()))
            rewards.append(result.reward)
            dones.append(float(result.terminated or result.truncated))
            values.append(float(value_tensor.item()))

            self.global_step += 1
            stats = {
                "global_step": self.global_step,
                "episode_index": result.info["episode_index"],
                "episode_return": result.info["episode_return"],
                "phase": result.info.get("phase", "stand"),
                "checkpoint_interval": self.config.checkpoint_interval,
            }
            self.env.draw(screen, stats)
            pygame.display.flip()
            clock.tick(self.config.render_fps)

            if result.terminated or result.truncated:
                self.best_return = max(self.best_return, result.info["episode_return"])
                self.observation = self.env.reset()
            else:
                self.observation = result.observation

            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()

            if self.config.total_steps is not None and self.global_step >= self.config.total_steps:
                break

        next_obs = torch.tensor(self.observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            next_value = float(self.model.get_value(next_obs).item())

        reward_array = np.asarray(rewards, dtype=np.float32)
        done_array = np.asarray(dones, dtype=np.float32)
        value_array = np.asarray(values, dtype=np.float32)
        advantages, returns = compute_gae(
            reward_array,
            done_array,
            value_array,
            next_value,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return RolloutBatch(
            observations=torch.tensor(np.asarray(observations), dtype=torch.float32, device=self.device),
            actions=torch.tensor(np.asarray(actions), dtype=torch.float32, device=self.device),
            log_probs=torch.tensor(np.asarray(log_probs), dtype=torch.float32, device=self.device),
            advantages=torch.tensor(advantages, dtype=torch.float32, device=self.device),
            returns=torch.tensor(returns, dtype=torch.float32, device=self.device),
            values=torch.tensor(value_array, dtype=torch.float32, device=self.device),
        )

    def update(self, batch: RolloutBatch) -> None:
        for _ in range(self.config.update_epochs):
            for minibatch in iter_minibatches(batch, self.config.minibatch_size):
                new_log_prob, entropy, new_values = self.model.evaluate_actions(minibatch.observations, minibatch.actions)
                log_ratio = new_log_prob - minibatch.log_probs
                ratio = log_ratio.exp()
                unclipped = ratio * minibatch.advantages
                clipped = torch.clamp(ratio, 1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef) * minibatch.advantages
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_loss = 0.5 * torch.max(
                    (new_values - minibatch.returns) ** 2,
                    (minibatch.values + torch.clamp(new_values - minibatch.values, -self.config.clip_coef, self.config.clip_coef) - minibatch.returns) ** 2,
                ).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
        self.updates += 1

    def train(self) -> None:
        pygame.init()
        pygame.display.set_caption("RL Stick Walker Demo")
        screen = pygame.display.set_mode((960, 640))
        activate_macos_app()
        clock = pygame.time.Clock()

        try:
            while self.config.total_steps is None or self.global_step < self.config.total_steps:
                batch = self.collect_rollout(screen, clock)
                if batch.observations.shape[0] == 0:
                    break
                self.update(batch)
        except KeyboardInterrupt:
            pass
        finally:
            self.save_checkpoint()
            pygame.quit()


def parse_args() -> DemoConfig:
    parser = argparse.ArgumentParser(description="Train a stick walker PPO demo with live playback.")
    parser.add_argument("--total-steps", type=int, default=None, help="Stop after this many training steps. Default is unlimited.")
    parser.add_argument("--checkpoint-interval", type=int, default=4_096, help="Save the latest checkpoint every N steps.")
    parser.add_argument("--render-fps", type=int, default=60, help="Limit playback speed to this FPS.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    args = parser.parse_args()
    return DemoConfig(
        total_steps=args.total_steps,
        checkpoint_interval=args.checkpoint_interval,
        render_fps=args.render_fps,
        seed=args.seed,
    )


def main() -> None:
    config = parse_args()
    trainer = DemoTrainer(config)
    trainer.train()

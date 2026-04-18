from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_size: int, hidden_size: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.policy_mean = nn.Linear(hidden_size, action_size)
        self.value_head = nn.Linear(hidden_size, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), -0.35))

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.backbone(observations)
        mean = self.policy_mean(hidden)
        value = self.value_head(hidden).squeeze(-1)
        log_std = self.log_std.expand_as(mean)
        return mean, log_std, value

    def act(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, value = self.forward(observations)
        distribution = Normal(mean, log_std.exp())
        actions = distribution.rsample()
        log_prob = distribution.log_prob(actions).sum(dim=-1)
        squashed_actions = torch.tanh(actions)
        return squashed_actions, log_prob, value

    def evaluate_actions(self, observations: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, values = self.forward(observations)
        clipped = torch.clamp(actions, -0.999, 0.999)
        raw_actions = torch.atanh(clipped)
        distribution = Normal(mean, log_std.exp())
        log_prob = distribution.log_prob(raw_actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy, values

    def get_value(self, observations: torch.Tensor) -> torch.Tensor:
        _, _, values = self.forward(observations)
        return values


@dataclass(slots=True)
class RolloutBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor


def compute_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros_like(rewards)
    last_advantage = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        if index == len(rewards) - 1:
            next_non_terminal = 1.0 - dones[index]
            next_values = next_value
        else:
            next_non_terminal = 1.0 - dones[index + 1]
            next_values = values[index + 1]
        delta = rewards[index] + gamma * next_values * next_non_terminal - values[index]
        last_advantage = delta + gamma * gae_lambda * next_non_terminal * last_advantage
        advantages[index] = last_advantage
    returns = advantages + values
    return advantages, returns


def iter_minibatches(batch: RolloutBatch, minibatch_size: int) -> list[RolloutBatch]:
    batch_size = batch.observations.shape[0]
    indices = np.arange(batch_size)
    np.random.shuffle(indices)
    minibatches: list[RolloutBatch] = []
    for start in range(0, batch_size, minibatch_size):
        current = indices[start : start + minibatch_size]
        minibatches.append(
            RolloutBatch(
                observations=batch.observations[current],
                actions=batch.actions[current],
                log_probs=batch.log_probs[current],
                advantages=batch.advantages[current],
                returns=batch.returns[current],
                values=batch.values[current],
            )
        )
    return minibatches

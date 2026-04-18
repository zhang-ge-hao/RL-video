from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
import pygame
import pymunk


@dataclass(slots=True)
class StepResult:
    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict


class StickWalkerEnv:
    observation_size = 17
    action_size = 5
    ground_y = 0.0
    render_scale = 3.0

    def __init__(self, episode_length: int = 720, seed: int = 7) -> None:
        self.episode_length = episode_length
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.step_count = 0
        self.episode_return = 0.0
        self.episode_index = 0
        self.x = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.height = 0.0
        self.torso_angle = 0.0
        self.torso_ang_vel = 0.0
        self.left_hip_angle = 0.0
        self.right_hip_angle = 0.0
        self.left_knee_angle = 0.0
        self.right_knee_angle = 0.0
        self.left_hip_vel = 0.0
        self.right_hip_vel = 0.0
        self.left_knee_vel = 0.0
        self.right_knee_vel = 0.0
        self.left_foot_angle = 0.0
        self.right_foot_angle = 0.0
        self.left_contact = 0.0
        self.right_contact = 0.0
        self._last_contact_pattern = (0.0, 0.0)
        self._font: pygame.font.Font | None = None
        self._small_font: pygame.font.Font | None = None
        self._dt = 1.0 / 60.0
        self._physics_steps = 5
        self._filter = pymunk.ShapeFilter(group=1)

        self._torso_half_length = 28.0
        self._torso_radius = 6.0
        self._head_radius = 11.0
        self._hip_y = -15.0
        self._hip_width = 16.0
        self._shoulder_y = 14.0
        self._shoulder_width = 24.0

        self._upper_leg_top = 12.0
        self._upper_leg_bottom = -16.0
        self._lower_leg_top = 11.0
        self._lower_leg_bottom = -15.0
        self._upper_arm_top = 8.0
        self._upper_arm_bottom = -10.0
        self._lower_arm_top = 7.0
        self._lower_arm_bottom = -9.0
        self._foot_size = (20.0, 6.0)
        self._foot_ankle_local = (-4.0, 2.0)

        self._torso_torque_scale = 32000.0
        self._hip_motor_speed = 4.8
        self._knee_motor_speed = 5.4
        self._units_per_meter = 100.0
        self._stand_phase_seconds = 1.5
        self._stable_counter = 0
        self._walk_phase = False
        self._episode_start_x = 0.0
        self._standing_head_height = 1.0
        self._visual_scroll_x = 0.0
        self._build_world()

    def reset(self) -> np.ndarray:
        self._build_world()
        self.step_count = 0
        self.episode_return = 0.0
        self.episode_index += 1

        torso_angle = float(self.rng.normal(0.0, 0.03))
        self.torso_body.position = (0.0, 146.0 + float(self.rng.normal(0.0, 1.5)))
        self.torso_body.velocity = (0.0, 0.0)
        self.torso_body.angle = torso_angle
        self.torso_body.angular_velocity = 0.0

        left_hip_world = self.torso_body.local_to_world((-self._hip_width / 2, self._hip_y))
        right_hip_world = self.torso_body.local_to_world((self._hip_width / 2, self._hip_y))
        left_shoulder_world = self.torso_body.local_to_world((-self._shoulder_width / 2, self._shoulder_y))
        right_shoulder_world = self.torso_body.local_to_world((self._shoulder_width / 2, self._shoulder_y))

        self._place_body(
            self.left_upper_leg_body,
            left_hip_world,
            (0.0, self._upper_leg_top),
            torso_angle + float(self.rng.normal(0.18, 0.04)),
        )
        self._place_body(
            self.right_upper_leg_body,
            right_hip_world,
            (0.0, self._upper_leg_top),
            torso_angle + float(self.rng.normal(-0.18, 0.04)),
        )

        left_knee_world = self.left_upper_leg_body.local_to_world((0.0, self._upper_leg_bottom))
        right_knee_world = self.right_upper_leg_body.local_to_world((0.0, self._upper_leg_bottom))
        self._place_body(
            self.left_lower_leg_body,
            left_knee_world,
            (0.0, self._lower_leg_top),
            self.left_upper_leg_body.angle + 0.25,
        )
        self._place_body(
            self.right_lower_leg_body,
            right_knee_world,
            (0.0, self._lower_leg_top),
            self.right_upper_leg_body.angle - 0.25,
        )

        left_ankle_world = self.left_lower_leg_body.local_to_world((0.0, self._lower_leg_bottom))
        right_ankle_world = self.right_lower_leg_body.local_to_world((0.0, self._lower_leg_bottom))
        self._place_body(self.left_foot_body, left_ankle_world, self._foot_ankle_local, 0.02)
        self._place_body(self.right_foot_body, right_ankle_world, self._foot_ankle_local, -0.02)

        self._place_body(
            self.left_upper_arm_body,
            left_shoulder_world,
            (0.0, self._upper_arm_top),
            torso_angle + float(self.rng.normal(0.32, 0.05)),
        )
        self._place_body(
            self.right_upper_arm_body,
            right_shoulder_world,
            (0.0, self._upper_arm_top),
            torso_angle + float(self.rng.normal(-0.32, 0.05)),
        )

        left_elbow_world = self.left_upper_arm_body.local_to_world((0.0, self._upper_arm_bottom))
        right_elbow_world = self.right_upper_arm_body.local_to_world((0.0, self._upper_arm_bottom))
        self._place_body(self.left_lower_arm_body, left_elbow_world, (0.0, self._lower_arm_top), self.left_upper_arm_body.angle + 0.18)
        self._place_body(self.right_lower_arm_body, right_elbow_world, (0.0, self._lower_arm_top), self.right_upper_arm_body.angle - 0.18)

        self.left_hip_motor.rate = 0.0
        self.right_hip_motor.rate = 0.0
        self.left_knee_motor.rate = 0.0
        self.right_knee_motor.rate = 0.0

        for _ in range(24):
            self.space.step(self._dt / self._physics_steps)

        self._sync_kinematics()
        self._episode_start_x = self.x
        self._standing_head_height = max(self._head_height(), 1e-6)
        self._stable_counter = 0
        self._walk_phase = False
        self._visual_scroll_x = self.x
        self._last_contact_pattern = (self.left_contact, self.right_contact)
        return self._get_observation()

    def step(self, action: np.ndarray) -> StepResult:
        action = np.clip(action.astype(np.float32), -1.0, 1.0)
        self.step_count += 1

        previous_x = float(self.torso_body.position.x)

        self.torso_body.torque += float(action[0]) * self._torso_torque_scale
        self.left_hip_motor.rate = float(-action[1] * self._hip_motor_speed)
        self.right_hip_motor.rate = float(-action[2] * self._hip_motor_speed)
        self.left_knee_motor.rate = float(action[3] * self._knee_motor_speed)
        self.right_knee_motor.rate = float(action[4] * self._knee_motor_speed)

        self.left_shoulder_spring.rest_angle = 0.26 + 0.45 * self.right_hip_angle
        self.right_shoulder_spring.rest_angle = -0.26 + 0.45 * self.left_hip_angle
        self.left_elbow_spring.rest_angle = 0.22 + 0.12 * max(self.left_hip_angle, 0.0)
        self.right_elbow_spring.rest_angle = -0.22 + 0.12 * min(self.right_hip_angle, 0.0)
        self.left_ankle_spring.rest_angle = -0.08 - 0.15 * self.left_knee_angle
        self.right_ankle_spring.rest_angle = 0.08 - 0.15 * self.right_knee_angle

        for _ in range(self._physics_steps):
            self.space.step(self._dt / self._physics_steps)

        self._sync_kinematics()

        head_height = self._head_height()
        stable_now = (
            self.height > 1.0
            and head_height > 0.92 * self._standing_head_height
            and abs(self.torso_angle) < 0.18
            and abs(self.torso_ang_vel) < 1.4
            and (self.left_contact or self.right_contact)
        )
        required_stable_steps = int(self._stand_phase_seconds / self._dt)
        if stable_now:
            self._stable_counter += 1
        elif not self._walk_phase:
            self._stable_counter = max(0, self._stable_counter - 2)

        if not self._walk_phase and self._stable_counter >= required_stable_steps:
            self._walk_phase = True

        progress = (self.torso_body.position.x - previous_x) / 26.0
        contact_pattern = (self.left_contact, self.right_contact)
        step_bonus = 0.04 if contact_pattern != self._last_contact_pattern and sum(contact_pattern) == 1.0 else 0.0
        self._last_contact_pattern = contact_pattern

        upright_bonus = 0.09 * max(np.cos(self.torso_angle), 0.0)
        alive_bonus = 0.03
        height_bonus = 0.03 * max(self.height - 1.0, 0.0)
        posture_penalty = 0.15 * abs(self.torso_angle)
        knee_penalty = 0.01 * (abs(self.left_knee_angle - 0.45) + abs(self.right_knee_angle - 0.45))
        hip_penalty = 0.006 * (abs(self.left_hip_angle) + abs(self.right_hip_angle))
        control_penalty = 0.005 * float(np.square(action).sum())
        drag_penalty = 0.025 if self.left_contact and self.right_contact and abs(self.vx) < 4.0 else 0.0
        head_ratio = min(head_height / self._standing_head_height, 1.4)
        support_bonus = 0.06 if self.left_contact or self.right_contact else 0.0
        balance_reward = 0.22 * max(np.cos(self.torso_angle), 0.0) + 0.14 * head_ratio + support_bonus
        stillness_penalty = 0.02 * min(abs(self.vx) / 10.0, 1.5)
        stable_progress_bonus = 0.10 * max(progress, 0.0)

        if self._walk_phase:
            reward = float(
                1.15 * progress
                + 0.10 * step_bonus
                + upright_bonus
                + height_bonus
                + alive_bonus
                - posture_penalty
                - knee_penalty
                - hip_penalty
                - control_penalty
                - drag_penalty
            )
        else:
            reward = float(
                balance_reward
                + alive_bonus
                + stable_progress_bonus
                - 0.65 * posture_penalty
                - 0.45 * knee_penalty
                - 0.35 * hip_penalty
                - 0.60 * control_penalty
                - stillness_penalty
            )

        self.episode_return += reward
        stalled_for_30_seconds = self.step_count >= int(30.0 / self._dt) and (self.x - self._episode_start_x) < 2.0 * self._units_per_meter
        terminated = head_height < 0.5 * self._standing_head_height or stalled_for_30_seconds
        truncated = self.step_count >= self.episode_length
        info = {
            "x": self.x,
            "vx": self.vx,
            "height": self.height,
            "episode_return": self.episode_return,
            "episode_index": self.episode_index,
            "phase": "walk" if self._walk_phase else "stand",
        }
        return StepResult(self._get_observation(), reward, terminated, truncated, info)

    def _build_world(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, -980.0)
        self.space.damping = 0.992
        self.space.iterations = 40

        self.ground = pymunk.Segment(self.space.static_body, (-10000.0, self.ground_y), (10000.0, self.ground_y), 4.0)
        self.ground.friction = 2.4
        self.ground.elasticity = 0.0
        self.space.add(self.ground)

        self.torso_body, self.torso_shape = self._make_segment_body(
            mass=9.2,
            start=(0.0, -self._torso_half_length),
            end=(0.0, self._torso_half_length),
            radius=self._torso_radius,
            friction=0.9,
        )

        self.left_upper_leg_body, self.left_upper_leg_shape = self._make_segment_body(
            mass=3.2,
            start=(0.0, self._upper_leg_top),
            end=(0.0, self._upper_leg_bottom),
            radius=4.5,
            friction=1.1,
        )
        self.right_upper_leg_body, self.right_upper_leg_shape = self._make_segment_body(
            mass=3.2,
            start=(0.0, self._upper_leg_top),
            end=(0.0, self._upper_leg_bottom),
            radius=4.5,
            friction=1.1,
        )
        self.left_lower_leg_body, self.left_lower_leg_shape = self._make_segment_body(
            mass=2.5,
            start=(0.0, self._lower_leg_top),
            end=(0.0, self._lower_leg_bottom),
            radius=4.0,
            friction=1.2,
        )
        self.right_lower_leg_body, self.right_lower_leg_shape = self._make_segment_body(
            mass=2.5,
            start=(0.0, self._lower_leg_top),
            end=(0.0, self._lower_leg_bottom),
            radius=4.0,
            friction=1.2,
        )

        self.left_upper_arm_body, self.left_upper_arm_shape = self._make_segment_body(
            mass=1.5,
            start=(0.0, self._upper_arm_top),
            end=(0.0, self._upper_arm_bottom),
            radius=3.4,
            friction=0.8,
        )
        self.right_upper_arm_body, self.right_upper_arm_shape = self._make_segment_body(
            mass=1.5,
            start=(0.0, self._upper_arm_top),
            end=(0.0, self._upper_arm_bottom),
            radius=3.4,
            friction=0.8,
        )
        self.left_lower_arm_body, self.left_lower_arm_shape = self._make_segment_body(
            mass=1.1,
            start=(0.0, self._lower_arm_top),
            end=(0.0, self._lower_arm_bottom),
            radius=3.0,
            friction=0.8,
        )
        self.right_lower_arm_body, self.right_lower_arm_shape = self._make_segment_body(
            mass=1.1,
            start=(0.0, self._lower_arm_top),
            end=(0.0, self._lower_arm_bottom),
            radius=3.0,
            friction=0.8,
        )

        self.left_foot_body, self.left_foot_shape = self._make_box_body(mass=1.2, size=self._foot_size, friction=2.8)
        self.right_foot_body, self.right_foot_shape = self._make_box_body(mass=1.2, size=self._foot_size, friction=2.8)

        self.space.add(
            self.torso_body,
            self.torso_shape,
            self.left_upper_leg_body,
            self.left_upper_leg_shape,
            self.right_upper_leg_body,
            self.right_upper_leg_shape,
            self.left_lower_leg_body,
            self.left_lower_leg_shape,
            self.right_lower_leg_body,
            self.right_lower_leg_shape,
            self.left_upper_arm_body,
            self.left_upper_arm_shape,
            self.right_upper_arm_body,
            self.right_upper_arm_shape,
            self.left_lower_arm_body,
            self.left_lower_arm_shape,
            self.right_lower_arm_body,
            self.right_lower_arm_shape,
            self.left_foot_body,
            self.left_foot_shape,
            self.right_foot_body,
            self.right_foot_shape,
        )

        left_hip = (-self._hip_width / 2, self._hip_y)
        right_hip = (self._hip_width / 2, self._hip_y)
        left_shoulder = (-self._shoulder_width / 2, self._shoulder_y)
        right_shoulder = (self._shoulder_width / 2, self._shoulder_y)

        self.left_hip_joint = pymunk.PivotJoint(self.torso_body, self.left_upper_leg_body, left_hip, (0.0, self._upper_leg_top))
        self.right_hip_joint = pymunk.PivotJoint(self.torso_body, self.right_upper_leg_body, right_hip, (0.0, self._upper_leg_top))
        self.left_hip_limit = pymunk.RotaryLimitJoint(self.torso_body, self.left_upper_leg_body, -0.9, 0.9)
        self.right_hip_limit = pymunk.RotaryLimitJoint(self.torso_body, self.right_upper_leg_body, -0.9, 0.9)
        self.left_hip_spring = pymunk.DampedRotarySpring(self.torso_body, self.left_upper_leg_body, 0.0, 160000.0, 7000.0)
        self.right_hip_spring = pymunk.DampedRotarySpring(self.torso_body, self.right_upper_leg_body, 0.0, 160000.0, 7000.0)
        self.left_hip_motor = pymunk.SimpleMotor(self.torso_body, self.left_upper_leg_body, 0.0)
        self.right_hip_motor = pymunk.SimpleMotor(self.torso_body, self.right_upper_leg_body, 0.0)
        self.left_hip_motor.max_force = 150000.0
        self.right_hip_motor.max_force = 150000.0

        self.left_knee_joint = pymunk.PivotJoint(
            self.left_upper_leg_body,
            self.left_lower_leg_body,
            (0.0, self._upper_leg_bottom),
            (0.0, self._lower_leg_top),
        )
        self.right_knee_joint = pymunk.PivotJoint(
            self.right_upper_leg_body,
            self.right_lower_leg_body,
            (0.0, self._upper_leg_bottom),
            (0.0, self._lower_leg_top),
        )
        self.left_knee_limit = pymunk.RotaryLimitJoint(self.left_upper_leg_body, self.left_lower_leg_body, -0.05, 1.25)
        self.right_knee_limit = pymunk.RotaryLimitJoint(self.right_upper_leg_body, self.right_lower_leg_body, -1.25, 0.05)
        self.left_knee_spring = pymunk.DampedRotarySpring(self.left_upper_leg_body, self.left_lower_leg_body, 0.42, 130000.0, 6000.0)
        self.right_knee_spring = pymunk.DampedRotarySpring(self.right_upper_leg_body, self.right_lower_leg_body, -0.42, 130000.0, 6000.0)
        self.left_knee_motor = pymunk.SimpleMotor(self.left_upper_leg_body, self.left_lower_leg_body, 0.0)
        self.right_knee_motor = pymunk.SimpleMotor(self.right_upper_leg_body, self.right_lower_leg_body, 0.0)
        self.left_knee_motor.max_force = 120000.0
        self.right_knee_motor.max_force = 120000.0

        self.left_ankle_joint = pymunk.PivotJoint(
            self.left_lower_leg_body,
            self.left_foot_body,
            (0.0, self._lower_leg_bottom),
            self._foot_ankle_local,
        )
        self.right_ankle_joint = pymunk.PivotJoint(
            self.right_lower_leg_body,
            self.right_foot_body,
            (0.0, self._lower_leg_bottom),
            self._foot_ankle_local,
        )
        self.left_ankle_limit = pymunk.RotaryLimitJoint(self.left_lower_leg_body, self.left_foot_body, -0.55, 0.45)
        self.right_ankle_limit = pymunk.RotaryLimitJoint(self.right_lower_leg_body, self.right_foot_body, -0.55, 0.45)
        self.left_ankle_spring = pymunk.DampedRotarySpring(self.left_lower_leg_body, self.left_foot_body, -0.05, 60000.0, 3500.0)
        self.right_ankle_spring = pymunk.DampedRotarySpring(self.right_lower_leg_body, self.right_foot_body, 0.05, 60000.0, 3500.0)

        self.left_shoulder_joint = pymunk.PivotJoint(self.torso_body, self.left_upper_arm_body, left_shoulder, (0.0, self._upper_arm_top))
        self.right_shoulder_joint = pymunk.PivotJoint(self.torso_body, self.right_upper_arm_body, right_shoulder, (0.0, self._upper_arm_top))
        self.left_shoulder_limit = pymunk.RotaryLimitJoint(self.torso_body, self.left_upper_arm_body, -1.2, 1.2)
        self.right_shoulder_limit = pymunk.RotaryLimitJoint(self.torso_body, self.right_upper_arm_body, -1.2, 1.2)
        self.left_shoulder_spring = pymunk.DampedRotarySpring(self.torso_body, self.left_upper_arm_body, 0.22, 24000.0, 1800.0)
        self.right_shoulder_spring = pymunk.DampedRotarySpring(self.torso_body, self.right_upper_arm_body, -0.22, 24000.0, 1800.0)

        self.left_elbow_joint = pymunk.PivotJoint(
            self.left_upper_arm_body,
            self.left_lower_arm_body,
            (0.0, self._upper_arm_bottom),
            (0.0, self._lower_arm_top),
        )
        self.right_elbow_joint = pymunk.PivotJoint(
            self.right_upper_arm_body,
            self.right_lower_arm_body,
            (0.0, self._upper_arm_bottom),
            (0.0, self._lower_arm_top),
        )
        self.left_elbow_limit = pymunk.RotaryLimitJoint(self.left_upper_arm_body, self.left_lower_arm_body, -0.2, 1.2)
        self.right_elbow_limit = pymunk.RotaryLimitJoint(self.right_upper_arm_body, self.right_lower_arm_body, -1.2, 0.2)
        self.left_elbow_spring = pymunk.DampedRotarySpring(self.left_upper_arm_body, self.left_lower_arm_body, 0.2, 12000.0, 900.0)
        self.right_elbow_spring = pymunk.DampedRotarySpring(self.right_upper_arm_body, self.right_lower_arm_body, -0.2, 12000.0, 900.0)

        self.space.add(
            self.left_hip_joint,
            self.right_hip_joint,
            self.left_hip_limit,
            self.right_hip_limit,
            self.left_hip_spring,
            self.right_hip_spring,
            self.left_hip_motor,
            self.right_hip_motor,
            self.left_knee_joint,
            self.right_knee_joint,
            self.left_knee_limit,
            self.right_knee_limit,
            self.left_knee_spring,
            self.right_knee_spring,
            self.left_knee_motor,
            self.right_knee_motor,
            self.left_ankle_joint,
            self.right_ankle_joint,
            self.left_ankle_limit,
            self.right_ankle_limit,
            self.left_ankle_spring,
            self.right_ankle_spring,
            self.left_shoulder_joint,
            self.right_shoulder_joint,
            self.left_shoulder_limit,
            self.right_shoulder_limit,
            self.left_shoulder_spring,
            self.right_shoulder_spring,
            self.left_elbow_joint,
            self.right_elbow_joint,
            self.left_elbow_limit,
            self.right_elbow_limit,
            self.left_elbow_spring,
            self.right_elbow_spring,
        )

    def _make_segment_body(
        self,
        mass: float,
        start: tuple[float, float],
        end: tuple[float, float],
        radius: float,
        friction: float,
    ) -> tuple[pymunk.Body, pymunk.Segment]:
        moment = pymunk.moment_for_segment(mass, start, end, radius)
        body = pymunk.Body(mass, moment)
        shape = pymunk.Segment(body, start, end, radius)
        shape.friction = friction
        shape.elasticity = 0.0
        shape.filter = self._filter
        return body, shape

    def _make_box_body(self, mass: float, size: tuple[float, float], friction: float) -> tuple[pymunk.Body, pymunk.Poly]:
        moment = pymunk.moment_for_box(mass, size)
        body = pymunk.Body(mass, moment)
        shape = pymunk.Poly.create_box(body, size=size)
        shape.friction = friction
        shape.elasticity = 0.0
        shape.filter = self._filter
        return body, shape

    def _place_body(
        self,
        body: pymunk.Body,
        world_anchor: tuple[float, float] | pymunk.Vec2d,
        local_anchor: tuple[float, float],
        angle: float,
    ) -> None:
        anchor = pymunk.Vec2d(*world_anchor) if not isinstance(world_anchor, pymunk.Vec2d) else world_anchor
        local = pymunk.Vec2d(*local_anchor).rotated(angle)
        body.angle = angle
        body.position = anchor - local
        body.velocity = (0.0, 0.0)
        body.angular_velocity = 0.0

    def _wrap_angle(self, angle: float) -> float:
        return ((angle + pi) % (2 * pi)) - pi

    def _relative_angle(self, parent: pymunk.Body, child: pymunk.Body) -> float:
        return self._wrap_angle(child.angle - parent.angle)

    def _relative_velocity(self, parent: pymunk.Body, child: pymunk.Body) -> float:
        return float(child.angular_velocity - parent.angular_velocity)

    def _foot_contact(self, body: pymunk.Body) -> float:
        half_width = self._foot_size[0] / 2
        half_height = self._foot_size[1] / 2
        points = [
            body.local_to_world((-half_width, -half_height)),
            body.local_to_world((half_width, -half_height)),
        ]
        return 1.0 if min(point.y for point in points) <= self.ground_y + 2.5 else 0.0

    def _head_height(self) -> float:
        head_center = self.torso_body.local_to_world((0.0, self._torso_half_length + self._head_radius + 9.0))
        return float((head_center.y - self.ground_y) / 100.0)

    def _sync_kinematics(self) -> None:
        self.x = float(self.torso_body.position.x)
        self.vx = float(self.torso_body.velocity.x)
        self.vy = float(self.torso_body.velocity.y)
        self.height = float((self.torso_body.position.y - self.ground_y) / 100.0)
        self.torso_angle = float(self._wrap_angle(self.torso_body.angle))
        self.torso_ang_vel = float(self.torso_body.angular_velocity)

        self.left_hip_angle = self._relative_angle(self.torso_body, self.left_upper_leg_body)
        self.right_hip_angle = self._relative_angle(self.torso_body, self.right_upper_leg_body)
        self.left_knee_angle = abs(self._relative_angle(self.left_upper_leg_body, self.left_lower_leg_body))
        self.right_knee_angle = abs(self._relative_angle(self.right_upper_leg_body, self.right_lower_leg_body))
        self.left_hip_vel = self._relative_velocity(self.torso_body, self.left_upper_leg_body)
        self.right_hip_vel = self._relative_velocity(self.torso_body, self.right_upper_leg_body)
        self.left_knee_vel = self._relative_velocity(self.left_upper_leg_body, self.left_lower_leg_body)
        self.right_knee_vel = self._relative_velocity(self.right_upper_leg_body, self.right_lower_leg_body)

        self.left_foot_angle = self._wrap_angle(self.left_foot_body.angle)
        self.right_foot_angle = self._wrap_angle(self.right_foot_body.angle)
        self.left_contact = self._foot_contact(self.left_foot_body)
        self.right_contact = self._foot_contact(self.right_foot_body)

        scroll_delta = self.x - self._visual_scroll_x
        self._visual_scroll_x += scroll_delta * 0.16

    def _get_observation(self) -> np.ndarray:
        return np.array(
            [
                self.vx / 260.0,
                self.vy / 260.0,
                self.torso_angle,
                self.torso_ang_vel / 8.0,
                self.height - 1.1,
                self.left_hip_angle / 1.0,
                self.left_hip_vel / 8.0,
                self.right_hip_angle / 1.0,
                self.right_hip_vel / 8.0,
                self.left_knee_angle / 1.3,
                self.left_knee_vel / 8.0,
                self.right_knee_angle / 1.3,
                self.right_knee_vel / 8.0,
                self.left_foot_angle / 0.7,
                self.right_foot_angle / 0.7,
                self.left_contact,
                self.right_contact,
            ],
            dtype=np.float32,
        )

    def _world_to_screen(self, width: int, height: int, camera_x: float, point: pymunk.Vec2d) -> tuple[int, int]:
        ground_screen_y = height - 110
        screen_x = int(width * 0.35 + (point.x - camera_x) * self.render_scale)
        screen_y = int(ground_screen_y - point.y * self.render_scale)
        return screen_x, screen_y

    def _segment_endpoints(
        self,
        width: int,
        height: int,
        camera_x: float,
        body: pymunk.Body,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return (
            self._world_to_screen(width, height, camera_x, body.local_to_world(start)),
            self._world_to_screen(width, height, camera_x, body.local_to_world(end)),
        )

    def _joint_screen(
        self,
        width: int,
        height: int,
        camera_x: float,
        body: pymunk.Body,
        anchor: tuple[float, float],
    ) -> tuple[int, int]:
        return self._world_to_screen(width, height, camera_x, body.local_to_world(anchor))

    def _draw_pixel_city_background(self, surface: pygame.Surface, width: int, road_y: int) -> None:
        sky_top = (10, 18, 44)
        sky_bottom = (50, 70, 122)
        for y_pos in range(road_y):
            blend = y_pos / max(road_y - 1, 1)
            color = (
                int(sky_top[0] + (sky_bottom[0] - sky_top[0]) * blend),
                int(sky_top[1] + (sky_bottom[1] - sky_top[1]) * blend),
                int(sky_top[2] + (sky_bottom[2] - sky_top[2]) * blend),
            )
            pygame.draw.line(surface, color, (0, y_pos), (width, y_pos))

        moon_x = width - 132
        moon_y = 86
        pygame.draw.circle(surface, (255, 226, 150), (moon_x, moon_y), 24)
        pygame.draw.circle(surface, sky_top, (moon_x + 10, moon_y - 8), 17)

        for star_index in range(18):
            star_x = int((star_index * 61 + 35) % (width + 80)) - 40
            star_y = 26 + (star_index * 23) % max(road_y - 180, 60)
            size = 2 if star_index % 3 else 3
            pygame.draw.rect(surface, (255, 243, 185), (star_x, star_y, size, size))

        layers = [
            {
                "base_y": road_y - 210,
                "color": (29, 34, 66),
                "roof": (69, 88, 141),
                "window": (248, 204, 110),
                "heights": [110, 140, 96, 132, 118, 152, 104, 126],
                "widths": [72, 86, 68, 92, 76, 82, 70, 88],
            },
            {
                "base_y": road_y - 148,
                "color": (43, 52, 88),
                "roof": (97, 129, 178),
                "window": (255, 188, 95),
                "heights": [84, 108, 94, 118, 88, 106, 98, 112],
                "widths": [62, 76, 58, 80, 64, 72, 60, 78],
            },
        ]

        for layer in layers:
            x_cursor = -120
            index = 0
            while x_cursor < width + 120:
                building_width = layer["widths"][index % len(layer["widths"])]
                building_height = layer["heights"][index % len(layer["heights"])]
                building_rect = pygame.Rect(x_cursor, layer["base_y"] - building_height, building_width, building_height)
                pygame.draw.rect(surface, layer["color"], building_rect)
                pygame.draw.rect(surface, layer["roof"], (building_rect.x, building_rect.y, building_rect.width, 6))

                for window_x in range(building_rect.x + 8, building_rect.right - 9, 12):
                    for window_y in range(building_rect.y + 12, building_rect.bottom - 10, 15):
                        lit = ((window_x // 12) + (window_y // 15) + index) % 3 != 0
                        if lit:
                            pygame.draw.rect(surface, layer["window"], (window_x, window_y, 6, 8))

                x_cursor += building_width + 16
                index += 1

        sidewalk_y = road_y - 34
        pygame.draw.rect(surface, (58, 62, 78), (0, sidewalk_y, width, 20))
        for curb_x in range(-24, width + 24, 30):
            pygame.draw.rect(surface, (164, 128, 102), (curb_x, sidewalk_y + 16, 18, 4))

        for lamp_x in range(0, width + 220, 220):
            pole_x = lamp_x + 70
            pygame.draw.rect(surface, (30, 36, 48), (pole_x, sidewalk_y - 82, 5, 82))
            pygame.draw.rect(surface, (30, 36, 48), (pole_x - 2, sidewalk_y - 82, 20, 5))
            pygame.draw.circle(surface, (255, 214, 125), (pole_x + 12, sidewalk_y - 74), 7)

    def _draw_pixel_road(self, surface: pygame.Surface, width: int, height: int, scroll_x: float) -> int:
        road_y = height - 104
        pygame.draw.rect(surface, (44, 46, 57), (0, road_y, width, height - road_y))
        pygame.draw.rect(surface, (91, 97, 111), (0, road_y, width, 8))

        lane_offset = int(scroll_x * 0.75) % 170
        lane_y = road_y + 48
        for lane_x in range(-lane_offset, width + 170, 170):
            pygame.draw.rect(surface, (241, 214, 109), (lane_x + 20, lane_y, 96, 6))

        seam_offset = int(scroll_x) % 44
        for seam_x in range(-seam_offset, width + 44, 44):
            pygame.draw.line(surface, (63, 67, 79), (seam_x, road_y + 10), (seam_x + 10, road_y + 32), 2)

        return road_y

    def draw(self, surface: pygame.Surface, stats: dict) -> None:
        width, height = surface.get_size()
        camera_x = self.torso_body.position.x
        scroll_x = self._visual_scroll_x
        road_y = self._draw_pixel_road(surface, width, height, scroll_x)
        self._draw_pixel_city_background(surface, width, road_y)
        road_y = self._draw_pixel_road(surface, width, height, scroll_x)
        torso_bottom = self._joint_screen(width, height, camera_x, self.torso_body, (0.0, self._hip_y))
        torso_top = self._joint_screen(width, height, camera_x, self.torso_body, (0.0, self._torso_half_length))
        neck = self._world_to_screen(width, height, camera_x, self.torso_body.local_to_world((0.0, self._torso_half_length - 6.0)))
        head_center = self._world_to_screen(
            width,
            height,
            camera_x,
            self.torso_body.local_to_world((0.0, self._torso_half_length + self._head_radius + 9.0)),
        )
        pelvis_left = self._world_to_screen(width, height, camera_x, self.torso_body.local_to_world((-self._hip_width / 2, self._hip_y)))
        pelvis_right = self._world_to_screen(width, height, camera_x, self.torso_body.local_to_world((self._hip_width / 2, self._hip_y)))

        left_hip_joint = self._joint_screen(width, height, camera_x, self.torso_body, (-self._hip_width / 2, self._hip_y))
        right_hip_joint = self._joint_screen(width, height, camera_x, self.torso_body, (self._hip_width / 2, self._hip_y))
        left_knee_joint = self._joint_screen(width, height, camera_x, self.left_upper_leg_body, (0.0, self._upper_leg_bottom))
        right_knee_joint = self._joint_screen(width, height, camera_x, self.right_upper_leg_body, (0.0, self._upper_leg_bottom))
        left_ankle_joint = self._joint_screen(width, height, camera_x, self.left_lower_leg_body, (0.0, self._lower_leg_bottom))
        right_ankle_joint = self._joint_screen(width, height, camera_x, self.right_lower_leg_body, (0.0, self._lower_leg_bottom))

        left_upper_leg_top = left_hip_joint
        left_upper_leg_bottom = left_knee_joint
        left_lower_leg_top = left_knee_joint
        left_lower_leg_bottom = left_ankle_joint
        right_upper_leg_top = right_hip_joint
        right_upper_leg_bottom = right_knee_joint
        right_lower_leg_top = right_knee_joint
        right_lower_leg_bottom = right_ankle_joint

        left_shoulder_joint = self._joint_screen(width, height, camera_x, self.torso_body, (-self._shoulder_width / 2, self._shoulder_y))
        right_shoulder_joint = self._joint_screen(width, height, camera_x, self.torso_body, (self._shoulder_width / 2, self._shoulder_y))
        left_elbow_joint = self._joint_screen(width, height, camera_x, self.left_upper_arm_body, (0.0, self._upper_arm_bottom))
        right_elbow_joint = self._joint_screen(width, height, camera_x, self.right_upper_arm_body, (0.0, self._upper_arm_bottom))
        left_hand_joint = self._joint_screen(width, height, camera_x, self.left_lower_arm_body, (0.0, self._lower_arm_bottom))
        right_hand_joint = self._joint_screen(width, height, camera_x, self.right_lower_arm_body, (0.0, self._lower_arm_bottom))

        left_upper_arm_top = left_shoulder_joint
        left_upper_arm_bottom = left_elbow_joint
        left_lower_arm_top = left_elbow_joint
        left_lower_arm_bottom = left_hand_joint
        right_upper_arm_top = right_shoulder_joint
        right_upper_arm_bottom = right_elbow_joint
        right_lower_arm_top = right_elbow_joint
        right_lower_arm_bottom = right_hand_joint

        half_width = self._foot_size[0] / 2
        left_heel = self._world_to_screen(width, height, camera_x, self.left_foot_body.local_to_world((-half_width, 0.0)))
        left_toe = self._world_to_screen(width, height, camera_x, self.left_foot_body.local_to_world((half_width, 0.0)))
        right_heel = self._world_to_screen(width, height, camera_x, self.right_foot_body.local_to_world((-half_width, 0.0)))
        right_toe = self._world_to_screen(width, height, camera_x, self.right_foot_body.local_to_world((half_width, 0.0)))

        shadow_width = 56 + int(10 * max(0.0, 1.1 - self.height))
        pelvis_center = ((pelvis_left[0] + pelvis_right[0]) // 2, (pelvis_left[1] + pelvis_right[1]) // 2)
        pygame.draw.ellipse(surface, (18, 20, 28), (pelvis_center[0] - shadow_width // 2, road_y - 16, shadow_width, 12))

        limb_color = (233, 236, 245)
        accent = (255, 122, 84)
        pygame.draw.line(surface, limb_color, torso_bottom, torso_top, 10)
        pygame.draw.line(surface, limb_color, pelvis_left, pelvis_right, 5)
        pygame.draw.line(surface, limb_color, left_upper_leg_top, left_upper_leg_bottom, 8)
        pygame.draw.line(surface, limb_color, left_lower_leg_top, left_lower_leg_bottom, 7)
        pygame.draw.line(surface, limb_color, right_upper_leg_top, right_upper_leg_bottom, 8)
        pygame.draw.line(surface, limb_color, right_lower_leg_top, right_lower_leg_bottom, 7)
        pygame.draw.line(surface, limb_color, left_upper_arm_top, left_upper_arm_bottom, 5)
        pygame.draw.line(surface, limb_color, left_lower_arm_top, left_lower_arm_bottom, 4)
        pygame.draw.line(surface, limb_color, right_upper_arm_top, right_upper_arm_bottom, 5)
        pygame.draw.line(surface, limb_color, right_lower_arm_top, right_lower_arm_bottom, 4)
        pygame.draw.line(surface, accent, left_heel, left_toe, 5)
        pygame.draw.line(surface, accent, right_heel, right_toe, 5)
        pygame.draw.circle(surface, accent, head_center, int(self._head_radius * 1.45))

        joints = [
            neck,
            pelvis_left,
            pelvis_right,
            left_hip_joint,
            right_hip_joint,
            left_knee_joint,
            right_knee_joint,
            left_ankle_joint,
            right_ankle_joint,
            left_shoulder_joint,
            right_shoulder_joint,
            left_elbow_joint,
            right_elbow_joint,
            left_hand_joint,
            right_hand_joint,
        ]
        for joint in joints:
            pygame.draw.circle(surface, limb_color, joint, 4)

        if self._font is None or self._small_font is None:
            self._font = pygame.font.SysFont("Menlo", 20)
            self._small_font = pygame.font.SysFont("Menlo", 16)

        title = self._font.render("RL Stick Walker Training", True, (239, 237, 255))
        surface.blit(title, (24, 20))

        lines = [
            f"global step: {stats['global_step']}",
            f"episode: {stats['episode_index']}",
            f"episode return: {stats['episode_return']:.2f}",
            f"phase: {stats.get('phase', 'stand')}",
            f"speed: {self.vx:.3f}",
            f"height: {self.height:.3f}",
            f"checkpoint: every {stats['checkpoint_interval']} steps",
        ]
        for index, text in enumerate(lines):
            surface.blit(self._small_font.render(text, True, (211, 215, 230)), (24, 58 + index * 22))

#!/usr/bin/env python3
# multi_pursuer_env.py (V3 - 协同围堵版)
# 关键改动：
# 1. 添加团队围堵奖励检测
# 2. 围堵成功才终止回合
# 3. 增加团队协作激励

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Int32, Float32
import numpy as np
import threading
import time
import math
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Pose, Twist


class PursuerEnv:
    def __init__(self, node, robot_id, action_type='discrete'):
        self.node = node
        self.robot_id = robot_id
        self.ns = f'pursuer_{robot_id}'
        self.action_type = action_type

        self.latest_state = None
        self.latest_reward = 0.0
        self.state_lock = threading.Lock()
        self.reward_lock = threading.Lock()

        if action_type == 'discrete':
            self.action_pub = node.create_publisher(Int32, f'/{self.ns}/action', 10)
        else:
            self.action_pub = node.create_publisher(Float32MultiArray, f'/{self.ns}/action', 10)

        node.create_subscription(Float32MultiArray, f'/{self.ns}/state', self.state_cb, 10)
        node.create_subscription(Float32, f'/{self.ns}/reward', self.reward_cb, 10)

    def state_cb(self, msg):
        with self.state_lock:
            self.latest_state = np.array(msg.data, dtype=np.float32)

    def reward_cb(self, msg):
        with self.reward_lock:
            self.latest_reward = msg.data

    def get_state(self):
        with self.state_lock:
            return self.latest_state.copy() if self.latest_state is not None else None

    def get_reward(self):
        with self.reward_lock:
            return self.latest_reward

    def send_action(self, action):
        if self.action_type == 'discrete':
            self.action_pub.publish(Int32(data=int(action)))
        else:
            self.action_pub.publish(Float32MultiArray(data=action.tolist()))


class MultiPursuerEnv:
    def __init__(self, node, num_pursuers, num_evaders, action_type='discrete'):
        self.node = node
        self.num_pursuers = num_pursuers
        self.num_evaders = num_evaders
        self.envs = [PursuerEnv(node, i + 1, action_type) for i in range(num_pursuers)]
        self.action_type = action_type

        self.episode_steps = 0
        self.max_episode_steps = 500
        self.team_encircle_reward = 0.0  # 累积团队围堵奖励

        self.set_state_client = node.create_client(SetEntityState, '/set_entity_state')
        self.service_ready = self.set_state_client.wait_for_service(timeout_sec=5.0)
        if self.service_ready:
            self.node.get_logger().info('Service /set_entity_state connected.')
        else:
            self.node.get_logger().warn('Service /set_entity_state not available. Soft reset only.')

        self._wait_for_states()

    def _wait_for_states(self, timeout=10.0):
        start = time.time()
        while time.time() - start < timeout:
            if all(env.get_state() is not None for env in self.envs):
                return
            time.sleep(0.1)
        self.node.get_logger().warn('Timeout waiting for states')

    def reset(self):
        self.episode_steps = 0
        self.team_encircle_reward = 0.0
        self.node.get_logger().info('Soft reset performed', throttle_duration_sec=5.0)
        return self.get_obs()

    def get_obs(self):
        return [env.get_state() for env in self.envs]

    def step(self, actions):
        self.episode_steps += 1

        for env, action in zip(self.envs, actions):
            env.send_action(action)
        time.sleep(0.15)

        obs = [env.get_state() for env in self.envs]
        rewards = [env.get_reward() for env in self.envs]

        # 累积团队围堵奖励
        team_bonus = 0.0
        if self.episode_steps % 10 == 0:
            team_bonus = self._detect_team_encircle(obs, rewards)
            if team_bonus > 0:
                self.team_encircle_reward += team_bonus
                rewards = [r + team_bonus for r in rewards]

        timeout = self.episode_steps >= self.max_episode_steps
        completed = any(r >= 20.0 for r in rewards)
        collision = any(r <= -10.0 for r in rewards)

        done = timeout or completed or collision
        dones = [done] * self.num_pursuers
        infos = [{}] * self.num_pursuers

        if done:
            reason = 'timeout' if timeout else ('capture' if capture_success else 'encircle')
            self.node.get_logger().info(
                f'Episode done: {reason}, steps={self.episode_steps}, team_encircle={self.team_encircle_reward:.1f}'
            )
            self.reset()

        return obs, rewards, dones, infos

    def _detect_team_encircle(self, obs, rewards):
        """检测团队围堵情况"""
        # 如果所有追猎者都在接近目标，给团队奖励
        all_approaching = all(r > 0 for r in rewards if r != 0)
        if all_approaching and len([r for r in rewards if r > 0]) >= 2:
            return 2.0  # 团队协作奖励
        return 0.0

    def _check_encircle_success(self):
        """检查是否成功围堵（多个追猎者同时捕获目标）"""
        # 获取所有追猎者的奖励
        rewards = [env.get_reward() for env in self.envs]
        # 如果至少2个追猎者获得捕获奖励，认为围堵成功
        capture_count = sum(1 for r in rewards if r >= 50.0)
        return capture_count >= 2

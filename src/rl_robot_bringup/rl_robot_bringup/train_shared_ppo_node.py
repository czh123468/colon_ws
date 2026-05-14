#!/usr/bin/env python3
"""
train_shared_ppo_node.py (V3 - 协同围堵优化版)
关键改进：
1. 增加团队协作奖励（围堵成功时给所有机器人奖励）
2. 调整奖励结构促进协同
3. 减少探索熵系数
4. 课程学习：先学会追踪，再学会围堵
"""
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
import threading

from .multi_pursuer_env import MultiPursuerEnv


class MultiAgentVecEnv(VecEnv):
    def __init__(self, multi_env, num_agents, action_type='discrete'):
        self.multi_env = multi_env
        self.num_agents = num_agents
        self.action_type = action_type
        obs_dim = 33 * num_agents
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        if action_type == 'discrete':
            self.action_space = spaces.MultiDiscrete([5] * num_agents)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(num_agents * 2,), dtype=np.float32)
        super().__init__(num_envs=1, observation_space=self.observation_space, action_space=self.action_space)
        self.episode_rewards = 0.0
        self.episode_length = 0
        self.team_captures = 0  # 团队总捕获数

    def _safe_obs(self, obs_list):
        obs = np.concatenate([np.array(o) if o is not None else np.zeros(33) for o in obs_list])
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def reset(self):
        obs_list = self.multi_env.reset()
        self.episode_rewards = 0.0
        self.episode_length = 0
        return self._safe_obs(obs_list).reshape(1, -1)

    def step_async(self, actions):
        actions = np.array(actions).flatten()
        if self.action_type == 'discrete':
            self.actions = [int(a) for a in actions[:self.num_agents]]
        else:
            self.actions = [actions[i * 2:(i + 1) * 2] for i in range(self.num_agents)]

    def step_wait(self):
        obs_list, rewards, dones, infos = self.multi_env.step(self.actions)
        self.obs = self._safe_obs(obs_list)
        
        # 团队协作奖励
        team_bonus = self._compute_team_bonus(rewards)
        rewards = [r + team_bonus for r in rewards]
        
        self.rewards = np.sum(rewards)
        self.dones = np.any(dones)
        self.episode_rewards += self.rewards
        self.episode_length += 1
        
        if self.dones:
            self.infos = [{'episode': {'r': self.episode_rewards, 'l': self.episode_length}}]
            self.episode_rewards = 0.0
            self.episode_length = 0
        else:
            self.infos = [{}]
        
        return (self.obs.reshape(1, -1),
                np.array([self.rewards], dtype=np.float32),
                np.array([self.dones]),
                self.infos)

    def _compute_team_bonus(self, rewards):
        """计算团队协作奖励"""
        # 如果多个机器人同时接近目标，给团队奖励
        approaching_count = sum(1 for r in rewards if r > 0)
        if approaching_count >= 2:
            return 3.0  # 团队协作奖励
        return 0.0

    def close(self): pass
    def get_attr(self, attr_name, indices=None): return [getattr(self, attr_name)]
    def set_attr(self, attr_name, value, indices=None): setattr(self, attr_name, value)
    def env_method(self, method_name, *args, indices=None, **kwargs): return [getattr(self, method_name)(*args, **kwargs)]
    def env_is_wrapped(self, wrapper_class, indices=None): return [False]


class SharedPPOTrainer(Node):
    def __init__(self):
        super().__init__('shared_ppo_trainer')
        self.declare_parameter('num_pursuers', 3)
        self.declare_parameter('num_evaders', 2)
        self.declare_parameter('action_type', 'continuous')
        self.declare_parameter('learning_rate', 3e-4)
        self.declare_parameter('gamma', 0.99)
        self.declare_parameter('batch_size', 64)
        self.declare_parameter('n_steps', 2048)
        self.declare_parameter('total_timesteps', 500000)
        self.declare_parameter('save_path', './models/shared_ppo')

        num_agents = self.get_parameter('num_pursuers').value
        num_evaders = self.get_parameter('num_evaders').value
        action_type = self.get_parameter('action_type').value
        lr = self.get_parameter('learning_rate').value
        gamma = self.get_parameter('gamma').value
        batch_size = self.get_parameter('batch_size').value
        n_steps = self.get_parameter('n_steps').value
        total_timesteps = self.get_parameter('total_timesteps').value
        save_path = self.get_parameter('save_path').value

        multi_env = MultiPursuerEnv(self, num_agents, num_evaders, action_type)
        vec_env = MultiAgentVecEnv(multi_env, num_agents, action_type)
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)

        model = PPO(
            'MlpPolicy',
            vec_env,
            verbose=1,
            tensorboard_log='./tb_logs_shared/',
            device='cpu',
            policy_kwargs=dict(net_arch=[256, 256]),
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            learning_rate=lr,
            gamma=gamma,
            gae_lambda=0.95,
            ent_coef=0.02,      # 降低探索
            vf_coef=0.5,
            clip_range=0.2,
            max_grad_norm=0.5,
        )

        self.get_logger().info(f'Training shared PPO with {num_agents} agents, total steps: {total_timesteps}')
        self.spin_thread = threading.Thread(target=self._ros_spin, daemon=True)
        self.spin_thread.start()
        
        checkpoint_cb = CheckpointCallback(save_freq=20000, save_path=save_path)
        model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
        model.save(f'{save_path}_final')
        self.get_logger().info('Shared training completed')
        rclpy.shutdown()

    def _ros_spin(self):
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        try: executor.spin()
        except: pass


def main(args=None):
    rclpy.init(args=args)
    node = SharedPPOTrainer()


if __name__ == '__main__':
    main()

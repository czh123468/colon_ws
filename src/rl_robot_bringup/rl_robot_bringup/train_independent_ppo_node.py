#!/usr/bin/env python3
"""
train_independent_ppo_node.py - 独立策略PPO训练
每个机器人有独立的策略网络，但通过团队奖励协作
"""
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
import threading
import os

from .multi_pursuer_env import MultiPursuerEnv


class IndependentPPOTrainer(Node):
    def __init__(self):
        super().__init__('independent_ppo_trainer')
        self.declare_parameter('num_pursuers', 3)
        self.declare_parameter('num_evaders', 2)
        self.declare_parameter('action_type', 'continuous')
        self.declare_parameter('total_timesteps', 500000)
        self.declare_parameter('save_path', './models/independent_ppo')

        self.num_pursuers = self.get_parameter('num_pursuers').value
        self.num_evaders = self.get_parameter('num_evaders').value
        self.action_type = self.get_parameter('action_type').value
        self.total_timesteps = self.get_parameter('total_timesteps').value
        self.save_path = self.get_parameter('save_path').value

        os.makedirs(self.save_path, exist_ok=True)

        self.get_logger().info(f'Starting Independent PPO with {self.num_pursuers} agents')

        # 创建环境
        multi_env = MultiPursuerEnv(self, self.num_pursuers, self.num_evaders, self.action_type)
        
        # 为每个智能体创建独立的环境包装器
        self.vec_envs = []
        for i in range(self.num_pursuers):
            env_wrapper = SingleAgentEnvWrapper(multi_env, i, self.num_pursuers, self.action_type)
            vec = DummyVecEnv([lambda env=env_wrapper: env])
            vec = VecNormalize(vec, norm_obs=True, norm_reward=True)
            self.vec_envs.append(vec)

        # 创建独立的PPO模型
        self.models = []
        for i in range(self.num_pursuers):
            model = PPO(
                'MlpPolicy',
                self.vec_envs[i],
                verbose=0,
                tensorboard_log=f'./tb_logs_independent/',
                device='cpu',
                policy_kwargs=dict(net_arch=[256, 256]),
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                learning_rate=3e-4,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.05,
                clip_range=0.2,
                max_grad_norm=0.5,
            )
            self.models.append(model)

        self.get_logger().info(f'Training {self.num_pursuers} independent PPO agents, total steps: {self.total_timesteps}')

        # 启动ROS spin线程
        self.spin_thread = threading.Thread(target=self._ros_spin, daemon=True)
        self.spin_thread.start()

        # 开始训练
        self._train()

    def _ros_spin(self):
        executor = SingleThreadedExecutor()
        executor.add_node(self)
        try:
            while rclpy.ok():
                executor.spin_once(timeout_sec=0.1)
        except:
            pass

    def _train(self):
        total_steps_per_agent = self.total_timesteps // self.num_pursuers
        
        for agent_id, model in enumerate(self.models):
            self.get_logger().info(f'Training agent {agent_id + 1}/{self.num_pursuers}')
            save_path_agent = f'{self.save_path}/agent_{agent_id}'
            os.makedirs(save_path_agent, exist_ok=True)
            checkpoint_cb = CheckpointCallback(
                save_freq=10000 // self.num_pursuers, 
                save_path=save_path_agent,
                name_prefix=f'agent_{agent_id}'
            )
            model.learn(total_timesteps=total_steps_per_agent, callback=checkpoint_cb)
            model.save(f'{save_path_agent}_final')
        
        # 保存所有模型
        for agent_id, model in enumerate(self.models):
            model.save(f'{self.save_path}/agent_{agent_id}_final')
        
        self.get_logger().info('Independent training completed!')
        rclpy.shutdown()


class SingleAgentEnvWrapper(gym.Env):
    """包装单个智能体的环境"""
    def __init__(self, multi_env, agent_id, num_agents, action_type):
        super().__init__()
        self.multi_env = multi_env
        self.agent_id = agent_id
        self.num_agents = num_agents
        self.action_type = action_type
        
        # 观察空间和动作空间
        obs_dim = 33
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        if action_type == 'discrete':
            self.action_space = spaces.Discrete(5)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        self._max_episode_steps = 300

    def reset(self, seed=None, options=None):
        self.multi_env.reset()
        obs = self.multi_env.envs[self.agent_id].get_state()
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32), {}

    def step(self, action):
        # 获取当前动作
        actions = [0] * self.num_agents
        actions[self.agent_id] = action
        
        # 如果需要获取所有智能体的动作（使用随机策略）
        # 这里简化处理：其他智能体使用随机动作
        for i in range(self.num_agents):
            if i != self.agent_id:
                if self.action_type == 'discrete':
                    actions[i] = np.random.randint(0, 5)
                else:
                    actions[i] = np.random.uniform(-1, 1, 2)
        
        obs_list, rewards, dones, infos = self.multi_env.step(actions)
        obs = obs_list[self.agent_id]
        reward = rewards[self.agent_id]
        done = dones[self.agent_id]
        info = infos[self.agent_id]
        
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        return obs, reward, done, done, info

    def close(self):
        pass


def main(args=None):
    rclpy.init(args=args)
    node = IndependentPPOTrainer()


if __name__ == '__main__':
    main()

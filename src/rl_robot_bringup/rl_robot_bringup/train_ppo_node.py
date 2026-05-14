#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

# 导入多智能体环境
from .multi_pursuer_env import MultiPursuerEnv


class SingleAgentEnvWrapper(gym.Env):
    """将多智能体环境中的单个智能体包装为 Gymnasium 环境"""
    def __init__(self, multi_env, agent_idx, action_type='discrete'):
        super().__init__()
        self.multi_env = multi_env
        self.agent_idx = agent_idx
        self.action_type = action_type

        # 状态空间：33维连续，归一化到[-1,1]
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(33,), dtype=np.float32)

        # 动作空间
        if action_type == 'discrete':
            self.action_space = spaces.Discrete(5)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def _safe_state(self, state):
        """将状态转换为安全数组：替换NaN，裁剪到[-1,1]"""
        if state is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        state = np.array(state, dtype=np.float32)
        state = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(state, -1.0, 1.0)

    def reset(self, seed=None, options=None):
        obs = self.multi_env.reset()
        state = self._safe_state(obs[self.agent_idx])
        return state, {}

    def step(self, action):
        # 构造全零动作，仅当前智能体更新
        if self.action_type == 'discrete':
            actions = [0] * self.multi_env.num_pursuers
        else:
            actions = [np.zeros(2, dtype=np.float32)] * self.multi_env.num_pursuers
        actions[self.agent_idx] = action

        obs, rewards, dones, infos = self.multi_env.step(actions)

        state = self._safe_state(obs[self.agent_idx])
        reward = rewards[self.agent_idx] if rewards[self.agent_idx] is not None else 0.0
        done = dones[self.agent_idx]

        return state, reward, done, False, infos[self.agent_idx]


class TrainPPONode(Node):
    def __init__(self):
        super().__init__('train_ppo_node')

        # 声明参数
        self.declare_parameter('num_pursuers', 2)
        self.declare_parameter('action_type', 'continuous')
        self.declare_parameter('total_timesteps', 50000)
        self.declare_parameter('save_path', './models/ppo_pursuer')
        self.declare_parameter('use_tensorboard', False)   # 可选，默认关闭避免未安装问题

        num_pursuers = self.get_parameter('num_pursuers').value
        action_type = self.get_parameter('action_type').value
        total_timesteps = self.get_parameter('total_timesteps').value
        save_path = self.get_parameter('save_path').value
        use_tb = self.get_parameter('use_tensorboard').value

        # 创建多智能体环境
        num_evaders = 2  # 默认2个evader
        self.env = MultiPursuerEnv(self, num_pursuers, num_evaders, action_type)

        # 配置 TensorBoard 日志
        tb_log = './tb_logs/' if use_tb else None

        self.models = []
        for agent_id in range(num_pursuers):
            def make_env(idx):
                return lambda: SingleAgentEnvWrapper(self.env, idx, action_type)

            vec_env = DummyVecEnv([make_env(agent_id)])
            vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)

            model = PPO(
                'MlpPolicy',
                vec_env,
                verbose=1,
                tensorboard_log=tb_log,
                device='cpu',
                policy_kwargs=dict(net_arch=[256, 256]),
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                learning_rate=3e-4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                max_grad_norm=0.5,
            )
            self.models.append(model)

        self.get_logger().info(f'Training {num_pursuers} agents with PPO, total steps: {total_timesteps}')

        # 依次训练每个智能体（可并行，这里简化）
        for agent_id, model in enumerate(self.models):
            self.get_logger().info(f'Training agent {agent_id}...')
            callback = CheckpointCallback(save_freq=10000, save_path=f'{save_path}_agent{agent_id}')
            try:
                model.learn(total_timesteps=total_timesteps, callback=callback)
            except Exception as e:
                self.get_logger().error(f'Training failed for agent {agent_id}: {e}')
                continue
            model.save(f'{save_path}_agent{agent_id}_final')
            self.get_logger().info(f'Agent {agent_id} training finished')

        self.get_logger().info('All training completed')
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = TrainPPONode()
    # 注意：训练过程会阻塞，无需 spin，但若有其他回调可考虑多线程执行器，此处简化。


if __name__ == '__main__':
    main()
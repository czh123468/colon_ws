# 文件：rl_robot_bringup/custom_metrics_callback.py

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from torch.utils.tensorboard import SummaryWriter

class CustomMetricsCallback(BaseCallback):
    def __init__(self, env, eval_freq=1000, verbose=1):
        super().__init__(verbose)
        self.env = env
        self.eval_freq = eval_freq
        self.writer = None
        self.encirclement_success_count = 0
        self.episode_rewards = []
        self.avg_distances = []

    def _on_training_start(self):
        self.writer = SummaryWriter(self.logger.dir) if self.logger.dir else None

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            # 执行评估回合（此处可调用 reset 并运行一个 episode）
            obs = self.env.reset()
            done = False
            total_reward = 0
            steps = 0
            distances = []
            encirclement_triggered = False
            
            while not done and steps < 500:
                action = [self.model.predict(o, deterministic=True)[0] for o in obs]
                obs, rewards, dones, infos = self.env.step(action)
                done = dones[0]  # 假设单环境
                total_reward += rewards[0]
                
                # 记录最近目标距离（需从 infos 获取，此处简化）
                # distances.append(...)
                steps += 1
            
            self.episode_rewards.append(total_reward)
            self.avg_distances.append(np.mean(distances) if distances else 0.0)
            
            if self.writer:
                self.writer.add_scalar('eval/mean_reward', total_reward, self.num_timesteps)
                self.writer.add_scalar('eval/avg_target_distance', self.avg_distances[-1], self.num_timesteps)
                if encirclement_triggered:
                    self.encirclement_success_count += 1
                self.writer.add_scalar('eval/encirclement_success_rate', 
                                       self.encirclement_success_count / (len(self.episode_rewards) + 1), 
                                       self.num_timesteps)
        return True
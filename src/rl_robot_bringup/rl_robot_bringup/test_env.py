#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from multi_pursuer_env import MultiPursuerEnv
import random

class TestEnvNode(Node):
    def __init__(self):
        super().__init__('test_env_node')
        self.env = MultiPursuerEnv(self, num_pursuers=2, action_type='discrete')
        self.timer = self.create_timer(0.5, self.random_step)

    def random_step(self):
        actions = [random.randint(0, 4) for _ in range(self.env.num_pursuers)]
        obs, rewards, _, _ = self.env.step(actions)
        self.get_logger().info(f'Actions: {actions}')
        self.get_logger().info(f'Rewards: {rewards}')

def main():
    rclpy.init()
    node = TestEnvNode()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
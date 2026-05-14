#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

class RewardChecker(Node):
    def __init__(self):
        super().__init__('reward_checker')
        self.rewards_received = []
        
        # 订阅所有pursuer的reward
        for i in range(1, 4):
            self.create_subscription(
                Float32, f'/pursuer_{i}/reward',
                lambda msg, idx=i: self.callback(msg, idx), 10)
        
        self.create_timer(1.0, self.print_stats)
        
    def callback(self, msg, idx):
        self.rewards_received.append((idx, msg.data))
        if len(self.rewards_received) > 100:
            self.rewards_received.pop(0)
            
    def print_stats(self):
        if self.rewards_received:
            total = sum(r[1] for r in self.rewards_received)
            count = len(self.rewards_received)
            self.get_logger().info(f'Received {count} rewards, avg={total/count:.3f}, last={self.rewards_received[-1]}')
        else:
            self.get_logger().info('No rewards received yet!')

def main():
    rclpy.init()
    node = RewardChecker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

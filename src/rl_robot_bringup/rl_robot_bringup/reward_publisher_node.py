#!/usr/bin/env python3
"""
reward_publisher_node.py (V10 - 优化追捕+协同围堵版)
优化：
1. 简化围堵检测，增加团队奖励
2. 惩罚偏离目标的行为
3. 奖励更快接近目标
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32
import math
import time
import numpy as np

class RewardPublisherNode(Node):
    def __init__(self):
        super().__init__('reward_publisher_node')
        self.declare_parameter('robot_id', 1)
        self.declare_parameter('num_evaders', 2)
        self.declare_parameter('num_pursuers', 3)

        robot_id = self.get_parameter('robot_id').value
        self.num_evaders = self.get_parameter('num_evaders').value
        self.num_pursuers = self.get_parameter('num_pursuers').value
        self.robot_ns = f'pursuer_{robot_id}'

        self.odom_sub = self.create_subscription(Odometry, f'/{self.robot_ns}/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(LaserScan, f'/{self.robot_ns}/scan', self.scan_callback, 10)

        # 订阅目标位置
        self.evader_positions = {}
        for i in range(1, self.num_evaders + 1):
            self.create_subscription(Odometry, f'/evader_{i}/odom',
                                     lambda msg, ns=f'evader_{i}': self.evader_odom_callback(msg, ns), 10)

        # 订阅队友位置
        self.pursuer_positions = {}
        for i in range(1, self.num_pursuers + 1):
            self.create_subscription(Odometry, f'/pursuer_{i}/odom',
                                     lambda msg, ns=f'pursuer_{i}': self.pursuer_odom_callback(msg, ns), 10)

        self.reward_pub = self.create_publisher(Float32, f'/{self.robot_ns}/reward', 10)
        self.latest_odom = None
        self.latest_scan = None
        self.last_distance = None
        self.last_print_time = time.time()
        self.total_team_captures = 0  # 团队总捕获数

        self.capture_dist = 0.3
        self.capture_reward = 10.0
        self.collision_penalty = -10.0
        self.time_penalty = -0.01
        self.complete_reward = 20.0
        self.alpha = 1.0
        self.scan_collision_threshold = 0.05

        self.timer = self.create_timer(0.1, self.compute_and_publish_reward)
        self.get_logger().info(f'[Reward V11] Chapter-aligned reward for {self.robot_ns}')

    def odom_callback(self, msg):
        self.latest_odom = msg

    def scan_callback(self, msg):
        self.latest_scan = msg

    def evader_odom_callback(self, msg, ns):
        self.evader_positions[ns] = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if not hasattr(self, '_first_evader_logged'):
            self._first_evader_logged = True
            self.get_logger().info(f'✓ First evader position received: {ns} at ({msg.pose.pose.position.x:.2f}, {msg.pose.pose.position.y:.2f})')

    def pursuer_odom_callback(self, msg, ns):
        self.pursuer_positions[ns] = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def compute_and_publish_reward(self):
        if self.latest_odom is None:
            return

        if self.robot_ns == 'pursuer_1' and not self.evader_positions:
            now = time.time()
            if now - self.last_print_time > 5.0:
                self.last_print_time = now
                self.get_logger().warn('No evader positions received!')

        if self.latest_scan is not None:
            ranges = np.array(self.latest_scan.ranges, dtype=np.float32)
            ranges = np.where(np.isfinite(ranges), ranges, 10.0)
            if np.min(ranges) < self.scan_collision_threshold:
                self.reward_pub.publish(Float32(data=self.collision_penalty))
                return

        reward = self.time_penalty
        pos = self.latest_odom.pose.pose.position
        my_pos = (pos.x, pos.y)

        if not self.evader_positions:
            self.reward_pub.publish(Float32(data=reward))
            return

        evader_dists = [(name, math.hypot(my_pos[0] - ex, my_pos[1] - ey), ex, ey)
                        for name, (ex, ey) in self.evader_positions.items()]
        evader_dists.sort(key=lambda x: x[1])
        min_name, min_dist, min_ex, min_ey = evader_dists[0]

        captured = min_dist < self.capture_dist
        if captured:
            reward += self.capture_reward

        if self.last_distance is not None:
            reward += self.alpha * (self.last_distance - min_dist)
        self.last_distance = min_dist

        q = self.latest_odom.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        my_yaw = math.atan2(siny, cosy)
        angle = math.atan2(min_ey - my_pos[1], min_ex - my_pos[0])
        angle_diff = abs(math.atan2(math.sin(angle - my_yaw), math.cos(angle - my_yaw)))
        if angle_diff < math.pi / 2:
            reward += 0.5 * (1.0 - angle_diff / (math.pi / 2))

        all_captured = True
        for _, dist, ex, ey in evader_dists:
            is_captured = any(math.hypot(px - ex, py - ey) < self.capture_dist
                              for px, py in self.pursuer_positions.values())
            if not is_captured:
                all_captured = False
                break
        if all_captured:
            reward += self.complete_reward

        self.reward_pub.publish(Float32(data=reward))

        now = time.time()
        if self.robot_ns == 'pursuer_1' and now - self.last_print_time > 3.0:
            self.last_print_time = now
            self.get_logger().info(f'dist={min_dist:.2f}, captured={captured}, reward={reward:.2f}')


def main(args=None):
    rclpy.init(args=args)
    node = RewardPublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

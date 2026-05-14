#!/usr/bin/env python3
# action_controller_node.py (5动作 + 避障版)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32, Float32MultiArray
import math
import numpy as np

class ActionControllerNode(Node):
    def __init__(self):
        super().__init__('action_controller_node')
        self.declare_parameter('robot_id', 1)
        self.declare_parameter('action_space', 'discrete')
        robot_id = self.get_parameter('robot_id').value
        self.action_space = self.get_parameter('action_space').value

        self.robot_ns = f'pursuer_{robot_id}'
        self.cmd_pub = self.create_publisher(Twist, f'/{self.robot_ns}/cmd_vel', 10)
        self.scan_sub = self.create_subscription(LaserScan, f'/{self.robot_ns}/scan', self.scan_callback, 10)

        self.latest_scan = None

        # 动作意图（5个离散动作：停止、前进、后退、左前、右前）
        if self.action_space == 'discrete':
            self.action_sub = self.create_subscription(Int32, f'/{self.robot_ns}/action', self.discrete_callback, 10)
            self.discrete_intent = {
                0: (0.0, 0.0),       # 停止
                1: (2.0, 0.0),       # 前进
                2: (-1.0, 0.0),      # 后退
                3: (1.5, 3.0),       # 左前
                4: (1.5, -3.0),      # 右前
            }
            self.current_intent = (0.0, 0.0)
        else:
            self.action_sub = self.create_subscription(Float32MultiArray, f'/{self.robot_ns}/action', self.continuous_callback, 10)
            self.current_intent = (0.0, 0.0)
            self.max_linear = 1.0
            self.max_angular = 2.0

        # 避障参数
        self.safe_distance = 0.5
        self.critical_distance = 0.25
        self.avoid_gain = 1.5

        # 脱困状态机
        self.stuck_counter = 0
        self.stuck_threshold = 15
        self.escape_timer = 0
        self.escape_duration = 20

        self.timer = self.create_timer(0.05, self.publish_cmd)   # 20 Hz
        self.get_logger().info(f'Action controller (5 actions + obstacle avoidance) for {self.robot_ns}')

    def scan_callback(self, msg):
        self.latest_scan = msg

    def discrete_callback(self, msg):
        action = msg.data
        if action in self.discrete_intent:
            self.current_intent = self.discrete_intent[action]

    def continuous_callback(self, msg):
        if len(msg.data) >= 2:
            raw_linear = max(min(msg.data[0], 1.0), -1.0)
            raw_angular = max(min(msg.data[1], 1.0), -1.0)
            linear = (raw_linear + 1.0) * 0.5 * self.max_linear
            angular = raw_angular * self.max_angular
            self.current_intent = (linear, angular)

    def compute_obstacle_avoidance(self, intended_linear, intended_angular):
        if self.latest_scan is None:
            return intended_linear, intended_angular

        ranges = np.array(self.latest_scan.ranges, dtype=np.float32)
        ranges = np.where(np.isfinite(ranges), ranges, 10.0)
        angle_min = self.latest_scan.angle_min
        angle_inc = self.latest_scan.angle_increment
        num = len(ranges)

        # 脱困模式优先
        if self.escape_timer > 0:
            self.escape_timer -= 1
            return -0.2, 1.0

        # 检测是否卡住（四周均受限）
        front_idx = int((-angle_min) / angle_inc) if angle_min < 0 else 0
        left_idx = (front_idx + num // 4) % num
        right_idx = (front_idx - num // 4) % num
        front_dist = ranges[front_idx]
        left_dist = ranges[left_idx]
        right_dist = ranges[right_idx]

        if front_dist < 0.4 and left_dist < 0.4 and right_dist < 0.4:
            self.stuck_counter += 1
            if self.stuck_counter > self.stuck_threshold:
                self.get_logger().info('Stuck detected, escape mode')
                self.escape_timer = self.escape_duration
                self.stuck_counter = 0
                return -0.3, 1.2
        else:
            self.stuck_counter = max(0, self.stuck_counter - 1)

        # 前方安全走廊检测（±30°）
        front_start = int((-math.radians(30) - angle_min) / angle_inc)
        front_end = int((math.radians(30) - angle_min) / angle_inc)
        front_start = max(0, front_start)
        front_end = min(num - 1, front_end)
        if front_start <= front_end:
            min_front = np.min(ranges[front_start:front_end + 1])
        else:
            min_front = front_dist

        # 无障碍：完全信任意图
        if min_front > self.safe_distance:
            return intended_linear, intended_angular

        # 紧急刹车
        if min_front < self.critical_distance:
            danger_angle = (np.argmin(ranges[front_start:front_end + 1]) + front_start) * angle_inc + angle_min
            turn = 1.0 if danger_angle > 0 else -1.0
            return -0.15, turn

        # 避障介入：动态权重融合
        sector_angle = math.radians(10)
        num_sectors = 36
        sector_dists = np.ones(num_sectors) * 10.0
        for i in range(num):
            angle = angle_min + i * angle_inc
            angle = (angle + 2 * math.pi) % (2 * math.pi)
            sector = int(angle / sector_angle) % num_sectors
            if ranges[i] < sector_dists[sector]:
                sector_dists[sector] = ranges[i]

        best_sector = np.argmax(sector_dists)
        best_angle = best_sector * sector_angle + sector_angle / 2.0
        if best_angle > math.pi:
            best_angle -= 2 * math.pi
        avoid_turn = 1.0 * best_angle
        avoid_turn = np.clip(avoid_turn, -1.0, 1.0)

        safety_factor = min(1.0, (min_front - self.critical_distance) / (self.safe_distance - self.critical_distance))
        safety_factor = max(0.3, safety_factor)
        safe_linear = intended_linear * safety_factor

        alpha = 1.0 - safety_factor
        final_angular = (1 - alpha) * intended_angular + alpha * avoid_turn
        return safe_linear, final_angular

    def publish_cmd(self):
        linear, angular = self.current_intent
        linear, angular = self.compute_obstacle_avoidance(linear, angular)
        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.cmd_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = ActionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
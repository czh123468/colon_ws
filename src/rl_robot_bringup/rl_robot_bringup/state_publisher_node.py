#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from std_msgs.msg import Float32MultiArray
import math
import numpy as np

class StatePublisherNode(Node):
    def __init__(self):
        super().__init__('state_publisher_node')
        self.declare_parameter('robot_id', 1)
        self.declare_parameter('num_pursuers', 3)
        robot_id = self.get_parameter('robot_id').value
        self.num_pursuers = self.get_parameter('num_pursuers').value
        self.robot_ns = f'pursuer_{robot_id}'

        self.odom_sub = self.create_subscription(
            Odometry, f'/{self.robot_ns}/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, f'/{self.robot_ns}/scan', self.scan_callback, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.state_pub = self.create_publisher(Float32MultiArray, f'/{self.robot_ns}/state', 10)

        self.perception_radius = 5.0
        self.capture_radius = 0.3
        self.max_linear_speed = 2.0
        self.max_angular_speed = 3.0
        self.scan_bins = 12  # 12维激光雷达
        self.scan_range = self.perception_radius

        self.latest_odom = None
        self.latest_scan = None

        self.timer = self.create_timer(0.1, self.publish_state)
        self.get_logger().info(f'State publisher for {self.robot_ns} started (18 dims: 2 vel + 2 target + 12 lidar + 2 teammate)')

    def odom_callback(self, msg):
        self.latest_odom = msg

    def scan_callback(self, msg):
        self.latest_scan = msg

    def get_robot_positions(self):
        positions = {'pursuers': [], 'evaders': []}
        try:
            for i in range(1, self.num_pursuers + 1):
                frame = f'pursuer_{i}/base_link'
                try:
                    trans = self.tf_buffer.lookup_transform('odom', frame, rclpy.time.Time())
                    pos = trans.transform.translation
                    if f'pursuer_{i}' != self.robot_ns:
                        positions['pursuers'].append((pos.x, pos.y))
                except:
                    pass
            for i in range(1, 5):
                frame = f'evader_{i}/base_link'
                try:
                    trans = self.tf_buffer.lookup_transform('odom', frame, rclpy.time.Time())
                    pos = trans.transform.translation
                    positions['evaders'].append((pos.x, pos.y))
                except:
                    pass
        except:
            pass
        return positions

    def compute_relative(self, target_pos):
        if self.latest_odom is None:
            return None, None
        my_pos = self.latest_odom.pose.pose.position
        dx = target_pos[0] - my_pos.x
        dy = target_pos[1] - my_pos.y
        dist = math.hypot(dx, dy)
        q = self.latest_odom.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny, cosy)
        angle = math.atan2(dy, dx) - yaw
        angle = math.atan2(math.sin(angle), math.cos(angle))
        return dist, angle

    def publish_state(self):
        if self.latest_odom is None or self.latest_scan is None:
            return

        state = []

        # 1. 机器人自身状态：位置、朝向、线速度、角速度（6维）
        pos = self.latest_odom.pose.pose.position
        vx = self.latest_odom.twist.twist.linear.x
        vz = self.latest_odom.twist.twist.angular.z
        q = self.latest_odom.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny, cosy)

        state.append(np.clip(pos.x / 10.0, -1.0, 1.0))
        state.append(np.clip(pos.y / 10.0, -1.0, 1.0))
        state.append(np.clip(math.cos(yaw), -1.0, 1.0))
        state.append(np.clip(math.sin(yaw), -1.0, 1.0))
        state.append(np.clip(vx / self.max_linear_speed, -1.0, 1.0))
        state.append(np.clip(vz / self.max_angular_speed, -1.0, 1.0))

        positions = self.get_robot_positions()

        # 2. 目标状态信息：对最多3个目标编码为5维向量
        evader_infos = []
        for ev_pos in positions['evaders']:
            dist, angle = self.compute_relative(ev_pos)
            if dist is not None:
                evader_infos.append((dist, angle, ev_pos))
        evader_infos.sort(key=lambda x: x[0])

        for i in range(3):
            if i < len(evader_infos):
                dist, angle, ev_pos = evader_infos[i]
                dx = ev_pos[0] - pos.x
                dy = ev_pos[1] - pos.y
                captured_flag = 1.0 if dist < self.capture_radius else 0.0
                state.append(np.clip(dx / self.perception_radius, -1.0, 1.0))
                state.append(np.clip(dy / self.perception_radius, -1.0, 1.0))
                state.append(np.clip(dist / self.perception_radius, 0.0, 1.0))
                state.append(np.clip(angle / math.pi, -1.0, 1.0))
                state.append(captured_flag)
            else:
                state.extend([0.0, 0.0, 0.0, 0.0, 0.0])

        # 3. 激光雷达降维（12维）
        if self.latest_scan is not None:
            ranges = np.array(self.latest_scan.ranges, dtype=np.float32)
            ranges = np.where(np.isfinite(ranges), ranges, self.scan_range)
            ranges = np.clip(ranges, 0.0, self.scan_range)
            num_points = len(ranges)
            bin_size = max(1, num_points // self.scan_bins)
            for i in range(self.scan_bins):
                start = i * bin_size
                end = min((i + 1) * bin_size, num_points)
                bin_min = np.min(ranges[start:end]) if start < end else self.scan_range
                state.append(bin_min / self.scan_range)
        else:
            state.extend([1.0] * self.scan_bins)

        state = [0.0 if np.isnan(x) else x for x in state]
        state = np.clip(state, -1.0, 1.0).tolist()

        msg = Float32MultiArray()
        msg.data = state
        self.state_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = StatePublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

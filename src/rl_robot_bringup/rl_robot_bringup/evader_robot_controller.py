#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import time

class EvaderRobotController(Node):
    def __init__(self):
        super().__init__('evader_robot_controller')
        self.declare_parameter('evader_id', 1)
        self.evader_id = self.get_parameter('evader_id').value

        topic = f'/evader_{self.evader_id}/cmd_vel'
        self.cmd_pub = self.create_publisher(Twist, topic, 10)

        self.odom_sub = self.create_subscription(
            Odometry, f'/evader_{self.evader_id}/odom', self.odom_callback, 10)

        self.current_pos = None
        self.last_position = None
        self.stuck_time = 0.0
        self.stuck_threshold = 4.0          # 4秒无明显位移触发卡住
        self.last_check_time = time.time()

        # 脱困状态机
        self.escape_mode = False
        self.escape_end_time = 0.0
        self.escape_duration = 2.5          # 脱困持续2.5秒

        # 冷却机制：脱困结束后5秒内不触发新的脱困（避免反复）
        self.cooldown_until = 0.0
        self.cooldown_duration = 5.0

        # 边界阈值（放宽，避免频繁触发）
        self.boundary_limit = 9.2

        self.linear_speed = 1.0  # 增加逃跑速度
        self.check_timer = self.create_timer(0.5, self.control_loop)
        
        # 调试：记录上次发送的命令，用于检查是否真的在发送
        self.last_cmd_time = 0.0
        self.cmd_count = 0

        self.get_logger().info(f'Evader {self.evader_id} ready with cooldown')

    def odom_callback(self, msg):
        pos = msg.pose.pose.position
        self.current_pos = (pos.x, pos.y)
        # 调试：首次收到odom时打印
        if not hasattr(self, '_odom_logged'):
            self._odom_logged = True
            self.get_logger().info(f'✓ Evader {self.evader_id} odom received: ({pos.x:.2f}, {pos.y:.2f})')
        if self.last_position is not None:
            dx = self.current_pos[0] - self.last_position[0]
            dy = self.current_pos[1] - self.last_position[1]
            dist = math.hypot(dx, dy)
            now = time.time()
            if dist < 0.05:
                self.stuck_time += (now - self.last_check_time)
            else:
                self.stuck_time = 0.0
            self.last_check_time = now
        self.last_position = self.current_pos

    def control_loop(self):
        twist = Twist()
        now = time.time()
        self.cmd_count += 1
        
        # 调试：每10次打印一次状态
        if self.cmd_count % 10 == 0:
            self.get_logger().info(f'E{self.evader_id} loop#{self.cmd_count}: pos={self.current_pos}, cooldown={now < self.cooldown_until}, escape={self.escape_mode}')

        # 脱困模式优先
        if self.escape_mode:
            if now < self.escape_end_time:
                twist.linear.x = -0.35
                twist.angular.z = 1.5
                self.cmd_pub.publish(twist)
                return
            else:
                self.escape_mode = False
                self.cooldown_until = now + self.cooldown_duration
                self.stuck_time = 0.0
                self.get_logger().info('Escape finished, entering cooldown')
                # 继续执行下面的正常逻辑

        # 如果在冷却期，强制直行，不检测边界和卡住
        if now < self.cooldown_until:
            twist.linear.x = self.linear_speed
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            return

        # 边界检测（放宽阈值，且只在非冷却期检测）
        if self.current_pos is not None:
            x, y = self.current_pos
            if abs(x) > self.boundary_limit or abs(y) > self.boundary_limit:
                self.get_logger().info(f'Boundary! x={x:.2f}, y={y:.2f}. Entering escape')
                self.escape_mode = True
                self.escape_end_time = now + self.escape_duration
                twist.linear.x = -0.35
                if abs(x) > self.boundary_limit:
                    twist.angular.z = 1.5 if x < 0 else -1.5
                else:
                    twist.angular.z = 1.5 if y < 0 else -1.5
                self.cmd_pub.publish(twist)
                return

        # 卡住检测
        if self.stuck_time > self.stuck_threshold:
            self.get_logger().info('Stuck detected, entering escape')
            self.escape_mode = True
            self.escape_end_time = now + self.escape_duration
            twist.linear.x = -0.35
            twist.angular.z = 1.5
            self.cmd_pub.publish(twist)
            return

        # 正常直行
        twist.linear.x = self.linear_speed
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = EvaderRobotController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
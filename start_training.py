#!/usr/bin/env python3
import subprocess
import time
import sys

# 等待仿真启动
print("等待仿真系统启动...")
time.sleep(20)

# 启动训练脚本
print("启动PPO训练...")
train_script = "/home/c/colcon_ws/src/rl_robot_bringup/scripts/train_ppo.py"
try:
    subprocess.run(["python3", train_script], check=True)
except Exception as e:
    print(f"训练启动失败: {e}")
    sys.exit(1)

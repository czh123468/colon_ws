from setuptools import setup
import os
from glob import glob

package_name = 'rl_robot_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your_email@example.com',
    description='RL robot simulation package',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'rl_agent_node = rl_robot_bringup.rl_agent_node:main',
            'evader_robot_controller = rl_robot_bringup.evader_robot_controller:main',
            'state_publisher_node = rl_robot_bringup.state_publisher_node:main',
            'action_controller_node = rl_robot_bringup.action_controller_node:main',
            'reward_publisher_node = rl_robot_bringup.reward_publisher_node:main',
            'train_ppo_node = rl_robot_bringup.train_ppo_node:main',
            'train_shared_ppo = rl_robot_bringup.train_shared_ppo_node:main',
            'train_independent_ppo = rl_robot_bringup.train_independent_ppo_node:main',
        ],
    },
)
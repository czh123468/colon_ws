import os
import random
import tempfile
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    pkg_share = get_package_share_directory('rl_robot_bringup')
    urdf_file = os.path.join(pkg_share, 'urdf', 'robot.urdf')
    evader_urdf = os.path.join(pkg_share, 'urdf', 'evader_robot.urdf')
    world_file = os.path.join(pkg_share, 'worlds', 'simple_world.world')

    # 启动 Gazebo
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')
        ]),
        launch_arguments={
            'world': world_file,
            'verbose': 'false'
        }.items()
    )

    # 固定数量：3追捕者，2目标
    num_pursuers = 3
    num_evaders = 2

    # ==================== 生成追捕机器人 ====================
    pursuer_spawners = []
    pursuer_state_publishers = []
    pursuer_state_extractors = []
    pursuer_action_controllers = []
    pursuer_reward_publishers = []

    colors = ['blue', 'green', 'orange']
    color_materials = {
        'blue':   '0.0 0.0 0.8 1.0',
        'green':  '0.0 0.8 0.0 1.0',
        'orange': '1.0 0.5 0.0 1.0',
    }

    for i in range(1, num_pursuers + 1):
        robot_name = f'pursuer_{i}'
        namespace = robot_name
        color_name = colors[(i-1) % len(colors)]
        color_rgba = color_materials[color_name]

        x = random.uniform(-2.0, 2.0)
        y = random.uniform(-2.0, 2.0)
        while abs(x) < 1.0 and abs(y) < 1.0:
            x = random.uniform(-2.0, 2.0)
            y = random.uniform(-2.0, 2.0)

        with open(urdf_file, 'r') as f:
            urdf_content = f.read()
        # 替换全局 material 定义 (line 5)
        urdf_content = urdf_content.replace(
            '<material name="blue"><color rgba="0.0 0.0 0.8 1.0"/></material>',
            f'<material name="{color_name}"><color rgba="{color_rgba}"/></material>'
        )
        # 替换 link 中的 material 引用 (line 16)
        urdf_content = urdf_content.replace(
            f'<material name="blue"/>',
            f'<material name="{color_name}"/>'
        )
        temp_urdf = tempfile.NamedTemporaryFile(mode='w', suffix='.urdf', delete=False)
        temp_urdf.write(urdf_content)
        temp_urdf.close()

        spawner = Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            arguments=['-file', temp_urdf.name,
                       '-entity', robot_name,
                       '-robot_namespace', namespace,
                       '-x', str(x), '-y', str(y), '-z', '0.1'],
            output='screen'
        )
        pursuer_spawners.append(spawner)

        state_pub = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='state_publisher',
            namespace=namespace,
            output='screen',
            parameters=[{'robot_description': urdf_content}],
            remappings=[
                ('tf', '/tf'),
                ('tf_static', '/tf_static'),
            ]
        )
        pursuer_state_publishers.append(state_pub)

        state_extractor = Node(
            package='rl_robot_bringup',
            executable='state_publisher_node',
            name=f'state_extractor',
            namespace=namespace,
            parameters=[{'robot_id': i, 'num_pursuers': num_pursuers}],
            output='screen'
        )
        pursuer_state_extractors.append(state_extractor)

        action_controller = Node(
            package='rl_robot_bringup',
            executable='action_controller_node',
            name=f'action_controller',
            namespace=namespace,
            parameters=[{'robot_id': i, 'action_space': 'continuous'}],
            output='screen'
        )
        pursuer_action_controllers.append(action_controller)

        reward_publisher = Node(
            package='rl_robot_bringup',
            executable='reward_publisher_node',
            name=f'reward_publisher',
            namespace=namespace,
            parameters=[{'robot_id': i, 'num_evaders': num_evaders, 'num_pursuers': num_pursuers}],
            output='screen'
        )
        pursuer_reward_publishers.append(reward_publisher)

    # ==================== 生成 Evader ====================
    evader_spawners = []
    evader_state_publishers = []
    evader_controllers = []

    for i in range(1, num_evaders + 1):
        x = random.uniform(-8.0, 8.0)
        y = random.uniform(-8.0, 8.0)
        while abs(x) < 2.0 and abs(y) < 2.0:
            x = random.uniform(-8.0, 8.0)
            y = random.uniform(-8.0, 8.0)
        name = f'evader_{i}'

        with open(evader_urdf, 'r') as f:
            evader_urdf_content = f.read()

        spawn_evader = Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            arguments=['-file', evader_urdf,
                       '-entity', name,
                       '-robot_namespace', name,
                       '-x', str(x), '-y', str(y), '-z', '0.1'],
            output='screen'
        )
        evader_spawners.append(spawn_evader)

        evader_state_pub = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='state_publisher',
            namespace=name,
            output='screen',
            parameters=[{'robot_description': evader_urdf_content}],
            remappings=[
                ('tf', '/tf'),
                ('tf_static', '/tf_static'),
            ]
        )
        evader_state_publishers.append(evader_state_pub)

        controller = Node(
            package='rl_robot_bringup',
            executable='evader_robot_controller',
            name=f'controller',
            parameters=[{'evader_id': i}],
            output='screen'
        )
        evader_controllers.append(controller)

    # 延迟启动
    delayed_pursuer_spawn = TimerAction(period=2.0, actions=pursuer_spawners)
    delayed_pursuer_pubs = TimerAction(period=3.0, actions=pursuer_state_publishers)
    delayed_pursuer_extractors = TimerAction(period=4.0, actions=pursuer_state_extractors)
    delayed_pursuer_actions = TimerAction(period=5.0, actions=pursuer_action_controllers)
    delayed_pursuer_rewards = TimerAction(period=6.0, actions=pursuer_reward_publishers)

    delayed_evader_spawn = TimerAction(period=7.0, actions=evader_spawners)
    delayed_evader_pubs = TimerAction(period=8.0, actions=evader_state_publishers)
    delayed_evader_ctrl = TimerAction(period=9.0, actions=evader_controllers)

    return LaunchDescription([
        gazebo,
        delayed_pursuer_spawn,
        delayed_pursuer_pubs,
        delayed_pursuer_extractors,
        delayed_pursuer_actions,
        delayed_pursuer_rewards,
        delayed_evader_spawn,
        delayed_evader_pubs,
        delayed_evader_ctrl,
    ])
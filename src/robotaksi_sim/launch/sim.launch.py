"""Robotaksi parkur simulasyonunu baslatir (Ignition Gazebo Fortress + ROS 2 Humble).

Kullanim:
  ros2 launch robotaksi_sim sim.launch.py
  ros2 launch robotaksi_sim sim.launch.py rviz:=true
  ros2 launch robotaksi_sim sim.launch.py x:=-24 y:=-45 yaw:=1.5708

Araci surmek icin (ayri terminalde):
  ros2 run teleop_twist_keyboard teleop_twist_keyboard
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (SetEnvironmentVariable, AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

WORLD_NAME = 'robotaksi_parkur'
ROBOT_NAME = 'robotaksi'


def generate_launch_description():
    pkg = get_package_share_directory('robotaksi_sim')
    models = os.path.join(pkg, 'models')
    plugins = os.path.join(get_package_prefix('robotaksi_sim'), 'lib')
    xacro_file = os.path.join(pkg, 'urdf', 'robotaksi.urdf.xacro')

    world = LaunchConfiguration('world')
    use_rviz = LaunchConfiguration('rviz')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': [world, ' -r']}.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen',
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', WORLD_NAME,
            '-name', ROBOT_NAME,
            '-topic', 'robot_description',
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', LaunchConfiguration('z'),
            '-Y', LaunchConfiguration('yaw'),
        ],
        output='screen',
    )

    # Gazebo <-> ROS 2 kopru
    #   [  : Gazebo -> ROS     ]  : ROS -> Gazebo
    joint_state_gz = f'/world/{WORLD_NAME}/model/{ROBOT_NAME}/joint_state'
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            '/tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
            f'{joint_state_gz}@sensor_msgs/msg/JointState[ignition.msgs.Model',
            '/imu@sensor_msgs/msg/Imu[ignition.msgs.IMU',
            '/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/zed_tilt/command@std_msgs/msg/Float64]ignition.msgs.Double',
            '/zed_height/command@std_msgs/msg/Float64]ignition.msgs.Double',
            '/traffic_lights/trafik_isigi_1@std_msgs/msg/String[ignition.msgs.StringMsg',
            '/traffic_lights/trafik_isigi_2@std_msgs/msg/String[ignition.msgs.StringMsg',
            '/traffic_lights/trafik_isigi_3@std_msgs/msg/String[ignition.msgs.StringMsg',
            '/ground_truth/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
        ],
        remappings=[(joint_state_gz, '/joint_states')],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # ZED 2: Gazebo topic'leri zed-ros2-wrapper isimleriyle yayinlanir.
    # Ayni Gazebo topic'i birden fazla ROS ismine verilecegi icin (rgb = left gibi)
    # her isim seti ayri bir kopru dugumunde.
    IMG = 'sensor_msgs/msg/Image[ignition.msgs.Image'
    INFO = 'sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo'
    ZN = '/zed/zed_node'

    def zed_bridge(name, pairs):
        return Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name=name,
            arguments=[f'{gz}@{typ}' for gz, _, typ in pairs],
            remappings=[(gz, ros) for gz, ros, _ in pairs],
            parameters=[{'use_sim_time': True}],
            output='screen',
        )

    zed_bridges = [
        zed_bridge('zed_bridge', [
            ('/zed/left/image', f'{ZN}/rgb/image_rect_color', IMG),
            ('/zed/left/camera_info', f'{ZN}/rgb/camera_info', INFO),
            ('/zed/right/image', f'{ZN}/right/image_rect_color', IMG),
            ('/zed/right/camera_info', f'{ZN}/right/camera_info', INFO),
            ('/zed/left/depth_image', f'{ZN}/depth/depth_registered', IMG),
            ('/zed/cloud/points', f'{ZN}/point_cloud/cloud_registered',
             'sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked'),
            ('/zed/imu', f'{ZN}/imu/data', 'sensor_msgs/msg/Imu[ignition.msgs.IMU'),
        ]),
        zed_bridge('zed_bridge_left', [
            ('/zed/left/image', f'{ZN}/left/image_rect_color', IMG),
            ('/zed/left/camera_info', f'{ZN}/left/camera_info', INFO),
        ]),
        zed_bridge('zed_bridge_depth_info', [
            ('/zed/left/camera_info', f'{ZN}/depth/camera_info', INFO),
        ]),
        # Ikinci ZED (tabela kamerasi): sadece renkli + derinlik
        zed_bridge('zed_2_bridge', [
            ('/zed_2/left/image', '/zed_2/zed_node/rgb/image_rect_color', IMG),
            ('/zed_2/left/camera_info', '/zed_2/zed_node/rgb/camera_info', INFO),
            ('/zed_2/left/depth_image', '/zed_2/zed_node/depth/depth_registered', IMG),
        ]),
    ]

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(pkg, 'config', 'robotaksi.rviz')],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(use_rviz),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'world', default_value=os.path.join(pkg, 'worlds', f'{WORLD_NAME}.sdf'),
            description='Yuklenecek SDF dunya dosyasi'),
        DeclareLaunchArgument('rviz', default_value='false', description='RViz2 ac'),
        # Varsayilan baslangic: parkurun sol ust uzantisi, guneye bakarak, sag seritte
        DeclareLaunchArgument('x', default_value='-51.5'),
        DeclareLaunchArgument('y', default_value='55.0'),
        DeclareLaunchArgument('z', default_value='0.30'),
        DeclareLaunchArgument('yaw', default_value='-1.5708'),
        # DDS ayari: simulasyon + otonom dugumler ~12 ROS sureci acar; varsayilan CycloneDDS
        # ayari (~10 surec) yetmez ve bazi dugumler acilamaz/birbirini goremez.
        # Bu launch'in actigi butun dugumler katilimci siniri yukseltilmis ayari kullanir.
        SetEnvironmentVariable('CYCLONEDDS_URI', 'file://' + os.path.join(get_package_share_directory('robotaksi_sim'), 'config', 'cyclonedds_sim.xml')),
        AppendEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', models),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models),
        AppendEnvironmentVariable('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', plugins),
        AppendEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', plugins),
        gz_sim,
        robot_state_publisher,
        spawn,
        bridge,
        *zed_bridges,
        rviz,
    ])

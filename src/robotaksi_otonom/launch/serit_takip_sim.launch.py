"""Simulasyonda serit takibi: lane_following_node -> mux_node -> sim_arac_arayuzu_node -> /cmd_vel

Once simulasyonu baslat (ayri terminal):
  ros2 launch robotaksi_sim sim.launch.py x:=-51.5 y:=55 yaw:=-1.5708
Sonra:
  ros2 launch robotaksi_otonom serit_takip_sim.launch.py
  ros2 launch robotaksi_otonom serit_takip_sim.launch.py show_gui:=false speed:=2.0

Gercek aractaki zincirin aynisi; tek fark serial_comm_node yerine
sim_arac_arayuzu_node'un /cmd_vel yayinlamasi.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    show_gui = LaunchConfiguration('show_gui')
    speed = LaunchConfiguration('speed')
    image_topic = LaunchConfiguration('image_topic')
    sim_params = os.path.join(get_package_share_directory('robotaksi_otonom'), 'config', 'serit_sim.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('show_gui', default_value='true',
                              description='OpenCV pencereleri ve trackbar\'lar'),
        DeclareLaunchArgument('speed', default_value='1.5',
                              description='GAZ modunda arac hizi [m/s]'),
        DeclareLaunchArgument('image_topic', default_value='/zed/zed_node/rgb/image_rect_color',
                              description='Simulasyondaki ZED sol renkli goruntu topic\'i'),

        Node(
            package='robotaksi_otonom', executable='lane_following_node',
            # Gercek kodda abone olunan topic /zed_left_image_raw; simulasyon topic'ine esle
            remappings=[('/zed_left_image_raw', image_topic)],
            parameters=[sim_params, {
                'use_sim_time': True,
                'show_gui': ParameterValue(show_gui, value_type=bool),
            }],
            output='screen',
        ),
        Node(
            package='robotaksi_otonom', executable='mux_node',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='robotaksi_otonom', executable='sim_arac_arayuzu_node',
            parameters=[{
                'use_sim_time': True,
                'speed': ParameterValue(speed, value_type=float),
            }],
            output='screen',
        ),
    ])

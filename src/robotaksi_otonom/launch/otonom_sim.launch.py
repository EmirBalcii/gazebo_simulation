"""Simulasyonda otonom surus: waypoint haritasi + tabelaya gore anlik rota + lidar ile engelden kacma.

Once simulasyonu baslat (ayri terminal):
  ros2 launch robotaksi_sim sim.launch.py
Sonra:
  ros2 launch robotaksi_otonom otonom_sim.launch.py
  ros2 launch robotaksi_otonom otonom_sim.launch.py tabela_kaynagi:=model show_gui:=false

Zincir (gercek aractaki mux onceligiyle):
  tabela kaynagi -> /traffic_sign -> filtre_node -> /confirmed_sign -> rota_planlayici_node
  /confirmed_sign -> isik_kontrol_node -> brake_on / speed_on (kirmizi / yesil isik)
  rota_planlayici_node -> /rota/path -> waypoint_takip_node -> /pure_pursuit/angle  (mux 2. oncelik)
  lidar_engel_node -> /command/angle (manevrada)                                    (mux 1. oncelik)
  mux_node -> /steering_angle_topic -> sim_arac_arayuzu_node -> /cmd_vel

tabela_kaynagi:
  sim   : sim_tabela_node, tabelalarin gercek yerlerinden (varsayilan; tabela modeli sol/sag
          levhalari ayirt edemedigi icin)
  model : gercek tabela_node (YOLO, epoch34.onnx), ikinci ZED goruntusunden
Serit takibi (lane_following_node) artik arac surmuyor; serit:=true ile yine acilabilir
(mux'ta pure pursuit ondan oncelikli oldugu icin sadece izlemek icin).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    show_gui = ParameterValue(LaunchConfiguration('show_gui'), value_type=bool)
    speed = ParameterValue(LaunchConfiguration('speed'), value_type=float)
    sim_params = os.path.join(get_package_share_directory('robotaksi_otonom'), 'config', 'serit_sim.yaml')
    simt = {'use_sim_time': True}

    return LaunchDescription([
        # DDS ayari: simulasyon + otonom dugumler ~12 ROS sureci acar; varsayilan CycloneDDS
        # ayari (~10 surec) yetmez ve bazi dugumler acilamaz/birbirini goremez.
        # Bu launch'in actigi butun dugumler katilimci siniri yukseltilmis ayari kullanir.
        SetEnvironmentVariable('CYCLONEDDS_URI', 'file://' + os.path.join(get_package_share_directory('robotaksi_sim'), 'config', 'cyclonedds_sim.xml')),
        DeclareLaunchArgument('show_gui', default_value='true', description='OpenCV pencereleri'),
        DeclareLaunchArgument('speed', default_value='1.5', description='GAZ modunda hiz [m/s]'),
        DeclareLaunchArgument('tabela_kaynagi', default_value='model', description='sim | model'),
        DeclareLaunchArgument('engel', default_value='true', description='Lidar ile engelden kacma'),
        DeclareLaunchArgument('serit', default_value='false',
                              description='Serit takip dugumu (arac surmez, sadece izleme)'),

        # --- Tabela ---
        Node(package='robotaksi_otonom', executable='sim_tabela_node.py', name='sim_tabela_node',
             parameters=[simt], output='screen',
             condition=LaunchConfigurationEquals('tabela_kaynagi', 'sim')),
        Node(package='robotaksi_otonom', executable='tabela_node',
             remappings=[('/zed_left_image_raw_2', '/zed_2/zed_node/rgb/image_rect_color'),
                         ('/zed_depth_raw_2', '/zed_2/zed_node/depth/depth_registered')],
             parameters=[{**simt, 'show_gui': show_gui}], output='screen',
             condition=LaunchConfigurationEquals('tabela_kaynagi', 'model')),
        Node(package='robotaksi_otonom', executable='filtre_node', parameters=[simt], output='screen'),
        # Trafik isigi: /confirmed_sign kirmizi_isik -> brake_on, yesil_isik -> speed_on
        Node(package='robotaksi_otonom', executable='isik_kontrol_node', parameters=[simt], output='screen'),

        # --- Rota + waypoint takip ---
        Node(package='robotaksi_otonom', executable='rota_planlayici_node.py', name='rota_planlayici_node',
             parameters=[simt], output='screen'),
        Node(package='robotaksi_otonom', executable='waypoint_takip_node.py', name='waypoint_takip_node',
             parameters=[simt], output='screen'),

        # --- Lidar ile engelden kacma ---
        Node(package='robotaksi_otonom', executable='lidar_engel_node', parameters=[simt],
             condition=IfCondition(LaunchConfiguration('engel')), output='screen'),

        # --- Serit takip (istege bagli, arac surmez) ---
        Node(package='robotaksi_otonom', executable='lane_following_node',
             remappings=[('/zed_left_image_raw', '/zed/zed_node/rgb/image_rect_color')],
             parameters=[sim_params, {**simt, 'show_gui': show_gui}],
             condition=IfCondition(LaunchConfiguration('serit')), output='screen'),

        # --- Mux + arac arayuzu ---
        Node(package='robotaksi_otonom', executable='mux_node', parameters=[simt], output='screen'),
        Node(package='robotaksi_otonom', executable='sim_arac_arayuzu_node',
             parameters=[{**simt, 'speed': speed}], output='screen'),
    ])

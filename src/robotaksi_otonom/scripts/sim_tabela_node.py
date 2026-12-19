#!/usr/bin/env python3
"""
Simulasyon icin "kesin" tabela kaynagi.

Yon tabelalarinin dunyadaki yerlerini yol_agi.json'dan okur. Arac bir levhayi tabela
kamerasinin (ikinci ZED) gorus acisinda ve levhanin yuzu araca donukken gorurse,
/traffic_sign'a gercek tabela_node ile AYNI formatta yayin yapar:
    "sinif,mesafe_m,guven"      ornek: "soladon,4.21,0.90"
Boylece filtre_node ve rota planlayici degismeden calisir.

Neden: tabela modeli (epoch34.onnx) sol/sag yon levhalarini birbirinden ayirt edemiyor
(ayna goruntusu ayni sinifi aliyor). Model duzelince launch'ta tabela_kaynagi:=model
ile gercek tabela_node kullanilir.
"""
import json
import math
import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String


class SimTabela(Node):
    def __init__(self):
        super().__init__('sim_tabela_node')
        default = os.path.join(get_package_share_directory('robotaksi_sim'), 'config', 'yol_agi.json')
        path = self.declare_parameter('yol_agi', default).value
        # Tabela kamerasi (zed_2 sol lens) base_link'e gore
        self.cam_x = self.declare_parameter('kamera_x', 0.84).value
        self.cam_y = self.declare_parameter('kamera_y', 0.06).value
        self.cam_z = self.declare_parameter('kamera_yukseklik', 1.27).value
        self.hfov = self.declare_parameter('yatay_aci', 1.7605).value
        self.vfov = self.declare_parameter('dikey_aci', 1.19).value
        self.max_d = self.declare_parameter('max_mesafe', 15.0).value
        self.guven = self.declare_parameter('guven', 0.90).value
        self.signs = json.load(open(path))['tabelalar']
        self.pose = None
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 10)
        self.pub = self.create_publisher(String, '/traffic_sign', 10)
        self.create_timer(0.1, self.tick)     # tabela_node gibi 10 Hz
        self.get_logger().info(f'{len(self.signs)} tabela yuklendi ({path})')

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def tick(self):
        if self.pose is None:
            return
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        cx, cy = x + c * self.cam_x - s * self.cam_y, y + s * self.cam_x + c * self.cam_y
        for t in self.signs:
            dx, dy = t['x'] - cx, t['y'] - cy
            fwd = c * dx + s * dy             # kamera ileri ekseni boyunca (derinlik)
            lat = -s * dx + c * dy
            if fwd < 0.3 or math.hypot(fwd, lat) > self.max_d:
                continue
            if abs(math.atan2(lat, fwd)) > self.hfov / 2 - 0.05:
                continue
            if abs(math.atan2(t['levha_yukseklik'] - self.cam_z, fwd)) > self.vfov / 2:
                continue
            # levhanin yuzu (-Y, yaw kadar donmus) kameraya donuk mu?
            nx, ny = math.sin(t['yaw']), -math.cos(t['yaw'])
            d = math.hypot(dx, dy)
            if (nx * -dx + ny * -dy) / d < 0.5:
                continue
            self.pub.publish(String(data=f"{t['sinif']},{fwd:.2f},{self.guven:.2f}"))


def main():
    rclpy.init()
    rclpy.spin(SimTabela())


if __name__ == '__main__':
    main()

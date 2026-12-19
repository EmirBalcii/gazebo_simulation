#!/usr/bin/env python3
"""
Waypoint takibi (pure pursuit).

/rota/path (map cercevesi, rota planlayicidan) uzerinde, aracin rotaya en yakin noktasindan
rota boyunca 'bakis' metre ilerideki noktayi hedefler (arka aks = base_link); gereken teker acisini direksiyon komut
birimine cevirip /pure_pursuit/angle'a (std_msgs/Int32) yayinlar. Mux'ta pure pursuit
2. oncelik: lidar engel dugumu (/command/angle) manevra yaparken onu ezer.

Bakis mesafesi (4.5 m) aracin en kucuk donus yaricapindan (~2.45 m) belirgin buyuk olmali;
yoksa rotaya acili yaklasirken hedef donus dairesinin icinde kalir.

Komut birimi gercek araçtaki gibi: 90 civari duz, >90 saga (sim_arac_arayuzu ile ayni
donusum: komut = 92 - teker_derece / 31.5 * 73).
"""
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Int32


class WaypointTakip(Node):
    def __init__(self):
        super().__init__('waypoint_takip_node')
        self.L = self.declare_parameter('wheel_base', 1.5).value
        self.look = self.declare_parameter('bakis_mesafesi', 4.5).value
        self.center = self.declare_parameter('steer_center', 92.0).value
        self.range = self.declare_parameter('steer_range', 73.0).value
        self.max_deg = self.declare_parameter('max_wheel_angle_deg', 31.5).value
        self.path = None
        self.pose = None
        self.create_subscription(Path, '/rota/path', self.on_path, 1)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 10)
        self.pub = self.create_publisher(Int32, '/pure_pursuit/angle', 10)
        self.create_timer(0.05, self.tick)      # 20 Hz
        self.get_logger().info(f'Waypoint takip basladi (bakis {self.look} m)')

    def on_path(self, m):
        if m.poses:
            self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses])

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def tick(self):
        if self.path is None or self.pose is None or len(self.path) < 2:
            return
        x, y, yaw = self.pose
        d = np.hypot(self.path[:, 0] - x, self.path[:, 1] - y)
        i0 = int(np.argmin(d))
        # Hedef: rotada en yakin noktadan itibaren ROTA BOYUNCA 'bakis' metre ileride.
        # (Araca duz mesafeyle secilirse, arac rotaya acili/kaymisken geride kalan bir nokta
        #  secilebilir; hedef donus dairesinin icine duserse arac yerinde daire cizer.)
        seg = np.hypot(np.diff(self.path[i0:, 0]), np.diff(self.path[i0:, 1]))
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        k = int(np.searchsorted(acc, self.look))
        j = min(i0 + k, len(self.path) - 1)
        tx, ty = self.path[j]
        dx, dy = tx - x, ty - y
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = c * dx + s * dy, -s * dx + c * dy     # arac cercevesi
        Ld = max(math.hypot(fx, fy), 0.5)
        alpha = math.atan2(fy, fx)
        wheel = math.atan2(2.0 * self.L * math.sin(alpha), Ld)   # sola pozitif
        cmd = self.center - math.degrees(wheel) / self.max_deg * self.range
        self.pub.publish(Int32(data=int(round(min(165, max(25, cmd))))))


def main():
    rclpy.init()
    rclpy.spin(WaypointTakip())


if __name__ == '__main__':
    main()

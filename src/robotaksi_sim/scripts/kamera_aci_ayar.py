#!/usr/bin/env python3
"""
ZED kamera egimi ve yuksekligini canli ayarlama penceresi.

ZED goruntusunu gosterir; kaydiricilarla kamera egimini (derece) ve tavandaki
ayagin uzunlugunu (cm) degistirirsin, kamera simulasyonda aninda hareket eder.
Begendigin degerleri kalici yapmak icin pencerede yazan tilt/mast degerlerini
urdf/robotaksi.urdf.xacro'daki <xacro:zed2 ... tilt="..." mast="..."/> satirina yaz.

Kullanim (simulasyon acikken):
  ros2 run robotaksi_sim kamera_aci_ayar.py
Tuslar: q / ESC = cik
"""
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64

WIN = 'Kamera Ayari'
TILT_JOINT, HEIGHT_JOINT = 'zed_tilt_joint', 'zed_height_joint'
TILT_MIN, TILT_MAX = -20, 80        # derece  (eklem limiti -0.35 .. 1.40 rad)
H_MIN, H_MAX = 0, 60                # cm      (eklem limiti 0 .. 0.60 m)
TB_TILT, TB_H = 'egim (derece) +20', 'ayak (cm)'


class Eklem:
    """Bir eklemin olculen degeri, hedefi ve 'oturdu mu' kontrolu."""

    def __init__(self):
        self.actual = None
        self.target = None
        self.recent = []

    def update(self, value):
        self.actual = value
        self.recent = (self.recent + [value])[-20:]

    def settled(self, tol):
        return len(self.recent) == 20 and max(self.recent) - min(self.recent) < tol


class KameraAyar(Node):
    def __init__(self):
        super().__init__('kamera_aci_ayar')
        self.declare_parameter('image_topic', '/zed/zed_node/rgb/image_rect_color')
        topic = self.get_parameter('image_topic').value
        self.pub_tilt = self.create_publisher(Float64, '/zed_tilt/command', 10)
        self.pub_h = self.create_publisher(Float64, '/zed_height/command', 10)
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.image = None
        self.tilt = Eklem()   # derece
        self.h = Eklem()      # cm
        self.sliders = False
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 960, 640)
        self.create_timer(0.05, self.loop)
        self.create_timer(0.2, self.publish_targets)   # hedefleri duzenli tekrarla
        self.get_logger().info(f'{topic} gosteriliyor; kaydiricilarla egim ve yuksekligi ayarla (q = cik)')

    def on_image(self, msg):
        if msg.encoding not in ('rgb8', 'bgr8'):
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        self.image = img[..., ::-1].copy() if msg.encoding == 'rgb8' else img.copy()

    def on_joints(self, msg):
        if TILT_JOINT in msg.name:
            self.tilt.update(math.degrees(msg.position[msg.name.index(TILT_JOINT)]))
        if HEIGHT_JOINT in msg.name:
            self.h.update(100.0 * msg.position[msg.name.index(HEIGHT_JOINT)])
        # Kaydiricilari, kamera simulasyon acilisinda hedefine oturduktan sonra
        # o anki degerlerden baslat
        if not self.sliders and self.tilt.settled(0.3) and self.h.settled(0.3):
            self.tilt.target = round(self.tilt.actual)
            self.h.target = round(self.h.actual)
            cv2.createTrackbar(TB_TILT, WIN, int(self.tilt.target - TILT_MIN), TILT_MAX - TILT_MIN, lambda v: None)
            cv2.createTrackbar(TB_H, WIN, int(self.h.target - H_MIN), H_MAX - H_MIN, lambda v: None)
            self.sliders = True

    def publish_targets(self):
        if self.tilt.target is not None:
            self.pub_tilt.publish(Float64(data=math.radians(self.tilt.target)))
        if self.h.target is not None:
            self.pub_h.publish(Float64(data=self.h.target / 100.0))

    def loop(self):
        if self.sliders:
            t = cv2.getTrackbarPos(TB_TILT, WIN) + TILT_MIN
            hh = cv2.getTrackbarPos(TB_H, WIN) + H_MIN
            if t != self.tilt.target or hh != self.h.target:
                self.tilt.target, self.h.target = t, hh
                self.publish_targets()
        if self.image is None:
            frame = np.zeros((360, 640, 3), np.uint8)
            cv2.putText(frame, 'goruntu bekleniyor...', (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        else:
            frame = self.image.copy()
            h, w = frame.shape[:2]
            cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
            lines = []
            if self.tilt.actual is not None:
                lines.append(f'egim: hedef {self.tilt.target if self.tilt.target is not None else "-"}'
                             f'  gercek {self.tilt.actual:.1f} derece')
            if self.h.actual is not None:
                lines.append(f'ayak: hedef {self.h.target if self.h.target is not None else "-"}'
                             f'  gercek {self.h.actual:.1f} cm')
            if self.tilt.target is not None and self.h.target is not None:
                lines.append(f'URDF: tilt="{math.radians(self.tilt.target):.3f}" mast="{self.h.target / 100:.2f}"')
            for i, txt in enumerate(lines):
                y = 45 + i * 45
                cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WIN, frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            raise SystemExit


def main():
    rclpy.init()
    node = KameraAyar()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

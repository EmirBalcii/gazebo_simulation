#!/usr/bin/env python3
"""
A* ile tabelaya gore anlik rota planlayici.

YOL AGI (robotaksi_sim/config/yol_agi.json)
  Kenarlar: 'serit' (iki yonlu yollarin her seridi) ve 'baglanti' (kavsakta bir seritten
  digerine donus yolu, donus etiketi: sag / sol / duz). Waypoint'ler 0.4 m aralikli.

A* GRAFI
  Her kenar bir arama dugumu. Gecisler:  serit -> (o seridin sonundaki kavsagin) baglantilari
                                          baglanti -> bagladigi serit
  g (maliyet)   = gecilen kenarlarin uzunlugu [m] + donus cezasi (sol 4 m, sag 2 m)
  h (sezgisel)  = kenarin bitisinden hedefe kus ucusu mesafe. Yol bundan kisa olamayacagi icin
                  h hicbir zaman abartmaz (kabul edilebilir) -> A* en kisa yolu garanti eder.

TABELALAR = KISIT
  /confirmed_sign'dan onaylanan tabela bir kavsaga kural olarak eklenir (izin verilen donusler).
  Tabelalarin dunyadaki yeri BILINMEZ (rastgele konabilir); hangi kavsaga ait oldugu YOLO'nun
  (/traffic_sign) olctugu mesafeden bulunur: arac konumundan tabela mesafesi kadar ilerideki
  nokta rota boyunca hesaplanir, o noktadan sonra gelen ilk kavsak tabelanin kavsagidir.
  Mesafe yoksa aracin bulundugu seridin sonundaki kavsak varsayilir.
  Kural eklenince A* hemen yeniden calisir.
    sag, sagadon -> {sag}      sol, soladon -> {sol}       zileri -> {duz}
    sagnot -> sag yasak        solnot -> sol yasak
    ileri_ve_sag -> {duz, sag} ileri_ve_sol -> {duz, sol}
  Kavsaga girilince kural tuketilir ve /gorev_tamamlandi yayinlanir (filtre_node ayni tabelayi
  sonra tekrar onaylayabilsin - gercek aractaki command_node gibi).

GOREV
  'hedefler' parametresi: sirayla gidilecek seritler ("J6->J10" gibi). Hedef seridin sonuna
  yaklasilinca siradakine gecilir; gorev bitince (gorev_bitince_dur) /brake_on cagrilir.

mod:=kural  hedef yok, tabela varsa ona uy yoksa duz > sag > sol.

Konum: /ground_truth/odom (map). Gercek aracta RTK GPS + IMU.
Yayinlar: /rota/path (onumuzdeki ~60 m), /rota/a_yildiz (hedefe kadar butun rota),
          /rota/durum (okunur ozet)
"""
import heapq
import json
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

ALL = {'sag', 'sol', 'duz'}
SIGN_RULES = {
    'sag': {'sag'}, 'sagadon': {'sag'}, 'sol': {'sol'}, 'soladon': {'sol'}, 'zileri': {'duz'},
    'sagnot': ALL - {'sag'}, 'solnot': ALL - {'sol'},
    'ileri_ve_sag': {'duz', 'sag'}, 'ileri_ve_sol': {'duz', 'sol'},
}
TR = {'sag': 'SAGA', 'sol': 'SOLA', 'duz': 'DUZ'}
TURN_COST = {'sol': 4.0, 'sag': 2.0, 'duz': 0.0}
CAM_AHEAD = 0.84     # tabela kamerasinin base_link'in onundeki mesafesi [m]
DIST_TOL = 2.0       # tabela kavsagin giris cizgisinden bu kadar once/sonra olabilir [m]
DIST_MEMORY = 2.5    # tabela mesafesi icin bakilan son olcumler [s]
DEFAULT_GOALS = ['J6->J10', 'J13->J12', 'J2->J1']   # tunel, sag yoldaki durak cebinin onu, baslangica donus


class RotaPlanlayici(Node):
    def __init__(self):
        super().__init__('rota_planlayici_node')
        default = os.path.join(get_package_share_directory('robotaksi_sim'), 'config', 'yol_agi.json')
        path = self.declare_parameter('yol_agi', default).value
        self.mode = self.declare_parameter('mod', 'astar').value
        self.ahead = self.declare_parameter('ileri_mesafe', 60.0).value
        goals = self.declare_parameter('hedefler', DEFAULT_GOALS).value
        self.stop_at_end = self.declare_parameter('gorev_bitince_dur', True).value

        g = json.load(open(path))
        self.edges = {e['id']: e for e in g['kenarlar']}
        for e in self.edges.values():
            e['pts'] = np.array(e['points'])
            d = np.diff(e['pts'], axis=0)
            hdg = np.arctan2(d[:, 1], d[:, 0])
            e['hdg'] = np.append(hdg, hdg[-1]) if len(hdg) else np.zeros(len(e['pts']))
            e['len'] = float(np.sum(np.hypot(d[:, 0], d[:, 1]))) if len(d) else 0.0
            e['cum'] = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))]) if len(d) else np.zeros(1)
        self.opts = {}       # serit id -> {donus: baglanti}
        for e in self.edges.values():
            if e['tur'] == 'baglanti':
                self.opts.setdefault(e['in_edge'], {})[e['donus']] = e
        lane_by_name = {f"{e['from']}->{e['to']}": e['id'] for e in self.edges.values() if e['tur'] == 'serit'}
        self.goals = []
        for name in goals:
            if name in lane_by_name:
                self.goals.append((name, lane_by_name[name]))
            else:
                self.get_logger().error(f'Bilinmeyen hedef serit: {name} (ornek: J6->J10)')
        self.goal_i = 0

        self.pose = None
        self.cur = None          # (kenar id, sira)
        self.rules = {}          # serit id -> (izinli donusler, tabela adi)
        self.route = []          # A* sonucu: kenar id listesi (aracin bulundugu kenardan baslar)
        self.need_plan = True
        self.last_conn = None
        self.done = False
        self.seen = deque(maxlen=200)   # (zaman, sinif, mesafe) YOLO ham olcumleri

        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 10)
        self.create_subscription(String, '/confirmed_sign', self.on_sign, 10)
        self.create_subscription(String, '/traffic_sign', self.on_raw_sign, 50)
        self.path_pub = self.create_publisher(Path, '/rota/path', 1)
        self.full_pub = self.create_publisher(Path, '/rota/a_yildiz', 1)
        self.state_pub = self.create_publisher(String, '/rota/durum', 10)
        self.reset_pub = self.create_publisher(String, '/gorev_tamamlandi', 10)
        self.brake = self.create_client(Trigger, 'brake_on')
        self.create_timer(0.1, self.tick)
        hd = ', '.join(n for n, _ in self.goals) if self.mode == 'astar' else '-'
        self.get_logger().info(f'Yol agi: {len(self.edges)} kenar | mod: {self.mode} | hedefler: {hd}')

    # ------------------------------------------------------------------ girdiler
    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def on_raw_sign(self, m):
        """tabela_node ham cikisi 'sinif,mesafe,guven': mesafeyi hatirla (filtre mesafeyi atiyor)."""
        parts = m.data.split(',')
        if len(parts) < 3:
            return
        try:
            d = float(parts[1])
        except ValueError:
            return
        if d > 0.0 and math.isfinite(d):
            self.seen.append((time.monotonic(), parts[0], d))

    def sign_distance(self, sign):
        now = time.monotonic()
        ds = sorted(d for t, c, d in self.seen if c == sign and now - t <= DIST_MEMORY)
        return ds[len(ds) // 2] if ds else None

    def lanes_ahead(self):
        """Aracin onunden gecen seritler ve her birinin sonuna (arac konumundan) rota mesafesi."""
        eid, idx = self.cur
        e = self.edges[eid]
        out, dist = [], float(e['cum'][-1] - e['cum'][min(idx, len(e['cum']) - 1)])
        if e['tur'] == 'serit':
            out.append((eid, dist))
        route = self.route if eid in self.route else [eid]
        k = route.index(eid)
        for nid in route[k + 1:]:
            n = self.edges[nid]
            dist += n['len']
            if n['tur'] == 'serit':
                out.append((nid, dist))
        if e['tur'] == 'baglanti' and not out:           # kavsak icindeyiz, rota bilinmiyor
            out.append((e['out_edge'], dist + self.edges[e['out_edge']]['len']))
        return out

    def sign_lane(self, sign):
        """Tabelanin ait oldugu kavsagin giris seridi (YOLO mesafesine gore)."""
        lanes = self.lanes_ahead()
        d = self.sign_distance(sign)
        if d is None or not lanes:
            return lanes[0][0], None
        s = d + CAM_AHEAD
        for lane, end in lanes:
            if end >= s - DIST_TOL:
                return lane, d
        return lanes[-1][0], d

    def drop_rule(self, lane, why):
        allowed, sign = self.rules.pop(lane)
        self.reset_pub.publish(String(data=sign))       # filtre ayni tabelayi tekrar onaylayabilsin
        self.get_logger().info(f'Tabela kurali birakildi ({sign}, {self.edges[lane]["to"]}): {why}')

    def on_sign(self, m):
        allowed = SIGN_RULES.get(m.data)
        if allowed is None or self.cur is None:
            self.reset_pub.publish(String(data=m.data))  # yon tabelasi degil: filtre kilitlenmesin
            return
        lane, d = self.sign_lane(m.data)
        if lane in self.rules and self.rules[lane][1] != m.data:
            self.drop_rule(lane, 'ayni kavsakta yeni tabela')
        self.rules[lane] = (allowed, m.data)
        node = self.edges[lane]['to']
        dtxt = f'{d:.1f} m' if d is not None else 'mesafe yok'
        self.get_logger().warn(f"Tabela: {m.data} ({dtxt}) -> {node} kavsaginda izinli: "
                               f"{', '.join(TR[t] for t in sorted(allowed))}")
        self.need_plan = True

    # ------------------------------------------------------------------ A*
    def allowed_conns(self, lane):
        opts = self.opts.get(lane, {})
        if lane in self.rules:
            ok = {t: c for t, c in opts.items() if t in self.rules[lane][0]}
            return ok if ok else opts          # tabela bu kavsakta gecersizse kisit yok say
        return opts

    def astar(self, start, goal):
        """start/goal: kenar id. Doner: start..goal kenar listesi (yoksa [])."""
        gx, gy = self.edges[goal]['pts'][-1]

        def h(eid):
            x, y = self.edges[eid]['pts'][-1]
            return math.hypot(x - gx, y - gy)

        openq = [(h(start), 0.0, start)]
        came = {start: None}
        best = {start: 0.0}
        while openq:
            _, gcost, eid = heapq.heappop(openq)
            if eid == goal:
                route = []
                while eid is not None:
                    route.append(eid)
                    eid = came[eid]
                return route[::-1]
            if gcost > best[eid]:
                continue
            e = self.edges[eid]
            if e['tur'] == 'serit':
                succ = [(c['id'], c['len'] + TURN_COST[c['donus']]) for c in self.allowed_conns(eid).values()]
            else:
                succ = [(e['out_edge'], self.edges[e['out_edge']]['len'])]
            for nid, w in succ:
                ng = gcost + w
                if ng < best.get(nid, 1e18):
                    best[nid] = ng
                    came[nid] = eid
                    heapq.heappush(openq, (ng + h(nid), ng, nid))
        return []

    def rule_route(self, start):
        """mod=kural: tabela varsa ona, yoksa duz > sag > sol; ~ileri_mesafe kadar."""
        route, length, eid = [start], 0.0, start
        while length < self.ahead:
            e = self.edges[eid]
            if e['tur'] == 'baglanti':
                eid = e['out_edge']
            else:
                opts = self.allowed_conns(eid)
                c = next((opts[t] for t in ('duz', 'sag', 'sol') if t in opts), None)
                if c is None:
                    break
                eid = c['id']
            route.append(eid)
            length += self.edges[eid]['len']
        return route

    def plan(self):
        start = self.cur[0]
        if self.mode != 'astar':
            self.route = self.rule_route(start)
            return
        if self.goal_i >= len(self.goals):
            self.route = self.rule_route(start)
            return
        name, goal = self.goals[self.goal_i]
        r = self.astar(start, goal)
        if not r and self.rules:
            self.get_logger().error(f'A*: tabela kurallariyla {name} hedefine yol yok, kurallar birakiliyor')
            for lane in list(self.rules):
                self.drop_rule(lane, 'hedefe ulasilamiyor')
            r = self.astar(start, goal)
        if not r:
            self.get_logger().error(f'A*: {name} hedefine yol bulunamadi')
            self.route = self.rule_route(start)
            return
        self.route = r
        turns = [f"{self.edges[e]['node']}:{TR[self.edges[e]['donus']]}" for e in r if self.edges[e]['tur'] == 'baglanti']
        L = sum(self.edges[e]['len'] for e in r)
        self.get_logger().info(f"A* -> {name}: {L:.0f} m, {len(turns)} kavsak [{' '.join(turns)}]")
        self.publish_path(self.full_pub, r, 0, 1e9)

    # ------------------------------------------------------------------ konum
    def nearest(self, eid, x, y, yaw):
        e = self.edges[eid]
        d = np.hypot(e['pts'][:, 0] - x, e['pts'][:, 1] - y)
        dh = np.abs((e['hdg'] - yaw + np.pi) % (2 * np.pi) - np.pi)
        d = d + 3.0 * (dh > math.radians(60))
        i = int(np.argmin(d))
        return d[i], i

    def localize(self):
        x, y, yaw = self.pose
        if self.cur is None:
            best = min(((self.nearest(eid, x, y, yaw), eid) for eid, e in self.edges.items()
                        if e['tur'] == 'serit'), key=lambda t: t[0][0])
            self.cur = (best[1], best[0][1])
            self.need_plan = True
            return
        eid, _ = self.cur
        # adaylar: bulundugum kenar + planli rotada sonraki iki kenar (kavsakta butun donusler ayni
        # noktadan basladigi icin sadece PLANLANAN donus aday olur)
        cands = [eid]
        if eid in self.route:
            k = self.route.index(eid)
            cands += self.route[k + 1:k + 3]
        res = [(self.nearest(c, x, y, yaw), c) for c in cands]
        (dist, i), c = min(res, key=lambda t: t[0][0])
        (d0, i0), _ = res[0]
        if c != eid and d0 < dist + 0.15 and i0 < len(self.edges[eid]['pts']) - 1:
            c, i = eid, i0
        if dist > 4.0 and d0 > 4.0:              # rotadan cikmisiz: bastan konumlan + yeniden planla
            self.get_logger().warn('Rotadan cikildi, yeniden konumlaniliyor')
            self.cur = None
            return self.localize()
        self.cur = (c, i)

    # ------------------------------------------------------------------ yayin
    def publish_path(self, pub, route, idx, max_len):
        pts, length = [], 0.0
        for k, eid in enumerate(route):
            p = self.edges[eid]['pts'][idx if k == 0 else 0:]
            pts.append(p)
            length += len(p) * 0.4
            if length > max_len:
                break
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for p in np.concatenate(pts):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(p[0]), float(p[1])
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        pub.publish(msg)

    # ------------------------------------------------------------------ dongu
    def tick(self):
        if self.pose is None:
            return
        self.localize()
        eid, idx = self.cur
        e = self.edges[eid]

        # Kavsaga girildi: o kavsagin tabela kuralini tuket
        if e['tur'] == 'baglanti' and self.last_conn != eid:
            self.last_conn = eid
            note = ''
            if e['in_edge'] in self.rules:
                allowed, sign = self.rules.pop(e['in_edge'])
                note = f' (tabela {sign} {"uygulandi" if e["donus"] in allowed else "gecersiz"})'
                self.reset_pub.publish(String(data=sign))
            self.get_logger().info(f"Kavsak {e['node']}: {TR[e['donus']]}{note}")

        # Hedefe varildi mi?
        if self.mode == 'astar' and self.goal_i < len(self.goals):
            name, goal = self.goals[self.goal_i]
            if eid == goal and idx >= len(e['pts']) - 8:
                self.get_logger().warn(f'Hedefe varildi: {name} ({self.goal_i + 1}/{len(self.goals)})')
                self.goal_i += 1
                self.need_plan = True
                if self.goal_i >= len(self.goals) and self.stop_at_end and not self.done:
                    self.done = True
                    self.get_logger().warn('Gorev tamamlandi, fren')
                    if self.brake.service_is_ready():
                        self.brake.call_async(Trigger.Request())

        if self.need_plan or eid not in self.route or (self.mode != 'astar' and len(self.route) < 4):
            self.need_plan = False
            self.plan()
        if eid in self.route:
            k = self.route.index(eid)
            if k:
                self.route = self.route[k:]        # gecilen kenarlari at
        for lane in list(self.rules):              # rotanin disinda kalan (gecilmis/yanlis) kurallar
            if lane not in self.route:
                self.drop_rule(lane, 'rotada degil')
        self.publish_path(self.path_pub, self.route, idx, self.ahead)

        where = f"{e['from']}->{e['to']}" if e['tur'] == 'serit' else f"kavsak {e['node']} ({TR[e['donus']]})"
        nxt = next((self.edges[r] for r in self.route[1:] if self.edges[r]['tur'] == 'baglanti'), None)
        nt = f"{nxt['node']}'de {TR[nxt['donus']]}" if nxt else '-'
        hd = self.goals[self.goal_i][0] if self.mode == 'astar' and self.goal_i < len(self.goals) else '-'
        kural = ', '.join(f"{self.edges[l]['to']}:{s}" for l, (_, s) in self.rules.items()) or '-'
        self.state_pub.publish(String(data=f'konum: {where} | siradaki: {nt} | hedef: {hd} | tabela kurali: {kural}'))


def main():
    rclpy.init()
    rclpy.spin(RotaPlanlayici())


if __name__ == '__main__':
    main()

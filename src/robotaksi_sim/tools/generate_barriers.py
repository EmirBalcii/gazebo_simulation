#!/usr/bin/env python3
"""
Plastik (su dolgulu) yol bariyeri / duba modellerini uretir.

Cikti:
  models/duba/            tek kirmizi duba  (elle yerlestirmek icin)
  models/duba_beyaz/      tek beyaz duba
  models/duba_cevre/      parkurun dis cevresini saran kirmizi-beyaz duba dizisi
                          (tek model: 2 gorsel mesh + duba basina 1 carpisma kutusu)

Cevre: yol maskesinin (parkur STL + EXTRA_ROAD) dis konturu, yol kenarindan
OFFSET kadar disariya kaydirilir; dubalar bu hat boyunca uc uca dizilir.

Gereken: numpy, opencv-python
Kullanim: python3 tools/generate_barriers.py
"""
import os
import struct
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_parkur_texture import EXTRA_ROAD, load_tris  # noqa: E402

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- Ayarlar ----------------
LENGTH = 1.80        # duba uzunlugu [m]
GAP = 0.03           # dubalar arasi bosluk [m]
OFFSET = 0.75        # duba merkez hatti ile yol kenari arasi [m]
RES = 0.05           # kontur hesaplama cozunurlugu [m/piksel]
MIN_CLEAR = 0.35     # duba merkez hattinin yola en fazla bu kadar yaklasmasina izin ver

RED = ('0.70 0.16 0.24 1', '0.86 0.22 0.32 1')     # fotograftaki pembe-kirmizi
WHITE = ('0.85 0.85 0.85 1', '0.96 0.96 0.96 1')

# Jersey profili (yarim genislik, yukseklik) [m]; Y'ye gore simetrik
PROFILE_HALF = [(0.25, 0.00), (0.25, 0.07), (0.20, 0.24), (0.115, 0.66),
                (0.10, 0.74), (0.075, 0.785), (0.04, 0.80)]


def profile_polygon():
    right = [(w, z) for w, z in PROFILE_HALF]
    left = [(-w, z) for w, z in reversed(PROFILE_HALF)]
    return np.array(right + left)          # saat yonunun tersi (Y-Z duzleminde)


def barrier_tris(L=LENGTH):
    """Orijin: taban merkezi; uzun eksen X. Profil disbukey -> uc kapaklar fan ile."""
    P = profile_polygon()
    n = len(P)
    x0, x1 = -L / 2, L / 2
    tris = []
    # yan yuzler
    for i in range(n):
        (ya, za), (yb, zb) = P[i], P[(i + 1) % n]
        a0, b0 = (x0, ya, za), (x0, yb, zb)
        a1, b1 = (x1, ya, za), (x1, yb, zb)
        tris += [(a0, b0, b1), (a0, b1, a1)]
    # uc kapaklar
    for i in range(1, n - 1):
        tris.append(((x0, *P[0]), (x0, *P[i + 1]), (x0, *P[i])))
        tris.append(((x1, *P[0]), (x1, *P[i]), (x1, *P[i + 1])))
    T = np.array(tris, dtype=np.float64)
    # normalleri disa baktir (merkezden uzaga)
    c = np.array([0, 0, 0.35])
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = np.einsum('ij,ij->i', nrm, T.mean(1) - c) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T


def write_stl(path, tris):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dt = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    out = np.zeros(len(tris), dtype=dt)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    out['n'] = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0)
    out['v'] = tris
    with open(path, 'wb') as f:
        f.write(b'robotaksi duba'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        f.write(out.tobytes())


def material(m):
    return (f'<material><ambient>{m[0]}</ambient><diffuse>{m[1]}</diffuse>'
            f'<specular>0.3 0.3 0.3 1</specular></material>')


def single_model(name, mat, desc):
    d = os.path.join(PKG, 'models', name)
    write_stl(os.path.join(d, 'meshes', 'duba.stl'), barrier_tris())
    open(os.path.join(d, 'model.sdf'), 'w').write(f'''<?xml version="1.0"?>
<!-- {desc}. Orijin: taban merkezi, uzun eksen X. tools/generate_barriers.py ile uretilir. -->
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <geometry><mesh><uri>model://{name}/meshes/duba.stl</uri></mesh></geometry>
        {material(mat)}
      </visual>
      <collision name="collision">
        <pose>0 0 0.4 0 0 0</pose>
        <geometry><box><size>{LENGTH} 0.45 0.8</size></box></geometry>
      </collision>
    </link>
  </model>
</sdf>
''')
    open(os.path.join(d, 'model.config'), 'w').write(f'''<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.8">model.sdf</sdf>
  <description>{desc}. {LENGTH} x 0.5 x 0.8 m.</description>
</model>
''')


def outer_path():
    """Yol maskesinin dis konturunu OFFSET kadar disari kaydirilmis kapali hat [m]."""
    T = load_tris(os.path.join(PKG, 'models', 'parkur', 'meshes', 'parkur.stl'))
    pad = OFFSET + 3.0
    xmin, ymin = T[..., 0].min() - pad, T[..., 1].min() - pad
    xmax, ymax = T[..., 0].max() + pad, T[..., 1].max() + pad
    W, H = int((xmax - xmin) / RES) + 1, int((ymax - ymin) / RES) + 1

    def to_px(x, y):
        return (x - xmin) / RES, (ymax - y) / RES

    mask = np.zeros((H, W), np.uint8)
    cx, cy = to_px(T[..., 0], T[..., 1])
    for p in np.round(np.stack([cx, cy], -1) * 16).astype(np.int32):
        cv2.fillConvexPoly(mask, p, 255, lineType=cv2.LINE_8, shift=4)
    for ex0, ey0, ex1, ey1 in EXTRA_ROAD:
        c0, r0 = to_px(ex0, ey1)
        c1, r1 = to_px(ex1, ey0)
        cv2.rectangle(mask, (int(round(c0)), int(round(r0))), (int(round(c1)), int(round(r1))), 255, -1)
    # yolun disina olan mesafe -> OFFSET esik
    dist_out = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * RES
    grown = ((mask > 0) | (dist_out <= OFFSET)).astype(np.uint8)
    cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    pts = np.stack([xmin + c[:, 0] * RES, ymax - c[:, 1] * RES], -1)
    # hafif yumusatma (piksel merdivenini gider)
    k = 7
    ext = np.concatenate([pts[-k:], pts, pts[:k]])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    pts = np.stack([np.convolve(ext[:, i], ker, 'valid') for i in range(2)], -1)

    def road_dist(q):
        cc, rr = to_px(q[:, 0], q[:, 1])
        cc = np.clip(np.round(cc).astype(int), 0, W - 1)
        rr = np.clip(np.round(rr).astype(int), 0, H - 1)
        return dist_out[rr, cc]
    return pts, road_dist


def place_along(pts, road_dist):
    """Kapali hat boyunca uc uca duba pozlari (x, y, yaw)."""
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    closed = np.vstack([pts, pts[:1]])

    def at(t):
        t = t % total
        return np.array([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])

    # kirisin (iki uc arasi) LENGTH olmasi icin adimi ayarla
    poses = []
    t = 0.0
    while t < total - 0.5:
        a = at(t)
        lo, hi = t + LENGTH * 0.9, t + LENGTH * 2.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if np.linalg.norm(at(mid) - a) < LENGTH:
                lo = mid
            else:
                hi = mid
        t_end = (lo + hi) / 2
        b = at(t_end)
        c = (a + b) / 2
        poses.append((c[0], c[1], float(np.arctan2(b[1] - a[1], b[0] - a[0]))))
        # bir sonrakine kadar kucuk bosluk
        lo2, hi2 = t_end, t_end + 0.5
        for _ in range(30):
            mid = (lo2 + hi2) / 2
            if np.linalg.norm(at(mid) - b) < GAP:
                lo2 = mid
            else:
                hi2 = mid
        t = (lo2 + hi2) / 2
    # halka kapanisinda son duba ilkiyle cakisiyorsa at
    if len(poses) > 1:
        (x0_, y0_, _), (x1_, y1_, _) = poses[0], poses[-1]
        if np.hypot(x1_ - x0_, y1_ - y0_) < LENGTH:
            poses.pop()
    # yola tasan dubalari kontrol et (orta nokta + uclar)
    bad = 0
    for x, y, yaw in poses:
        d = np.array([np.cos(yaw), np.sin(yaw)])
        q = np.array([[x, y], [x, y] + d * LENGTH / 2, [x, y] - d * LENGTH / 2])
        if road_dist(q).min() < MIN_CLEAR:
            bad += 1
            print(f'  uyari: ({x:.2f}, {y:.2f}) yola {road_dist(q).min():.2f} m')
    return poses, bad


def main():
    single_model('duba', RED, 'Kirmizi plastik yol bariyeri (duba)')
    single_model('duba_beyaz', WHITE, 'Beyaz plastik yol bariyeri (duba)')

    pts, road_dist = outer_path()
    poses, bad = place_along(pts, road_dist)
    base = barrier_tris()
    groups = {0: [], 1: []}
    cols = ''
    for i, (x, y, yaw) in enumerate(poses):
        c, s_ = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        groups[i % 2].append(base @ R.T + [x, y, 0])
        cols += (f'      <collision name="c{i}"><pose>{x:.3f} {y:.3f} 0.4 0 0 {yaw:.4f}</pose>'
                 f'<geometry><box><size>{LENGTH} 0.45 0.8</size></box></geometry></collision>\n')
    d = os.path.join(PKG, 'models', 'duba_cevre')
    write_stl(os.path.join(d, 'meshes', 'kirmizi.stl'), np.concatenate(groups[0]))
    write_stl(os.path.join(d, 'meshes', 'beyaz.stl'), np.concatenate(groups[1]))
    open(os.path.join(d, 'model.sdf'), 'w').write(f'''<?xml version="1.0"?>
<!--
  Parkurun dis cevresini saran kirmizi-beyaz duba dizisi ({len(poses)} duba).
  Koordinatlar dunya cercevesinde (modeli 0 0 0 pozunda ekle).
  tools/generate_barriers.py ile uretilir; elle duzenleme.
-->
<sdf version="1.8">
  <model name="duba_cevre">
    <static>true</static>
    <link name="link">
      <visual name="kirmizi">
        <geometry><mesh><uri>model://duba_cevre/meshes/kirmizi.stl</uri></mesh></geometry>
        {material(RED)}
      </visual>
      <visual name="beyaz">
        <geometry><mesh><uri>model://duba_cevre/meshes/beyaz.stl</uri></mesh></geometry>
        {material(WHITE)}
      </visual>
{cols}    </link>
  </model>
</sdf>
''')
    open(os.path.join(d, 'model.config'), 'w').write('''<?xml version="1.0"?>
<model>
  <name>duba_cevre</name>
  <version>1.0</version>
  <sdf version="1.8">model.sdf</sdf>
  <description>Parkurun dis cevresini saran kirmizi-beyaz plastik bariyer dizisi.</description>
</model>
''')
    print(f'cevre uzunlugu {np.linalg.norm(np.diff(pts, axis=0), axis=1).sum():.1f} m, '
          f'{len(poses)} duba, yola cok yakin: {bad}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
~/gazebo_things icindeki SolidWorks STL ciktilarini Gazebo'ya uygun hale getirir.

SolidWorks ciktilari:
  * birim: mm (parkur1 haric; o 1/1000 olcekli kaydedilmis)
  * eksen: Y yukari  ->  Gazebo/ROS: Z yukari, birim metre

Her mesh olceklenir, dondurulur, orijini anlamli bir noktaya (direk tabani,
merkez vb.) tasinir ve binary STL olarak models/<model>/meshes altina yazilir.

Kullanim:
  python3 tools/convert_meshes.py [kaynak_klasor]   (varsayilan: ~/gazebo_things)
  python3 tools/generate_parkur_texture.py          (parkur degistiyse: yol + serit dokusu)
"""
import os
import struct
import sys

import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/gazebo_things')

# Y-yukari -> Z-yukari : X ekseni etrafinda +90 derece  (x, y, z) -> (x, -z, y)
Y_UP_TO_Z_UP = np.array([[1, 0, 0],
                         [0, 0, -1],
                         [0, 1, 0]], dtype=float)
IDENTITY = np.eye(3)
# Arac parcalari (Y yukari, burun +Z) -> ROS arac cercevesi (X ileri, Y sol, Z yukari)
#   (x, y, z) -> (z, x, y)
VEHICLE = np.array([[0, 0, 1],
                    [1, 0, 0],
                    [0, 1, 0]], dtype=float)

# (kaynak dosya, hedef yol (paket icinde), olcek, rotasyon, orijin secimi)
#   orijin: 'center'  -> XY merkez, Z min = 0
#           'bbox'    -> sinir kutusunun tam merkezi
#           (x, y, z) -> kaynak koordinatlarda (olcek/rotasyon oncesi) bu nokta orijin olur
JOBS = [
    # --- Parkur ve trafik elemanlari ---
    ('parkur1.STL',        'models/parkur/meshes/parkur.stl',                 1000.0, IDENTITY,     'center'),
    # Trafik isiklari: sadece direk + kol alinir ('largest'); STL'deki kucuk lamba
    # kafalari atilir, yerlerine models/sinyal_basi kullanilir.
    ('TRAFIK2.STL',        'models/trafik_isigi_1/meshes/trafik_isigi_1.stl', 0.001,  Y_UP_TO_Z_UP, (4000.0, 0.0, 65.0), 'largest'),
    ('TRAFIK_ISIGI_2.STL', 'models/trafik_isigi_2/meshes/trafik_isigi_2.stl', 0.001,  Y_UP_TO_Z_UP, (3500.0, 0.0, 65.0), 'largest'),
    ('Yaya_Gecidi2.STL',   'models/yaya_gecidi/meshes/yaya_gecidi.stl',       0.001,  Y_UP_TO_Z_UP, 'center'),
    # --- Arac ---
    # Kabuk: orijin = alt yuzey merkezi, burun +X
    ('Gazebo ölçeklendirilmiş  araç kabuğu 29.06.26.STL', 'meshes/kabuk.stl', 0.001, VEHICLE, 'center'),
    # Tekerler: dönme ekseni Y, orijin = teker merkezi, jant gobegi -Y tarafinda
    ('Gazebo Ön Teker Ölçülendirilmiş (260ç.130).STL', 'meshes/on_teker.stl', 0.001, Y_UP_TO_Z_UP, 'bbox'),
    # Arka teker dosyasi on tekerle ayni profilde ama 6.5 kat kucuk (Ø80 mm) kaydedilmis;
    # on tekerle ayni boyuta (Ø520 mm) olceklenir.
    ('Gazebo Arka tekerlek ölçekli.STL', 'meshes/arka_teker.stl', 0.001 * 6.5, Y_UP_TO_Z_UP, 'bbox'),
    ('Gazebo Lidar Ölçülendilirmiş (50ç.60).STL', 'meshes/lidar.stl', 0.001, VEHICLE, 'bbox'),
    ('Gazebo Zed Ölçülendirilmiş (380.40.100).STL', 'meshes/zed.stl', 0.001, VEHICLE, 'bbox'),
]

DT = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])


def read_stl(path):
    data = open(path, 'rb').read()
    n = struct.unpack('<I', data[80:84])[0]
    if 84 + n * 50 != len(data):
        raise RuntimeError(f'{path}: binary STL degil (ASCII destegi yok)')
    return np.frombuffer(data[84:], dtype=DT, count=n)['v'].astype(np.float64)


def write_stl(path, tris, name):
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0)
    out = np.zeros(len(tris), dtype=DT)
    out['n'] = nrm
    out['v'] = tris
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(name.encode('ascii')[:80].ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        f.write(out.tobytes())


def largest_component(tris):
    """Birbirine bagli ucgen gruplarindan sinir kutusu en buyuk olani dondurur."""
    _, inv = np.unique(np.round(tris.reshape(-1, 3), 4), axis=0, return_inverse=True)
    inv = inv.ravel().reshape(-1, 3)
    parent = np.arange(inv.max() + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in inv:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(a) for a in inv[:, 0]])
    best, best_size = None, -1.0
    for r in np.unique(roots):
        pts = tris[roots == r].reshape(-1, 3)
        size = np.linalg.norm(pts.max(0) - pts.min(0))
        if size > best_size:
            best, best_size = r, size
    return tris[roots == best]


def main():
    for job in JOBS:
        src, dst_rel, scale, rot, origin = job[:5]
        opts = job[5:]
        tris = read_stl(os.path.join(SRC, src))
        if 'largest' in opts:
            tris = largest_component(tris)
        if not isinstance(origin, str):
            tris = tris - np.asarray(origin)
        tris = (tris.reshape(-1, 3) * scale) @ rot.T
        tris = tris.reshape(-1, 3, 3)
        if origin == 'center':
            mn, mx = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
            tris = tris - np.array([(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]])
        elif origin == 'bbox':
            mn, mx = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
            tris = tris - (mn + mx) / 2
        if dst_rel.endswith('parkur.stl'):
            # Parkur sifir kalinlikli bir yuzey; ucgen yonleri karisik.
            # Hepsini yukari baktir ki ustten bakinca her ucgen gorunsun.
            c = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            flip = c[:, 2] < 0
            tris[flip] = tris[flip][:, [0, 2, 1]]
        dst = os.path.join(PKG, dst_rel)
        write_stl(dst, tris, os.path.splitext(os.path.basename(dst))[0])
        mn, mx = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        print(f'{src[:30]:30s} -> {os.path.relpath(dst, PKG)}  '
              f'min={np.round(mn, 3)} max={np.round(mx, 3)}')


if __name__ == '__main__':
    main()

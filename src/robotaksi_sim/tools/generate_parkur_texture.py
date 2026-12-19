#!/usr/bin/env python3
"""
Parkur dokusu (yol + serit cizgileri) uretir.

Girdi : models/parkur/meshes/parkur.stl   (convert_meshes.py ciktisi)
        worlds/robotaksi_parkur.sdf        (yaya gecitlerinin yeri; orta cizgi orada kesilir)
Cikti : models/parkur/materials/textures/parkur.png
        models/parkur/materials/textures/cim.png   (zemin icin tek renk doku)
        models/parkur/model.sdf                    (dokulu duzlem)

Cizgiler:
  * Kenar cizgileri: yol kenarindan EDGE_OFFSET iceride, EDGE_WIDTH genisliginde, duz.
    Kose ve kavislerde yolu takip eder.
  * Orta cizgi: yolun iki kenarina esit uzakliktaki noktalar (mesafe haritasinin
    sirt hatti), kesikli. Kavsaklarda ve genis ceplerde otomatik kesilir.

Gereken: numpy, opencv-python (cv2)
Kullanim: python3 tools/generate_parkur_texture.py
"""
import os
import re
import struct
from collections import deque

import cv2
import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- Ayarlar (metre) ----------------
RES = 0.02            # hesaplama cozunurlugu [m/piksel]
OUT_RES = 0.025       # doku cozunurlugu [m/piksel]
MARGIN = 1.0          # parkur etrafinda cim payi
EDGE_OFFSET = 0.25    # kenar cizgisinin yol kenarina uzakligi
EDGE_WIDTH = 0.15     # kenar cizgisi genisligi
CENTER_WIDTH = 0.12   # orta cizgi genisligi
DASH_LEN = 3.0        # kesik uzunlugu
GAP_LEN = 3.0         # kesikler arasi bosluk
HALF_WIDTH_MIN = 2.2  # orta cizginin cizilecegi yari-genislik araligi
HALF_WIDTH_MAX = 3.3  #   (bunun disi: kavsak / genis cep -> cizgi yok)
MIN_CENTER_LEN = 2.0  # bundan kisa orta cizgi parcalari atilir
CROSSWALK_MARGIN = 1.0  # yaya gecidi etrafinda orta cizgi boslugu
RING_DASHES = False   # gobek halkasina kesikli serit cizilsin mi

# Parkur STL'inde olmayan ek asfalt alanlari (x0, y0, x1, y1) [m]
# Park alani: uzun yol (x<-47.28) ile kisa cikmaz yol (x -14.24..-8.42) arasinda,
# kisa yolun bittigi yerden (y=47.1) parkurun ucuna kadar.
EXTRA_ROAD = [(-47.28, 47.0, -8.42, 62.449)]
# Orta cizgi cizilmeyecek bolgeler (park alani)
CENTER_EXCLUDE = [(-47.28, 46.0, -8.42, 62.5)]
# Park yerleri: mavi zemin + beyaz ayirici cizgiler, uzun kenari Y yonunde
PARKING = dict(x0=-45.85, x1=-9.85, y0=56.44, y1=62.04, stall_width=3.0, line_width=0.10)
PARKING_BLUE = (30, 85, 190)

# Durak ceplerinin agzi: ana yolun kenar cizgisi cebin onunden duz devam eder
# (arac durağa girerken bu duz cizgiyi ezip gecer).
# (eksen, kenar koordinati, disari yonu (+1/-1), arama araligi [min, max])
#   eksen 'y': yatay yol kenari (y = sabit), 'x': dikey yol kenari (x = sabit)
POCKET_EDGES = [
    ('y', 2.02, +1, (-30.0, 10.0)),    # orta yolun kuzeyindeki durak cebi
    ('y', -56.60, -1, (-10.0, 30.0)),  # alt yolun guneyindeki cep
    ('x', 47.30, +1, (-50.0, -10.0)),  # sag yolun dogusundaki cep
]
POCKET_MAX_DEPTH = 7.5   # bundan derine uzanan acikliklar cep degil, kavsak kolu
HOOK_ANGLE = 4.0      # [derece] uclarda bundan fazla kivrilan kisim kirpilir (kavsak girisi)
BRIDGE_MAX = 45.0     # [m] ayni dogrultudaki iki orta cizgi parcasi arasindaki boslugu
                      #     (kavsak degil, cep/genislemeyse) birlestir

ASPHALT = (62, 62, 64)      # RGB (sRGB)
MARKING = (238, 238, 232)
GRASS = (89, 115, 71)


def load_tris(path):
    d = open(path, 'rb').read()
    n = struct.unpack('<I', d[80:84])[0]
    return np.frombuffer(d[84:], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]),
                         count=n)['v'][:, :, :2].astype(np.float64)


def crosswalks(world_path):
    """Dunya dosyasindaki yaya_gecidi include'larinin (x, y, yaw) listesi."""
    s = open(world_path).read()
    out = []
    for m in re.finditer(r'<include>(.*?)</include>', s, re.S):
        blk = m.group(1)
        if 'model://yaya_gecidi' not in blk:
            continue
        p = re.search(r'<pose>([^<]+)</pose>', blk)
        v = [float(t) for t in p.group(1).split()] if p else [0] * 6
        out.append((v[0], v[1], v[5]))
    return out


def order_component(pix):
    """Ince bir egri olusturan pikselleri (N,2 [row,col]) bastan sona siralar.
    Donus: her piksel icin egri boyunca uzaklik (piksel)."""
    idx = {(int(r), int(c)): i for i, (r, c) in enumerate(pix)}
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def bfs(start):
        dist = np.full(len(pix), -1.0)
        dist[start] = 0
        q = deque([start])
        while q:
            i = q.popleft()
            r, c = pix[i]
            for dr, dc in nb:
                j = idx.get((int(r) + dr, int(c) + dc))
                if j is not None and dist[j] < 0:
                    dist[j] = dist[i] + (1.4142 if dr and dc else 1.0)
                    q.append(j)
        return dist

    d0 = bfs(0)
    end = int(np.argmax(d0))          # bir uc
    return bfs(end)


def main():
    stl = os.path.join(PKG, 'models', 'parkur', 'meshes', 'parkur.stl')
    world = os.path.join(PKG, 'worlds', 'robotaksi_parkur.sdf')
    tex_dir = os.path.join(PKG, 'models', 'parkur', 'materials', 'textures')
    os.makedirs(tex_dir, exist_ok=True)

    T = load_tris(stl)
    xmin, ymin = T[..., 0].min() - MARGIN, T[..., 1].min() - MARGIN
    xmax, ymax = T[..., 0].max() + MARGIN, T[..., 1].max() + MARGIN
    W, H = int(round((xmax - xmin) / RES)), int(round((ymax - ymin) / RES))

    def to_px(x, y):
        return (x - xmin) / RES, (ymax - y) / RES   # col, row (row 0 = +Y kenari)

    # --- yol maskesi (ucgenler tek tek; mesh'te cift/ust uste ucgenler var) ---
    mask = np.zeros((H, W), np.uint8)
    cx, cy = to_px(T[..., 0], T[..., 1])
    P = np.round(np.stack([cx, cy], -1) * 16).astype(np.int32)
    for p in P:
        cv2.fillConvexPoly(mask, p, 255, lineType=cv2.LINE_8, shift=4)
    for ex0, ey0, ex1, ey1 in EXTRA_ROAD:
        c0, r0 = to_px(ex0, ey1)
        c1, r1 = to_px(ex1, ey0)
        cv2.rectangle(mask, (int(round(c0)), int(round(r0))), (int(round(c1)) - 1, int(round(r1)) - 1), 255, -1)
    road = mask > 0
    print(f'doku {W}x{H} @ {RES} m, yol alani {road.sum() * RES * RES:.0f} m2')

    D = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * RES

    # --- kenar cizgileri (mesafe bandi, kenar yumusatmali) ---
    a_in = np.clip((D - EDGE_OFFSET) / RES + 0.5, 0, 1)
    a_out = np.clip((EDGE_OFFSET + EDGE_WIDTH - D) / RES + 0.5, 0, 1)
    edge_alpha = (a_in * a_out * road).astype(np.float32)

    # --- durak cebi agiz cizgileri ---
    def is_road_m(x, y):
        c, r = to_px(x, y)
        c, r = int(round(c)), int(round(r))
        return 0 <= r < H and 0 <= c < W and road[r, c]

    mouth = np.zeros((H, W), np.uint8)
    for axis, edge, out_sign, (lo, hi) in POCKET_EDGES:
        span, spans = [], []
        for t in np.arange(lo, hi, RES):
            def pt(d):   # kenar boyunca t, disari dogru d
                return (t, edge + out_sign * d) if axis == 'y' else (edge + out_sign * d, t)
            if not is_road_m(*pt(0.3)):
                depth = 0.0
            else:
                depth = 0.3
                while depth < POCKET_MAX_DEPTH + 0.5 and is_road_m(*pt(depth + 0.2)):
                    depth += 0.2
            if 0.3 < depth <= POCKET_MAX_DEPTH:
                span.append(t)
            elif span:
                spans.append((span[0], span[-1])); span = []
        if span:
            spans.append((span[0], span[-1]))
        inset = EDGE_OFFSET + EDGE_WIDTH / 2     # cizgi merkezi, kenarin bu kadar iceride
        for a, b in spans:
            if b - a < 2.0:
                continue
            if axis == 'y':
                p0, p1 = (a, edge - out_sign * inset), (b, edge - out_sign * inset)
            else:
                p0, p1 = (edge - out_sign * inset, a), (edge - out_sign * inset, b)
            c0, r0 = to_px(*p0); c1, r1 = to_px(*p1)
            cv2.line(mouth, (int(round(c0 * 16)), int(round(r0 * 16))), (int(round(c1 * 16)), int(round(r1 * 16))),
                     255, max(1, int(round(EDGE_WIDTH / RES))), cv2.LINE_AA, shift=4)
            print(f'durak cebi agiz cizgisi: {axis}={edge} boyunca {a:.1f} .. {b:.1f} m')
    edge_alpha = np.clip(edge_alpha + mouth.astype(np.float32) / 255.0, 0, 1)

    # --- orta cizgi: mesafe haritasinin sirt hatti ---
    ridge = np.zeros_like(road)
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = np.roll(D, (dy, dx), (0, 1))
        b = np.roll(D, (-dy, -dx), (0, 1))
        ridge |= (D >= a) & (D >= b) & ((D > a) | (D > b))
    ridge &= (D >= HALF_WIDTH_MIN) & (D <= HALF_WIDTH_MAX)
    HALF_NOM = float(np.median(D[ridge]))
    print(f'nominal yari genislik {HALF_NOM:.2f} m')
    # 2 piksel kalin sirtlari birlestir, sonra tek tek bilesenler
    ridge = cv2.dilate(ridge.astype(np.uint8), np.ones((3, 3), np.uint8))
    ridge &= road.astype(np.uint8)
    ncomp, labels = cv2.connectedComponents(ridge, connectivity=8)

    # yaya gecidi bolgeleri (orta cizgi cizilmez)
    cw = crosswalks(world)
    cw_mask = np.zeros((H, W), np.uint8)
    for x, y, yaw in cw:
        hx, hy = 2.125 + CROSSWALK_MARGIN, 1.0 + CROSSWALK_MARGIN
        corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        wc = corners @ R.T + [x, y]
        pc, pr = to_px(wc[:, 0], wc[:, 1])
        cv2.fillConvexPoly(cw_mask, np.round(np.stack([pc, pr], -1)).astype(np.int32), 1)
    print(f'{len(cw)} yaya gecidi bulundu')

    def to_m(col, row):
        return np.stack([xmin + col * RES, ymax - row * RES], -1)

    def m_to_px(pts):
        return np.stack([(pts[:, 0] - xmin) / RES, (ymax - pts[:, 1]) / RES], -1)

    def is_road(pts):
        c, r = np.round(m_to_px(np.atleast_2d(pts))).astype(int).T
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        out = np.zeros(len(c), bool)
        out[ok] = road[r[ok], c[ok]]
        return out

    # ---- gobekler: dairesel adalar ----
    rings = []
    cnts, hier = cv2.findContours((~road).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        if area * RES * RES < 10 or per == 0 or 4 * np.pi * area / per ** 2 < 0.85:
            continue
        (ccol, crow), _ = cv2.minEnclosingCircle(c)
        ctr = to_m(ccol, crow)
        r_in = np.sqrt(area / np.pi) * RES
        runs = []
        for ang in np.linspace(0, 2 * np.pi, 360, endpoint=False):
            dvec = np.array([np.cos(ang), np.sin(ang)])
            t = np.arange(r_in + 0.1, r_in + 15, 0.05)
            inside = is_road(ctr + t[:, None] * dvec)
            runs.append((t[np.argmin(inside)] if not inside.all() else t[-1]) - r_in)
        w = float(np.percentile(runs, 20))
        if 3.0 < w < 10.0:
            rings.append((ctr, r_in, w))
            print(f'gobek: merkez ({ctr[0]:.2f}, {ctr[1]:.2f}), ada r={r_in:.2f} m, halka genisligi {w:.2f} m')

    def in_ring_zone(pts):
        z = np.zeros(len(pts), bool)
        for ex0, ey0, ex1, ey1 in CENTER_EXCLUDE:
            z |= (pts[:, 0] >= ex0) & (pts[:, 0] <= ex1) & (pts[:, 1] >= ey0) & (pts[:, 1] <= ey1)
        for ctr, r_in, w in rings:
            z |= np.linalg.norm(pts - ctr, axis=1) < r_in + w + 1.5
        return z

    # ---- sirt bilesenleri -> duzgun polylinelar [m] ----
    def split(pts, keep):
        out, cur = [], []
        for p, k in zip(pts, keep):
            if k:
                cur.append(p)
            elif cur:
                out.append(np.array(cur)); cur = []
        if cur:
            out.append(np.array(cur))
        return out

    def heading(seg):
        d = seg[-1] - seg[0]
        return np.arctan2(d[1], d[0])

    def angdiff(a, b):
        return abs((a - b + np.pi) % (2 * np.pi) - np.pi)

    def trim_hooks(pl):
        # her uctan, ilk 1 m'nin yonu sonraki 1-4 m'nin yonunden HOOK_ANGLE'dan fazla
        # sapiyorsa 0.2 m kirp (en fazla 5 m)
        for _ in range(2):
            for _k in range(30):
                if len(pl) < 10:
                    break
                ref = heading(pl[25:75]) if len(pl) >= 75 else heading(pl[5:])
                if angdiff(heading(pl[:6]), ref) > np.radians(HOOK_ANGLE):
                    pl = pl[1:]
                else:
                    break
            pl = pl[::-1]
        return pl

    polylines = []
    for k in range(1, ncomp):
        pix = np.argwhere(labels == k)
        if len(pix) * RES < MIN_CENTER_LEN * 1.5:
            continue
        sv = order_component(pix) * RES
        if sv.max() < MIN_CENTER_LEN:
            continue
        bins = np.round(sv / 0.2).astype(int)
        nb = bins.max() + 1
        cnt = np.bincount(bins, minlength=nb)
        ok = cnt > 0
        rr = np.bincount(bins, pix[:, 0], minlength=nb)[ok] / cnt[ok]
        cc = np.bincount(bins, pix[:, 1], minlength=nb)[ok] / cnt[ok]
        pts = to_m(cc, rr)
        if len(pts) >= 5:
            ker = np.ones(5) / 5
            pts = np.stack([np.convolve(np.pad(pts[:, i], 2, mode='edge'), ker, 'valid') for i in range(2)], -1)
        for pl in split(pts, ~in_ring_zone(pts)):
            pl = trim_hooks(pl)
            if len(pl) * 0.2 >= 1.0:          # kisa tohumlar uzatmadan sonra elenir
                polylines.append(pl)

    # ---- cep/genisleme bosluklarini birlestir ----
    def side_dist(p, n):
        # p noktasindan n ve -n yonunde ilk yol disi noktaya uzaklik
        t = np.arange(0.05, 6, 0.05)
        res = []
        for sgn in (1, -1):
            inside = is_road(p + sgn * t[:, None] * n)
            res.append(t[np.argmin(inside)] if not inside.all() else 99)
        return res

    def bridge_ok(a, b):
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        samples = a + np.arange(0, L, 0.25)[:, None] * u
        if in_ring_zone(samples).any() or not is_road(samples).all():
            return False
        for p in samples[::2]:
            d1, d2 = side_dist(p, n)
            if not (HALF_WIDTH_MIN <= min(d1, d2) <= HALF_WIDTH_MAX):
                return False      # iki taraf da acik -> gercek kavsak
        return True

    merged = True
    while merged:
        merged = False
        best = None
        for i in range(len(polylines)):
            for j in range(len(polylines)):
                if i == j:
                    continue
                A, B = polylines[i], polylines[j]
                a, b = A[-1], B[0]
                gap = np.linalg.norm(b - a)
                if not (0.3 < gap < BRIDGE_MAX):
                    continue
                ha, hb, hab = heading(A[-11:]), heading(B[:11]), heading(np.array([a, b]))
                if angdiff(ha, hab) > np.radians(3) or angdiff(hb, hab) > np.radians(3):
                    continue
                if best is None or gap < best[0]:
                    if bridge_ok(a, b):
                        best = (gap, i, j)
                # ters yonlu parcalari da dene
        if best is None:
            # parca yonleri rastgele; ters cevirip tekrar dene
            for i in range(len(polylines)):
                for j in range(len(polylines)):
                    if i == j:
                        continue
                    for A, B, fa, fb in ((polylines[i], polylines[j][::-1], False, True),
                                         (polylines[i][::-1], polylines[j], True, False)):
                        a, b = A[-1], B[0]
                        gap = np.linalg.norm(b - a)
                        if not (0.3 < gap < BRIDGE_MAX):
                            continue
                        ha, hb, hab = heading(A[-11:]), heading(B[:11]), heading(np.array([a, b]))
                        if angdiff(ha, hab) > np.radians(3) or angdiff(hb, hab) > np.radians(3):
                            continue
                        if (best is None or gap < best[0]) and bridge_ok(a, b):
                            best = (gap, i, j, fa, fb)
            if best is not None:
                _, i, j, fa, fb = best
                if fa:
                    polylines[i] = polylines[i][::-1]
                if fb:
                    polylines[j] = polylines[j][::-1]
        if best is not None:
            i, j = best[1], best[2]
            A, B = polylines[i], polylines[j]
            n_fill = max(2, int(np.linalg.norm(B[0] - A[-1]) / 0.2))
            fill = A[-1] + np.linspace(0, 1, n_fill)[1:-1, None] * (B[0] - A[-1])
            polylines[i] = np.concatenate([A, fill, B])
            del polylines[j]
            merged = True
            print(f'  bosluk birlestirildi: {best[0]:.1f} m')

    # ---- neredeyse duz kisimlari tam duz yap (Ramer-Douglas-Peucker) ----
    def rdp(pts, eps):
        keep = [0, len(pts) - 1]
        stack = [(0, len(pts) - 1)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            a, b = pts[i], pts[j]
            ab = b - a
            L = np.linalg.norm(ab)
            seg = pts[i + 1:j]
            dd = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L if L > 0 else np.linalg.norm(seg - a, axis=1)
            k = int(np.argmax(dd))
            if dd[k] > eps:
                keep.append(i + 1 + k)
                stack += [(i, i + 1 + k), (i + 1 + k, j)]
        return sorted(keep)

    def straighten():
        for idx, pl in enumerate(polylines):
            ks = rdp(pl, 0.25)
            pl = pl.copy()
            for i, j in zip(ks[:-1], ks[1:]):
                a, b = pl[i].copy(), pl[j].copy()
                if np.linalg.norm(b - a) < 4.0:
                    continue
                # eksene yakin (<3 derece) duz parcalari tam eksene oturt
                d = b - a
                ang = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
                seg = pl[i:j + 1]
                if ang < 6:
                    yv = np.median(seg[:, 1]); a[1] = b[1] = yv
                elif ang > 84:
                    xv = np.median(seg[:, 0]); a[0] = b[0] = xv
                tt = np.linspace(0, 1, j - i + 1)[:, None]
                pl[i:j + 1] = a + tt * (b - a)
            polylines[idx] = pl

    straighten()

    # ---- uclari, bir tarafta yol kenari devam ettigi surece duz uzat ----
    def near_other(p, me):
        for k, q in enumerate(polylines):
            if k != me and np.min(np.linalg.norm(q - p, axis=1)) < 1.0:
                return True
        return False

    for idx in range(len(polylines)):
        for _end in range(2):
            pl = polylines[idx]
            u = pl[-1] - pl[-16] if len(pl) > 16 else pl[-1] - pl[0]
            u = u / np.linalg.norm(u)
            # eksene yakin yonleri (<15 derece) tam eksene oturt
            ang = np.degrees(np.arctan2(abs(u[1]), abs(u[0])))
            if ang < 15:
                u = np.array([np.sign(u[0]), 0.0])
            elif ang > 75:
                u = np.array([0.0, np.sign(u[1])])
            n = np.array([-u[1], u[0]])
            ext = []
            p = pl[-1].copy()
            for _ in range(int(BRIDGE_MAX / 0.2)):
                q = p + 0.2 * u
                if not is_road(q)[0] or in_ring_zone(q[None])[0] or near_other(q, idx):
                    break
                d1, d2 = side_dist(q, n)
                if not (HALF_WIDTH_MIN <= min(d1, d2) <= HALF_WIDTH_MAX):
                    break
                # yakin kenardan nominal yari-genislikte kal (cep onlerinde dogru yer)
                if abs(d1 - d2) > 0.5:
                    q = q + (n if d1 > d2 else -n) * 0.5 * (HALF_NOM - min(d1, d2))
                ext.append(q)
                p = q
            if ext:
                pl = np.concatenate([pl, np.array(ext)])
            polylines[idx] = pl[::-1]
        if len(ext) > 5:
            pass

    straighten()
    polylines = [trim_hooks(pl) for pl in polylines]

    # uclardaki kisa, yonu sapmis parcalari at
    def drop_bent_ends(pl):
        for _ in range(2):
            for _k in range(5):
                ks = rdp(pl, 0.08)
                if len(ks) < 3:
                    break
                a, b, c = pl[ks[0]], pl[ks[1]], pl[ks[2]]
                if (np.linalg.norm(b - a) < 2.5 and
                        angdiff(heading(np.array([a, b])), heading(np.array([b, c]))) > np.radians(6)):
                    pl = pl[ks[1]:]
                else:
                    break
            pl = pl[::-1]
        return pl
    polylines = [drop_bent_ends(pl) for pl in polylines if len(pl) >= 3]

    # ust uste binen parcalari temizle (en uzundan baslayarak)
    polylines.sort(key=lambda q: -len(q))
    covered = np.zeros((H, W), np.uint8)
    cleaned = []
    for pl in polylines:
        c, r = np.round(m_to_px(pl)).astype(int).T
        free = covered[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)] == 0
        for part in split(pl, free):
            if len(part) >= 2:
                cleaned.append(part)
                cv2.polylines(covered, [np.round(m_to_px(part)).astype(np.int32)], False, 1,
                              thickness=int(1.2 / RES))
    polylines = cleaned
    polylines = [pl for pl in polylines
                 if np.linalg.norm(np.diff(pl, axis=0), axis=1).sum() >= MIN_CENTER_LEN]

    # ---- kesikleri ciz ----
    center = np.zeros((H, W), np.uint8)
    thick = max(1, int(round(CENTER_WIDTH / RES)))
    period = DASH_LEN + GAP_LEN

    def in_cw(pts):
        c, r = np.round(m_to_px(pts)).astype(int).T
        return cw_mask[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)] > 0

    def draw_dash(seg):
        for part in split(seg, ~in_cw(seg)):
            if len(part) >= 2 and np.linalg.norm(np.diff(part, axis=0), axis=1).sum() >= 0.5:
                cv2.polylines(center, [np.round(m_to_px(part) * 16).astype(np.int32)], False, 255,
                              thickness=thick, lineType=cv2.LINE_AA, shift=4)

    n_dash = 0
    for pl in polylines:
        sv = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])
        length = sv[-1]
        n_full = int((length + GAP_LEN) // period)
        st = (length - (n_full * period - GAP_LEN)) / 2 if n_full > 0 else 0
        for i in range(n_full):
            a, b = st + i * period, st + i * period + DASH_LEN
            seg = np.array([np.interp(t, sv, pl[:, 0]) for t in np.arange(a, b + 1e-6, 0.1)])
            seg = np.stack([seg, [np.interp(t, sv, pl[:, 1]) for t in np.arange(a, b + 1e-6, 0.1)]], -1)
            draw_dash(seg)
            n_dash += 1

    # gobek halkasinin ortasina kesikli daire
    for ctr, r_in, w in (rings if RING_DASHES else []):
        rm = r_in + w / 2
        circ = 2 * np.pi * rm
        n = max(4, int(round(circ / period)))
        dash = circ / n * DASH_LEN / period
        for i in range(n):
            t0 = i * circ / n / rm
            angs = np.linspace(t0, t0 + dash / rm, 20)
            draw_dash(ctr + rm * np.stack([np.cos(angs), np.sin(angs)], -1))
            n_dash += 1

    center_alpha = (center.astype(np.float32) / 255.0) * road
    print(f'{n_dash} kesik cizildi')

    # --- doku birlestirme ---
    road_f = cv2.GaussianBlur(road.astype(np.float32), (3, 3), 0)   # yol kenari yumusatma
    img = np.empty((H, W, 3), np.float32)
    for i in range(3):
        img[..., i] = GRASS[i] * (1 - road_f) + ASPHALT[i] * road_f
    if PARKING:
        P_ = PARKING
        c0, r0 = to_px(P_['x0'], P_['y1'])
        c1, r1 = to_px(P_['x1'], P_['y0'])
        blue = np.zeros((H, W), np.float32)
        cv2.rectangle(blue, (int(round(c0)), int(round(r0))), (int(round(c1)), int(round(r1))), 1.0, -1)
        blue *= road
        img = img * (1 - blue[..., None]) + np.array(PARKING_BLUE, np.float32) * blue[..., None]
        n_st = int(round((P_['x1'] - P_['x0']) / P_['stall_width']))
        park_lines = np.zeros((H, W), np.uint8)
        lw = max(1, int(round(P_['line_width'] / RES)))
        for i in range(n_st + 1):
            x = P_['x0'] + i * (P_['x1'] - P_['x0']) / n_st
            a = np.round(np.array(to_px(x, P_['y0'])) * 16).astype(int)
            b = np.round(np.array(to_px(x, P_['y1'])) * 16).astype(int)
            cv2.line(park_lines, tuple(a), tuple(b), 255, lw, cv2.LINE_AA, shift=4)
        # park yerlerinin on cizgisi (koridor tarafi)
        a = np.round(np.array(to_px(P_['x0'], P_['y0'])) * 16).astype(int)
        b = np.round(np.array(to_px(P_['x1'], P_['y0'])) * 16).astype(int)
        cv2.line(park_lines, tuple(a), tuple(b), 255, lw, cv2.LINE_AA, shift=4)
        center_alpha = np.clip(center_alpha + park_lines.astype(np.float32) / 255.0, 0, 1)
        print(f'{n_st} park yeri')
    mark = np.clip(edge_alpha + center_alpha, 0, 1)[..., None]
    img = img * (1 - mark) + np.array(MARKING, np.float32) * mark

    Wo, Ho = int(round(W * RES / OUT_RES)), int(round(H * RES / OUT_RES))
    out = cv2.resize(img, (Wo, Ho), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(tex_dir, 'parkur.png'),
                np.clip(out[..., ::-1] + 0.5, 0, 255).astype(np.uint8),
                [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(os.path.join(tex_dir, 'cim.png'),
                np.full((8, 8, 3), GRASS[::-1], np.uint8))

    sx, sy = xmax - xmin, ymax - ymin
    ox, oy = (xmax + xmin) / 2, (ymax + ymin) / 2
    open(os.path.join(PKG, 'models', 'parkur', 'model.sdf'), 'w').write(f'''<?xml version="1.0"?>
<!--
  Robotaksi parkuru: yol + serit cizgileri tek bir dokuda.
  Bu dosya tools/generate_parkur_texture.py ile uretilir; elle duzenleme yerine betigi calistir.
  Sadece gorsel; carpisma dunyadaki zemin duzleminden gelir.
-->
<sdf version="1.8">
  <model name="parkur">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <pose>{ox:.4f} {oy:.4f} 0 0 0 0</pose>
        <cast_shadows>false</cast_shadows>
        <geometry>
          <plane><normal>0 0 1</normal><size>{sx:.4f} {sy:.4f}</size></plane>
        </geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0.05 0.05 0.05 1</specular>
          <pbr>
            <metal>
              <albedo_map>model://parkur/materials/textures/parkur.png</albedo_map>
              <roughness>0.9</roughness>
              <metalness>0.0</metalness>
            </metal>
          </pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
''')
    print(f'parkur.png {Wo}x{Ho} @ {OUT_RES} m/piksel, duzlem {sx:.2f} x {sy:.2f} m')


if __name__ == '__main__':
    main()

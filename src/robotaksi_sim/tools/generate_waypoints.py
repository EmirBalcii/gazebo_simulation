#!/usr/bin/env python3
"""
Parkurun waypoint haritasini (yol agi) ve yon tabelalarini uretir.

Yol agi:
  * Her yolun iki seridi (gidis/gelis) icin serit ortasindan WP_STEP (0.4 m) aralikli waypoint'ler.
  * Kavsaklarda her giris seridinden her cikis seridine donus yollari (saga / sola / duz).
  * Gobek: saat yonunun tersine tek seritli halka; girisler ve cikislar egriyle baglanir,
    gobege girislerde secenekler saga (1. cikis) / duz (2.) / sola (3.).
  * Otopark, kisa cikmaz yol ve durak cepleri yol agina dahil degil.

Tabelalar (ileriden saga / sola mecburi yon):
  * Kavsak yaklasimlarina rastgele dagitilir (RANDOM_SEED ile tekrarlanabilir).
  * Arac baslangictan, tabelalara uyarak (tabela yoksa: duz > saga > sola) once ilk duzlugu
    sonuna kadar gidip sonra mutlaka tunelden gecsin diye rota onceden simule edilir;
    saglamayan dagilimlar atilir.
  * Tabelalar dunya dosyasina <!-- YON TABELALARI BASLA/BITIS --> isaretleri arasina yazilir.

Ciktilar:
  config/yol_agi.json        rota planlayicinin okudugu yol agi
  config/waypoints.csv       butun waypoint'ler (kenar_id, sira, x, y)
  config/yol_agi_onizleme.png  parkur dokusu uzerinde yol agi + tabelalar + tunel rotasi
  worlds/robotaksi_parkur.sdf  (tabela bolumu guncellenir)

Kullanim: python3 tools/generate_waypoints.py [--seed N]
"""
import argparse
import json
import math
import os
import random
import re

import cv2
import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WP_STEP = 0.40          # waypoint araligi [m]
HALF_ROAD = 2.91        # yol yari genisligi
LANE_OFF = 1.455        # serit merkezinin yol merkezinden sagdaki uzakligi
J = 4.5                 # kavsak merkezinden serit bitis/baslangic mesafesi
RB_C = (17.85, -0.88)   # gobek merkezi
RB_R = 7.955            # halka serit yaricapi
RB_ARM = 11.5           # gobek merkezinden kol seritlerinin bitis mesafesi
RB_GAP = math.radians(30)  # halkaya giris/cikis noktasinin kol acisina uzakligi
SIGN_BACK = 8.0         # tabela, kavsak girisinden bu kadar once
SIGN_SIDE = 0.35        # tabela diregi, yol kenarindan bu kadar disarida
RANDOM_SEED = 7
N_SIGNS = (8, 11)       # rastgele tabela sayisi araligi

COLS = {'W': -50.19, 'A': -24.16, 'B': 17.87, 'E': 44.39}
ROWS = {'T': 30.66, 'M': -0.90, 'R3': -32.48, 'Bt': -53.69}

NODES = {
    'WEND': (COLS['W'], 62.0),          # baslangic ucu (otopark tarafi), sadece guneye
    'J1': (COLS['W'], ROWS['T']), 'J2': (COLS['W'], ROWS['M']), 'J3': (COLS['W'], ROWS['R3']),
    'CBL': (COLS['W'], ROWS['Bt']),
    'J4': (COLS['A'], ROWS['T']), 'J5': (COLS['A'], ROWS['M']), 'J6': (COLS['A'], ROWS['R3']),
    'J7': (COLS['A'], ROWS['Bt']),
    'J9': (COLS['B'], ROWS['T']), 'RB': RB_C, 'J10': (COLS['B'], ROWS['R3']), 'J11': (COLS['B'], ROWS['Bt']),
    'CTR': (COLS['E'], ROWS['T']), 'J12': (COLS['E'], ROWS['M']), 'J13': (COLS['E'], ROWS['R3']),
    'CBR': (COLS['E'], ROWS['Bt']),
}
# (n1, n2, tek_yon): tek_yon ise sadece n1 -> n2
ROADS = [
    ('WEND', 'J1', True), ('J1', 'J2', False), ('J2', 'J3', False), ('J3', 'CBL', False),
    ('J1', 'J4', False), ('J4', 'J9', False), ('J9', 'CTR', False),
    ('J2', 'J5', False), ('J5', 'RB', False), ('RB', 'J12', False),
    ('J3', 'J6', False), ('J6', 'J10', False), ('J10', 'J13', False),
    ('CBL', 'J7', False), ('J7', 'J11', False), ('J11', 'CBR', False),
    ('J4', 'J5', False), ('J5', 'J6', False), ('J6', 'J7', False),
    ('J9', 'RB', False), ('RB', 'J10', False), ('J10', 'J11', False),
    ('CTR', 'J12', False), ('J12', 'J13', False), ('J13', 'CBR', False),
]
TUNNEL_EDGES = {('J6', 'J10'), ('J10', 'J6')}   # tunel bu yolda (x -19 .. 13)
FIRST_STRAIGHT = [('WEND', 'J1'), ('J1', 'J2'), ('J2', 'J3')]   # baslangictaki ilk duzluk

# Tabela koyulamayacak yerler (mevcut nesneler) : (x, y, yaricap)
KEEP_OUT = [(-19.5, -37.5, 2.5), (-29.0, -5.5, 2.5), (-54.4, -26.5, 2.5),        # trafik isiklari
            (-7.23, 7.55, 2.0), (12.27, -62.12, 2.0), (52.79, -30.21, 2.0),     # durak tabelalari
            (-50.19, -43.66, 4.0), (-11.33, 43.35, 4.0)]                         # yaya gecitleri + tabelalari
TUNNEL_BOX = (-19.5, 13.5, -36.5, -28.5)


# ----------------------------------------------------------------------------
def unit(v):
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n)


def resample(pts, step=WP_STEP):
    """Polyline'i yaklasik 'step' aralikli noktalara yeniden ornekler (uclar korunur)."""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(1, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], -1)


def bezier(p0, h0, p3, h3, k):
    p0, p3 = np.array(p0), np.array(p3)
    p1 = p0 + k * np.array(h0)
    p2 = p3 - k * np.array(h3)
    t = np.linspace(0, 1, 200)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def arm_name(d):
    return {(1, 0): 'E', (-1, 0): 'W', (0, 1): 'N', (0, -1): 'S'}[(round(d[0]), round(d[1]))]


def end_dist(node):
    return 0.0 if node == 'WEND' else (RB_ARM if node == 'RB' else J)


# ----------------------------------------------------------------------------
def build_graph():
    edges = []          # her kenar: dict
    lanes_in = {}       # node -> [lane edge id] (o dugume gelen)
    lanes_out = {}      # node -> [lane edge id] (o dugumden cikan)

    def add_lane(a, b):
        pa, pb = np.array(NODES[a]), np.array(NODES[b])
        h = unit(pb - pa)
        right = np.array([h[1], -h[0]])
        L = np.linalg.norm(pb - pa)
        s0, s1 = end_dist(a), L - end_dist(b)
        p_start = pa + np.array(h) * s0 + right * LANE_OFF
        p_end = pa + np.array(h) * s1 + right * LANE_OFF
        e = {'id': len(edges), 'tur': 'serit', 'from': a, 'to': b,
             'in_arm': arm_name(-np.array(h)), 'heading': list(h),
             'points': resample([p_start, p_end]).round(3).tolist()}
        edges.append(e)
        lanes_out.setdefault(a, []).append(e['id'])
        lanes_in.setdefault(b, []).append(e['id'])

    for a, b, oneway in ROADS:
        add_lane(a, b)
        if not oneway:
            add_lane(b, a)

    def turn_of(h_in, h_out):
        cz = h_in[0] * h_out[1] - h_in[1] * h_out[0]
        dot = h_in[0] * h_out[0] + h_in[1] * h_out[1]
        if dot > 0.7:
            return 'duz'
        return 'sol' if cz > 0 else 'sag'

    # Kavsak / kose baglantilari
    for node in NODES:
        if node in ('RB', 'WEND'):
            continue
        for ei in lanes_in.get(node, []):
            ein = edges[ei]
            for eo in lanes_out.get(node, []):
                eout = edges[eo]
                if eout['to'] == ein['from']:
                    continue                      # U donusu yok
                h_in, h_out = ein['heading'], eout['heading']
                t = turn_of(h_in, h_out)
                p0, p3 = ein['points'][-1], eout['points'][0]
                if t == 'duz':
                    pts = [p0, p3]
                else:
                    d = np.abs(np.array(p3) - np.array(p0))
                    k = 0.5523 * min(d[0], d[1])
                    pts = bezier(p0, h_in, p3, h_out, k)
                edges.append({'id': len(edges), 'tur': 'baglanti', 'node': node,
                              'in_edge': ei, 'out_edge': eo, 'donus': t,
                              'points': resample(pts).round(3).tolist()})

    # Gobek
    cx, cy = RB_C
    arm_ang = {'E': 0.0, 'N': math.pi / 2, 'W': math.pi, 'S': 3 * math.pi / 2}

    def ring_pt(a):
        return np.array([cx + RB_R * math.cos(a), cy + RB_R * math.sin(a)])

    def ring_tan(a):        # saat yonunun tersi
        return np.array([-math.sin(a), math.cos(a)])

    for ei in lanes_in.get('RB', []):
        ein = edges[ei]
        a_in = arm_ang[ein['in_arm']]
        for eo in lanes_out.get('RB', []):
            eout = edges[eo]
            a_out = arm_ang[arm_name(eout['heading'])]
            delta = (a_out - a_in) % (2 * math.pi)
            if delta < 0.1:
                continue                          # ayni kola donus yok
            t = {1: 'sag', 2: 'duz', 3: 'sol'}[int(round(delta / (math.pi / 2)))]
            g_in, g_out = a_in + RB_GAP, a_in + delta - RB_GAP
            p0 = np.array(ein['points'][-1]); q0 = ring_pt(g_in)
            entry = bezier(p0, ein['heading'], q0, ring_tan(g_in), 0.45 * np.linalg.norm(q0 - p0))
            arc = np.array([ring_pt(a) for a in np.linspace(g_in, g_out, 80)])
            q1 = ring_pt(g_out); p3 = np.array(eout['points'][0])
            exitp = bezier(q1, ring_tan(g_out), p3, eout['heading'], 0.45 * np.linalg.norm(p3 - q1))
            pts = np.concatenate([entry, arc[1:], exitp[1:]])
            edges.append({'id': len(edges), 'tur': 'baglanti', 'node': 'RB',
                          'in_edge': ei, 'out_edge': eo, 'donus': t,
                          'points': resample(pts).round(3).tolist()})
    return edges


def options(edges, lane_id):
    return {e['donus']: e for e in edges if e['tur'] == 'baglanti' and e['in_edge'] == lane_id}


def choose(opts, sign):
    """Rota planlayiciyla AYNI kural: tabela varsa ona uy, yoksa duz > sag > sol."""
    if sign in opts:
        return opts[sign]
    for t in ('duz', 'sag', 'sol'):
        if t in opts:
            return opts[t]
    return None


def simulate(edges, signs, start_lane, n_junctions=14):
    """Baslangictan tabelalara uyarak git. Doner: gecilen kenarlar, kullanilan tabelalar."""
    path, used = [start_lane], []
    lane = start_lane
    for _ in range(n_junctions):
        opts = options(edges, lane)
        if not opts:
            break
        s = signs.get(lane)
        if s and s in opts:
            used.append(lane)
        c = choose(opts, s)
        path += [c['id'], c['out_edge']]
        lane = c['out_edge']
    return path, used


def sign_pose(edge, back=SIGN_BACK):
    """Tabela: serit bitisinden 'back' once, yolun sag kenarinin SIGN_SIDE disinda."""
    h = np.array(edge['heading'])
    right = np.array([h[1], -h[0]])
    end = np.array(edge['points'][-1])
    p = end - h * back + right * (HALF_ROAD - LANE_OFF + SIGN_SIDE)
    yaw = math.atan2(-h[0], h[1])            # levha yuzu (-Y) gelen araca baksin
    return p, yaw


def sign_ok(p):
    if TUNNEL_BOX[0] < p[0] < TUNNEL_BOX[1] and TUNNEL_BOX[2] < p[1] < TUNNEL_BOX[3]:
        return False
    return all(math.hypot(p[0] - x, p[1] - y) > r for x, y, r in KEEP_OUT)


def place_signs(edges, start_lane, seed):
    rng = random.Random(seed)
    cands = []
    for e in edges:
        if e['tur'] != 'serit':
            continue
        opts = options(edges, e['id'])
        turns = [t for t in ('sag', 'sol') if t in opts]
        L = len(e['points']) * WP_STEP
        if len(opts) >= 2 and turns and L >= SIGN_BACK + 4 and sign_ok(sign_pose(e)[0]):
            cands.append((e['id'], turns))
    for attempt in range(5000):
        k = rng.randint(*N_SIGNS)
        chosen = rng.sample(cands, min(k, len(cands)))
        signs = {lid: rng.choice(turns) for lid, turns in chosen}
        path, used = simulate(edges, signs, start_lane)
        lanes = [edges[i] for i in path if edges[i]['tur'] == 'serit']
        hit = [i for i, e in enumerate(lanes) if (e['from'], e['to']) in TUNNEL_EDGES]
        # Arac once ilk duzlugu sonuna kadar gitsin (serit kapatan duba + yeni trafik isigi orada)
        ilk_duzluk = [(e['from'], e['to']) for e in lanes[:3]] == FIRST_STRAIGHT
        if ilk_duzluk and hit and hit[0] <= 7 and len(used) >= 2:
            return signs, path, used, attempt
    raise RuntimeError('tunel garantili tabela dagilimi bulunamadi')


def add_default_signs(edges, signs):
    """Rastgele sag/sol tabelasi olmayan her kavsak yaklasimina 'ileri' (zileri) tabelasi ekler.
    Duz yolu olmayan kavsakta (T) ileri anlamsiz: oraya 'sag' tabelasi konur (eski varsayilan).
    Doner: {serit: sinif}, {serit: tabela mesafesi}. Tabelalar tunel/engel bolgesine ve birbirine
    carpmasin diye gerekirse tabela serit sonundan farkli mesafede konur."""
    all_signs = {lid: ('sag' if t == 'sag' else 'sol') for lid, t in signs.items()}
    backs = {lid: SIGN_BACK for lid in signs}
    placed = [np.array(sign_pose(edges[lid])[0]) for lid in signs]
    skipped = []
    for e in edges:
        lid = e['id']
        if e['tur'] != 'serit' or lid in signs:
            continue
        opts = options(edges, lid)
        if len(opts) < 2:
            continue
        cls = 'duz' if 'duz' in opts else 'sag'
        L = len(e['points']) * WP_STEP
        for back in (8.0, 7.0, 6.0, 9.0, 10.0, 5.0, 11.0, 4.0, 3.0):
            if back > L - 1.5:
                continue
            p = sign_pose(e, back)[0]
            if sign_ok(p) and all(np.hypot(*(p - q)) > 1.5 for q in placed):
                all_signs[lid], backs[lid] = cls, back
                placed.append(np.array(p))
                break
        else:
            skipped.append((e['from'], e['to']))
    return all_signs, backs, skipped


TXT = {'sag': 'saga', 'sol': 'sola', 'duz': 'ileri'}
CLS = {'sag': 'sagadon', 'sol': 'soladon', 'duz': 'zileri'}


def write_world_signs(edges, signs, backs):
    world = os.path.join(PKG, 'worlds', 'robotaksi_parkur.sdf')
    s = open(world).read()
    blk = ['    <!-- YON TABELALARI BASLA (tools/generate_waypoints.py uretir; elle duzenleme) -->']
    for i, (lid, t) in enumerate(sorted(signs.items())):
        p, yaw = sign_pose(edges[lid], backs[lid])
        model = {'sag': 'tabela_sagadon', 'sol': 'tabela_soladon', 'duz': 'tabela_zileri'}[t]
        e = edges[lid]
        blk.append(f'    <!-- {e["from"]} -> {e["to"]} seridi, {e["to"]} kavsagindan once: {TXT[t]} -->')
        blk.append(f'    <include><uri>model://{model}</uri><name>yon_tabela_{i + 1}</name>'
                   f'<pose>{p[0]:.2f} {p[1]:.2f} 0 0 0 {yaw:.4f}</pose></include>')
    blk.append('    <!-- YON TABELALARI BITIS -->')
    blk = '\n'.join(blk) + '\n'
    pat = re.compile(r'    <!-- YON TABELALARI BASLA.*?<!-- YON TABELALARI BITIS -->\n', re.S)
    if pat.search(s):
        s = pat.sub(lambda m: blk, s)
    else:
        s = s.replace('    <!-- Yaya gecitleri -->', blk + '\n    <!-- Yaya gecitleri -->', 1)
    open(world, 'w').write(s)


def preview(edges, signs, backs, path):
    tex = cv2.imread(os.path.join(PKG, 'models', 'parkur', 'materials', 'textures', 'parkur.png'))
    res, xmin, ymax = 0.025, -54.1148, 63.449   # parkur.png ile ayni
    sc = 0.4
    img = cv2.resize(tex, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    px = lambda p: (int(round((p[0] - xmin) / res * sc)), int(round((ymax - p[1]) / res * sc)))
    for e in edges:
        col = (255, 200, 0) if e['tur'] == 'serit' else (200, 120, 255)
        pts = np.array([px(p) for p in e['points']], np.int32)
        cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
    for i in path:
        pts = np.array([px(p) for p in edges[i]['points']], np.int32)
        cv2.polylines(img, [pts], False, (0, 0, 255), 3, cv2.LINE_AA)
    for lid, t in signs.items():
        p, _ = sign_pose(edges[lid], backs[lid])
        cv2.circle(img, px(p), 9, (255, 80, 0) if t != 'duz' else (0, 150, 0), -1)
        cv2.putText(img, {'sag': 'R', 'sol': 'L', 'duz': 'F'}[t], (px(p)[0] - 5, px(p)[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(img, 'kirmizi: tabelalara gore beklenen rota (baslangictan)', (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(PKG, 'config', 'yol_agi_onizleme.png'), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    edges = build_graph()
    start_lane = next(e['id'] for e in edges if e['tur'] == 'serit' and e['from'] == 'WEND')
    signs, path, used, attempt = place_signs(edges, start_lane, args.seed)
    n_random = len(signs)
    signs, backs, skipped = add_default_signs(edges, signs)

    os.makedirs(os.path.join(PKG, 'config'), exist_ok=True)
    tabelalar = []
    for lid, t in sorted(signs.items()):
        p, yaw = sign_pose(edges[lid], backs[lid])
        tabelalar.append({'sinif': CLS[t], 'serit': lid,
                          'x': round(float(p[0]), 3), 'y': round(float(p[1]), 3), 'yaw': round(yaw, 4),
                          'levha_yukseklik': 2.3})
    json.dump({'waypoint_araligi': WP_STEP, 'baslangic_seridi': start_lane,
               'kural': 'her kavsak yaklasiminda tabela var (sag/sol rastgele, digerleri ileri)',
               'dugumler': {k: list(v) for k, v in NODES.items()},
               'tabelalar': tabelalar,
               'kenarlar': edges}, open(os.path.join(PKG, 'config', 'yol_agi.json'), 'w'))
    with open(os.path.join(PKG, 'config', 'waypoints.csv'), 'w') as f:
        f.write('kenar_id,tur,sira,x,y\n')
        for e in edges:
            for i, (x, y) in enumerate(e['points']):
                f.write(f'{e["id"]},{e["tur"]},{i},{x},{y}\n')
    write_world_signs(edges, signs, backs)
    preview(edges, signs, backs, path)

    n_wp = sum(len(e['points']) for e in edges)
    n_lane = sum(e['tur'] == 'serit' for e in edges)
    print(f'{n_lane} serit + {len(edges) - n_lane} kavsak baglantisi, {n_wp} waypoint ({WP_STEP} m aralik)')
    print(f'{n_random} sag/sol + {len(signs) - n_random} ileri/varsayilan = {len(signs)} yon tabelasi '
          f'(seed {args.seed}, {attempt + 1}. deneme); rotada kullanilan sag/sol: {len(used)}')
    if skipped:
        print('UYARI tabela konamayan kavsak yaklasimlari:', skipped)
    route = []
    for i in path:
        e = edges[i]
        if e['tur'] == 'serit':
            route.append(f'{e["from"]}->{e["to"]}' + (' [TUNEL]' if (e['from'], e['to']) in TUNNEL_EDGES else ''))
        else:
            route.append(f'({e["donus"]}{"*" if e["in_edge"] in signs and signs[e["in_edge"]] == e["donus"] else ""})')
    print('beklenen rota:', ' '.join(route))


if __name__ == '__main__':
    main()

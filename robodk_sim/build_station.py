# -*- coding: utf-8 -*-
"""PCB 검사 셀 스테이션(PCB_Inspection_Cell.rdk)을 새로 만든다. 배치를 바꿀 때만 실행하면 된다.
실행: C:\\RoboDK\\Python-Embedded\\python.exe build_station.py   (RoboDK 가 켜져 있어야 함)"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pcb_episode import *

BLACK, DARK, SILVER = [.07, .07, .08, 1], [.17, .18, .2, 1], [.75, .77, .8, 1]
CREAM, PRINT = [.93, .91, .85, 1], [.96, .96, .94, 1]
WOOD = [.80, .62, .38, 1]
BOARD, TRACE, PAD = [.03, .30, .16, 1], [.12, .50, .28, 1], [.85, .62, .30, 1]


# ── 기본 도형 ──
def quad(a, b, c, d):
    return [a, b, c, a, c, d]


def box(x0, x1, y0, y1, z0, z1):
    p = [[x, y, z] for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    t = []
    for a, b, c, d in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        t += quad(p[a], p[b], p[c], p[d])
    return t


def cyl(cx, cy, cz, r, h, axis='z', n=28, r2=None):
    """(cx,cy,cz) 에서 axis 방향으로 h 만큼 뻗은 원기둥"""
    r2 = r if r2 is None else r2
    t = []

    def m(a, b, c):
        v = {'z': (a, b, c), 'x': (c, a, b), 'y': (b, c, a)}[axis]
        return [cx + v[0], cy + v[1], cz + v[2]]
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        t += quad(m(r * c0, r * s0, 0), m(r * c1, r * s1, 0), m(r2 * c1, r2 * s1, h), m(r2 * c0, r2 * s0, h))
        t += [m(0, 0, 0), m(r * c1, r * s1, 0), m(r * c0, r * s0, 0)]
        t += [m(0, 0, h), m(r2 * c0, r2 * s0, h), m(r2 * c1, r2 * s1, h)]
    return t


def rod(p, q, r, n=16):
    """두 점을 잇는 원기둥"""
    d = [q[i] - p[i] for i in range(3)]
    L = math.sqrt(sum(v * v for v in d))
    z = [v / L for v in d]
    u = [1, 0, 0] if abs(z[0]) < .9 else [0, 1, 0]
    x = cross(u, z)
    k = math.sqrt(sum(v * v for v in x))
    x = [v / k for v in x]
    y = cross(z, x)
    return [[p[i] + a * x[i] + b * y[i] + c * z[i] for i in range(3)] for a, b, c in cyl(0, 0, 0, r, L, n=n)]


def ring(cx, cy, z, r0, r1, n=64):
    t = []
    for i in range(n):
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        P = lambda r, q: [cx + r * math.cos(q), cy + r * math.sin(q), z]
        t += quad(P(r0, a), P(r1, a), P(r1, b), P(r0, b))
    return t


def open_box(x, y, w, d, h, t=3.0):
    return (box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, 0, t)
            + box(x - w / 2, x - w / 2 + t, y - d / 2, y + d / 2, t, h) + box(x + w / 2 - t, x + w / 2, y - d / 2, y + d / 2, t, h)
            + box(x - w / 2, x + w / 2, y - d / 2, y - d / 2 + t, t, h) + box(x - w / 2, x + w / 2, y + d / 2 - t, y + d / 2, t, h))


R = Robolink()
old = [s for s in R.getOpenStations() if s.Name() == 'PCB_Inspection_Cell']
for s in old:                       # 이전에 만든 같은 이름의 스테이션만 교체
    R.setActiveStation(s)
    R.CloseStation()
R.AddStation('PCB_Inspection_Cell')
R.Render(False)


def frame(name, parent, pose=eye(4)):
    f = R.AddFrame(name, parent)
    f.setPose(pose)
    f.setVisible(False, False)
    return f


def obj(name, parent, parts, pose=eye(4), visible=True, scale=1.0):
    o = R.AddShape(shape_list(parts, scale))
    o.setName(name)
    o.setParent(parent)
    o.setPose(pose)
    o.setVisible(visible, False)
    return o


world = frame('Cell', R.ActiveStation())

# ── 바닥, 라벨, 주행 경로 ──
INK = [.25, .29, .35, 1]
floor = [(box(-520, 760, -330, 720, -6, 0), [.90, .91, .92, 1])]
lab = []
for s, x, y in [('컨베이어 벨트', -190, -96), ('Dobot Magician', 0, -282), ('인계구역', HAND_XY[0], -212),
                ('SO-ARM 101', ARM_XY[0], -205), ('정상품 배출', OKBOX_XY[0] + 10, 94),
                ('적재 장소', DEPOT_XY[0], ROUTE_Y - 168)]:
    lab += text_tris(s, x, y, 22, .6, 'c')
path = []
X, Y = DOCK[0], DOCK[1]
for y in range(int(Y) + 150, int(ROUTE_Y) - 5, 40):
    path += box(X - 4, X + 4, y, y + 22, 0, .5)
for x in range(int(DUMP_X) - 100, int(X), 40):
    path += box(x, x + 22, ROUTE_Y - 4, ROUTE_Y + 4, 0, .5)
dock = []
for a, b, c, d in ((-165, 165, -150, -144), (-165, 165, 150, 156), (-165, -159, -150, 156), (159, 165, -150, 156)):
    dock += box(X + a, X + b, Y + c, Y + d, 0, .5)
obj('Floor', world, floor + [(lab, INK), (path + dock, [.95, .70, .10, 1])])

# ── 컨베이어 (폴더의 Conveyor-Belt-2m 을 실물 크기로 축소) ──
conv = R.AddFile(os.path.join(HERE, 'Conveyor-Belt-2m.robot'))
conv.setName('Conveyor')
conv.Scale([.3, .2, .2])       # 모델 내부 축 기준: [높이, 폭, 길이]
cf = conv.Parent()
cf.setName('Conveyor Base')
cf.setParent(world)
cf.setPose(transl(CONV_X0, -44, BELT_Z - .2))
conv.setVisible(True, False)
cf.setVisible(False, False)
legs = []
for x in (CONV_X0 + 40, CONV_X0 + CONV_L - 60):
    for y in (-52, 44):
        legs += box(x, x + 22, y, y + 8, 0, 30)
obj('Conveyor Legs', world, [(legs, CREAM)])
obj('Infeed Table', world, [(box(-318, CONV_X0 - 10, -38, 38, BELT_Z - 5, BELT_Z - .3), SILVER),
                            (box(-312, -300, -34, 34, 0, BELT_Z - 5) + box(-236, -224, -34, 34, 0, BELT_Z - 5), DARK)])
obj('OK Box', world, [(open_box(OKBOX_XY[0], 0, 96, 84, 44), [.25, .55, .85, 1])])

# ── Dobot Magician + 흡착컵 ──
dob = R.AddFile(os.path.join(HERE, 'Dobot-Magician.robot'))
dob.setName('Dobot Magician')
df = dob.Parent()
df.setName('Dobot Base')
df.setParent(world)
df.setPose(transl(DOBOT_XY[0], DOBOT_XY[1], .1) * rotz(pi / 2))
dob.setVisible(True, False)
df.setVisible(False, False)
CUP = 62.0
cup = dob.AddTool(transl(0, 0, CUP), 'Suction Cup')
R.AddShape(shape_list([
    (box(-20, 12, -12, 12, -22, 12), DARK), (cyl(0, 0, 12, 7, 32), BLACK),
    (cyl(0, 0, 44, 4, 10), SILVER), (cyl(0, 0, 54, 4, CUP - 54, r2=10), [.85, .87, .85, 1])]), cup)
cup.setVisible(True, False)
dob.setPoseFrame(df)
dob.setPoseTool(cup)
Bi = invH(transl(DOBOT_XY[0], DOBOT_XY[1], .1) * rotz(pi / 2))


def dobot_target(name, x, y, z):
    """월드 좌표의 PCB 윗면 중심을 흡착하는 타겟. PCB 방향은 항상 월드와 나란하게 유지."""
    rz = pi / 2             # 집을 때와 놓을 때 같은 값 → PCB 방향 유지
    P = Bi * transl(x, y, z) * rotx(pi) * rotz(rz)
    j = dob.SolveIK(P, tool=transl(0, 0, CUP)).list()
    if len(j) < 4:
        raise Exception('Dobot 도달 불가: ' + name)
    t = R.AddTarget(name, df, dob)
    t.setAsCartesianTarget()
    t.setPose(P)
    t.setJoints(j[:4])
    t.setVisible(False)
    print('  target %-15s joints=%s' % (name, [round(v, 1) for v in j[:4]]))
    return t


h = R.AddTarget('Dobot Home', df, dob)
h.setAsJointTarget()
h.setJoints([-48, 10, 25, 0])
h.setVisible(False)
top = HAND_Z + 4.5
dobot_target('Pick Approach', CAM_X, 0, BELT_Z + PCB_T + 45)
dobot_target('Pick', CAM_X, 0, BELT_Z + PCB_T)
dobot_target('Place Approach', HAND_XY[0], HAND_XY[1], top + 5 * PCB_T + 45)
for k in range(PALLET_CAPACITY):
    dobot_target('Place %d' % (k + 1), HAND_XY[0], HAND_XY[1], top + (k + 1) * PCB_T)

# ── 인계구역 + 팔레트 (폴더의 pallet_with_box) ──
hx, hy = HAND_XY
obj('Handover Plate', world, [(box(hx - 58, hx + 60, hy - 58, hy + 58, 0, 4), [.55, .60, .66, 1])])
pal = frame('Pallet', world, transl(hx, hy, HAND_Z))
po = R.AddFile(os.path.join(HERE, 'pallet_with_box.stl'))
po.setName('pallet_with_box')
po.setParent(pal)
po.setPose(eye(4))
po.setColor(WOOD)
po.setVisible(True, False)

# ── D435i + 삼각대 ──
cx, cy, cz = CAM_POS
v = [0, -cy, BELT_Z + PCB_T - cz]                 # 광축: PCB 정지 위치를 향함
n = math.sqrt(sum(a * a for a in v))
zc = [a / n for a in v]
xc = [1, 0, 0]
yc = cross(zc, xc)
cam = frame('D435i Optical', world, Mat([[xc[i], yc[i], zc[i], CAM_POS[i]] for i in range(3)] + [[0, 0, 0, 1]]))
lens = []
for x in (-32, -12, 12, 32):
    lens += cyl(x, 0, -1, 4.5, 1.6)
obj('D435i', cam, [(box(-45, 45, -12.5, 12.5, -26, -1), SILVER), (box(-43, 43, -10, 10, -1, -.4), BLACK), (lens, [.2, .22, .35, 1])])
D = n
hv, hh = D * math.tan(math.radians(21)), D * math.tan(math.radians(21)) * 848 / 480
c = [[-hh * .62, -hv * .62, D], [hh * .62, -hv * .62, D], [hh * .62, hv * .62, D], [-hh * .62, hv * .62, D]]
o3 = [0, 0, 2]
fov = []
for i in range(4):
    fov += [o3, c[i], c[(i + 1) % 4]]
obj('D435i FOV', cam, [(fov, [.2, .8, 1, .22])], visible=False)
by = 215
obj('Tripod', world, [
    (rod([cx, cy + 14, cz + 14], [cx, by, 60], 8), SILVER),
    (rod([cx, by, 0], [cx, by, 74], 11) + rod([cx, by, 8], [cx - 95, by + 60, 5], 6) + rod([cx, by, 8], [cx + 95, by + 60, 5], 6)
     + rod([cx, by, 8], [cx, by - 85, 5], 6) + cyl(cx, cy + 14, cz + 2, 12, 24), BLACK)])

# ── SO-ARM 101 (실물 링크 길이로 만든 단순 형상) ──
base = frame('SO101 Base', world, transl(ARM_XY[0], ARM_XY[1], 0))
servo = lambda x, y, z: box(x - 23, x + 12, y - 12.5, y + 12.5, z - 12.5, z + 12.5)
obj('SO101 Base Body', base, [(box(-42, 42, -48, 48, 0, 12) + box(-30, 30, -32, 32, 12, 58), PRINT), (cyl(0, 0, 58, 24, 8), BLACK)])
J1 = frame('SO101 J1', base)
obj('SO101 Shoulder', J1, [(cyl(0, 0, 66, 26, 8) + box(-22, 22, -27, -21, 74, 134) + box(-22, 22, 21, 27, 74, 134), PRINT),
                           (servo(4, 0, 90), BLACK), (cyl(0, -30, SHOULDER_Z, 12, 60, 'y'), DARK)])
J2 = frame('SO101 J2', J1, transl(0, 0, SHOULDER_Z))
obj('SO101 UpperArm', J2, [(box(-14, L1 + 14, -19, -14, -14, 14) + box(-14, L1 + 14, 14, 19, -14, 14) + box(30, 86, -14, 14, -10, 10), PRINT),
                           (servo(6, 0, 0), BLACK), (cyl(L1, -23, 0, 11, 46, 'y'), DARK)])
J3 = frame('SO101 J3', J2, transl(L1, 0, 0))
obj('SO101 Forearm', J3, [(box(12, L2 - 16, -13, 13, -11, 11) + box(L2 - 20, L2 + 12, -18, -13, -12, 12) + box(L2 - 20, L2 + 12, 13, 18, -12, 12), PRINT),
                          (servo(6, 0, 0), BLACK), (cyl(L2, -21, 0, 10, 42, 'y'), DARK)])
J4 = frame('SO101 J4', J3, transl(L2, 0, 0))
obj('SO101 Wrist', J4, [(servo(8, 0, 0), BLACK), (box(12, 44, -14, 14, -14, 14), PRINT), (cyl(44, 0, 0, 13, L_WRIST - 44, 'x'), DARK)])
J5 = frame('SO101 J5', J4, transl(L_WRIST, 0, 0))
# 고정 조: 손잡이(폭 20mm)의 +Y 쪽 면에 닿음 / 가동 조: J6, -Y 쪽
obj('SO101 FixedJaw', J5, [(box(0, 34, -16, 26, -14, 14) + box(34, L_GRIP + 12, 10.3, 15, -11, 11) + box(34, 58, 15, 22, -9, 9), PRINT),
                           (box(6, 32, -26, -16, -12, 12), BLACK)])
J6 = frame('SO101 J6', J5, transl(18, -13, 0))
obj('SO101 MovingJaw', J6, [(box(18, L_GRIP - 6, -2, 2.7, -11, 11) + box(0, 34, -9, -2, -9, 9), PRINT), (cyl(0, 0, -16, 8, 32), DARK)])

# ── TurtleBot3 Waffle Pi + 틸팅 트레이 (281x306x141 mm) ──
bot = frame('TurtleBot3', world, transl(DOCK[0], DOCK[1], 0) * rotz(math.radians(DOCK[2])))
plates, posts = [], []
for z in (24, 62, 100):
    plates += box(-141, 125, -98, 98, z, z + 5) + box(-105, -40, -133, 133, z, z + 5) + box(-141, 60, -124, 124, z, z + 5) if z > 24 else \
        box(-141, 125, -98, 98, z, z + 5)
for x in (-118, -20, 108):
    for y in (-86, 86):
        posts += cyl(x, y, 29, 4, 71, n=12)
body = [(plates, BLACK), (posts, SILVER),
        (box(-75, 45, -46, 46, 29, 55), [.15, .3, .55, 1]),                                  # 배터리
        (box(-40, 45, -38, 38, 67, 72), [.05, .4, .2, 1]), (box(-120, -60, -45, 45, 67, 72), [.1, .35, .6, 1]),   # RPi / OpenCR
        (box(118, 130, -13, 13, 72, 94), DARK), (cyl(130, 0, 83, 5, 3, 'x'), [.3, .35, .5, 1]),
        (cyl(-64, 0, 105, 35, 14) + cyl(-64, 0, 119, 28, 20), DARK),                         # LDS 라이다
        (cyl(-120, -60, 12, 12, 12) + cyl(-120, 60, 12, 12, 12), DARK)]
sup = []
for x in (12, 112):
    for y in (-62, 62):
        sup += cyl(x, y, 105, 4, TRAY_Z - 5 - 105, n=12)
obj('TB3 Body', bot, body + [(sup, SILVER)])
for name, s in (('TB3 Wheel L', 1), ('TB3 Wheel R', -1)):
    wf = frame(name, bot, transl(0, s * 144, 33))
    spokes = []
    for k in range(5):
        a = 2 * math.pi * k / 5
        yo = 9.2 * s
        spokes += rod([8 * math.cos(a), yo, 8 * math.sin(a)], [25 * math.cos(a), yo, 25 * math.sin(a)], 2, 8)
    obj(name + ' Body', wf, [(cyl(0, -9, 0, 33, 18, 'y'), BLACK), (spokes, SILVER)])
tray = frame('TB3 Tray', bot, transl(TRAY_PIVOT_X, 0, TRAY_Z))
px = TRAY_PIVOT_X
obj('TB3 Tray Body', tray, [
    (box(0 - px, 0, -66, 66, -5, 0), [.95, .60, .15, 1]),
    (box(0 - px, 0, -66, -62, 0, 12) + box(0 - px, 0, 62, 66, 0, 12)
     + box(112 - px, 116 - px, -50, -32, 0, 8) + box(112 - px, 116 - px, 32, 50, 0, 8), [.80, .45, .08, 1])])

# ── 적재장소 ──
obj('Depot', world, [(ring(DEPOT_XY[0], DEPOT_XY[1], .5, 118, 126), [.85, .2, .2, 1]),
                     (open_box(DEPOT_XY[0], DEPOT_XY[1], 128, 128, 74), [.75, .22, .22, 1])])

# ── HMI 패널 ──
hmi = frame('HMI', world, transl(-90, 690, 12) * rotx(math.radians(75)))
obj('HMI Panel', hmi, [(box(0, HMI_W, 0, HMI_H, -6, 0), [.06, .09, .15, 1]),
                       (box(0, HMI_W, HMI_H - 30, HMI_H, 0, .4), [.10, .24, .45, 1]),
                       (text_tris('PCB 검사·분류 셀', 12, HMI_H - 25, 17, 1), WHITE),
                       (box(10, HMI_W - 10, 62, 63, 0, .5), GREY)], scale=HMI_S)

# ── PCB 템플릿 (정상 + 불량 6종) ──
tpl = frame('PCB Templates', world, transl(0, 0, -300))


def pcb(kind):
    T = PCB_T
    t1, t2, t3 = T, T + .15, T + .3           # 기판면 / 패턴 / 패드 높이
    r2 = lambda x0, x1, y0, y1, z: quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z])
    white = box(-PCB_L / 2, PCB_L / 2, -PCB_W / 2, PCB_W / 2, 0, T - .3)
    board = box(-33, 33, -21, 26, T - .4, t1)
    label = text_tris('PCB  70 x 56 mm', -32, -26.5, 4.2, T - .1)
    tr, pad = [], []
    for row, y in enumerate((20, 12, 4, -4)):         # IC 핀 열
        for i in range(12):
            x = -26 + i * 4
            if kind == 'missing_hole' and (x, y) == (-14, 12):
                continue
            pad += r2(x - 1.1, x + 1.1, y - 1.1, y + 1.1, t3)
            if i % 2 == 0 and row < 3:
                tr += r2(x - .4, x + .4, y - 8, y, t2)
    for y in (-9, -11, -13, -15, -17):                # 가로 배선
        gap = kind == 'open_circuit' and y == -17
        tr += r2(-28, 2.6, y - .5, y + .5, t2) + r2(5.4, 28, y - .5, y + .5, t2) if gap else r2(-28, 28, y - .5, y + .5, t2)
        for x in (-28, 28):
            pad += r2(x - .9, x + .9, y - .8, y + .8, t3)
    dx, dy = DEFECT_XY.get(kind, (0, 0))
    extra, cut = [], []
    if kind == 'mouse_bite':
        cut += cyl(dx, dy + .7, t2, .9, .1, n=12) + cyl(dx + 1.4, dy + .6, t2, .7, .1, n=12)
    if kind == 'short':
        extra += r2(dx - .7, dx + .7, dy - 2, dy + 2, t2 + .05)
    if kind == 'spur':
        extra += [[dx - 1, dy, t2 + .05], [dx + 1, dy, t2 + .05], [dx + .4, dy + 3.4, t2 + .05]]
    if kind == 'spurious_copper':
        extra += cyl(dx, dy, t2, 1.9, .1, n=9) + cyl(dx + 1.6, dy + 1, t2, 1.2, .1, n=9)
    obj('Template ' + kind, tpl, [(white, [.93, .95, .95, 1]), (board, BOARD), (tr, TRACE), (pad, PAD),
                                  (label, [.2, .2, .2, 1]), (extra, TRACE), (cut, BOARD)], visible=False)


for k in [OK] + list(DEFECTS):
    pcb(k)

# ── 에피소드 매크로 포함, 초기 상태, 시점, 저장 ──
m = R.AddFile(os.path.join(HERE, 'pcb_episode.py'))
m.setName('PCB_Episode')
R.setSimulationSpeed(1)
R.setParam('PCB_DIR', HERE.replace('\\', '/'))
R.Command('Trace', 'Off')
R.Cam2D_Close()
Cell(R).reset()
R.setCollisionActive(COLLISION_OFF)


def look(t, dist, az, el):
    a, e = math.radians(az), math.radians(el)
    z = [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]
    x = [-math.sin(a), math.cos(a), 0]
    y = cross(z, x)
    R.setViewPose(invH(Mat([[x[i], y[i], z[i], t[i] + dist * z[i]] for i in range(3)] + [[0, 0, 0, 1]])))


look([70, 275, 40], 1800, -103, 47)
R.Render(True)
R.Save(os.path.join(HERE, 'PCB_Inspection_Cell.rdk'))
print('저장 완료: PCB_Inspection_Cell.rdk')

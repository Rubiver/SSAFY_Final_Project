# -*- coding: utf-8 -*-
"""
PCB 불량 검사·분류·이송 에피소드 (RoboDK 매크로)

RoboDK 트리에서 이 스크립트를 더블클릭하면 에피소드 1회가 실행됩니다.
  투입 → D435i 중앙 정지 → 검사 → 정상: 배출함 / 불량: Dobot 이 팔레트에 적재
  → 불량 5개 → SO-ARM 101 이 팔레트를 TurtleBot3 에 적재 → 적재장소에서 하역 → 복귀

검사 결과는 아래 EPISODE 에 적힌 정답값입니다 (실제 YOLO 추론이 아님).
"""
import csv
import math
import os
import random
import time

from robodk.robolink import *
from robodk.robomath import *

# ───────────────────────── 에피소드 설정 (여기만 바꾸면 됩니다) ─────────────────────────
OK = 'OK'
# 투입 순서. OK = 정상, 그 외 = 불량 종류
EPISODE = [OK, 'missing_hole', OK, 'mouse_bite', 'open_circuit',
           OK, 'short', OK, OK, 'spur']
RANDOM_EPISODE = False      # True: 불량 PALLET_CAPACITY 개가 찰 때까지 무작위 투입
DEFECT_RATE = 0.5           # RANDOM_EPISODE 일 때 불량 확률
PALLET_CAPACITY = 5         # 이 개수만큼 불량이 쌓이면 이송 시작
SPEED = 1.0                 # 시작할 때 설정하는 시뮬레이션 배속
INSPECT_TIME = 1.2          # 검사 시간 [s]
SHOW_CAMERA = True          # D435i 가상 카메라 창 + 검사 이미지 저장
# ─────────────────────────────────────────────────────────────────────────────

DEFECTS = {
    'missing_hole': '홀 누락', 'mouse_bite': '마우스 바이트', 'open_circuit': '단선',
    'short': '쇼트', 'spur': '스퍼', 'spurious_copper': '잔류 동박',
}
# 불량 위치 (PCB 중심 기준 mm)
DEFECT_XY = {
    'missing_hole': (-14.0, 12.0), 'mouse_bite': (12.0, -13.0), 'open_circuit': (4.0, -17.0),
    'short': (-8.0, -15.0), 'spur': (18.0, -9.0), 'spurious_copper': (24.0, 4.0),
}

# ── 배치 [mm] : 그림의 위쪽 = +Y, 오른쪽 = +X, 벨트 중심선 Y=0 ──
PCB_L, PCB_W, PCB_T = 70.0, 56.0, 4.0
BELT_Z = 60.0
CONV_X0, CONV_L = -208.0, 410.0
FEED_X, CAM_X, EXIT_X = -275.0, -62.0, 198.0
CAM_POS = (CAM_X, 72.0, 292.0)
DOBOT_XY = (0.0, -165.0)
HAND_XY = (245.0, -120.0)           # 인계구역 (팔레트 중심)
HAND_Z = 4.0 + 4.5                  # 받침판 + 팔레트 하판 높이 → 팔레트 원점
OKBOX_XY = (285.0, 0.0)
ARM_XY = (550.0, -120.0)
SHOULDER_Z, L1, L2, L_WRIST, L_GRIP = 117.0, 116.0, 135.0, 61.0, 98.0
GRIP_XZ = (70.5, 14.0)              # 팔레트 좌표계에서 손잡이 파지점
R_GRIP = 235.0                      # SO-ARM 축 ~ 파지점 거리
R_PAL = R_GRIP + GRIP_XZ[0]         # SO-ARM 축 ~ 팔레트 중심 거리 (=305.5)
TRAY_Z, TRAY_PIVOT_X = 152.0, 128.0
BOT_PAL_X = 60.0                    # 터틀봇 중심 → 팔레트 중심
DOCK = (ARM_XY[0], ARM_XY[1] + R_PAL - BOT_PAL_X, 90.0)
ROUTE_Y = 530.0
DEPOT_XY = (-330.0, ROUTE_Y)
DUMP_X = DEPOT_XY[0] + 245.0        # 하역 정지 위치 (터틀봇 중심)
HMI_W, HMI_H, HMI_S = 280.0, 165.0, 1.45

GREEN, RED, AMBER, WHITE = [.2, .95, .4, 1], [1, .25, .22, 1], [1, .75, .15, 1], [.93, .96, 1, 1]
GREY = [.55, .62, .72, 1]


# ───────────────────────── 글자를 메쉬로 만드는 도구 (HMI / 바닥 라벨) ─────────────────────────
_font_cache = {}


def text_tris(text, x, y, h, z=0.0, align='l'):
    """글자를 XY 평면 위 삼각형 목록으로 변환 (한글 가능). h = 글자 높이 mm"""
    from PIL import Image, ImageDraw, ImageFont
    if text not in _font_cache:
        px = 40
        f = None
        for p in ('C:/Windows/Fonts/malgunbd.ttf', 'C:/Windows/Fonts/malgun.ttf'):
            if os.path.exists(p):
                f = ImageFont.truetype(p, px)
                break
        f = f or ImageFont.load_default()
        w = int(f.getlength(text)) + 2
        im = Image.new('L', (w, px + 14), 0)
        ImageDraw.Draw(im).text((0, 0), text, font=f, fill=255)
        d = im.load()
        runs, active = [], {}
        for r in range(im.height + 1):          # 같은 폭의 가로줄은 세로로 병합
            cur = set()
            if r < im.height:
                c = 0
                while c < w:
                    if d[c, r] > 110:
                        s = c
                        while c < w and d[c, r] > 110:
                            c += 1
                        cur.add((s, c))
                    c += 1
            for k in [k for k in active if k not in cur]:
                runs.append((k[0], k[1], active.pop(k), r))
            for k in cur:
                active.setdefault(k, r)
        _font_cache[text] = (runs, w, px)
    runs, w, px = _font_cache[text]
    s = h / px
    ox = x - (w * s if align == 'r' else w * s / 2 if align == 'c' else 0)
    t = []
    for c0, c1, r0, r1 in runs:
        xa, xb, ya, yb = ox + c0 * s, ox + c1 * s, y + (px - r1) * s, y + (px - r0) * s
        t += [[xa, ya, z], [xb, ya, z], [xb, yb, z], [xa, ya, z], [xb, yb, z], [xa, yb, z]]
    return t


def shape_list(parts, s=1.0):
    """[(tris, color), ...] → RDK.AddShape 형식"""
    out = []
    for tris, color in parts:
        if tris:
            out += [Mat([[a * s for a in p] for p in tris] if s != 1 else tris).tr(), color]
    return out


# ───────────────────────── 시뮬레이션 ─────────────────────────
def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def arm_ik(r, z, pitch):
    """평면 3R 역기구학 (팔꿈치 위). r,z = 파지점, pitch = 그리퍼 각도[deg]"""
    p = math.radians(pitch)
    wr = r - (L_WRIST + L_GRIP) * math.cos(p)
    wz = z - (L_WRIST + L_GRIP) * math.sin(p) - SHOULDER_Z
    d = math.hypot(wr, wz)
    if not abs(L1 - L2) < d < L1 + L2:
        raise Exception('SO-ARM 도달 불가: r=%.0f z=%.0f pitch=%.0f' % (r, z, pitch))
    a = math.atan2(wz, wr) + math.acos((L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d))
    b = -(math.pi - math.acos((L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2)))
    return math.degrees(a), math.degrees(b), pitch - math.degrees(a + b)


class Cell:
    ARM_HOME = dict(r=170.0, z=190.0, pitch=-45.0, yaw=165.0, jaw=8.0)

    def __init__(self, rdk):
        self.R = rdk
        g = self.get
        self.conv = g('Conveyor', ITEM_TYPE_ROBOT)
        self.dobot = g('Dobot Magician', ITEM_TYPE_ROBOT)
        self.cup = g('Suction Cup', ITEM_TYPE_TOOL)
        self.world = g('Cell', ITEM_TYPE_FRAME)
        self.hmi = g('HMI', ITEM_TYPE_FRAME)
        self.pallet = g('Pallet', ITEM_TYPE_FRAME)
        self.bot = g('TurtleBot3', ITEM_TYPE_FRAME)
        self.tray = g('TB3 Tray', ITEM_TYPE_FRAME)
        self.wheels = [g('TB3 Wheel L', ITEM_TYPE_FRAME), g('TB3 Wheel R', ITEM_TYPE_FRAME)]
        self.j = [g('SO101 J%d' % i, ITEM_TYPE_FRAME) for i in range(1, 7)]
        self.cam = g('D435i Optical', ITEM_TYPE_FRAME)
        self.fov = g('D435i FOV', ITEM_TYPE_OBJECT)
        self.arm = dict(self.ARM_HOME)
        self.pose = list(DOCK)
        self.wheel_a = 0.0
        self.n = self.n_ok = self.n_ng = self.on_pallet = self.shipped = 0
        self.hmi_state = None
        self.cam_id = None
        self.log = []
        self.pcbs = []
        self.conv_pos = 0.0

    def get(self, name, typ):
        it = self.R.Item(name, typ)
        if not it.Valid() or it.Name() != name:
            raise Exception('스테이션에 "%s" 이(가) 없습니다. PCB_Inspection_Cell.rdk 를 열고 실행하세요.' % name)
        return it

    # ── 공통 ──
    def animate(self, seconds, fn):
        """fn(u) 를 u=0→1 로 호출. RoboDK 시뮬레이션 배속을 따라간다."""
        t, last = 0.0, time.time()
        while True:
            u = min(1.0, t / seconds)
            self.R.Render(False)
            fn(u)
            self.R.Render(True)
            if u >= 1.0:
                return
            time.sleep(0.012)
            now = time.time()
            t += (now - last) * self.speed()
            last = now

    def speed(self):
        now = time.time()
        if now - getattr(self, '_sp_t', 0) > 0.5:
            self._sp, self._sp_t = max(0.01, self.R.SimulationSpeed()), now
        return self._sp

    def wait(self, s):
        self.animate(s, lambda u: None)

    def status(self, text, color=WHITE, sub=''):
        self.hmi_state = (text, color, sub)
        self.draw_hmi()
        self.R.ShowMessage('[PCB 검사] %s %s' % (text, sub), False)

    def draw_hmi(self):
        text, color, sub = self.hmi_state
        W, H = HMI_W, HMI_H
        parts = [(text_tris(text, 14, H - 72, 27, 1), color),
                 (text_tris(sub, 14, H - 94, 13, 1), WHITE)]
        cols = [('검사', self.n, WHITE), ('정상', self.n_ok, GREEN), ('불량', self.n_ng, RED),
                ('팔레트', '%d/%d' % (self.on_pallet, PALLET_CAPACITY), AMBER)]
        lab, vals = [], []
        for i, (k, v, c) in enumerate(cols):
            x = W * (i + .5) / 4
            lab += text_tris(k, x, 44, 12, 1, 'c')
            vals.append((text_tris(str(v), x, 11, 27, 1, 'c'), c))
        self.R.Render(False)
        old = self.R.Item('HMI Text', ITEM_TYPE_OBJECT)
        if old.Valid() and old.Name() == 'HMI Text':
            old.Delete()
        o = self.R.AddShape(shape_list(parts + [(lab, GREY)] + vals, HMI_S))
        o.setName('HMI Text')
        o.setParent(self.hmi)
        o.setPose(eye(4))
        self.R.Render(True)

    # ── 초기화 ──
    def reset(self):
        self.R.Render(False)
        self.dobot.Stop()
        self.conv.Stop()
        for it in self.R.ItemList(ITEM_TYPE_OBJECT):
            if it.Name().startswith('PCB#'):
                it.Delete()
        self.conv.setJoints([0])
        self.conv.setSpeed(90, 90, 400, 400)
        self.dobot.setPoseFrame(self.get('Dobot Base', ITEM_TYPE_FRAME))
        self.dobot.setPoseTool(self.cup)
        self.dobot.setSpeed(180, 110, 900, 500)
        self.dobot.setJoints(self.target('Dobot Home').Joints())
        self.fov.setVisible(False)
        self.pallet.setParent(self.world)
        self.pallet.setPose(transl(HAND_XY[0], HAND_XY[1], HAND_Z))
        self.tray.setPose(transl(TRAY_PIVOT_X, 0, TRAY_Z))
        self.set_bot(*DOCK)
        self.set_arm(**self.ARM_HOME)
        self.R.Render(True)
        self.status('대기', WHITE, '에피소드 시작')

    def target(self, name):
        return self.get(name, ITEM_TYPE_TARGET)

    # ── 카메라 ──
    def open_camera(self):
        if not SHOW_CAMERA:
            return
        self.R.Cam2D_Close()
        self.cam_id = self.R.Cam2D_Add(
            self.cam, 'FOCAL_LENGTH=2 FOV=42 FAR_LENGTH=600 SIZE=424x240 SNAPSHOT=848x480 BG_COLOR=black NO_TASKBAR ALWAYS_VISIBLE')
        path = self.R.getParam('PATH_OPENSTATION') or ''
        if not os.path.exists(os.path.join(path, 'PCB_Inspection_Cell.rdk')):
            path = self.R.getParam('PCB_DIR') or ''         # build_station.py 가 저장해 둔 폴더
        if not os.path.isdir(path):
            path = os.path.expanduser('~')
        self.out = os.path.join(path, 'results', time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.out, exist_ok=True)

    def capture(self, i, kind):
        """가상 D435i 영상을 저장하고 판정 결과를 그려 넣는다."""
        if self.cam_id is None:
            return
        f = os.path.join(self.out, 'pcb_%02d_%s.png' % (i, kind))
        if not self.R.Cam2D_Snapshot(f, self.cam_id) or not os.path.exists(f):
            return
        from PIL import Image, ImageDraw, ImageFont
        im = Image.open(f).convert('RGB')
        d = ImageDraw.Draw(im)
        fpx = im.height / 2 / math.tan(math.radians(21))

        def proj(x, y, z):
            p = (invH(self.cam.PoseAbs()) * transl(x, y, z)).Pos()
            return im.width / 2 + fpx * p[0] / p[2], im.height / 2 + fpx * p[1] / p[2]

        def box(x, y, a, b, col, wd):
            c = [proj(x + sx * a, y + sy * b, BELT_Z + PCB_T) for sx in (-1, 1) for sy in (-1, 1)]
            d.rectangle([min(q[0] for q in c), min(q[1] for q in c),
                         max(q[0] for q in c), max(q[1] for q in c)], outline=col, width=wd)
        font = ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf', 24)
        col = (60, 230, 110) if kind == OK else (255, 60, 60)
        box(CAM_X, 0, PCB_L / 2, PCB_W / 2, col, 3)
        if kind != OK:
            dx, dy = DEFECT_XY[kind]
            box(CAM_X + dx, dy, 5, 5, (255, 220, 40), 3)
        label = '정상 (OK)' if kind == OK else '불량 (NG) - %s / %s' % (DEFECTS[kind], kind)
        d.text((14, 8), '#%02d  %s' % (i, label), font=font, fill=col)
        im.save(f)

    # ── PCB / 컨베이어 ──
    def spawn(self, i, kind):
        src = self.get('Template ' + kind, ITEM_TYPE_OBJECT)
        self.R.Render(False)
        src.Copy()
        p = self.world.Paste()
        p.setName('PCB#%02d %s' % (i, kind))
        p.setPose(transl(FEED_X, 0, BELT_Z))
        p.setVisible(True, False)
        self.R.Render(True)
        self.pcbs.append(p)
        return p

    def belt_to(self, dist):
        self.conv_pos += dist
        self.conv.MoveJ([self.conv_pos])

    def feed(self, p):
        # 투입대에서 벨트 위로 밀어 넣은 뒤 벨트가 카메라 중앙까지 이송
        x1 = CONV_X0 + 38
        self.animate(0.8, lambda u: p.setPose(transl(lerp(FEED_X, x1, smooth(u)), 0, BELT_Z)))
        self.conv.setJoints([0])            # 벨트 위가 비었으므로 원점 복귀 (누적 이동량 제거)
        self.conv_pos = 0.0
        self.R.Update()
        p.setParentStatic(self.conv)
        self.belt_to(CAM_X - x1)

    def pass_ok(self, p, slot):
        self.belt_to(EXIT_X - CAM_X)
        p.setParentStatic(self.world)
        z1 = 4 + slot * PCB_T

        def f(u):       # 벨트 끝에서 정상품 배출함으로 낙하
            p.setPose(transl(lerp(EXIT_X, OKBOX_XY[0], min(1, u * 1.25)), 0, lerp(BELT_Z, z1, u * u))
                      * roty(math.radians(24) * math.sin(math.pi * u)))
        self.animate(0.7, f)

    # ── Dobot ──
    def dobot_sort(self, p, slot):
        d = self.dobot
        d.MoveJ(self.target('Pick Approach'))
        d.MoveL(self.target('Pick'))
        self.wait(0.25)
        p.setParentStatic(self.cup)         # 흡착 ON
        d.MoveL(self.target('Pick Approach'))
        d.MoveJ(self.target('Place Approach'))
        d.MoveL(self.target('Place %d' % (slot + 1)))
        self.wait(0.25)
        p.setParentStatic(self.pallet)      # 흡착 OFF
        self.on_pallet += 1
        d.MoveL(self.target('Place Approach'))
        d.MoveJ(self.target('Dobot Home'), blocking=False)

    # ── SO-ARM 101 ──
    def set_arm(self, **kw):
        self.arm.update(kw)
        s = self.arm
        a, b, c = arm_ik(s['r'], s['z'], s['pitch'])
        J = self.j
        J[0].setPose(rotz(math.radians(s['yaw'])))
        J[1].setPose(transl(0, 0, SHOULDER_Z) * roty(-math.radians(a)))
        J[2].setPose(transl(L1, 0, 0) * roty(-math.radians(b)))
        J[3].setPose(transl(L2, 0, 0) * roty(-math.radians(c)))
        J[5].setPose(transl(18, -13, 0) * rotz(-math.radians(s['jaw'])))

    def move_arm(self, sec, **kw):
        s0 = dict(self.arm)

        def f(u):
            u = smooth(u)
            self.set_arm(**{k: lerp(s0[k], v, u) for k, v in kw.items()})
        self.animate(sec, f)

    def arm_carry(self, z_from, yaw_from, z_to, yaw_to, place_parent):
        """팔레트 손잡이를 45도로 파지해 (z,yaw) → (z,yaw) 로 옮긴다. z = 팔레트 원점 높이"""
        back = 48 / math.sqrt(2)
        zf, zt, zh = z_from + GRIP_XZ[1], z_to + GRIP_XZ[1], TRAY_Z + 4.5 + GRIP_XZ[1] + 24
        self.move_arm(1.4, r=R_GRIP - back, z=zf + back, yaw=yaw_from, jaw=32)
        self.move_arm(0.9, r=R_GRIP, z=zf)
        self.move_arm(0.4, jaw=0)
        self.pallet.setParentStatic(self.j[4])
        self.move_arm(1.4, z=zh)
        if yaw_to != yaw_from:
            self.move_arm(2.2, yaw=yaw_to)
        self.move_arm(1.2, z=zt)
        self.pallet.setParentStatic(place_parent)
        self.move_arm(0.4, jaw=32)
        self.move_arm(0.9, r=R_GRIP - back, z=zt + back)

    # ── TurtleBot3 ──
    def set_bot(self, x, y, th):
        self.pose = [x, y, th]
        self.bot.setPose(transl(x, y, 0) * rotz(math.radians(th)))

    def spin_wheels(self, l, r):
        for w, s, d in zip(self.wheels, (1, -1), (l, r)):
            w.setPose(transl(0, s * 144, 33) * roty(d / 33.0))

    def drive(self, dist, v=230.0):
        x, y, th = self.pose
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))

        def f(u):
            q = dist * smooth(u)
            self.set_bot(x + c * q, y + s * q, th)
            self.spin_wheels(q, q)
        self.animate(max(0.6, abs(dist) / v), f)

    def turn(self, deg, w=80.0):
        x, y, th = self.pose

        def f(u):
            q = deg * smooth(u)
            self.set_bot(x, y, th + q)
            a = math.radians(q) * 144
            self.spin_wheels(-a, a)
        self.animate(max(0.5, abs(deg) / w), f)

    def tilt(self, a0, a1, sec=1.0):
        self.animate(sec, lambda u: self.tray.setPose(
            transl(TRAY_PIVOT_X, 0, TRAY_Z) * roty(math.radians(lerp(a0, a1, smooth(u))))))

    def dump(self, stack):
        """트레이를 앞으로 기울여 PCB 를 적재장소 박스로 내린다 (팔레트는 걸림턱에 남음)."""
        TILT = 38.0
        self.tilt(0, TILT)
        for k, p in enumerate(reversed(stack)):
            p.setParentStatic(self.world)
            P0 = p.Pose()
            x0, y0, z0 = P0.Pos()
            ca, sa = math.cos(math.radians(TILT)), math.sin(math.radians(TILT))
            slide = 95.0
            xs, zs = x0 - slide * ca, z0 - slide * sa       # 터틀봇은 -X 를 향함
            rng = random.Random(k + 7 * self.shipped)
            x1, y1 = DEPOT_XY[0] + rng.uniform(-6, 6), DEPOT_XY[1] + rng.uniform(-6, 6)
            z1 = 4 + self.shipped * PCB_T
            yaw = rng.uniform(-8, 8)
            Rot0 = transl(-x0, -y0, -z0) * P0

            def f1(u):
                p.setPose(transl(lerp(x0, xs, u * u), y0, lerp(z0, zs, u * u)) * Rot0)

            def f2(u):
                rot = rotz(math.radians(yaw * u)) * roty(math.radians(TILT * u)) * Rot0
                p.setPose(transl(lerp(xs, x1, u), lerp(y0, y1, u), lerp(zs, z1, u * u)) * rot)
            self.animate(0.45, f1)
            self.animate(0.35, f2)
            self.shipped += 1
            self.on_pallet -= 1
            self.draw_hmi()
        self.wait(0.3)
        self.tilt(TILT, 0)

    # ── 이송 사이클 ──
    def transport(self, stack):
        n = len(stack)
        self.status('SO-ARM 적재', AMBER, '불량 %d개 → 컨베이어·Dobot 정지' % n)
        self.arm_carry(HAND_Z, 180.0, TRAY_Z + 4.5, 90.0, self.tray)
        self.move_arm(1.2, **self.ARM_HOME)
        self.status('AGV 이동', AMBER, 'TurtleBot3 → 적재장소')
        self.drive(ROUTE_Y - self.pose[1])
        self.turn(90)
        self.drive(self.pose[0] - DUMP_X)
        self.status('하역', AMBER, '불량 PCB %d개 내리는 중' % n)
        self.dump(stack)
        self.status('AGV 복귀', AMBER, '적재장소 → 도킹 위치')
        self.drive(-120)
        self.turn(-180)
        self.drive(DOCK[0] - self.pose[0])
        self.turn(90)
        self.drive(DOCK[1] - self.pose[1])      # 후진 도킹
        self.set_bot(*DOCK)
        self.status('팔레트 회수', AMBER, '빈 팔레트 → 인계구역')
        self.arm_carry(TRAY_Z + 4.5, 90.0, HAND_Z, 180.0, self.world)
        self.move_arm(1.4, **self.ARM_HOME)

    # ── 에피소드 ──
    def sequence(self):
        if not RANDOM_EPISODE:
            yield from EPISODE
            return
        ng = 0
        while ng < PALLET_CAPACITY:
            k = random.choice(list(DEFECTS)) if random.random() < DEFECT_RATE else OK
            ng += k != OK
            yield k

    def run(self):
        self.R.setSimulationSpeed(SPEED)
        self.R.Command('Trace', 'Off')
        self.reset()
        self.open_camera()
        stack = []
        for i, kind in enumerate(self.sequence(), 1):
            self.status('투입', WHITE, 'PCB #%02d' % i)
            p = self.spawn(i, kind)
            self.feed(p)
            self.dobot.WaitMove()
            self.status('검사 중', AMBER, 'PCB #%02d  카메라 중앙 정지' % i)
            self.fov.setVisible(True, False)
            self.wait(INSPECT_TIME)
            self.fov.setVisible(False)
            self.capture(i, kind)
            self.n += 1
            if kind == OK:
                self.n_ok += 1
                self.status('정상 OK', GREEN, 'PCB #%02d → 통과' % i)
                self.pass_ok(p, (self.n_ok - 1) % 9)
            else:
                self.n_ng += 1
                self.status('불량 NG', RED, 'PCB #%02d  %s → 팔레트' % (i, DEFECTS[kind]))
                self.dobot_sort(p, len(stack))
                stack.append(p)
                self.draw_hmi()
            self.log.append([i, 'OK' if kind == OK else 'NG', '' if kind == OK else kind, self.on_pallet])
            if len(stack) >= PALLET_CAPACITY:
                self.dobot.WaitMove()
                self.transport(stack)
                stack = []
        self.dobot.WaitMove()
        self.status('완료', GREEN, '정상 %d · 불량 %d · 이송 %d' % (self.n_ok, self.n_ng, self.shipped))
        if self.cam_id is not None:
            with open(os.path.join(self.out, 'log.csv'), 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f)
                w.writerow(['번호', '판정', '불량종류', '팔레트 적재수'])
                w.writerows(self.log)


if __name__ == '__main__':
    Cell(Robolink()).run()

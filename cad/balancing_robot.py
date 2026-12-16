# Two-wheel self-balancing robot chassis: parametric FreeCAD script
#
# Hardware: 2x N20 gear motors with encoders, 2S 18650 battery holder (or similar),
#           and your own soldered board (ESP32-S3 + MPU6050 + TB6612) on the middle deck.
#
# Run headless:   freecadcmd balancing_robot.py
# Or in the GUI:  Macro > Macros... > balancing_robot.py > Execute
#
# Output (next to this script):
#   balancing_robot.FCStd     assembled model + grey reference parts (not for printing)
#   balancing_robot.step      printable parts, assembled
#   stl/*.stl                 printable parts, already oriented for printing
#
# All sizes are in mm. MEASURE YOUR PARTS and edit the values below before printing.

import os
import FreeCAD as App
import Part
import Mesh

V = App.Vector

# ----------------------------------------------------------------- parameters
CLR = 0.3                       # printing clearance per side for slip fits

# deck plates (all three decks share this outline)
PLATE_X = 100.0                 # across the robot, along the wheel axle
PLATE_Y = 64.0                  # front to back
PLATE_T = 4.0                   # thickness
CORNER_R = 5.0
PILLAR_X = 45.0                 # pillar holes at (+-PILLAR_X, +-PILLAR_Y)
PILLAR_Y = 27.5
PILLAR_HOLE = 3.4               # M3 clearance
DECK_GAP = 30.0                 # gap between decks
# Joints use only short M3x10 screws that self-tap into 2.5 mm holes in the plastic:
# (nylon M3 screws, no nuts: the screw forms its thread in a 2.8 mm hole)
#   base -> middle : 4 printed spacers at the corners, screwed from below and from above
#   middle -> top  : 4 legs printed on the top deck, at (+-PILLAR_X, +-LEG_Y), screwed
#                    from under the middle deck (offset so the two screw sets never meet)
LEG_Y = 20.5
POST_D = 7.0                    # spacer / leg diameter
PILOT_M3 = 2.8                  # hole a NYLON M3 screw squeezes its thread into (2.5 for steel)
PILOT_DEPTH = 12.0

# N20 gear motor
N20_W = 12.0                    # gearbox width (Y)
N20_H = 10.0                    # gearbox height (Z), motor can has the same flats
N20_BODY_L = 24.0               # gearbox 9 + motor can 15 (GA12-N20 datasheet drawing)
N20_SHAFT_SLOT = 4.8            # U-slot in the end wall for the shaft and its 4 mm boss
MOTOR_END_WALL = 2.0            # stop wall the gearbox face rests against (shaft is 10 mm)
MOTOR_ROOF = 3.5               # mounting pad: drops the motor so the encoder PCB clears the plate

# bought plastic N20 bracket (U clip with two M2 screw flanges, 2btrading item 1534).
# Sellers list 16 mm or 18 mm between the holes, so the holes are slots that fit both.
BRK_W = 25.0                    # bracket width across the flanges
BRK_L = 10.0                    # bracket length along the motor
BRK_HOLE_MIN = 16.0
BRK_HOLE_MAX = 18.0
BRK_SCREW = 2.4                 # M2 clearance: screw from below, nut on top of the plate
BRK_THICK = 1.5                 # bracket material under the motor (for the clearance check)
BRK_ON_GEARBOX = False          # False: bracket over the motor can, True: over the gearbox
# encoder at the back of the motor: sellers give 41-46 mm overall INCLUDING the 10 mm shaft,
# i.e. 31-36 mm from the gearbox face. 36 is the worst case; measure yours and edit.
N20_TOTAL_L = 36.0             # gearbox face to back of encoder (shaft not included)
N20_ENC_W = 16.0               # encoder PCB width incl. connector (worst-case guess)
N20_ENC_H = 16.0               # encoder PCB height (worst-case guess)
ENC_GAP_MIN = 2.0              # minimum gap between the two encoders at the centre
ENC_WIN_MARGIN = 3.0           # extra room around the encoder boards in the plate window
TIE_SLOT = (4.0, 2.2)          # small cable tie slot

# --------------------------------------------- middle deck component layout
# Reference blocks only (not printed): move them to plan your perfboard.
# Positions are the centre of each part, deck coordinates: X along the axle,
# -Y = front (motor cable slots), +Y = back. Sizes are the modules' outlines.
PERF = dict(l=80.0, w=60.0, x=0.0, y=0.0,    # 6x8 cm perfboard: the biggest that fits
            standoff=6.0,                   # gap under the board for solder joints and wires
            hole_inset=4.0,                 # screw holes 4 mm in from each edge: 72 x 52 mm apart
            post_d=7.0, hole=2.8)           # nylon M3 screws thread into it, through post and plate
SIDE_SLOT_W, SIDE_SLOT_L = 5.0, 28.0        # wire slots beside the board (between the legs)
HEADER_H = 8.5                                                  # female headers
PARTS_TOP = {
    # name:        (length X, width Y, height, centre x, centre y)
    "TB6612":       (20.5, 20.5, 3.0,   0.0,  -5.5),   # front: short motor cables
    "MPU6050":      (21.2, 16.4, 3.0,   0.0,  14.5),   # centred on the robot, flat
    "ESP32S3_Zero": (18.0, 23.5, 4.0, -20.5,  11.0),   # 18x23.5 PCB, USB-C at the back edge
    "Power_in_cap": (10.0, 20.0, 10.0, 22.0,   0.0),   # switch / terminal + 100 uF cap
}
LM2596 = (61.0, 34.0, 12.0, 0.0, 13.0)                 # hangs UNDER the middle deck

# battery (default: 2x18650 holder side by side)
BAT_L = 77.0
BAT_W = 41.0
BAT_H = 21.0
# top deck: rows of long zip-tie slots (any battery size)
TIE_ROWS = 7                    # odd number: one row on the centre line
TIE_ROW_PITCH = 8.0             # distance between rows
TIE_ROW_W = 3.6                 # fits zip ties up to 3.6 mm wide
TIE_ROW_L = 70.0                # slot length along X


# reference wheel (shown in assembly only)
WHEEL_D = 43.0                  # 43x19 mm rubber wheel, 3 mm D bore (2btrading 4802)
WHEEL_W = 19.0
WHEEL_GAP = 1.5                 # gap between wheel and motor end wall


# -------------------------------------------------------------------- helpers
def box(lx, ly, lz, cx=0.0, cy=0.0, z0=0.0):
    """Box centred on (cx, cy) in XY, from z0 upwards."""
    return Part.makeBox(lx, ly, lz, V(cx - lx / 2, cy - ly / 2, z0))


def cyl(d, h, cx=0.0, cy=0.0, z0=0.0, axis=V(0, 0, 1)):
    return Part.makeCylinder(d / 2, h, V(cx, cy, z0), axis)


def rounded_plate(lx, ly, t, r, z0=0.0):
    p = box(lx, ly, t, z0=z0)
    edges = [e for e in p.Edges
             if abs(e.Vertexes[0].Point.x - e.Vertexes[1].Point.x) < 1e-6
             and abs(e.Vertexes[0].Point.y - e.Vertexes[1].Point.y) < 1e-6]
    return p.makeFillet(r, edges)


def slot(lx, ly, cx, cy, z0, h):
    """Stadium slot, long side along whichever of lx/ly is bigger."""
    r = min(lx, ly) / 2
    if lx >= ly:
        s = box(lx - 2 * r, ly, h, cx, cy, z0)
        s = s.fuse(cyl(2 * r, h, cx - lx / 2 + r, cy, z0))
        s = s.fuse(cyl(2 * r, h, cx + lx / 2 - r, cy, z0))
    else:
        s = box(lx, ly - 2 * r, h, cx, cy, z0)
        s = s.fuse(cyl(2 * r, h, cx, cy - ly / 2 + r, z0))
        s = s.fuse(cyl(2 * r, h, cx, cy + ly / 2 - r, z0))
    return s


def deck_plate(z0, hole_ys=(PILLAR_Y,)):
    p = rounded_plate(PLATE_X, PLATE_Y, PLATE_T, CORNER_R, z0)
    for hy in hole_ys:
        for sx in (-1, 1):
            for sy in (-1, 1):
                p = p.cut(cyl(PILLAR_HOLE, PLATE_T + 2, sx * PILLAR_X, sy * hy, z0 - 1))
    return p


# ------------------------------------------------------------ base deck (z=0)
def make_base_deck():
    deck = deck_plate(0.0)
    x_out = PLATE_X / 2                              # end wall flush with plate edge
    x_face = x_out - MOTOR_END_WALL                  # gearbox face position
    axle_z = -MOTOR_ROOF - N20_H / 2
    pad_l = N20_BODY_L + MOTOR_END_WALL
    pad_w = BRK_W + 4.0
    # the two encoders face each other in the middle: make sure they cannot touch
    enc_inner_x = x_face - N20_TOTAL_L
    assert 2 * enc_inner_x >= ENC_GAP_MIN, \
        "motors collide: widen PLATE_X or check N20_TOTAL_L (gap %.1f mm)" % (2 * enc_inner_x)
    assert MOTOR_ROOF + N20_H / 2 >= N20_ENC_H / 2, "encoder PCB hits the plate: raise MOTOR_ROOF"
    low_z = axle_z - N20_H / 2 - BRK_THICK
    assert -axle_z + WHEEL_D / 2 > -low_z + 3, "wheels too small: bracket scrapes the floor"
    print("encoder gap at centre: %.1f mm, ground clearance under brackets: %.1f mm"
          % (2 * enc_inner_x, -axle_z + WHEEL_D / 2 + low_z))
    brk_off = 4.5 if BRK_ON_GEARBOX else 9.0 + 7.5   # bracket centre behind the gearbox face
    brk_x = []
    for s in (-1, 1):
        # mounting pad under the plate: motor flat and bracket flanges sit against it
        deck = deck.fuse(box(pad_l, pad_w, MOTOR_ROOF, s * (x_out - pad_l / 2), 0, -MOTOR_ROOF))
        # end wall: gearbox face rests on it; U-slot so the shaft drops in from below
        wall_h = MOTOR_ROOF + N20_H + 1.0
        wx = s * (x_out - MOTOR_END_WALL / 2)
        wall = box(MOTOR_END_WALL, N20_W + 4.0, wall_h, wx, 0, -wall_h)
        wall = wall.cut(box(MOTOR_END_WALL + 2, N20_SHAFT_SLOT, axle_z + wall_h + 1, wx, 0, -wall_h - 1))
        wall = wall.cut(cyl(N20_SHAFT_SLOT, MOTOR_END_WALL + 2, wx - MOTOR_END_WALL / 2 - 1, 0, axle_z,
                            V(1, 0, 0)))
        deck = deck.fuse(wall)
        # bracket screw slots through pad and plate
        bx = s * (x_face - brk_off)
        brk_x.append(bx)
        r_in, r_out = BRK_HOLE_MIN / 2, BRK_HOLE_MAX / 2
        for sy in (-1, 1):
            deck = deck.cut(slot(BRK_SCREW, (r_out - r_in) + BRK_SCREW, bx, sy * (r_in + r_out) / 2,
                                 -MOTOR_ROOF - 1, MOTOR_ROOF + PLATE_T + 2))
    # Encoder window: the encoder board and its connector sit just behind each motor,
    # between the inner ends of the two housings. Open the plate over that whole zone
    # so the connectors can be reached and the cables go straight up.
    win_x = 2 * (x_out - pad_l)                       # inner end to inner end
    win_y = N20_ENC_W + 2 * ENC_WIN_MARGIN
    deck = deck.cut(box(win_x, win_y, PLATE_T + 2, 0, 0, -1))
    # cable-tie slots either side of the window to strap the two encoder cables
    for sx in (-1, 1):
        for sy in (-1, 1):
            deck = deck.cut(box(TIE_SLOT[0], TIE_SLOT[1], PLATE_T + 2,
                                sx * 8.0, sy * (win_y / 2 + 3.0), -1))
    return deck.removeSplitter(), axle_z, brk_x


# ------------------------------------------------------- middle deck (z=34)
def make_mid_deck(z0):
    deck = deck_plate(z0, (PILLAR_Y, LEG_Y))
    top = z0 + PLATE_T
    # 4 posts for the perfboard, nylon M3 screws (no nuts)
    hx, hy = PERF["l"] / 2 - PERF["hole_inset"], PERF["w"] / 2 - PERF["hole_inset"]
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = PERF["x"] + sx * hx, PERF["y"] + sy * hy
            deck = deck.fuse(cyl(PERF["post_d"], PERF["standoff"], px, py, top))
            # hole right through post and plate: nylon M3 screw from the top threads into it
            deck = deck.cut(cyl(PERF["hole"], PERF["standoff"] + PLATE_T + 2, px, py, z0 - 1))
    # wire slots in the two side strips outside the board, between the corner posts:
    # left = left motor, right = right motor + battery wires
    x_strip = (PERF["l"] / 2 + PLATE_X / 2) / 2
    for sx in (-1, 1):
        deck = deck.cut(slot(SIDE_SLOT_W, SIDE_SLOT_L, sx * x_strip, 0.0, z0 - 1, PLATE_T + 2))
    return deck.removeSplitter()


# ---------------------------------------------------------- top deck (z=68)
def make_top_deck(z0):
    """Flat deck with long zip-tie slots along X, symmetric about the centre line.
    Pick the pair of slots that sits just outside your battery and strap it down."""
    deck = deck_plate(z0, ())
    # 4 legs down to the middle deck, screwed from underneath with M3x10
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx, ly = sx * PILLAR_X, sy * LEG_Y
            deck = deck.fuse(cyl(POST_D, DECK_GAP, lx, ly, z0 - DECK_GAP))
            deck = deck.cut(cyl(PILOT_M3, PILOT_DEPTH, lx, ly, z0 - DECK_GAP - 0.01))
    n = TIE_ROWS // 2
    for i in range(-n, n + 1):
        deck = deck.cut(slot(TIE_ROW_L, TIE_ROW_W, 0.0, i * TIE_ROW_PITCH, z0 - 1, PLATE_T + 2))
    # battery wire holes at both ends, outside the slots
    for sx in (-1, 1):
        deck = deck.cut(slot(6, 14, sx * (TIE_ROW_L / 2 + 5.0), 0.0, z0 - 1, PLATE_T + 2))
    return deck.removeSplitter()


def make_spacer():
    s = cyl(POST_D, DECK_GAP)
    return s.cut(cyl(PILOT_M3, DECK_GAP + 2, z0=-1))      # M3 self-taps in from both ends


# ------------------------------------------------------------------ assembly
def build(out_dir):
    doc = App.newDocument("BalancingRobot")

    base, axle_z, brk_x = make_base_deck()
    mid_z = PLATE_T + DECK_GAP
    top_z = 2 * (PLATE_T + DECK_GAP)
    mid = make_mid_deck(mid_z)
    topd = make_top_deck(top_z)
    spacer = make_spacer()

    printable = {
        "BaseDeck_motors": base,
        "MidDeck_electronics": mid,
        "TopDeck_battery": topd,
    }
    colors = {"BaseDeck_motors": (0.20, 0.45, 0.85),
              "MidDeck_electronics": (0.95, 0.55, 0.10),
              "TopDeck_battery": (0.20, 0.70, 0.35)}
    objs = {}
    for name, shp in printable.items():
        o = doc.addObject("Part::Feature", name)
        o.Shape = shp
        objs[name] = o
        if App.GuiUp:
            o.ViewObject.ShapeColor = colors[name]

    spacers = []
    for lvl in (PLATE_T,):
        for sx in (-1, 1):
            for sy in (-1, 1):
                o = doc.addObject("Part::Feature", "Spacer")
                o.Shape = spacer.copy().translate(V(sx * PILLAR_X, sy * PILLAR_Y, lvl))
                spacers.append(o)

    # grey reference components (not printed) to check fit
    ref = doc.addObject("App::DocumentObjectGroup", "Reference_not_printed")
    refs = {
        "Battery": box(BAT_L, BAT_W, BAT_H, 0, 0, top_z + PLATE_T),
        "Perfboard": box(PERF["l"], PERF["w"], 1.6, PERF["x"], PERF["y"],
                         mid_z + PLATE_T + PERF["standoff"]),
        "LM2596_under_deck": box(LM2596[0], LM2596[1], LM2596[2], LM2596[3], LM2596[4],
                                 mid_z - LM2596[2]),
    }
    for s in (-1, 1):
        x_face = s * (PLATE_X / 2 - MOTOR_END_WALL)
        gear = box(9.0, N20_W, N20_H, x_face - s * 4.5, 0, axle_z - N20_H / 2)
        can = box(15.0, N20_W, N20_H, x_face - s * 16.5, 0, axle_z - N20_H / 2)
        enc_l = N20_TOTAL_L - 24.0
        enc = box(enc_l, N20_ENC_W, N20_ENC_H, x_face - s * (24.0 + enc_l / 2), 0, axle_z - N20_ENC_H / 2)
        refs["N20_%s" % ("L" if s < 0 else "R")] = gear.fuse(can).fuse(enc)
        bx = brk_x[0 if s < 0 else 1]
        b_out = box(BRK_L, N20_W + 2 * BRK_THICK, N20_H + BRK_THICK, bx, 0, axle_z - N20_H / 2 - BRK_THICK)
        b_out = b_out.fuse(box(BRK_L, BRK_W, BRK_THICK, bx, 0, axle_z + N20_H / 2 - BRK_THICK))
        b_out = b_out.cut(box(BRK_L + 2, N20_W, N20_H, bx, 0, axle_z - N20_H / 2))
        refs["Bracket_%s" % ("L" if s < 0 else "R")] = b_out
        refs["Wheel_%s" % ("L" if s < 0 else "R")] = cyl(WHEEL_D, WHEEL_W, 0, 0, 0, V(s, 0, 0)) \
            .translate(V(s * (PLATE_X / 2 + WHEEL_GAP), 0, axle_z))
    perf_top = mid_z + PLATE_T + PERF["standoff"] + 1.6
    for name, (l, w, h, x, y) in PARTS_TOP.items():
        z = perf_top + (0 if name == "Power_in_cap" else HEADER_H)
        refs[name] = box(l, w, h, x, y, z)
    usb = PARTS_TOP["ESP32S3_Zero"]
    # USB-C sticks out 1.3 mm past the PCB edge (24.8 mm overall, CircuitPython board page)
    refs["ESP32S3_Zero_USB"] = box(9.0, 7.5, 3.2, usb[3], usb[4] + usb[1] / 2 + 1.3 - 3.75,
                                   perf_top + HEADER_H + 1.0)
    for name, shp in refs.items():
        o = doc.addObject("Part::Feature", name)
        o.Shape = shp
        ref.addObject(o)
        if App.GuiUp:
            o.ViewObject.ShapeColor = (0.6, 0.6, 0.6)
            o.ViewObject.Transparency = 50

    doc.recompute()
    doc.saveAs(os.path.join(out_dir, "balancing_robot.FCStd"))
    Part.export(list(objs.values()) + spacers, os.path.join(out_dir, "balancing_robot.step"))

    # STL files, oriented flat for printing
    stl_dir = os.path.join(out_dir, "stl")
    os.makedirs(stl_dir, exist_ok=True)
    rot_flip = App.Rotation(V(1, 0, 0), 180)
    print_shapes = {
        # base deck upside down: plate on the bed, motor housings pointing up
        "BaseDeck_motors": base.copy().transformGeometry(App.Placement(V(0, 0, 0), rot_flip).toMatrix()),
        "MidDeck_electronics": mid.copy().translate(V(0, 0, -mid_z)),
        # top deck upside down: plate on the bed, legs pointing up
        "TopDeck_battery": topd.copy().transformGeometry(App.Placement(V(0, 0, 0), rot_flip).toMatrix()),
        "Spacer_x4": spacer,
    }
    for name, shp in print_shapes.items():
        bb = shp.BoundBox
        shp = shp.translate(V(0, 0, -bb.ZMin))
        m = Mesh.Mesh(shp.tessellate(0.05))
        m.write(os.path.join(stl_dir, name + ".stl"))
        print("%-22s %6.1f x %5.1f x %5.1f mm  valid=%s" %
              (name, bb.XLength, bb.YLength, bb.ZLength, shp.isValid()))
    return doc


OUT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
build(OUT)

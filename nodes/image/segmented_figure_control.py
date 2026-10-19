"""jz Segmented Figure Control — draw a schematic segmented figure from a pose.

For characters built out of stacked rounded segments, where a plain pose
skeleton is not enough to control an edit model.

A skeleton carries where the joints are and nothing else: no segment counts, and
limb thicknesses that belong to the photographed person rather than to the
character. Feeding that in as the control image is what renders a rounded figure
too thin.

This draws the same pose as a figure that already has the right structure: the
segment counts are drawn in, and every proportion is derived from the figure's
own torso height rather than the person's build. It is plain geometry, so the counts
are exact by construction rather than learned.

Two styles, because the representation matters more than it looks:

  outline  — white shapes with a black outline, the way these figures are drawn.
  regions  — one flat colour per segment and no outline at all.

"outline" is the default, and that is a measured result rather than an
expectation. Published comparisons on this model family rank a flat-colour
region map well above line art for control fidelity, so I expected "regions" to
win and defaulted to it. Run head to head on twelve poses it was far worse than
line art and worse than passing no control at all: the figure came out as a
literal stack of separate blobs with almost no outline.

The reason looks specific to this task. Those comparisons measure how well a
layout transfers when generating a photograph. Here the target is itself flat
white line art, so a control drawn in that same visual language reads to the
model as "refine this", while a map of coloured blobs reads as "render these
shapes". A control that already looks like the output style wins.

The count defaults — five per leg, four per arm, four torso bands — suit the
figure I built this for. They are inputs rather than constants: another
character wants other numbers, and reference material is not always
self-consistent about them.
"""
import colorsys
import json
import math

import numpy as np
import torch
from PIL import Image, ImageDraw

# COCO-18, the layout DWPose emits
IDX = dict(nose=0, neck=1, Rsho=2, Relb=3, Rwri=4, Lsho=5, Lelb=6, Lwri=7,
           Rhip=8, Rkne=9, Rank=10, Lhip=11, Lkne=12, Lank=13)

# measured off the reference art: head width is 0.36 of torso width. An earlier
# version drew it at 0.93 and the model rendered a ghost disc behind the
# figure's head in a third of frames.
HEAD_TO_TORSO = 0.36

STYLES = ["outline", "regions", "silhouette"]


class _Palette:
    """Well-separated colours, one per segment. Golden-ratio hue walk."""

    def __init__(self):
        self.n = 0

    def next(self):
        h = (self.n * 0.6180339887) % 1.0
        v = 0.72 + 0.28 * ((self.n % 3) / 2.0)
        s = 0.62 + 0.38 * (self.n % 2)
        self.n += 1
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return int(r * 255), int(g * 255), int(b * 255)


def _points(person, sx, sy):
    k = person["pose_keypoints_2d"]
    out = {}
    for name, i in IDX.items():
        x, y, c = k[3 * i], k[3 * i + 1], k[3 * i + 2]
        out[name] = (x * sx, y * sy) if c > 0 else None
    return out


def _chain(draw, pts, n, width, style, pal, outline_w):
    """n overlapping blobs along a polyline, tapering toward the far end."""
    legs = [(p, q) for p, q in pts if p is not None and q is not None]
    if not legs:
        return
    total = sum(math.dist(p, q) for p, q in legs)
    if total <= 1:
        return
    centres = []
    for i in range(n):
        want = ((i + 0.5) / n) * total
        run = 0.0
        for p, q in legs:
            d = math.dist(p, q)
            if run + d >= want or (p, q) == legs[-1]:
                f = min(max((want - run) / max(d, 1e-6), 0.0), 1.0)
                centres.append((p[0] + (q[0] - p[0]) * f,
                                p[1] + (q[1] - p[1]) * f,
                                (i + 0.5) / n))
                break
            run += d
    for cx, cy, t in centres:
        w = width * (1.0 - 0.26 * t)
        # overlap hard along the limb: at a smaller factor an outstretched arm
        # renders as a string of separate beads rather than one limb.
        h = max((total / n) * 1.52, w * 0.95)
        box = [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5]
        if style == "regions":
            draw.ellipse(box, fill=pal.next())
        else:
            draw.ellipse(box, fill=(255, 255, 255), outline=(0, 0, 0), width=outline_w)


def leg_straightness(P):
    """How extended the legs are: 1.0 is straight, lower is bent or foreshortened.

    A chain of ellipses laid along a squashed skeleton does not read as a body,
    so a crouched pose is better served by the plain skeleton. Measured as the
    hip-to-ankle distance over the hip-knee-ankle path length, worst leg.
    """
    worst = None
    for hp, kne, ank in (("Rhip", "Rkne", "Rank"), ("Lhip", "Lkne", "Lank")):
        a, b, c = P[hp], P[kne], P[ank]
        if a is None or b is None or c is None:
            continue
        path = math.dist(a, b) + math.dist(b, c)
        if path < 1e-6:
            continue
        r = math.dist(a, c) / path
        worst = r if worst is None else min(worst, r)
    return worst


def render(keypoints, width, height, style="regions",
           leg_segments=5, arm_segments=4, torso_bands=4, background=None,
           min_leg_straightness=0.0):
    """Return a PIL image, or None if the pose cannot carry a figure."""
    data = json.loads(keypoints) if isinstance(keypoints, str) else keypoints
    frame = data[0] if isinstance(data, list) else data
    people = frame.get("people") or []
    if not people:
        return None
    cw = frame.get("canvas_width") or width
    ch = frame.get("canvas_height") or height
    P = _points(people[0], width / cw, height / ch)
    hips = [p for p in (P["Rhip"], P["Lhip"]) if p]
    if P["neck"] is None or not hips:
        return None
    if min_leg_straightness > 0:
        # Judge the pose in its OWN coordinates, not in the output's. Scaling to
        # the target size is anisotropic whenever the photograph's aspect differs
        # from the output's, and straightness is a ratio of distances, so a
        # threshold calibrated on the raw pose does not survive the stretch.
        st = leg_straightness(_points(people[0], 1.0, 1.0))
        if st is not None and st < min_leg_straightness:
            return None        # crouched: let the caller fall back to the skeleton

    if background is None:
        background = (0, 0, 0) if style == "regions" else (7, 51, 142)
    img = Image.new("RGB", (width, height), background)
    d = ImageDraw.Draw(img)
    pal = _Palette()

    hip = (sum(p[0] for p in hips) / len(hips), sum(p[1] for p in hips) / len(hips))
    neck = P["neck"]
    torso_h = max(math.dist(neck, hip), 20)
    unit = torso_h / 2.6                       # the figure's scale, from its own torso
    ow = max(3, int(unit * 0.11))

    # legs, then torso, then arms, then head: the stacking order reads correctly
    for hp, kne, ank in (("Rhip", "Rkne", "Rank"), ("Lhip", "Lkne", "Lank")):
        _chain(d, [(P[hp], P[kne]), (P[kne], P[ank])],
               leg_segments, unit * 1.06, style, pal, ow)

    for i in range(torso_bands):
        t0, t1 = i / torso_bands, (i + 1) / torso_bands
        y0 = neck[1] + (hip[1] - neck[1]) * t0
        y1 = neck[1] + (hip[1] - neck[1]) * t1
        cx = neck[0] + (hip[0] - neck[0]) * ((t0 + t1) / 2)
        w = unit * (2.05 + 0.30 * math.sin(math.pi * (t0 + t1) / 2))
        box = [cx - w / 2, y0 - unit * 0.10, cx + w / 2, y1 + unit * 0.10]
        if style == "regions":
            d.ellipse(box, fill=pal.next())
        else:
            d.ellipse(box, fill=(255, 255, 255), outline=(0, 0, 0), width=ow)

    for sho, elb, wri in (("Rsho", "Relb", "Rwri"), ("Lsho", "Lelb", "Lwri")):
        _chain(d, [(P[sho], P[elb]), (P[elb], P[wri])],
               arm_segments, unit * 0.92, style, pal, ow)

    torso_w = unit * 2.20
    hr = (torso_w * HEAD_TO_TORSO) / 2.0
    hy = neck[1] - hr * 1.30
    box = [neck[0] - hr, hy - hr * 1.06, neck[0] + hr, hy + hr * 1.06]
    if style == "regions":
        d.ellipse(box, fill=pal.next())
    else:
        d.ellipse(box, fill=(255, 255, 255), outline=(0, 0, 0), width=ow)

    for ank in ("Rank", "Lank"):
        a = P[ank]
        if not a:
            continue
        bw, bh = unit * 1.02, unit * 0.62
        box = [a[0] - bw * 0.5, a[1] - bh * 0.4, a[0] + bw * 0.5, a[1] + bh * 0.9]
        if style == "regions":
            d.ellipse(box, fill=pal.next())
        else:
            d.ellipse(box, fill=(255, 255, 255), outline=(0, 0, 0), width=ow)

    if style == "silhouette":
        img = _to_silhouette(img, background, ow)
    return img


def _to_silhouette(img, background, outline_w):
    """Outer boundary only: the figure's shape with every internal line removed.

    This is the domain the silhouette LoRA was trained in, so it is the control
    that matches training rather than the one that happens to be to hand.
    """
    a = np.asarray(img).astype(int)
    bg = np.array(background, dtype=int)
    solid = (np.abs(a - bg).sum(2) > 40)
    if not solid.any():
        return img
    pad = np.zeros((solid.shape[0] + 2, solid.shape[1] + 2), bool)
    pad[1:-1, 1:-1] = solid
    # a pixel is on the boundary when it is solid and any 4-neighbour is not
    inner = (pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1]
             & pad[1:-1, :-2] & pad[1:-1, 2:])
    out = Image.new("RGB", img.size, background)
    arr = np.asarray(out).copy()
    arr[solid] = (255, 255, 255)
    edge = solid & ~inner
    for _ in range(max(1, outline_w // 2)):
        e = np.zeros_like(pad)
        e[1:-1, 1:-1] = edge
        edge = (e[1:-1, 1:-1] | e[:-2, 1:-1] | e[2:, 1:-1]
                | e[1:-1, :-2] | e[1:-1, 2:]) & solid
    arr[edge] = (0, 0, 0)
    return Image.fromarray(arr.astype(np.uint8))


class jz_SegmentedFigureControl:
    """Schematic segmented figure drawn from a pose skeleton, as a control image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_keypoint": ("POSE_KEYPOINT",),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 1536, "min": 64, "max": 4096, "step": 8}),
                "style": (STYLES, {"default": "outline"}),
                "leg_segments": ("INT", {"default": 5, "min": 1, "max": 12}),
                "arm_segments": ("INT", {"default": 4, "min": 1, "max": 12}),
                "torso_bands": ("INT", {"default": 4, "min": 1, "max": 12}),
                # 0 disables the check. Calibrated against the twelve-pose set:
                # the two that failed scored 0.660 and 0.927, the ten that worked
                # 0.942 to 1.000. So 0.93 separates them exactly -- but by only
                # 0.015, and one failure sat within 0.015 of a pose that rendered
                # fine. Treat it as a hint, not a classifier: it will refuse some
                # poses that would have worked and pass some that will not.
                "min_leg_straightness": ("FLOAT", {"default": 0.0, "min": 0.0,
                                                   "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN")
    RETURN_NAMES = ("control", "drawn")
    FUNCTION = "draw"
    CATEGORY = "jz/image"

    def draw(self, pose_keypoint, width, height, style,
             leg_segments, arm_segments, torso_bands, min_leg_straightness=0.0):
        img = render(pose_keypoint, width, height, style=style,
                     leg_segments=leg_segments, arm_segments=arm_segments,
                     torso_bands=torso_bands,
                     min_leg_straightness=min_leg_straightness)
        drawn = img is not None
        if img is None:
            # No usable pose. Return a blank frame and say so, so the graph can
            # fall back to the plain skeleton rather than failing the job.
            img = Image.new("RGB", (width, height), (0, 0, 0))
        arr = np.asarray(img).astype(np.float32) / 255.0
        return (torch.from_numpy(arr)[None, ...], drawn)


NODE_CLASS_MAPPINGS = {"jz_SegmentedFigureControl": jz_SegmentedFigureControl}
NODE_DISPLAY_NAME_MAPPINGS = {"jz_SegmentedFigureControl": "jz Segmented Figure Control"}

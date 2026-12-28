"""Builds src/niloys/qwen_avatar/own_mouth.pt: the photo's own lips, two rows of teeth, and how the motion moves them (student/mouth.py).

    python tools/dev/mouth/make_mouth.py --work DIR --ref weights/ref.jpeg --bank REFIT_OUT/bank.npz --renderer RENDERER.pt \
        --gfpgan gfpgan_1.4.onnx --landmarker face_landmarker.task --esrgan RealESRGAN_x2plus.pth

The file belongs to one photo. Another photo needs a new one; README.md next to this file tells the order of the commands and where the three
helper models come from. They work here, offline, and nowhere in the live program.

Every step leaves its result in --work and is skipped while that file exists (delete a file to repeat this step; later ones have to go too):

    pictures.npz   the mouth of every training picture, as it was drawn and restored, with 478 landmarks; the same for the photo
    photo.npz      the photo's lip line and the area of its lips
    openings.npz   landmarks with the lips' inner edges measured in the colours of the original pictures. The landmark model calls slits of up to
                   9 px nearly closed, which would swallow short vowels, and in open mouths it puts the lower lip's edge too low, which would
                   make a thin lip and long teeth
    shape.pt       motion -> lip fields that meet the landmarks of all pictures; every resting face stays closed; no field folds
    teeth.npz      both rows of teeth: medians of the pictures that show most of them, laid over each other by their biting edges and the gaps
                   between the teeth
    colours.npz    what the lips look like when they are parted, brought back to the photo's place from all open mouths
    light.pt       motion -> light on lips, teeth and inside, compared with the pictures
    hd.npz         photo and teeth at 1024 px; scaled down again they are the 512 px ones
    own_mouth.pt   the result; copy it to src/niloys/qwen_avatar/
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
from student.mouth import BOX, Mouth                                                              # noqa: E402

X0, Y0, W, H = BOX
LUM = np.float32([0.299, 0.587, 0.114])
# landmarks of the MediaPipe face mesh, each from the left to the right corner of the mouth
UP_OUT, LOW_OUT = [185, 40, 39, 37, 0, 267, 269, 270, 409], [146, 91, 181, 84, 17, 314, 405, 321, 375]
UP_IN, LOW_IN = [191, 80, 81, 82, 13, 312, 311, 310, 415], [95, 88, 178, 87, 14, 317, 402, 318, 324]
CORNERS = [61, 291, 78, 308]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def blur(z, s):
    return cv2.GaussianBlur(np.ascontiguousarray(z, np.float32), (0, 0), s)


def ease(q):
    q = q.clamp(0, 1) if torch.is_tensor(q) else np.clip(q, 0, 1)
    return q * q * (3 - 2 * q)


def show(z, k=5):
    return cv2.resize(np.nan_to_num(z).clip(0, 255).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[..., ::-1]


def read_photo(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB").resize((512, 512), Image.LANCZOS))


def gap_of(L):
    """px between the inner lips in the middle, by the landmarks"""
    return L[:, 14, 1] - L[:, 13, 1]


# -- pictures -------------------------------------------------------------------------------------------------------------------------
def pictures(a):
    """The pictures of refit_identity's bank that show one emotion family. `raw` tells the shape and the light of the lips; the teeth and the
    inside are read from the restored copy, which has edges where the renderer drew a grey haze."""
    import mediapipe as mp
    import onnxruntime as ort
    from mediapipe.tasks import python as T
    from mediapipe.tasks.python import vision as V
    from qwen_avatar.identity_lock import OWN
    with np.load(a.bank) as z:
        b = {k: z[k] for k in ("m", "w", "s", "y")}
    own, er = b["w"][:, list(OWN)].sum(1), torch.load(a.renderer, map_location="cpu", weights_only=False)["emotion_renderer"]
    lo, hi = (np.asarray(v, np.float32) for v in er["range_guard"])
    keep = np.flatnonzero((own < 1e-3) | (own > 0.999))                       # a change between the families mixes two drawn mouths
    keep = keep[:: max(1, round(len(keep) / a.pictures))] if a.pictures else keep
    o = ort.SessionOptions()
    o.enable_mem_pattern, o.execution_mode, o.log_severity_level = False, ort.ExecutionMode.ORT_SEQUENTIAL, 3          # DirectML needs both
    net = ort.InferenceSession(str(a.gfpgan), o, providers=[p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                                                            if p in ort.get_available_providers()])
    find = V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(
        base_options=T.BaseOptions(model_asset_buffer=Path(a.landmarker).read_bytes()), num_faces=1, min_face_detection_confidence=0.1,
        min_face_presence_confidence=0.1))

    def restore(x):
        y = net.run(None, {net.get_inputs()[0].name: (x.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]})[0][0]
        return ((y.transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1) * 255).round().astype(np.uint8)

    def landmarks(x):
        r = find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(x))).face_landmarks
        return np.array([[p.x * 512, p.y * 512] for p in r[0]], np.float32) if r else None
    raw, rest, L, got, t0 = [], [], [], [], time.time()
    for n, i in enumerate(keep):
        y = restore(b["y"][i])
        lm = landmarks(y)
        if lm is not None:
            raw.append(b["y"][i][Y0:Y0 + H, X0:X0 + W]); rest.append(y[Y0:Y0 + H, X0:X0 + W]); L.append(lm); got.append(i)
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(keep)} pictures, {time.time() - t0:.0f} s", flush=True)
    faces = np.array(json.loads((ROOT / "src/niloys/qwen_avatar/lip_rest.json").read_text(encoding="utf-8"))["rest"]["motion"], np.float32)
    ref, got = read_photo(a.ref), np.array(got)
    print(f"{len(got)} pictures with a mouth, {len(keep) - len(got)} without")
    return dict(raw=np.array(raw), rest=np.array(rest), L=np.array(L), m=b["m"][got].clip(lo, hi), w=b["w"][got], s=b["s"][got],
                every=b["m"].clip(lo, hi), faces=faces.clip(lo, hi), ref=ref, ref_lm=landmarks(ref))


class Data:
    """What pictures() returned, as attributes; L: corrected landmarks."""

    def __init__(self, arrays, L=None):
        for k, v in arrays.items():
            setattr(self, k, v)
        self.L = self.L if L is None else L
        self.emo, self.held = self.w.argmax(1), self.s % 10 == 7              # sessions n % 10 == 7 are never trained on, as in refit_identity
        self.motion, self.all = torch.from_numpy(self.m), torch.from_numpy(self.every)


# -- photo ----------------------------------------------------------------------------------------------------------------------------
def photo(d):
    """The line where the lower lip begins: the darkest way between the corners (dynamic programming), then half way up to the lip's colour."""
    ref, lm = d.ref.astype(np.float32), d.ref_lm
    left, right = lm[61], lm[291]
    x0, x1, y0, y1 = int(left[0]) - 9, int(right[0]) + 9, int(min(left[1], right[1])) - 13, int(max(left[1], right[1])) + 14
    g = blur(ref @ LUM, 0.7)
    c, cost, back = g[y0:y1, x0:x1], np.full((y1 - y0, x1 - x0), 1e9), np.zeros((y1 - y0, x1 - x0), int)
    cost[:, 0] = c[:, 0]
    for x in range(1, c.shape[1]):
        for y in range(c.shape[0]):
            i, j = max(0, y - 1), min(c.shape[0], y + 2)
            k = i + int((cost[i:j, x - 1] + 1.5 * np.abs(np.arange(i, j) - y)).argmin())
            cost[y, x], back[y, x] = c[y, x] + cost[k, x - 1] + 1.5 * abs(k - y), k
    way = [int(cost[:, -1].argmin())]
    for x in range(c.shape[1] - 1, 0, -1):
        way.append(back[way[-1], x])
    low = np.empty(x1 - x0, np.float32)
    for n, (x, y) in enumerate(zip(range(x0, x1), np.array(way[::-1]) + y0)):
        v = g[y:y + 7, x]
        half = (v[0] + v.max()) / 2
        k = int(np.argmax(v >= half))
        low[n] = y + k - (v[k] - half) / (v[k] - v[k - 1] + 1e-6) if k > 0 else y + 1
    low, xs = blur(low.reshape(-1, 1), 2.5).ravel(), np.arange(X0, X0 + W)
    line = np.interp(xs, np.arange(x0, x1), low)                               # straight on beside the corners
    i, j = int(left[0]) - 2 - X0, int(right[0]) + 2 - X0
    line[:i], line[j + 1:] = line[i], line[j]
    m = np.zeros((512, 512), np.uint8)
    cv2.fillPoly(m, [lm[[61, *LOW_OUT, 291, *UP_OUT[::-1]]].round().astype(np.int32).reshape(-1, 1, 2)], 1)
    dist = cv2.distanceTransform(1 - cv2.dilate(m, np.ones((3, 3), np.uint8)), cv2.DIST_L2, 5)
    cover = 1 - ease((dist - 3) / 9)
    return dict(line=blur(line.reshape(-1, 1), 2).ravel(), cover=cover[Y0:Y0 + H, X0:X0 + W].astype(np.float32),
                center=np.float32([(left[0] + right[0]) / 2, (right[0] - left[0]) / 2]))


def depth(k, line, center):
    """a (corners at -1 and 1) and d (px below the lip line) of every pixel of a texture k times as fine as the window"""
    s = lambda m: (np.arange(m * k) + 0.5) / k - 0.5                                                                  # noqa: E731
    x, y = np.meshgrid(s(W), s(H))
    return (x + X0 - center[0]) / center[1], y + Y0 - np.interp(x, np.arange(W), line)


def even_hue(z, k, line, center, cover=None, sides=(0, 1)):
    """A photo keeps its colour in blocks of 8 to 16 px (JPEG). Pushed together in a rounded mouth, the steps between the blocks become spots.
    Every pixel of z [k*H,k*W,3] keeps its lightness; only the hue is smoothed, for the upper (0) and the lower (1) lip on its own."""
    m = ease((depth(k, line, center)[1] + 1.4) / 1.7).astype(np.float32)
    lum, out, tot = (z @ LUM).clip(1e-3), 0.0, 0.0
    for j, q in enumerate((1 - m, m)):
        if j in sides:
            q = q + 1e-4
            hue = np.stack([blur(z[..., c] * q, 2.4 * k) for c in range(3)], -1) / blur(lum * q, 2.4 * k)[..., None]
            out, tot = out + hue * (lum * q)[..., None], tot + q
    v = 1.0 if cover is None else cover[..., None]
    return (z * (1 - v) + out / tot[..., None] * v).clip(0, 1).astype(np.float32)


def calm_corners(z, k, line, center):
    """Single bright pixels of the photo at the corners of the mouth would sparkle as soon as the lips move."""
    (a, d), lum = depth(k, line, center), z @ LUM
    m = np.stack([cv2.medianBlur((z[..., c] * 255).round().astype(np.uint8), 5 if k == 1 else 7) for c in range(3)], -1).astype(np.float32) / 255
    on = (np.abs(np.abs(a) - 1) < 0.14) & (d > -0.6) & (d < 7) & (lum > np.maximum(m @ LUM, 0.52) + 0.05)
    q = (blur(cv2.dilate(on.astype(np.uint8), np.ones((k + 1, k + 1), np.uint8)) * (d > -0.6), 0.5 * k) * (d > -0.6))[..., None]
    skin = np.median(z[(np.abs(a) > 1.05) & (np.abs(a) < 1.4) & (np.abs(d) < 12)], 0)
    return (z * (1 - q) + np.minimum(z, np.maximum(m, skin)) * q).astype(np.float32)


def lip_photo(photo_, k, own):
    """the window of a photo k times as fine -> the texture of the closed lips"""
    z = photo_[k * Y0:k * (Y0 + H), k * X0:k * (X0 + W)].astype(np.float32) / 255
    cover = own["cover"] if k == 1 else cv2.resize(own["cover"], (k * W, k * H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    return even_hue(calm_corners(z, k, own["line"], own["center"]), k, own["line"], own["center"], cover)


def start(d, own):
    """A Mouth that shows the photo's closed lips and does not know any motion yet; own = photo()."""
    n = Mouth()
    n.line.copy_(torch.from_numpy(own["line"])); n.cover.copy_(torch.from_numpy(own["cover"])[None]); n.center.copy_(torch.from_numpy(own["center"]))
    n.lips.copy_(torch.from_numpy(lip_photo(d.ref, 1, own)).permute(2, 0, 1))
    n.parted.copy_(n.lips[None].expand(2, -1, -1, -1))
    n.mean.copy_(d.all.mean(0)); n.std.copy_(d.all.std(0))
    return n


def load(path):
    n = Mouth()
    n.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return n


# -- openings -------------------------------------------------------------------------------------------------------------------------
UP, LOW = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
UPI, LOWI = [78, *UP_IN, 308], [78, *LOW_IN, 308]
AT = np.linspace(-0.96, 0.96, 33)      # places across the mouth, corners at -1 and 1
AX, COL = np.abs(AT), np.arange(X0, X0 + W, dtype=np.float32)
#   what the landmarks and the colours are off, px. Measured on drawings of the mouth model, whose edges are known:
LOW_BIAS = 0.13                        # per px of opening: how much too low the landmarks put the lower lip's inner edge
UP_OFF = np.interp(AX, [0.0, 0.35, 0.55, 0.75, 0.9], [0.0, 0.1, 0.4, 1.0, 1.4])       # the shade under the upper lip counts as inside
LOW_OFF = np.interp(AX, [0.0, 0.6, 0.8, 0.9], [0.4, 0.3, 0.0, -0.2])


def tones(im):
    """[H,W,3]: how red, how blue, how bright; the first two do not depend on the light."""
    a = np.log(blur(im, 0.5) + 6)
    return np.stack([a[..., 0] - a[..., 1], a[..., 2] - a[..., 1], np.log(blur(im, 0.5) @ LUM + 6)], -1)


def across(l, ids, x):
    return np.interp(x, l[ids, 0], l[ids, 1])


def frame(l):
    """middle and half width of the mouth"""
    return 0.5 * (l[61, 0] + l[291, 0]), 0.5 * (l[291, 0] - l[61, 0])


def inside_colours(d):
    """-> f(picture) = [H,W] how much a pixel looks like teeth or the dark behind the lips. Learned from the wide open mouths, where the landmarks
    say what is what; closed lips add the highlight of the lower lip, which is as bright as a tooth."""
    gap, rng, x, y = gap_of(d.L), np.random.default_rng(0), [], []

    def take(f, where, n, label):
        z = f[where]
        if len(z):
            x.append(z[rng.integers(0, len(z), n)]); y.append(np.full(n, label, np.float32))
    wide, shut = np.flatnonzero(gap > 9), np.flatnonzero(np.abs(gap) < 0.3)
    for k in rng.choice(wide, min(700, len(wide)), replace=False):
        f, l, (cx, hw) = tones(d.raw[k]), d.L[k], frame(d.L[k])
        uo, ui, li, lo = (across(l, q, COL) for q in (UP, UPI, LOWI, LOW))
        li = li - LOW_BIAS * (li - ui)
        mid = np.abs(XX + X0 - cx) < 0.6 * hw
        yy = YY + Y0
        take(f, (yy > ui + 2.5) & (yy < li - 2.5) & mid, 60, 1.0)
        take(f, ((yy > li + 2.5) & (yy < lo - 1) | (yy < ui - 2) & (yy > uo + 1)) & mid, 60, 0.0)
        take(f, (yy > lo + 3) | (yy < uo - 3), 20, 0.0)
    for k in rng.choice(shut, min(200, len(shut)), replace=False):
        f, (mx, my) = tones(d.raw[k]), d.L[k][[13, 14]].mean(0)
        part = f[int(my - Y0) + 4:int(my - Y0) + 14, int(mx - X0) - 15:int(mx - X0) + 16]
        take(part, part[..., 2] > np.percentile(part[..., 2], 85), 20, 0.0)
    x, y = torch.from_numpy(np.concatenate(x)).float(), torch.from_numpy(np.concatenate(y))
    mean, std, g = x.mean(0), x.std(0), torch.Generator().manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=2e-2, weight_decay=1e-4)
    for _ in range(600):
        j = torch.randint(len(x), (4096,), generator=g)
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(net((x[j] - mean) / std)[:, 0], y[j]).backward()
        opt.step()
    with torch.no_grad():
        p = net((x - mean) / std)[:, 0] > 0
    print(f"colours: {float(p[y > 0.5].float().mean()):.3f} of the inside recognised, {float(p[y < 0.5].float().mean()):.3f} of lips and skin mistaken for it")

    @torch.no_grad()
    def look(im):
        return net((torch.from_numpy(tones(im)).float() - mean) / std)[..., 0].sigmoid().numpy()
    return look


def edges(im, l, look, shut=None):
    """Upper edge, lower edge of the opening at the places AT (frame y, nan = lips there), [places,2] px of teeth and of darkness in it, and
    look(im). Only what touches the lip line counts. shut: the lip line of closed lips, to see what these show everywhere along it."""
    p, (cx, hw) = look(im), frame(l)
    uo, ui, li, lo = (across(l, q, COL) for q in (UP, UPI, LOWI, LOW))
    yy, line = YY + Y0, 0.5 * (ui + li)
    ok = (yy > uo + 1) & (yy < lo - 2) & (XX + X0 > l[61, 0] + 1.5) & (XX + X0 < l[291, 0] - 1.5)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(((p > 0.5) & ok).astype(np.uint8), connectivity=8)
    near = np.abs(yy - line) <= np.maximum(2.5, 0.5 * (li - ui) + 1.5)
    keep = np.array([j > 0 and stat[j, 4] >= 8 and bool((near & (lab == j)).any()) for j in range(n)])
    m, up, low = keep[lab], np.full(W, np.nan), np.full(W, np.nan)
    for j in np.flatnonzero(m.any(0)):                                           # where p crosses 0.5, between the pixels
        v, r = p[:, j], np.flatnonzero(m[:, j])
        cross = lambda i, k: min((v[i] - 0.5) / max(v[i] - v[k], 1e-3), 1.0)                                          # noqa: E731, B023
        up[j] = Y0 + r[0] - (cross(r[0], r[0] - 1) if r[0] else 0)
        low[j] = Y0 + r[-1] + (cross(r[-1], r[-1] + 1) if r[-1] < H - 1 else 0)
    i = np.clip(np.round(cx + AT * hw - X0).astype(int), 1, W - 2)
    med = lambda q: np.nanmedian(np.stack([q[i - 1], q[i], q[i + 1]]), 0)                                             # noqa: E731
    up, low, a, seen = med(up), med(low), blur(im, 0.5), np.zeros((len(AT), 2), np.float32)
    if shut is not None:
        up, low = np.fmin(up, shut - 1.5), np.fmax(low, shut + 0.5)
    s = lambda v, w: np.clip(v / w, 0, 1)                                                                             # noqa: E731
    for j in np.flatnonzero(np.isfinite(up)):
        c, y = a[:, i[j] - 1:i[j] + 2].mean(1), np.arange(H) + Y0
        lum, red, blue, (u, w) = c @ LUM, (c[:, 0] + 2) / (c[:, 1] + 2), (c[:, 2] + 2) / (c[:, 1] + 2), (up[j], low[j])
        lips = [lum[(y >= f) & (y <= f + 2)].mean() if ((y >= f) & (y <= f + 2)).any() else 120.0 for f in (u - 5, w + 3)]
        rel, run = lum / np.interp(y, [u - 4, w + 4], lips).clip(30), (y >= u - 0.5) & (y <= w + 0.5)      # brightness against the lips around it
        tooth = np.maximum(s(1.36 - red, 0.08), s(0.835 - blue, 0.05) * s(1.52 - red, 0.08)) * s(lum - 40, 10)
        shaded = s(1.56 - red, 0.10) * s(0.85 - rel, 0.15)                       # the dark between closed lips is red, a tooth in the shade is not
        seen[j] = np.maximum(tooth, shaded)[run].sum(), s(1 - rel, 1.0)[(y >= u - 2) & (y <= w + 2)].sum()
    return up, low, seen, p


def from_lip(im, l):
    """frame y of the lower lip's inner edge at the places AT, seen from the lip: from its middle upwards until the colour is not the lip's any more
    (nan: no lip there). edges() comes from the inside, where a tongue and side teeth in the shade have the colours of a lip and end the way early."""
    a, (cx, hw), out = np.log(blur(im, 0.5) + 6), frame(l), np.full(len(AT), np.nan)
    x = cx + AT * hw
    at = np.clip(np.round(x - X0).astype(int), 1, W - 2)[:, None] + [-1, 0, 1]
    lum, red = np.log(blur(im, 0.5) @ LUM + 6)[:, at].mean(-1), (a[..., 0] - a[..., 1])[:, at].mean(-1)
    top, lip, end = (across(l, q, x) - Y0 for q in (UPI, LOWI, LOW))
    for j in np.flatnonzero(end - lip >= 4):
        y0, y1 = (int(round(lip[j] + s * (end[j] - lip[j]))) for s in (0.3, 0.65))
        u, v = lum[:, j], red[:, j]
        f = np.hypot((u - np.median(u[y0:y1 + 1])) / 0.35, np.minimum(v - np.median(v[y0:y1 + 1]), 0) / 0.22)       # 1: half way to a tooth or the dark
        k = np.flatnonzero(f[:y0 + 1] >= 1)
        if len(k) and k[-1] < y0 and k[-1] >= top[j] - 1:
            out[j] = Y0 + k[-1] + (f[k[-1]] - 1) / max(f[k[-1]] - f[k[-1] + 1], 1e-3)
    return out


def closed_line(im, l, above=9, below=5):
    """frame y of the darkest line near the landmarks' lip line at the places AT, nan where there is none"""
    lum = cv2.GaussianBlur(im.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=0.7) @ LUM
    cx, hw = frame(l)
    x, out = np.clip(cx + AT * hw - X0, 1, W - 2), np.full(len(AT), np.nan)
    mid = 0.5 * (across(l, UPI, x + X0) + across(l, LOWI, x + X0)) - Y0
    for j, v in enumerate(x):
        c = lum[:, int(v)] * (1 - v % 1) + lum[:, int(v) + 1] * (v % 1)
        a, b = max(int(np.floor(mid[j] - above)), 1), min(int(np.ceil(mid[j] + below)), H - 2)
        k = a + int((c[a:b + 1] + 0.25 * np.maximum(np.abs(np.arange(a, b + 1) - mid[j]) - 3, 0) ** 1.5).argmin())
        if a < k < b and min(c[max(k - 5, 0):k].max(), c[k + 1:k + 6].max()) - c[k] > 5:
            out[j] = Y0 + k + (0.5 * (c[k - 1] - c[k + 1]) / max(c[k - 1] - 2 * c[k] + c[k + 1], 1e-3) if c[k - 1] >= c[k] <= c[k + 1] else 0)
    return out


def openings(d, line):
    """[pictures,478,2] landmarks whose inner lip contours are where the colours of the ORIGINAL pictures end. The landmark model calls every slit
    of up to 9 px nearly closed, and the restorer narrows small openings by 3 to 4 px; both together swallowed short vowels. line: photo()."""
    warnings.simplefilter("ignore", RuntimeWarning)                              # columns without an opening
    L, look, before, moved, t0 = d.L.copy(), inside_colours(d), gap_of(d.L), [], time.time()
    cx, hw = frame(d.ref_lm)                                                     # the darkest line is a little above the place where the lower lip begins
    offset = closed_line(d.ref[Y0:Y0 + H, X0:X0 + W], d.ref_lm, 12, 10) - np.interp(cx + AT * hw, COL, line)
    offset = blur(np.where(np.isfinite(offset), offset, np.nanmedian(offset))[None], 1.5)[0]
    at = np.interp(cx + AT * hw, COL, line)
    own = edges(d.ref[Y0:Y0 + H, X0:X0 + W], d.ref_lm, look, at)[2]              # what the photo's closed lips show does not count as an opening
    own = np.max([np.pad(own, ((3, 3), (0, 0)), mode="edge")[j:j + len(own)] for j in range(7)], 0)
    for k in range(len(L)):
        l, im, (cx, hw) = d.L[k], d.raw[k], frame(d.L[k])
        up, low, seen, p = edges(im, l, look)
        up, low = up + UP_OFF, low + LOW_OFF
        teeth_, dark = ((seen - [1.2, 1.1] * own - [0.3, 0.0]) / [1.0, 0.75]).clip(0).T                    # px more than between closed lips
        mid, more = 0.5 * (up + low), teeth_ + dark
        g = np.minimum(np.nan_to_num(low - up).clip(0) * ease((more - 0.7) / 1.5), 1.5 * more + 0.8)
        on = np.flatnonzero((g >= 1.5) & (AX < 0.65))                            # not the corners: the shade there looks like an opening
        if len(on) > 3:                                                          # faint teeth in the middle of a slit that is open on both sides
            m_, g_ = (np.interp(range(len(AT)), on, v[on]) for v in (mid, g))
            for j in set(range(on[0], on[-1])) - set(on):
                i, y = int(np.clip(round(cx + AT[j] * hw - X0), 1, W - 2)), int(round(m_[j] - Y0))
                v = p[:, i - 1:i + 2].mean(1) > 0.22
                if not v[max(y - 3, 0):y + 4].any():
                    continue                                                     # the lips touch here
                a = b = y
                while b + 1 < H and v[b + 1] and b - y < 9:
                    b += 1
                while a > 0 and v[a - 1] and y - a < 9:
                    a -= 1
                g[j], mid[j] = min(b - a + 1, g_[j]), m_[j] if b - a + 1 >= g_[j] else Y0 + 0.5 * (a + b)
        q = np.pad(g, 1, mode="edge")
        g = np.median(np.stack([q[:-2], q[1:-1], q[2:]]), 0)
        g = np.convolve(np.pad(g, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid") * ease((0.97 - AX) / 0.06)
        g = np.where(AX >= 0.5, np.minimum(g, g[AX < 0.5].max() + 0.6), g)       # the corners do not stand open while the middle is shut
        g[g < 0.8] = 0
        a = (0.5 * (l[UP_IN, 0] + l[LOW_IN, 0]) - cx) / hw
        new, size, has = 0.5 * (l[UP_IN, 1] + l[LOW_IN, 1]), np.interp(a, AT, g), np.isfinite(mid) & (g > 0)
        close = lambda f, r: np.abs(AT[f][None] - a[:, None]).min(1) < r                                              # noqa: E731, B023
        if has.any():
            new = np.where(close(has, 0.1), np.interp(a, AT[has], mid[has]), new)
        shut = g < 0.8
        if shut.mean() > 0.35:                                                   # closed parts: the line between the lips
            y = closed_line(im, l) - offset
            f = np.isfinite(y) & shut
            if f.sum() >= 8:
                y = np.interp(range(len(AT)), np.flatnonzero(f), y[f])
                y = blur(np.array([np.median(y[max(j - 2, 0):j + 3]) for j in range(len(y))])[None], 1.2)[0]
                y, use = np.interp(a, AT, y), (np.interp(a, AT, shut.astype(float)) > 0.5) & close(f, 0.15)
                use &= np.abs(y - new) < 9
                moved.append(float(np.abs(y - new)[use].mean()) if use.any() else 0.0)
                new = np.where(use, y, new)
        upper, lower, wide = new - 0.5 * size, new + 0.5 * size, g >= 3
        if wide.sum() > 4:                                                       # the lower lip's edge in three ways, each wrong in other places
            x = cx + AT * hw
            y = np.nanmedian(np.stack([np.where(wide, mid + 0.5 * g, np.nan), from_lip(im, l), across(l, LOWI, x)]), 0)
            y = np.interp(range(len(AT)), np.flatnonzero(wide), y[wide])
            y = blur(np.array([np.median(y[max(j - 2, 0):j + 3]) for j in range(len(y))])[None], 1.0)[0]
            lower = np.where(np.interp(a, AT, wide.astype(float)) > 0.5, np.maximum(np.interp(a, AT, y), upper), lower)
        L[k, UP_IN, 1], L[k, LOW_IN, 1] = upper, lower
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(L)} pictures, {time.time() - t0:.0f} s", flush=True)
    after = gap_of(L)
    groups = [(a, b, (before >= a) & (before < b)) for a, b in ((-9, 0), (0, 1), (1, 3), (3, 6), (6, 10), (10, 17), (17, 50))]
    print("px between the lips, landmarks -> pictures:", " | ".join(f"{a}..{b}: {np.median(after[q]):.1f}" for a, b, q in groups if q.any()))
    print(f"closed lips in {int((after < 0.8).sum())} of {len(L)} pictures, their line moved by {np.mean(moved or [0]):.1f} px on average")
    return L


# -- shape ----------------------------------------------------------------------------------------------------------------------------
class Shape:
    """What the lip fields must do, for a batch of pictures."""

    def __init__(self, n, d, seed=0):
        self.n, self.d, self.g = n, d, torch.Generator().manual_seed(seed)
        self.L, self.faces, cx, hw = torch.from_numpy(d.L), torch.from_numpy(d.faces), *n.center.tolist()
        at = lambda ids: torch.from_numpy(d.ref_lm[ids].astype(np.float32))                                          # noqa: E731
        x = at(UP_IN)[:, 0]
        y = torch.from_numpy(np.interp(x.numpy(), np.arange(X0, X0 + W), n.line.numpy()).astype(np.float32))
        self.inner = torch.stack([x, y], 1)                                     # both inner contours of the closed photo are its lip line
        self.off = (0.5 * (at(UP_IN) + at(LOW_IN)) - self.inner) * torch.tensor([1.0, 0.0])          # heights are measured: openings()
        self.up = torch.cat([at(UP_OUT), at(CORNERS), self.inner])
        self.low = torch.cat([at(LOW_OUT), self.inner])
        self.a, self.line, self.patches = (x - cx) / hw, torch.linspace(-0.97, 0.97, 41), []
        for s in (-1.0, 1.0):                                                   # places for the fold test: the lip and the skin around it
            gx = cx + hw * torch.linspace(-1.3, 1.3, 53)
            gd = s * torch.tensor([0.3, 2.0, 4.0, 6.5, 9.0, 12.0, 15.0, 18.0, 22.0, 27.0])
            gy = torch.from_numpy(np.interp(gx.numpy(), np.arange(X0, X0 + W), n.line.numpy()).astype(np.float32))
            self.patches.append(torch.stack([gx[None].expand(10, -1), gy[None] + gd[:, None]], -1))

    def raw_open(self, c, a):
        return self.n._at(c["open"], a[None, None].expand(len(c["open"]), 1, -1), torch.zeros(len(c["open"]), 1, len(a)))[:, 0, 0]

    def mixtures(self, k):
        """Any mixture of the resting faces: what an emotion change in silence shows."""
        w = torch.rand(k, len(self.faces), generator=self.g).pow(4)
        return w / w.sum(1, keepdim=True) @ self.faces

    def errors(self, c, i):
        """[B,points,2] px of the upper lip's and the lower lip's landmarks, and which inner points are closed."""
        n, T = self.n, self.L[i]
        moved = lambda move, q: (q[None, None].expand(len(i), 1, -1, -1) + move(c, q[None, None].expand(len(i), 1, -1, -1)))[:, 0]      # noqa: E731
        ti, tl = T[:, UP_IN] - self.off, T[:, LOW_IN] - self.off
        shut, mid = ((tl - ti)[..., 1] < 1.2)[..., None], 0.5 * (ti + tl)
        ti, tl = torch.where(shut, mid, ti), torch.where(shut, mid, tl)
        return (moved(n.move_up, self.up) - torch.cat([T[:, UP_OUT], T[:, CORNERS], ti], 1),
                moved(n.move_low, self.low) - torch.cat([T[:, LOW_OUT], tl], 1), shut[..., 0])

    def folds(self, c, smallest=False):
        """How far the fields are from folding: 1 px on the lip has to stay 0.42 px in the picture, in x, in y and as an area."""
        r, area = 0.0, []
        for q, move in zip(self.patches, (self.n.move_up, self.n.move_low)):
            q = q[None].expand(len(c["up"]), -1, -1, -1)
            f = lambda dx, dy: q + torch.tensor([dx, dy]) + move(c, q + torch.tensor([dx, dy]))                       # noqa: E731, B023
            px, py = (f(0.6, 0.0) - f(-0.6, 0.0)) / 1.2, (f(0.0, 0.25) - f(0.0, -0.25)) / 0.5
            det = px[..., 0] * py[..., 1] - px[..., 1] * py[..., 0]
            area.append(det.flatten(1).amin(1))
            r = r + sum(F.relu(0.42 - v).square().mean() for v in (px[..., 0], py[..., 1], det))
        return torch.cat(area) if smallest else r

    def smooth(self, c):
        r, u, w = 0.0, c["up"] / 8, c["low"] / 8
        for k, s in (("up", 8.0), ("low", 8.0), ("open", 16.0), ("slip", 4.0)):
            x = c[k] / s
            r = r + (x[..., 2:] - 2 * x[..., 1:-1] + x[..., :-2]).square().mean()
        r = r + 0.6 * ((u[:, :, 2] - u[:, :, 1]).square().mean() + (w[:, :, 1] - w[:, :, 0]).square().mean())
        r = r + 0.04 * ((u[:, :, 1] - u[:, :, 0]).square().mean() + w[:, :, 0].square().mean())
        for z in (u, w):                                                        # beside the mouth the skin goes along evenly
            r = r + 0.8 * sum((z[..., p] - z[..., q]).square().mean() for p, q in ((0, 1), (1, 2), (-1, -2), (-2, -3)))
        steep = lambda v, h: F.relu(v.abs() / h - 0.5).square().mean()                                                # noqa: E731
        r = r + 20 * (steep(c["up"][:, :, 1:] - c["up"][:, :, :-1], 13.0) + steep(c["low"][:, :, 0], 19.0) + steep(c["low"][:, :, 1] - c["low"][:, :, 0], 19.0))
        return r + 0.3 * (c["slip"] / 4).square().mean()

    def loss(self, c, i):
        up, low, shut = self.errors(c, i)
        hub = lambda e: F.huber_loss(e, torch.zeros_like(e), delta=1.5)                                               # noqa: E731
        closed = (gap_of(self.L[i]) < 0.6).float()[:, None]                     # closed lips: clearly below zero, along the whole line
        r = hub(up) + hub(low) + 0.6 * (F.relu(self.raw_open(c, self.a) + 1.0) * shut).mean()
        r = r + 0.6 * (F.relu(self.raw_open(c, self.line) + 1.0) * closed).mean()
        r = r + 0.15 * self.smooth(c) + F.relu(self.raw_open(self.n.codes(self.mixtures(48)), self.line) + 1.5).mean()
        some = self.d.all[torch.randint(len(self.d.all), (24,), generator=self.g)]
        return r + 30 * self.folds(self.n.codes(some))

    @torch.no_grad()
    def report(self, tag):
        n, d = self.n, self.d
        for name, s in (("trained", ~d.held), ("held out", d.held)):
            i = np.flatnonzero(s)
            up, low, _ = self.errors(n.codes(d.motion[i]), i)
            shut = i[gap_of(d.L[i]) < 0.6]
            print(f"{tag} {name}: error upper lip {up[:, :9].abs().mean():.2f} corners {up[:, 9:13].abs().mean():.2f} its edge {up[:, 13:].abs().mean():.2f} | "
                  f"lower lip {low[:, :9].abs().mean():.2f} its edge {low[:, 9:].abs().mean():.2f} px | closed lips: widest gap {n.gap(d.motion[shut]).max():.2f} px")
        area = torch.cat([self.folds(n.codes(z), True) for z in d.all.split(400)])
        print(f"{tag} smallest area factor {area.min():.2f}, resting faces and mixtures: widest gap {n.gap(self.mixtures(3000)).max():.3f} px", flush=True)


def shape(d, n, steps, tag="shape"):
    s, tr = Shape(n, d), np.flatnonzero(~d.held)
    opt, n.leak = torch.optim.Adam(n.net.parameters(), lr=2e-3), 0.1
    for k in range(steps):
        opt.param_groups[0]["lr"] = 2e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * k / steps)))
        i = tr[torch.randint(len(tr), (min(128, len(tr)),), generator=s.g).numpy()]
        opt.zero_grad()
        s.loss(n.codes(d.motion[i]), i).backward()
        opt.step()
    n.leak = 0.0
    s.report(tag)
    return n


# -- teeth ----------------------------------------------------------------------------------------------------------------------------
SEEN = 40                              # each row of teeth is the median of so many pictures


@torch.no_grad()
def teeth(d, n):
    """-> tex [2,4,H,W] (upper, lower row: colour + how solid), shift [pictures,4] (x, y of both rows), ok [pictures,2]"""
    lips = lambda c: (n.side(n.pull(n.move_up, c))[1], -n.side(n.pull(n.move_low, c))[1])                             # noqa: E731
    U, V = (torch.cat(v).numpy() for v in zip(*(lips(n.codes(m)) for m in d.motion.split(32))))                        # px below the upper, above the lower lip
    X, gap, N = d.rest.astype(np.float32), gap_of(d.L), len(d.m)
    lum, big = X @ LUM, np.flatnonzero(gap > 5.5)
    mid = int(round(float(n.center[0]))) - X0

    def edge(q, down):
        """The biting edge of a row in the middle of the mouth: from the lip through bright tooth to the dark gap. Upper teeth that reach down to
        the lower lip look the same from there, but end in the shadow right under the upper lip (0 to 4 px, true lower teeth: 6 or more)."""
        r = []
        for x in range(mid - 19, mid + 20, 2):
            s = np.flatnonzero((U[q, :, x] > 0) & (V[q, :, x] > 0))
            if len(s) < 6:
                continue
            p = lum[q, s if down else s[::-1], x]
            s = s if down else s[::-1]
            k = 1 + int(p[1:6].argmax())
            e = np.flatnonzero(p[k:] < 0.62 * p[k])
            if p[k] >= 118 and len(e) and p[k + e[0]:k + e[0] + 3].min() < 0.52 * p[k] and (down or U[q, s[k + e[0]], x] > 5.5):
                j = k + e[0]
                r.append(s[j] + (-1 if down else 1) * (0.62 * p[k] - p[j]) / (p[j - 1] - p[j] + 1e-6))
        return np.median(r) if len(r) >= 9 and np.std(r) < 2.2 else np.nan
    M = d.m.astype(float)
    B = np.c_[(M - M.mean(0)) / (M.std(0) + 1e-6), np.eye(7)[d.emo], np.ones(N)]
    R = np.diag(np.r_[np.full(32, 3.0), np.full(7, 0.5), 0.0])

    def robust(t):
        f = np.isfinite(t)
        w = f.astype(float)
        for _ in range(15):                                                     # an edge that no motion explains is a wrong one
            A = B * w[:, None]
            c = np.linalg.solve(A.T @ B + R + 1e-9 * np.eye(len(R)), A.T @ np.nan_to_num(t))
            r = np.abs(np.nan_to_num(t) - B @ c)
            w = f * np.minimum(1, 1.0 / np.maximum(r, 1e-3))
        return f, r
    edges, shift, ok = np.full((N, 2), np.nan), np.zeros((N, 4), np.float32), np.zeros((N, 2), bool)
    for q in big:
        edges[q] = edge(q, True), edge(q, False)
    rows, height, wide = [], [], np.abs(XX - mid) > 33

    def median(ks, col, cond, most):
        out = np.full((H, W, 3), np.nan, np.float32)
        for c0, c1, use in ((0, W, ks[np.linspace(0, len(ks) - 1, min(most, len(ks))).astype(int)]), (mid - 52, mid - 29, ks), (mid + 29, mid + 52, ks)):
            Z = []                                                              # the outer teeth show only in wide smiles: from every picture
            for k in use:
                c = cond(k)
                if c[:, c0:c1].any():
                    at = XX[:, c0:c1] + shift[k, col], YY[:, c0:c1] + shift[k, col + 1]
                    z = cv2.remap(X[k], *at, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    z[cv2.remap(c.astype(np.float32), *at, cv2.INTER_LINEAR) <= 0.97] = np.nan
                    Z.append(z)
            if Z:
                Z = np.array(Z)
                v = np.nanmedian(Z, 0)
                v[np.isfinite(Z[..., 0]).sum(0) < min(4, len(use))] = np.nan
                out[:, c0:c1] = v
        return out
    for r, (col, band, half, far) in enumerate(((0, (-8, -1), 35, 5), (2, (1, 7), 27, 3))):
        f, err = robust(edges[:, r])
        ok[:, r] = f & (err < (2.5, 3.5)[r])
        main = f & (d.emo != 5) if r == 0 else f & (d.emo == 1)                # the row's own height: where it is seen best
        at0 = float(np.median(edges[main if main.any() else f, r]))
        shift[:, col + 1] = np.where(f, edges[:, r] - at0, 0)
        cond = (lambda q: (U[q] > 1.7) & (V[q] > np.where(wide, 2.5, 7))) if r == 0 else (lambda q: (V[q] > 1.7) & (U[q] > np.where(wide, 4, 7)))
        ks = np.flatnonzero(ok[:, r] & (gap > 8))
        if len(ks) < 4:
            raise SystemExit(f"only {len(ks)} pictures show the {('upper', 'lower')[r]} teeth: more pictures are needed")
        best, line, s = np.zeros(N), slice(int(at0) + band[0], int(at0) + band[1]), slice(mid - half, mid + half + 1)
        hp = lambda v: v - blur(v.reshape(1, -1), 6).ravel()                    # noqa: E731  along the row: only the gaps between the teeth
        along = {q: hp(cv2.remap(lum[q], XX, YY + shift[q, col + 1], cv2.INTER_LINEAR)[line].mean(0)) for q in ks}

        def gaps(m):
            t = np.nanmean((m @ LUM)[line], 0)
            return hp(np.where(np.isfinite(t), t, np.nanmean(t)))
        alike = lambda t, q: float(np.corrcoef(t[s], along[q][s])[0, 1])                                              # noqa: E731
        # the emotion whose pictures look most alike starts: in a mean of all of them the gaps between the narrow lower teeth are gone
        first = [g for g in (ks[d.emo[ks] == k] for k in range(7)) if len(g) >= 8] or [ks]
        first = [(np.median([alike(gaps(m), q) for q in g]), m) for g in first for m in [median(g, col, cond, 60)]]
        m = max(first, key=lambda v: v[0])[1]
        for it in range(6):                                                     # sideways, by less than half a tooth; later only pictures that agree
            t = gaps(m)
            for q in ks:
                v = np.array([np.corrcoef(t[s], np.roll(along[q], -j)[s])[0, 1] for j in range(-far, far + 1)])
                j = int(v.argmax())
                shift[q, col] = j - far + (0 if j in (0, 2 * far) else 0.5 * (v[j - 1] - v[j + 1]) / (v[j - 1] - 2 * v[j] + v[j + 1] - 1e-9))
                best[q] = v[j]
            use = ks if it < 2 else ks[best[ks] >= np.quantile(best[ks], 0.6)]
            if it == 5:                                                         # the row itself: from the pictures that show the most of it
                near = (np.abs(XX - mid) < 46) & (YY > at0 - (17 if r == 0 else 6)) & (YY < at0 + (2 if r == 0 else 13))
                part = [(cond(q) & (cv2.warpAffine(near.astype(np.uint8), np.float32([[1, 0, 0], [0, 1, shift[q, col + 1]]]), (W, H)) > 0)).sum() for q in use]
                use = use[np.argsort(part)[::-1][:SEEN]]
            m = median(use, col, cond, 60 if it > 3 else 110)
        print(f"{('upper', 'lower')[r]} row from {len(ks)} pictures, agreement {np.median(best[use]):.2f}")
        shift[ks[best[ks] < 0.5], col] = np.median(shift[use, col])             # nothing to hold on to: where the row usually is
        rows.append(solid_row(np.nan_to_num(m), at0, r == 0, mid))
        height.append(at0)
    (up, low), front = rows, np.abs(XX - mid) < 24
    ivory = []                                                                  # both rows are the same ivory
    for z, at0, s in ((up, height[0], -1), (low, height[1], 1)):
        q = (z[3] > 0.95) & front & ((YY - at0) * s > 2) & ((YY - at0) * s < 7)
        c = z[:3, q].mean(1)
        ivory.append(c / (c @ LUM))
    tone = np.sqrt(ivory[0] * ivory[1])[:, None, None]
    for z, c in zip((up, low), ivory):
        z[:3] = (z[:3] * tone / c[:, None, None]).clip(0, 1)
        grey = np.tensordot(LUM, z[:3], 1)                                      # the restorer paints the gaps between the teeth orange, like stains:
        q = (grey / np.quantile(grey[(z[3] > 0.95) & front], 0.8)).clip(1e-3, 1.2)                                    # mostly ivory in the shade there
        shade = tone * np.stack([q ** 0.92, q ** 1.06, q ** 1.16])
        z[:3] = (0.45 * z[:3] + 0.55 * shade * grey / np.tensordot(LUM, shade, 1)).clip(0, 1)
        z[:3] *= shaded_ends(z)[:, None]
    return np.stack([up, low]), shift, ok


def shaded_ends(z, n=9.0):
    """-> [3,W] factors for a row z [4,H,W]. The cheeks shade the outermost tooth: at the end of a row it has about 0.62 of the light of the front
    teeth. It shows in few pictures; where it came out brighter it looked like a hook, cut off at the side."""
    x, at = np.flatnonzero(z[3].max(0) > 0.5), np.arange(W)
    t = blur(((np.tensordot(LUM, z[:3], 1) * z[3]).sum(0) / z[3].sum(0).clip(1e-3))[None], 1.5).ravel()
    most = np.quantile(t[x], 0.8) * (0.62 + 0.38 * ease(np.minimum(at - x[0], x[-1] - at) / n))
    f = np.minimum(most / t.clip(1e-3), 1)[at.clip(x[0], x[-1])]
    return np.stack([f ** 0.92, f ** 1.06, f ** 1.16])                          # shadow in a mouth is warm


def solid_row(m, r, up, mid):
    """[H,W,3] median colours of a row (0 = never seen) with its biting edge near y = r -> [4,H,W] colour 0..1 + solidity. The pixels that were
    seen stay as they are, with the shape of every tooth and the gums; behind the lips the row goes on in the colours of its last pixels."""
    m, s = m.astype(np.float32), -1 if up else 1                                # s: from the biting edge into the tooth
    light, x = m @ LUM, np.arange(W)
    core = cv2.erode((m.sum(-1) > 0).astype(np.uint8), np.ones((3, 3))) > 0     # at the rim of what was seen the lip shines through
    row = np.where(core & ((YY > r - 13) & (YY < r + 4) if up else (YY > r - 7) & (YY < r + 8)), light, 0)
    peak = blur(cv2.dilate(row.max(0)[None], np.ones((1, 9), np.uint8)), 2).ravel()                       # how bright the teeth are here
    edge, rim = np.full(W, np.nan), np.zeros(W)
    for i in np.flatnonzero(peak > np.where(np.abs(x - mid) > 33, 30, 62)):
        on = np.flatnonzero(row[:, i] > 0.55 * peak[i])
        if len(on):
            j = on[-1] if up else on[0]                                         # the tooth ends between this pixel and the next one
            n = np.clip(j - s, 0, H - 1)
            if core[n, i]:
                edge[i] = j - s * np.clip((light[j, i] - 0.55 * peak[i]) / max(light[j, i] - light[n, i], 1e-3), 0, 1)
                while 0 < j < H - 1 and core[j + s, i]:
                    j += s
                rim[i] = j
    good = np.flatnonzero(np.isfinite(edge))
    good = max(np.split(good, np.flatnonzero(np.diff(good) > 5) + 1), key=len)
    if len(good) < 20:
        raise SystemExit("the teeth can not be told from the inside of the mouth: more pictures are needed")
    a, b = good[0], good[-1]
    v = blur(cv2.medianBlur(np.interp(x, good, edge[good]).astype(np.float32)[None], 3), 0.6).ravel()
    rim = np.floor(np.interp(x, good, rim[good]) + 0.5).astype(int)
    last = np.stack([m[np.clip(np.where((rim - s * t - v) * s > 0, rim - s * t, rim), 0, H - 1), x] for t in (0, 1)]).mean(0)
    last[:a], last[b + 1:], c = last[a], last[b], m.copy()
    for t in range(1, 25):
        k = rim + s * t
        q = (k >= 0) & (k < H)
        c[k[q], x[q]] = (blur(last[None], 0.5 + 0.1 * t)[0] * (1 - 0.012 * t))[q]
    deep = (YY - v[None]) * s                                                   # px from the biting edge into the tooth
    src = np.where(deep < 1.6, v[None] + s * 1.6, YY).astype(np.float32)        # the edge's colour from a little further in: no dark fringe
    c = cv2.remap(c, XX, src, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    k = np.clip(deep + 0.5, 0, 1) * np.clip(np.minimum(x - a + 1, b + 1 - x) / 4.0, 0, 1)[None] * (deep < 22)
    return np.concatenate([c * (k[..., None] > 0) / 255.0, k[..., None]], -1).transpose(2, 0, 1).astype(np.float32)


# -- colours --------------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def open_colours(d, n):
    """Mean colour of the upper / lower lip in open mouths, taken back to its place in the photo by the mouth's own fields -> {name: [H,W,4]}"""
    gap, rng, acc = torch.cat([n.gap(m) for m in d.motion.split(256)]).numpy(), np.random.default_rng(0), {}
    big = np.flatnonzero(gap > 4)
    share = np.bincount(d.emo[big], minlength=7).astype(float)
    p = 1 / share[d.emo[big]]                                                   # every emotion counts the same
    big, q = rng.choice(big, min(len(big), 720), replace=False, p=p / p.sum()), n.grid(1)
    a = n.side(q)[0]
    for name, move in (("up", n.move_up), ("low", n.move_low)):
        s0, s1 = torch.zeros(3, H, W), torch.zeros(1, H, W)
        for s in np.array_split(big, max(1, len(big) // 12)):
            c, at = n.codes(d.motion[s]), q.expand(len(s), -1, -1, -1)
            at = at + move(c, at)
            inside = (at[..., 0] > X0 + 1) & (at[..., 0] < X0 + W - 2) & (at[..., 1] > Y0 + 1) & (at[..., 1] < Y0 + H - 2)
            wt = (((n.opening(c, 0.82 * a.expand(len(s), -1, -1)) - 3.0) / 2.0).clamp(0, 1) * inside)[:, None]
            g = torch.stack([(at[..., 0] - X0 + 0.5) * (2.0 / W) - 1, (at[..., 1] - Y0 + 0.5) * (2.0 / H) - 1], -1)
            z = F.grid_sample(torch.from_numpy(d.raw[s]).permute(0, 3, 1, 2).float(), g, mode="bicubic", padding_mode="border", align_corners=False)
            s0, s1 = s0 + (z * wt).sum(0), s1 + wt.sum(0)
        acc[name] = torch.cat([s0 / s1.clamp_min(1e-3), s1]).permute(1, 2, 0).numpy().astype(np.float32)
    return acc


def parted(photo_, reg, line, center, lm, k):
    """Lips without the shadow of the closed ones: the colours of the open mouths + the photo's fine lines. photo_ [k*H,k*W,3] 0..1 -> [2,3,k*H,k*W]"""
    def place(k):
        s = lambda m: ((np.arange(k * m) + 0.5) / k - 0.5).astype(np.float32)                                         # noqa: E731
        x, y = np.meshgrid(s(W), s(H))
        y_line = np.interp(s(W), np.arange(W), line).astype(np.float32)
        return x, y + Y0 - y_line[None], y_line, (x + X0 - center[0]) / center[1]

    def at(z, x, dep, y_line, k):
        y = (dep + (y_line[None] if y_line.ndim == 1 else y_line)) - Y0
        return cv2.remap(z.astype(np.float32), ((x + 0.5) * k - 0.5).astype(np.float32), ((y + 0.5) * k - 0.5).astype(np.float32), cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

    def thickness(ids):                                                          # of the photo's lip at the place a
        p = lm[[61, *ids, 291]]
        dep = np.abs(p[:, 1] - np.interp(p[:, 0], np.arange(W) + X0, line))
        dep[[0, -1]], g = 0, np.linspace(-1.6, 1.6, 321)
        t = np.interp(g, (p[:, 0] - center[0]) / center[1], dep, left=0, right=0)
        return lambda q: np.interp(q, g, t).astype(np.float32)
    (x, dep, y_line, a), (x1, d1, y1, a1), base = place(k), place(1), []
    small = photo_ if k == 1 else cv2.resize(photo_, (W, H), interpolation=cv2.INTER_AREA)
    # px from the lip line: free of the blur across the edge, free of the shadow line; for the upper and the lower lip
    clear = ((-2.6, -4.6), (2.4, 1.8))
    for up in (True, False):
        z, s, T, (e1, m1) = reg["up" if up else "low"], -1.0 if up else 1.0, thickness(UP_OUT if up else LOW_OUT), clear[0 if up else 1]
        wt = blur(np.clip(z[..., 3:] / 60.0, 0, 1) * ease((1.42 - np.abs(a1)) / 0.34)[..., None], 2.5)[..., None]
        A = np.where(z[..., 3:] > 1, z[..., :3] / 255, small)
        X = np.where(s * d1 > s * e1, d1, e1).astype(np.float32)
        C = at(A, x1, X, y1, 1)
        if up:                                                                   # its last px have the teeth's colour in them: hue from the middle of the lip
            D = at(blur(A, 1.0), x1, np.minimum(X, np.minimum(-np.minimum(6.0, 0.62 * T(a1)), e1)), y1, 1)
            C = (C @ LUM)[..., None] * (D / (D @ LUM)[..., None])
        own = at(small, x1, np.where(s * d1 > s * m1, d1, 2 * m1 - d1).astype(np.float32), y1, 1)                      # the lip goes on to its edge
        lip = np.exp(-0.5 * ((np.abs(d1) - (8 if up else 9)) / 3.0) ** 2) * (np.abs(a1) < 0.45) * (s * d1 > 0)
        cp, ca = ((q * lip[..., None]).sum((0, 1)) / lip.sum() for q in (own, C))
        C = blur(C, 0.8) * ((cp / (cp @ LUM)) / (ca / (ca @ LUM)))               # the photo's hue
        B = C * wt + blur(own, 2.0) * (1 - wt)
        b, t = np.abs(a1), T(a1)                                                 # towards the corner: plain lip colour from the same height further in
        src = np.sign(a1) * np.where(b > 0.6, 0.6 - 0.45 * (b - 0.6), b)
        xs = (src * center[1] + center[0] - X0).astype(np.float32)
        X = (np.maximum(np.clip(s * d1 / np.maximum(t, 1.5), 0, 1.6) * T(src), abs(e1)) * s).astype(np.float32)
        plain = at(blur(B, 1.2), xs, X, np.interp(xs, np.arange(W), line).astype(np.float32), 1)
        if up:                                                                   # the pictures' blur spreads the dark inside over the corner and the
            skin = at(blur(B, 0.8), x1, np.minimum(d1, -(t + 7.0)).astype(np.float32), y1, 1)                          # skin above it: skin from higher up
            q = (ease((b - 0.62) / 0.16) * ease((1.4 - b) / 0.2))[..., None]
            B = B * (1 - q) + skin * q
        q = ease((b - 0.6) / 0.14) * ease((1.06 - b) / 0.16) * ease((t - s * d1) / np.maximum(0.35 * t, 1.0) + 0.5) * (s * d1 > -6)
        q = (q if up else 0.7 * q)[..., None]
        B = B * (1 - q) + plain * q
        base.append(np.where((b < 1.25)[..., None], blur(B, 0.6), B).astype(np.float32))
    # at the corners the lips are one piece: both layers show the same there, a crease that ends softly in the skin
    b, q, out = np.abs(a1), ease((d1 + 4.0) / 8.0)[..., None], []
    one, share = base[0] * (1 - q) + base[1] * q, (ease((b - 0.85) / 0.08) * ease((1.5 - b) / 0.12))[..., None]
    one = one * (1 - 0.4 * np.exp(-(d1 / 1.3) ** 2) * ease((1.08 - b) / 0.18))[..., None] ** np.float32([1.0, 1.25, 1.3])
    for up, z in zip((True, False), base):
        s, m1, z = -1.0 if up else 1.0, clear[0 if up else 1][1], z * (1 - share) + one * share
        lines = lambda y: (lambda v: v - blur(v, 2.0 * k))(at(photo_, x, y.astype(np.float32), y_line, k))              # noqa: E731, B023
        # the photo's fine lines; at the corners they have the spots of the closed mouth: there the pores of the skin next to them
        q = (ease((np.abs(a) - 0.70) / 0.14) * ease(((9.0 if up else 6.0) - np.abs(dep)) / 2.5) * ease((1.35 - np.abs(a)) / 0.1))[..., None]
        fine = lines(np.where(s * dep > s * m1, dep, 2 * m1 - dep)) * (1 - q) + lines(dep + s * 14.0) * q
        z = z if k == 1 else cv2.resize(z, (W * k, H * k), interpolation=cv2.INTER_CUBIC)
        out.append(even_hue((z + 0.6 * fine).clip(0, 1).astype(np.float32), k, line, center, sides=(0 if up else 1,)))  # stretched, the lines flatten
    return np.stack(out).transpose(0, 3, 1, 2)


# -- light ----------------------------------------------------------------------------------------------------------------------------
def tblur(z, s):
    k = torch.exp(-torch.arange(-int(3 * s), int(3 * s) + 1).float() ** 2 / (2 * s * s))
    k, r, y = k / k.sum(), int(3 * s), z.reshape(-1, 1, *z.shape[-2:])
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1)).reshape(z.shape)


def light(d, n, T, steps, batch=10, tag="light"):
    """T = teeth(): where the rows are in the pictures."""
    n.teeth.copy_(torch.from_numpy(T["tex"]))
    s, tr, rng, k = Shape(n, d, 1), np.flatnonzero(~d.held), np.random.default_rng(1), 0
    for name, (a, b, c) in n.GROUPS.items():
        if name == "inside":                                                    # starts dark
            n.net[-1].weight.data[k:k + a * b * c] *= 0.05
            n.net[-1].bias.data[k:k + a * b * c] = -0.3
        k += a * b * c
    bite, seen = torch.from_numpy(T["shift"]), torch.from_numpy(np.repeat(T["ok"], 2, 1))
    raw, rest = (torch.from_numpy(z).permute(0, 3, 1, 2) for z in (d.raw, d.rest))
    pr, tight = np.where(gap_of(d.L)[tr] > 3, 1.0, 0.35), torch.from_numpy(((12 - gap_of(d.L)) / 3).clip(0, 1).astype(np.float32))
    opt = torch.optim.Adam([{"params": n.net.parameters(), "lr": 1.2e-3}, {"params": [n.shade], "lr": 1e-2}], betas=(0.9, 0.99))
    base, acc, t0 = [g["lr"] for g in opt.param_groups], [], time.time()
    u = lambda c, g: c[g] / n.SCALE[g]                                                                                # noqa: E731
    keep = torch.tensor([1.0] + [0.1] * (len(d.faces) - 1))[:, None, None, None]
    for k in range(steps):
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * min(1, (k + 1) / 20) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * k / steps)))
        i = rng.choice(tr, min(batch, len(tr)), replace=False, p=pr / pr.sum())
        rgb, cov, z = n(d.motion[i], parts=True)
        R, Q, wi = raw[i].float() / 255, rest[i].float() / 255, z["wi"][:, None].detach()
        (au, du), (al, dl) = ([v.detach()[:, None] for v in n.side(z[g])] for g in ("qu", "ql"))
        dl = -dl
        tg = tight[i][:, None, None, None]
        Q = torch.lerp(Q, R, tg)                                                # the restorer closes small openings: there the original picture is right
        core = wi * ease((du - 0.7) / 1.8) * ease((dl - 0.7) / 1.8)            # the inside, without the blurred rim of the pictures
        lip = (cov.detach() - wi).clamp_min(0)
        apart = ease(n.opening(z["c"], al[:, 0]).detach()[:, None] / 2)          # 0 where the lips touch
        # nothing is learned at the edges: they are blurred in the pictures, and between closed lips this would become a dark smudge
        near = torch.minimum(du.abs(), dl.abs())
        lip = lip * ease((near - 1.5 + 0.9 * apart) / (3.0 - 1.4 * apart))
        # nor at the corners: the dark inside is smeared over them. Their light is that of the skin and the lip around them
        side = torch.where(z["wu"][:, None] > 0.5, au, al).abs()
        lip = lip * (1 - ease((side - 0.66) / 0.1) * ease((1.16 - side) / 0.1) * ease((9.0 - near) / 3.0))
        full = rgb + (1 - cov) * R
        e = full - Q
        inside = (e.abs() * core).sum() / (3 * core.sum() + 300)                # colour of teeth and dark
        clear = core * (1 - tg)
        fine = ((e - tblur(e, 1.5)).abs() * clear).sum() / (3 * clear.sum() + 300)                                     # where the gaps between them are
        soft = ((tblur(full * (1 - wi) + R * wi, 1.6) - tblur(R, 1.6)).abs() * lip).sum() / (3 * lip.sum() + 300)      # light on the lips: only its soft part
        j = tr[torch.randint(len(tr), (min(96, len(tr)),), generator=s.g).numpy()]
        c = n.codes(d.motion[j])
        y = u(c, "inside")
        b = (F.huber_loss(c["bite"][:, :, 0, 0], bite[j], reduction="none", delta=1.0) * seen[j]).sum() / seen[j].sum().clamp_min(1)
        reg = sum(0.01 * u(c, g).square().mean() + 0.05 * (u(c, g) - u(c, g).mean(1, keepdim=True)).square().mean() for g in ("light_up", "light_low"))
        reg = reg + 0.02 * c["glow"].square().mean() + 0.012 * (y + 0.3).square().mean()
        for g in ("light_up", "light_low"):
            y_ = u(c, g)
            reg = reg + 0.1 * sum((y_[:, :, 0, x] - 0.5 * (y_[:, :, 1, x] + y_[:, :, 0, x_])).square().mean() for x, x_ in ((1, 2), (-2, -3)))
        c0 = n.codes(s.faces)                                                   # at rest the neutral mouth has the photo's own light
        reg = reg + sum((keep * u(c0, g).square()).mean() for g in ("light_up", "light_low"))
        steps_in = (y[:, :, 0] - y[:, :, 1], y[:, :, 3] - y[:, :, 2], y[..., 0] - y[..., 1] + 0.15, y[..., -1] - y[..., -2] + 0.15)
        reg = reg + 0.25 * sum(F.relu(v).square().mean() for v in steps_in)     # never brighter towards the lips and the corners
        loss = 3 * inside + 4 * soft + 1.5 * fine + 0.16 * s.loss(c, j) + 0.04 * b + reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0)
        opt.step()
        acc.append([float(v.detach()) for v in (inside * 255, soft * 255, fine * 255, b)])
        if (k + 1) % 100 == 0 or k == steps - 1:
            print(f"{tag} {k + 1}/{steps}: inside %.1f lips %.1f fine %.1f of 255, teeth %.2f px" % tuple(np.mean(acc[-100:], 0)),
                  f"({(time.time() - t0) / (k + 1):.2f} s/step)", flush=True)
    s.report(tag)
    return n


# -- 1024 px --------------------------------------------------------------------------------------------------------------------------
class RDB(nn.Module):
    def __init__(self, n=64, g=32):
        super().__init__()
        for k in range(5):
            setattr(self, f"conv{k + 1}", nn.Conv2d(n + k * g, g if k < 4 else n, 3, 1, 1))

    def forward(self, x):
        z = [x]
        for k in range(4):
            z.append(F.leaky_relu(getattr(self, f"conv{k + 1}")(torch.cat(z, 1)), 0.2))
        return self.conv5(torch.cat(z, 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = RDB(), RDB(), RDB()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class ESRGAN(nn.Module):
    """RealESRGAN_x2plus (RRDBNet, 23 blocks), only what is needed to run it."""

    def __init__(self):
        super().__init__()
        self.conv_first, self.body = nn.Conv2d(12, 64, 3, 1, 1), nn.Sequential(*[RRDB() for _ in range(23)])
        for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
            setattr(self, name, nn.Conv2d(64, 64, 3, 1, 1))
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        act, twice = (lambda z: F.leaky_relu(z, 0.2)), (lambda z: F.interpolate(z, scale_factor=2, mode="nearest"))
        f = self.conv_first(F.pixel_unshuffle(x, 2))
        f = f + self.conv_body(self.body(f))
        f = act(self.conv_up2(twice(act(self.conv_up1(twice(f))))))
        return self.conv_last(act(self.conv_hr(f)))


@torch.no_grad()
def hd(a, d, tex):
    """photo2 [1024,1024,3] uint8, teeth2 [2,4,2H,2W]: twice the size; what the enlarger changed at 512 px is put back"""
    net = ESRGAN().eval()
    net.load_state_dict(torch.load(a.esrgan, map_location="cpu", weights_only=True)["params_ema"])
    twice = lambda z: net(torch.from_numpy(z.astype(np.float32) / 255).permute(2, 0, 1)[None])[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255       # noqa: E731
    up = lambda z, s=1024: cv2.resize(z, (s, s * z.shape[0] // z.shape[1]), interpolation=cv2.INTER_CUBIC)               # noqa: E731
    down = lambda z: cv2.resize(z, (z.shape[1] // 2, z.shape[0] // 2), interpolation=cv2.INTER_AREA)                     # noqa: E731
    r, h = d.ref.astype(np.float32), twice(d.ref).round()
    near = cv2.resize(r, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    lo, hi = cv2.erode(np.minimum(near, h), np.ones((5, 5), np.uint8)) - 2, cv2.dilate(np.maximum(near, h), np.ones((5, 5), np.uint8)) + 2
    x = h.copy()
    for _ in range(8):                                                          # no brighter or darker than its surroundings: no halos
        x = np.clip(np.clip(x + up(r - down(x)), lo, hi), 0, 255)
    print(f"photo at 1024 px, scaled down again: {np.abs(down(x) - r).mean():.2f} of 255 from the photo")
    back, rows = np.float32([0.13, 0.07, 0.06])[:, None, None], []
    for t in tex:
        c = (t[:3] * t[3:] + back * (1 - t[3:])).transpose(1, 2, 0).astype(np.float32)
        y = twice((c * 255).round()).astype(np.float32) / 255
        for _ in range(4):
            y = np.clip(y + up(c - down(y), 2 * W), 0, 1)
        k, col = np.clip((up(t[3], 2 * W) - 0.5) * 1.7 + 0.5, 0, 1), up(np.ascontiguousarray(t[:3].transpose(1, 2, 0)), 2 * W)
        s = ease((cv2.distanceTransform((k > 0.5).astype(np.uint8), cv2.DIST_L2, 5) - 2.0) / 2.5)[..., None]          # the enlarger gives the edge a white rim
        rows.append(np.concatenate([y * s + col * (1 - s), k[..., None]], -1).transpose(2, 0, 1))
    return x.round().astype(np.uint8), np.stack(rows).astype(np.float32)


def build(n, own, photo2, teeth2, parted2, dst):
    N = Mouth(hd=True)
    N.load_state_dict({**N.state_dict(), **n.state_dict()})
    N.lips2.copy_(torch.from_numpy(lip_photo(photo2, 2, own)).permute(2, 0, 1))
    N.parted2.copy_(torch.from_numpy(parted2))
    N.cover2.copy_(torch.from_numpy(cv2.resize(n.cover[0].numpy(), (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC).clip(0, 1))[None])
    N.teeth2.copy_(torch.from_numpy(teeth2).clamp(0, 1))
    pictures_ = ("lips", "parted", "cover", "teeth")
    torch.save({"mouth": {k: (v.half() if k.startswith(pictures_) else v).clone() for k, v in N.state_dict().items()}, "box": N.box,
                "photo2": torch.from_numpy(photo2)}, dst)


# -- all of it ------------------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--ref", required=True, help="the avatar's photo")
    ap.add_argument("--bank", help="bank.npz of qwen_avatar.refit_identity --bank_only")
    ap.add_argument("--renderer", help="the renderer the bank was made with (its range guard)")
    ap.add_argument("--gfpgan", help="gfpgan_1.4.onnx")
    ap.add_argument("--landmarker", help="face_landmarker.task of MediaPipe")
    ap.add_argument("--esrgan", help="RealESRGAN_x2plus.pth")
    ap.add_argument("--pictures", type=int, default=0, help="use only about so many pictures of the bank (0 = all)")
    ap.add_argument("--shape_steps", type=int, default=6000)
    ap.add_argument("--light_steps", type=int, default=1200)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    work, t0 = Path(a.work), time.time()
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    def step(name, make):
        """The content of --work/name: a Mouth (.pt) or arrays (.npz). make() is asked for it only if the file is not there."""
        p = work / name
        if not p.exists():
            print(f"== {name} ({time.time() - t0:.0f} s)", flush=True)
            r = make()
            if p.suffix == ".pt":
                torch.save(r.state_dict(), p)
            else:
                np.savez(p, **r)
        if p.suffix == ".pt":
            return load(p)
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    P = step("pictures.npz", lambda: pictures(a))
    d = Data(P)
    own = step("photo.npz", lambda: photo(d))
    d = Data(P, step("openings.npz", lambda: {"L": openings(d, own["line"])})["L"])
    n = step("shape.pt", lambda: shape(d, start(d, own), a.shape_steps))
    T = step("teeth.npz", lambda: dict(zip(("tex", "shift", "ok"), teeth(d, n))))

    def colours():
        reg, lips = open_colours(d, n), d.ref[Y0:Y0 + H, X0:X0 + W].astype(np.float32) / 255
        return {**reg, "parted": parted(lips, reg, n.line.numpy(), n.center.numpy(), d.ref_lm, 1)}
    C = step("colours.npz", colours)
    n.parted.copy_(torch.from_numpy(C["parted"]))
    n = step("light.pt", lambda: light(d, n, T, a.light_steps))
    n.parted.copy_(torch.from_numpy(C["parted"]))                               # --work may keep the light of a build with other textures
    n.teeth.copy_(torch.from_numpy(T["tex"]))
    Z = step("hd.npz", lambda: dict(zip(("photo2", "teeth2"), hd(a, d, T["tex"]))))
    fine = parted(Z["photo2"][2 * Y0:2 * (Y0 + H), 2 * X0:2 * (X0 + W)].astype(np.float32) / 255, C, n.line.numpy(), n.center.numpy(), d.ref_lm, 2)
    build(n, own, Z["photo2"], Z["teeth2"], fine, work / "own_mouth.pt")
    print(f"done after {time.time() - t0:.0f} s: {work / 'own_mouth.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

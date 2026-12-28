"""CPU tests of the identity lock (2026-12-27: six emotions, one person). No weights, no network, no GPU.

    python tools/dev/test_identity_lock_cpu.py

Two drawn faces stand for "the avatar" and "the other man of the happy clips": other skin, other light, other brows. The tests prove that
a training target keeps the avatar's skin, pores, head outline and background, takes the expression (brow movement, creases, mouth, eyelids)
and, for happy and surprise, is the untouched renderer's own face; that the head which the happy and surprise motion carries is taken out of the
picture and nothing else is; and that the read-outs, the teacher wrapper, the re-fit loop and the gate do what they say. (Mouth, head outline and the renderer's
fixed parts have their own suite: test_mouth_cpu.py.)
"""
import contextlib
import inspect
import io
import json
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "dev"), str(ROOT / "src" / "niloys")]
import qwen_avatar.train_emotion_renderer as TR                      # noqa: E402
from qwen_avatar import identity_check as IC                         # noqa: E402
from qwen_avatar import refit_identity as RF                         # noqa: E402
from qwen_avatar.identity_lock import (HEAD, OWN, UPPER, VERSION, IdentityLock, bones_of, fit_shares, own_head_spec,             # noqa: E402
                                       shares_of, upper_of, usable_cpus)
from student.renderer import add_skin, build, static_skin            # noqa: E402
from synth_face import template                                      # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if str(detail) else ""), flush=True)
    if not cond:
        raise SystemExit(1)
    n_ok += 1


P = template() * 1.25 + np.array([256, 235])
LM = (P / 512).astype(np.float32)
AVATAR, OTHER = (196, 160, 140), (150, 112, 88)
GREY = (232, 232, 232)


def draw(skin=AVATAR, brow_dy=0.0, crease=False, mouth=0.0, shut=False, bg=GREY, light=0.0, teeth=(240, 235, 228), pupil=7, iris=(50, 40, 40)):
    im = np.zeros((512, 512, 3), np.uint8)
    im[:] = bg
    c = lambda q: tuple(int(v) for v in q)                                   # noqa: E731
    cv2.ellipse(im, (256, 262), (150, 205), 0, 0, 360, skin, -1, cv2.LINE_AA)
    rng = np.random.default_rng(1)                                           # skin texture, the same pores in every picture of a person
    im = np.clip(im + cv2.GaussianBlur(rng.normal(0, 14, (512, 512, 1)).astype(np.float32), (0, 0), 1.2)[..., None], 0, 255).astype(np.uint8)
    for a, b in ((17, 22), (22, 27)):
        q = (P[a:b] + [0, brow_dy]).astype(np.int32)
        cv2.polylines(im, [q], False, (60, 45, 38), 11, cv2.LINE_AA)
    for a in (36, 42):
        e = P[a:a + 6]
        if shut:
            cv2.line(im, c(e[0]), c(e[3]), (90, 66, 56), 3, cv2.LINE_AA)
        else:
            cv2.fillConvexPoly(im, e.astype(np.int32), (245, 245, 245), cv2.LINE_AA)
            cv2.circle(im, c(e.mean(0)), pupil, iris, -1, cv2.LINE_AA)
    cv2.line(im, c(P[27]), c(P[30]), tuple(int(v * 0.85) for v in skin), 4, cv2.LINE_AA)
    m = P[48:60].mean(0)
    cv2.ellipse(im, c(m), (36, int(8 + 14 * mouth)), 0, 0, 360, (150, 80, 80), -1, cv2.LINE_AA)
    if mouth:
        cv2.ellipse(im, c(m), (28, int(10 * mouth)), 0, 0, 360, teeth, -1, cv2.LINE_AA)
    if crease:
        cv2.line(im, c(P[27] + [0, -34]), c(P[27] + [0, -8]), tuple(int(v * 0.55) for v in skin), 3, cv2.LINE_AA)
    if light:
        im = np.clip(im + light * np.linspace(-1, 1, 512)[None, :, None], 0, 255).astype(np.uint8)
    return im


def brow_y(im):
    """row of the dark brow above the left eye"""
    x0, x1 = int(P[18, 0]), int(P[20, 0])
    col = im[90:195, x0:x1].astype(np.float32).mean((1, 2))
    w = np.clip(np.median(col) - col - 15, 0, None)
    return 90 + float((w * np.arange(len(col))).sum() / w.sum())


ref = draw()
lock = IdentityLock(ref, LM)
skin = IC.skin_mask(lock, LM) & (lock.yy > P[41, 1] + 12)              # cheeks and nose: the thick drawn brows really move
diff = lambda a, b, m: float(np.abs(a.astype(np.float32) - b.astype(np.float32))[m].mean())        # noqa: E731

# ---- 1. the target of two equal frames is that frame
out = lock(ref, ref)
check("same person, same expression: the target is that frame", diff(out, ref, slice(None)) < 1.5 and out.dtype == np.uint8 and out.shape == (512, 512, 3),
      f"{diff(out, ref, slice(None)):.2f}")

# ---- 2. angry on another face: the avatar's skin stays, the expression arrives
base = draw(brow_dy=2)                                                       # the untouched renderer: weak brows, no furrow
other = draw(OTHER, brow_dy=16, crease=True, mouth=0.8, bg=(200, 210, 220), light=25)
out = lock(base, other, 1.0)
look = lambda a: IC.look_drift([a], [base], skin)                            # noqa: E731
check("the skin keeps the avatar's colour and light", look(out) < 4.0 < 25 < look(other), f"other face {look(other):.1f}, target {look(out):.1f}")
check("the brows move to where the expression has them", brow_y(out) - brow_y(base) > 0.6 * (brow_y(other) - brow_y(base)),
      f"weak {brow_y(base):.0f}, wanted {brow_y(other):.0f}, target {brow_y(out):.0f}")
box = np.s_[int(P[27, 1]) - 26:int(P[27, 1]) - 12, int(P[27, 0]) - 16:int(P[27, 0]) + 17]
dip = lambda a: float(np.ptp(cv2.GaussianBlur(a[box].astype(np.float32).mean((0, 2)), (0, 0), 1)))         # noqa: E731
check("the furrow between the brows arrives", dip(out) > dip(base) + 0.35 * (dip(other) - dip(base)), f"{dip(base):.0f} -> {dip(out):.0f} (other {dip(other):.0f})")
mb = np.s_[int(P[62, 1]) - 4:int(P[62, 1]) + 5, 246:267]
check("the open mouth arrives", out[mb].mean() > base[mb].mean() + 40, f"{base[mb].mean():.0f} -> {out[mb].mean():.0f}")
check("the background is the reference's, not the clip's", diff(out, ref, np.s_[:40, :40]) < 1.0)

tint = np.clip(base.astype(np.float32) + [3, -2, 4], 0, 255)
check("a tint of the whole untouched picture is no property of the face: removed before comparing",
      IC.look_drift([base], [tint], skin) > 2.5 and IC.look_drift([base], [lock.in_place(tint)], skin) < 0.4,
      f"{IC.look_drift([base], [tint], skin):.1f} -> {IC.look_drift([base], [lock.in_place(tint)], skin):.1f}")

# ---- 3. happy: nothing of the other man may come in, the untouched renderer draws the expression itself
out0 = lock(base, other, UPPER[1])
check("happy (upper = 0): the brows stay the avatar's", abs(brow_y(out0) - brow_y(base)) < 0.2 * (brow_y(other) - brow_y(base)),
      f"{brow_y(base):.0f} -> {brow_y(out0):.0f}")
check("... no foreign crease", abs(dip(out0) - dip(base)) < 0.25 * (dip(other) - dip(base)), f"{dip(base):.0f} -> {dip(out0):.0f}")
check("... and not his mouth", abs(out0[mb].mean() - base[mb].mean()) < 6, f"{base[mb].mean():.0f} -> {out0[mb].mean():.0f}, his {other[mb].mean():.0f}")
check("only happy and surprise are drawn by the untouched renderer alone", UPPER == {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0, 5: 1.0} and OWN == (1, 4))
wide = draw(OTHER, brow_dy=16, mouth=0.8, bg=(200, 210, 220), light=25, pupil=12)                        # a staring eye
dark = lambda a: int((a[int(P[36:42, 1].min()):int(P[36:42, 1].max()), int(P[36, 0]):int(P[39, 0])].astype(int).sum(-1) < 330).sum())         # noqa: E731
check("... they keep the avatar's own eyes, the other four take the expression's",
      abs(dark(lock(base, wide, 0.0)) - dark(base)) < 0.15 * dark(base) and dark(lock(base, wide, 1.0)) > 1.3 * dark(base),
      f"dark pixels: own {dark(base)}, clip {dark(wide)}, happy {dark(lock(base, wide, 0.0))}, angry {dark(lock(base, wide, 1.0))}")

# ---- 3b. the photo's own skin and iris
fine = lambda a: a.astype(np.float32) - cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.6)              # noqa: E731
like = lambda a, b, m: float(np.corrcoef(fine(a)[m].ravel(), fine(b)[m].ravel())[0, 1])                  # noqa: E731
flat = lock.skin_mask > 0.95
soft = cv2.GaussianBlur(ref, (0, 0), 2.0)                                    # a renderer that drew every pore as a blur
got, f0 = lock.on_photo_skin(soft)
check("a frame gets the photo's pores back", like(soft, ref, flat) < 0.8 and like(got, ref, flat) > 0.9 and got.dtype == np.uint8,
      f"likeness {like(soft, ref, flat):.2f} -> {like(got, ref, flat):.2f}")
sh = np.float32([[1, 0, 5], [0, 1, -3]])
moved = lambda a: cv2.warpAffine(a, sh, (512, 512), borderMode=cv2.BORDER_REPLICATE)                     # noqa: E731
got, f5 = lock.on_photo_skin(moved(soft))
in5 = (moved(lock.skin_mask) > 0.95) & (lock.outline.t > 48)                # near the edge the head stays where the photo has it
check("... at the place where the face has moved to; the flow says where that is", like(got, moved(ref), in5) > 0.6
      and np.abs(f5[in5].mean(0) - [-5, 3]).max() < 0.5 and np.abs(f0[flat]).mean() < 0.3, f"flow {f5[in5].mean(0).round(1)}, likeness {like(got, moved(ref), in5):.2f}")
out_f, f1 = lock(base, other, 1.0, flow=True)
check("a target comes with its flow to the photo", np.array_equal(out_f, out) and f1.shape == (512, 512, 2) and RF.small_flow(f1).shape == (2, 64, 64)
      and np.allclose(RF.small_flow(f1)[:, 10, 20], f1[80:88, 160:168].mean((0, 1)), atol=1e-4))
blue = IdentityLock(draw(iris=(70, 110, 140)), LM)
tone = lambda a: a.astype(np.float32)[int(P[36:42, 1].mean()) - 2:int(P[36:42, 1].mean()) + 3, int(P[36:42, 0].mean()) - 2:int(P[36:42, 0].mean()) + 3].mean((0, 1))       # noqa: E731
b0, b1 = tone(draw(iris=(60, 105, 165))), tone(blue.on_ref_iris(draw(iris=(60, 105, 165))))
check("the iris keeps the photo's colour; a face without blue eyes is not touched", b0[2] - b0[0] > 95 and abs((b1[2] - b1[0]) - 70) < 15
      and np.array_equal(lock.on_ref_iris(base), base.astype(np.float32)), f"{b0.round()} -> {b1.round()}, photo {tone(draw(iris=(70, 110, 140))).round()}")

# ---- 3c. the head that the happy and the surprise motion carry is taken out of their pictures, the expression stays
spec = json.loads(Path(HEAD).read_text(encoding="utf-8"))
sd_, off = np.asarray(spec["motion_std"]), {e: np.asarray(spec["emotions"][str(e)]["offset"]) for e in OWN}
b_ = {e: np.asarray(spec["emotions"][str(e)]["bone"]) for e in OWN}
r0 = np.random.default_rng(2)
calm = r0.normal(0, 1, (300, 32)) * sd_ * 0.2
clips, lab = np.concatenate([calm, *(calm + off[e] for e in OWN)]).astype(np.float32), np.repeat([0, *OWN], 300)
reads = fit_shares(clips, lab)
bo = bones_of(clips, reads, spec)
check("happy and surprise: one head map for every frame, so it cannot disturb the speech; the others: none",
      all(np.abs(bo[lab == e] - b_[e]).max() < 1e-3 for e in OWN) and np.abs(bo[lab == 0]).max() == 0 and bones_of(clips, reads, None) is None)
way = np.stack([clips[0] + t * off[1] for t in np.linspace(0, 1, 25)]).astype(np.float32)
stp = np.linalg.norm(np.diff(bones_of(way, reads, spec), axis=0), axis=(1, 2)) / np.linalg.norm(b_[1])
check("... it comes in smoothly with a fade", 0.99 < stp.sum() < 1.01 and stp.max() < 0.08, f"largest step {stp.max():.3f}")
other_clips = lambda k: np.concatenate([calm, *(calm + k * off[e] for e in OWN)])                                          # noqa: E731
check("it is only used for the clips it was measured on", own_head_spec(clips, lab) is not None and own_head_spec(other_clips(-1.0), lab) is None
      and own_head_spec(other_clips(0.3), lab) is None and own_head_spec(clips[:600], lab[:600]) is None and own_head_spec(clips, lab, "no such file") is None)


def stretched(a, bone):
    """the picture a with its head moved as `bone` says: what the untouched renderer draws for a happy motion"""
    x, y = lock.xx.copy(), lock.yy.copy()
    for _ in range(12):                                                      # where does the point come from that lands here
        d = [cv2.remap(u, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for u in lock.inside(bone)]
        x, y = lock.xx - d[0], lock.yy - d[1]
    return cv2.remap(a, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


smile = draw(brow_dy=-3, mouth=0.8)                                          # the expression: brows a little up, mouth open
long = stretched(smile, b_[1])
at = {k: np.s_[int(P[i, 1].min()) - 4:int(P[i, 1].max()) + 5, int(P[i, 0].min()) - 4:int(P[i, 0].max()) + 5] for k, i in (("eyes", range(36, 48)), ("nose", range(27, 31)), ("mouth", range(48, 60)), ("brows", range(17, 27)))}
grey = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)                         # noqa: E731
away = lambda a, b: {k: float(np.median(np.abs(lock._flow(grey(a), grey(b))[s][..., 1]))) for k, s in at.items()}                      # noqa: E731
d0, d1 = away(smile, long), away(smile, lock.in_place(long, b_[1]))
brow1 = d1.pop("brows")                                                      # on this drawn face they reach into the band where the edge takes over
check("a stretched head goes back to its place: eyes, nose and brows, and the smile on it is still the same smile", d0["eyes"] > 7 and d0["nose"] > 5
      and max(d1.values()) < 0.5 and brow1 < 0.2 * d0["brows"], f"px up or down, before {({k: round(v, 1) for k, v in d0.items()})}, after {({k: round(v, 1) for k, v in d1.items()})}, brows {brow1:.1f}")
O = lock.outline
free = O.ok & ((O.p[:, 1] < P[17:27, 1].min() - 25) | (O.p[:, 1] > P[17:27, 1].max() + 25))              # the thick drawn brows stick out of this head
e0, e1 = (np.abs(O.displacement(O.tinted(a)))[free].max() for a in (long, lock.in_place(long, b_[1])))
check("... the outline of the head too", free.sum() > 40 and e0 > 10 and e1 < 0.8, f"edge {e0:.1f} -> {e1:.1f} px")
check("... a head that stands in its place is not touched by it", np.array_equal(lock.in_place(smile), lock.in_place(smile, np.zeros((3, 2)))))
t1, u1 = lock.on_photo_skin(long, b_[1])
check("... and the training target has it in place as well", max(v for k, v in away(lock.on_photo_skin(smile)[0], t1).items() if k != "brows") < 0.5 and np.abs(np.median(u1[at["nose"]][..., 1])) < 1.0)

# ---- 3d. a wide open mouth: the chin may stand far lower. It is found, and the jaw goes up as a whole, without bending the lip


def dropped(a, px):
    """the picture a with its jaw px lower, from the middle of the mouth to the chin"""
    y0, y1, y = P[48:60, 1].mean(), lock.yy[O.t > 0].max(), lock.yy
    for _ in range(25):                                                      # where does the point come from that lands here
        q = np.clip((y - y0) / (y1 - y0), 0, 1)
        y = lock.yy - px * q * q * (3 - 2 * q)
    return cv2.remap(a, lock.xx, y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def lip_edge(a):
    """row of the lower lip's lower edge in every column around the middle of the mouth"""
    mx, my = P[48:60].mean(0).round().astype(int)
    red = a[my:my + 60, mx - 26:mx + 27].astype(np.float32) @ np.float32([0.5, -1.0, 0.5])
    red = (cv2.GaussianBlur(red, (0, 0), 1.0) - 0.5 * (np.dot(AVATAR, [0.5, -1.0, 0.5]) + np.dot((150, 80, 80), [0.5, -1.0, 0.5]))) > 0
    return np.array([np.flatnonzero(c)[-1] for c in red.T], np.float32)


wide_open = draw(mouth=1.0)
for px in (12, 34):
    low = dropped(wide_open, px)
    _, found = O.measure(O.tinted(low))
    done = lock.in_place(low)
    edge, bend = np.abs(O.displacement(O.tinted(done)))[free].max(), lip_edge(done) - lip_edge(wide_open)
    check(f"a chin that stands {px} px lower is found and goes back to the photo's", abs(found - px) < 0.15 * px and edge < 1.5, f"found {found:.1f}, left {edge:.1f} px")
    check("... and the lower lip keeps its shape", np.ptp(bend) <= 2, f"moved {bend.min():.0f} to {bend.max():.0f} px over its width")

# ---- 4. a blink closes the eyes and leaves the rest alone
shut = lock(base, other, 1.0, draw(OTHER, brow_dy=16, crease=True, mouth=0.8, shut=True, bg=(200, 210, 220), light=25))
eye = np.s_[int(P[36:42, 1].min()) + 3:int(P[36:42, 1].max()) - 2, int(P[36, 0]) + 8:int(P[39, 0]) - 8]
check("a blink frame shows shut eyes in the avatar's skin", out[eye].max() > 215 and np.abs(shut[eye].mean((0, 1)) - np.array(AVATAR)).max() < 45,
      f"{out[eye].max()} -> {shut[eye].mean((0, 1)).round()}")
check("... and changes nothing far from the eyes", diff(shut, out, np.s_[380:]) < 0.5)
lid_o, lid_s = draw(OTHER), draw(OTHER, shut=True)                           # the open eye of the clip has a fold line, the avatar has none there
yf = int(P[37, 1]) - 17
cv2.line(lid_o, (int(P[37, 0]) - 8, yf), (int(P[38, 0]) + 8, yf), (40, 25, 20), 2, cv2.LINE_AA)
lid = lock(ref, lid_o, UPPER[1], lid_s).astype(np.float32).mean(-1)[yf - 2:yf + 3, int(P[37, 0]):int(P[38, 0])]
own_s = draw(brow_dy=2, shut=True)
s0 = lock(base, wide, 0.0, draw(OTHER, shut=True), own=own_s)
check("happy / surprise blink with the avatar's own lids", np.abs(s0[eye].astype(float) - own_s[eye]).mean() < 12 < 40 < np.abs(base[eye].astype(float) - own_s[eye]).mean(),
      f"{np.abs(s0[eye].astype(float) - own_s[eye]).mean():.0f}")
check("... and leaves no bright ghost where the open eye's fold line was", lid.mean() - np.mean(AVATAR) < 35, f"{lid.mean() - np.mean(AVATAR):+.0f} against the skin")

# ---- 5. deterministic, also when several threads share one lock (stage B2 does)
from concurrent.futures import ThreadPoolExecutor                    # noqa: E402
jobs = [(draw(brow_dy=k), draw(OTHER, brow_dy=3 * k, mouth=k / 8), 1.0) for k in range(8)] * 3
serial = [lock(*j) for j in jobs[:8]] * 3
with ThreadPoolExecutor(6) as ex:
    par = list(ex.map(lambda j: lock(*j), jobs))
check("a lock shared by 6 threads gives the serial result", all(np.array_equal(a, b) for a, b in zip(serial, par)))

# ---- 5b. the batched version (stage B2, on the GPU) makes the same targets; its flow is under way before the targets are asked for
shut_o = draw(OTHER, brow_dy=16, crease=True, mouth=0.8, shut=True, bg=(200, 210, 220), light=25)
own_t = np.clip(own_s.astype(np.float32) + [3, -2, 4], 0, 255).astype(np.uint8)
four = [(base, other, 1.0, other, base), (dropped(base, 26), other, 0.0, shut_o, dropped(own_s, 26)), (tint.astype(np.uint8), other, 0.4, shut_o, own_t), (base, other, 1.0, shut_o, own_s)]
nchw = lambda i: torch.from_numpy(np.stack([f[i] for f in four])).permute(0, 3, 1, 2).float()              # noqa: E731
bones = np.stack([0 * b_[1], b_[1], 0.6 * b_[1], 0 * b_[1]])                 # the other man's head comes and goes with his emotion
want, flow_w = (np.stack(z) for z in zip(*(lock(*f[:4], flow=True, own=f[4], bone=b, bone_x=b) for f, b in zip(four, bones))))
n_flow, _real_flow = [], lock._flow
lock._flow = lambda p, q: (n_flow.append(1), _real_flow(p, q))[1]
with ThreadPoolExecutor(3) as ex:
    finish = lock.begin(nchw(0), nchw(1), [f[2] for f in four], nchw(3), run=ex.map, flow=True, own=nchw(4), bone=bones, bone_x=bones)
started = len(n_flow)                                                        # the pool has run dry, finish() was not called yet
got, flow_g = (z.permute(0, 2, 3, 1).numpy() for z in finish())
lock._flow = _real_flow
d4 = [diff(g, w, slice(None)) for g, w in zip(got, want)]
off_, off_f = np.abs(got - want.astype(np.float32)).max(-1), np.abs(flow_g - flow_w).max(-1)[:, lock.moves > 0.5]          # OpenCV rounds positions to 1/32 px, torch does not:
check("batch = one by one: angry, happy with a blink and a low jaw, a fade with a blink, an angry blink", max(d4) < 0.1 and (off_ > 5).mean() < 1e-4 and off_[1:3].max() < 10,
      f"mean {np.round(d4, 3)}, {int((off_ > 5).sum())} pixels differ by more than 5")                                  # a few pixels on the tips of the drawn brows differ
check("... with the same flow on the skin", off_f.mean() < 0.02 and (off_f > 0.5).mean() < 2e-3, f"mean {off_f.mean():.3f} px, {100 * (off_f > 0.5).mean():.3f} % over 0.5 px")
check("... both flows of a target run before the targets are asked for", started == 8 == len(n_flow), started)
with tempfile.TemporaryDirectory() as td:
    cg, n_cpu = Path(td), usable_cpus("nowhere")
    (cg / "cpu.max").write_text("150000 100000\n")
    lim = usable_cpus(td)
    (cg / "cpu.max").write_text("max 100000\n")
    free = usable_cpus(td)
    (cg / "cpu.max").unlink()
    (cg / "cpu").mkdir()
    (cg / "cpu" / "cpu.cfs_quota_us").write_text("100000\n")
    (cg / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    check("a container's CPU limit is respected (cgroup v2, none, v1)", (lim, free, usable_cpus(td)) == (min(2, n_cpu), n_cpu, 1), (lim, free, n_cpu))

# ---- 6. the read-outs motion -> share of happy / of surprise follow a fade smoothly
rng = np.random.default_rng(0)
C = rng.normal(0, 2, (6, 32))
mot = lambda e, n: C[e] + rng.normal(0, 0.5, (n, 32))                        # noqa: E731
M = np.concatenate([mot(e, 200) for e in range(6)])
shares = fit_shares(M, np.repeat(np.arange(6), 200))
u = np.array([upper_of(mot(e, 100), shares).mean() for e in range(6)])
check("upper is 0 for happy and surprise and 1 for the other four", u[[1, 4]].max() < 0.02 and np.delete(u, [1, 4]).min() > 0.98, np.round(u, 2))
one = {e: np.array([shares_of(mot(k, 100), shares)[e].mean() for k in range(6)]) for e in OWN}
check("each of the two has a read-out of its own", all(one[e][e] > 0.98 and np.delete(one[e], e).max() < 0.02 for e in OWN), {e: v.round(2).tolist() for e, v in one.items()})
fade = upper_of(np.stack([(1 - t) * C[2] + t * C[1] for t in np.linspace(0, 1, 18)]), shares)
check("... and falls monotonically, without a jump, through a fade sad -> happy", (np.diff(fade) <= 1e-9).all() and np.abs(np.diff(fade)).max() < 0.15,
      f"largest step {np.abs(np.diff(fade)).max():.2f}")
check("the read-outs can be stored in a pack", json.loads(json.dumps(shares)) == shares and sorted(shares) == ["1", "4"])


# ---- 7. IdentityTeacher: the wrapped stage A teacher keeps its interface and shows the locked frames
def stub(face, closed=()):
    t = types.SimpleNamespace(device=torch.device("cpu"), ref=torch.from_numpy(ref).permute(2, 0, 1)[None] / 255.0, blink_len=10,
                              blink_active=list(closed), ref_x=torch.ones(1, 32), tone="kept")
    fr = lambda s: torch.from_numpy(face(s)).permute(2, 0, 1).float() / 255.0                             # noqa: E731
    t.render = lambda m, phase=None: torch.stack([fr(phase is not None and int(phase[i]) % 10 in closed) for i in range(len(m))])
    return t


ang = dict(brow_dy=16, crease=True, mouth=0.8, bg=(200, 210, 220), light=25)
T = TR.IdentityTeacher(stub(lambda s: draw(OTHER, shut=s, **ang), closed=(4,)), stub(lambda s: base), lock, shares, workers=3)
m3 = torch.from_numpy(np.stack([C[3], C[1], C[3]])).float()
fr = (T.render(m3, torch.tensor([0, 0, 14])) * 255).round().byte().permute(0, 2, 3, 1).numpy()
check("the wrapper gives everything else of the teacher", T.tone == "kept" and T.blink_len == 10 and torch.equal(T.ref_x, torch.ones(1, 32)))
check("frame 0 (angry) = the lock of base and expression", diff(fr[0], out, slice(None)) < 1.0, f"{diff(fr[0], out, slice(None)):.2f}")
check("frame 1 (happy) keeps the avatar's brows", abs(brow_y(fr[1]) - brow_y(base)) < 3)
check("frame 2 (phase 14 of a table of 10 = shut) shows the blink", diff(fr[2], shut, slice(None)) < 1.0, f"{diff(fr[2], shut, slice(None)):.2f}")
bank = {"seqs": {c: {"m": [torch.from_numpy(mot(e, 40)).float() for e in range(6)], "emo": list(range(6)), "val": [False] * 6} for c in (0, 1, 2)}}
T.mouth = lambda x, m: x * 0 + float(m[1, 0])
check("the student's mouth is added to the frames a check sees, not to the training targets", float(T.render(m3)[0, 0, 0, 0]) == float(m3[1, 0])
      and float(T.begin(m3)()[0, 0, 0, 0]) != float(m3[1, 0]))
check("bank_shares reads the labelled clips of the B2 bank", np.allclose(upper_of(C, TR.bank_shares(bank)), [1, 0, 1, 1, 0, 1], atol=0.05))
check("bank_spec: clips of another dataset get no head map, those with the known offsets do", TR.bank_spec(bank) is None and TR.bank_spec(
    {"seqs": {0: {"m": [torch.tensor(clips[lab == e]) for e in (0, *OWN)], "emo": [0, *OWN], "val": [False] * 3}}}) is not None)
seen = []
B2 = stub(lambda s: draw(brow_dy=2, shut=s), closed=(4,))
_r = B2.render
B2.render = lambda m, phase=None: (seen.append((m.clone(), None if phase is None else phase.tolist())), _r(m, phase))[1]
E2 = stub(lambda s: draw(OTHER, shut=s, **ang), closed=(4,))
asked, _begin = [], lock.begin
lock.begin = lambda *a, **k: (asked.append(k), _begin(*a, **k))[1]
fr2 = TR.IdentityTeacher(E2, B2, lock, shares, workers=2, spec=spec).begin(m3, torch.tensor([4, 4, 4]), flow=True)()
del lock.begin
check("both renderers draw the motion as it is, and only happy asks the untouched one for its own blink",
      torch.equal(seen[0][0], m3) and seen[0][1] is None and seen[1][1] == [4] and torch.equal(seen[1][0], m3[1:2])
      and fr2[0].shape == (3, 3, 512, 512) and fr2[1].shape == (3, 2, 512, 512) and len(seen) == 2)
check("... and the lock is told where the head stands in the happy picture, in both", len(asked) == 1 and np.allclose(asked[0]["bone"], np.stack([0 * b_[1], b_[1], 0 * b_[1]]), atol=1e-3)
      and np.array_equal(asked[0]["bone"], asked[0]["bone_x"]))

# the videos of notebook 05c compare a finished renderer with the frames it learned: everything for them comes from its own file
from qwen_avatar import renderer_videos as RV                                                             # noqa: E402
va, er_ = types.SimpleNamespace(final="new.pt", identity_base="base.ckpt", ref="ref.jpeg", imtalker_dir="imt", blink="blink.pt"), {"ref_landmarks": LM.tolist()}
er_["identity_lock"] = {"version": VERSION, "shares": shares, "head": spec}
called, _identity_teacher = [], TR.identity_teacher
TR.identity_teacher = lambda *a, **k: (called.append((a, k)), types.SimpleNamespace(mouth=None))[1]
D_m = types.SimpleNamespace(mouth=True, put_mouth=lambda x, m: x + m.sum())
T_v = RV.own_teacher_frames(va, er_, "teacher", D_m, "cpu")
sig = inspect.signature(_identity_teacher).bind(*called[0][0], **called[0][1]).arguments
check("05c's videos draw the teacher with the shares and the head map of the renderer's own file, and give it the same mouth",
      sig["teacher"] == "teacher" and sig["shares"] is shares and sig["spec"] is spec and sig["blink"] == "blink.pt" and sig["base_ckpt"] == "base.ckpt"
      and float(T_v.mouth(torch.ones(1), torch.ones(2))) == 3.0, sorted(sig))
check("a renderer without the identity lock keeps its teacher", RV.own_teacher_frames(va, {}, "teacher", D_m, "cpu") == "teacher" and len(called) == 1)


def _refused(er, a=va):
    try:
        RV.own_teacher_frames(a, er, "teacher", D_m, "cpu")
    except SystemExit as e:
        return str(e)


check("one of an older lock version, or a run without the untouched renderer, is refused with a reason",
      "version 2" in (_refused({**er_, "identity_lock": {"version": 2, "shares": shares}}) or "")
      and "--identity_base" in (_refused(er_, types.SimpleNamespace(**{**vars(va), "identity_base": ""})) or ""))
TR.identity_teacher = _identity_teacher

# ---- 8. the gate: the measurements of 2026-12-27
old = {"neutral": (.916, .911, 2.0), "happy": (.530, .799, 7.0), "sad": (.773, .904, 6.1), "angry": (.732, .858, 4.0), "surprise": (.727, .772, 5.0), "disgust": (.630, .805, 4.7)}
tgt = {"neutral": (.909, .911, 0.7), "happy": (.730, .799, 0.6), "sad": (.762, .904, 1.8), "angry": (.729, .858, 2.0), "surprise": (.734, .772, 1.9), "disgust": (.662, .805, 2.2)}
per = lambda d: {e: {"id": a, "id_base": b, "look": c} for e, (a, b, c) in d.items()}                    # noqa: E731
g = IC.judge(per(old))
bad = {c["name"] for c in g["failures"]}
check("the renderer that swapped faces FAILS, on the happy face first", not g["pass"] and "identity_emotion/happy/face" in bad and all(c["cause"] for c in g["failures"]), sorted(bad))
check("the locked targets PASS", IC.judge(per(tgt))["pass"])
g = IC.judge({e: {**v, "id": None, "id_base": None} for e, v in per(old).items()})
check("without the face model the skin look is still judged", not g["pass"] and all(c["name"].endswith("/look") for c in g["checks"]))
check("nothing measured is not a pass", not IC.judge({})["pass"])
still = {"outline": {"shift": 0.05, "size": 0.02, "edge": 0.4}, "place": [0.2, -0.6], "lips": 0.0}
g = IC.judge({e: {**v, **still, **({"outline": {"shift": 5.8, "size": 0.6, "edge": 9.0}, "place": [-2.9, 1.0]} if e == "happy" else {})} for e, v in per(tgt).items()})
check("a smile with a larger head further left FAILS (happy of the renderer before this gate looked at the outline)",
      [c["name"].split("/", 1)[1] for c in g["failures"]] == ["happy/outline_shift", "happy/outline_size", "happy/outline_edge", "happy/nose_sideways"], [c["name"] for c in g["failures"]])
g = IC.judge({e: {**v, **still, **({"lips": 1.4} if e == "surprise" else {})} for e, v in per(tgt).items()})
check("lips that stay open in silence FAIL", [c["name"] for c in g["failures"]] == ["identity_emotion/surprise/lips_closed"])
check("the same head and closed lips PASS", IC.judge({e: {**v, **still} for e, v in per(tgt).items()})["pass"])
g = [IC.judge({e: {**v, **still, **({"place": xy} if e == who else {})} for e, v in per(tgt).items()})["pass"]
     for who, xy in (("happy", [-1.5, -2.5]), ("happy", [-6.0, -2.2]), ("surprise", [-3.7, -5.3]))]
check("a nose that moves with a smile and with speech PASSES, a head that was not taken out FAILS (happy and surprise of 2026-12-28)", g == [True, False, False], g)
g = [IC.judge({e: {**v, **still, **({"place": [-0.4, y]} if e == who else {})} for e, v in per(tgt).items()})["pass"] for who, y in (("disgust", -10.1), ("disgust", 6.0), ("happy", -10.1))]
check("a nose that is pulled up is part of disgust, and of no other emotion", g == [True, False, False], g)
far_ = IC.outline_drift([ref, moved(ref)], lock)
check("outline_drift measures a moved head in pixels", IC.outline_drift([ref], lock)["shift"] < 0.1 and abs(far_["shift"] - np.hypot(5, 3)) < 0.6 and far_["edge"] > 4,
      {k: round(v, 2) for k, v in far_.items()})
nose_ = IC.nose_drift([moved(base)], lock, LM)
check("nose_drift measures a moved nose in pixels", np.abs(IC.nose_drift([base], lock, LM)).max() < 0.4 and np.abs(np.array(nose_) - [5, -3]).max() < 1.0, np.round(nose_, 1))

# ---- 9. the re-fit loop on a tiny renderer: learns, keeps the frozen buffers, resumes
G = np.array([(n, t) for n in range(30) for t in range(68) for _ in range(2)])
pairs = [(x, y) for x in range(6) for y in range(6) if x != y]
fade_ = np.clip((G[:, 1] - RF.SWITCH) / 5, 0, 1)[:, None]                     # an emotion change takes 5 steps
Wp = ((1 - fade_) * np.eye(7)[[pairs[n][0] for n in G[:, 0]]] + fade_ * np.eye(7)[[pairs[n][1] for n in G[:, 0]]]).astype(np.float32)
Mp, faces = (Wp[:, :6] @ C + rng.normal(0, 0.5, (len(G), 32))).astype(np.float32), rng.normal(0, 2, (6, 32)).astype(np.float32)
mp, wp, sp = RF.plan(Mp, Wp, G, faces, np.random.default_rng(0))
m2_, w2_, s2_ = RF.plan(Mp, Wp, G, faces, np.random.default_rng(0))
check("the plan of the training pictures is the same every time", np.array_equal(mp, m2_) and np.array_equal(wp, w2_) and np.array_equal(sp, s2_), f"{len(mp)} pictures")
rest_ = np.array([(np.abs(mp - f).max(1) < 1e-5).sum() for f in faces])
check("... every emotion speaks, comes to its resting face and blinks there", all((wp[:, e] > 0.999).sum() > 250 for e in range(6)) and rest_.min() >= 22, rest_.tolist())
check("... happy and surprise get more pictures than the others", min((wp[:, e] > 0.999).sum() for e in OWN) > max((wp[:, e] > 0.999).sum() for e in (0, 2, 3, 5)))
quiet = sp >= 900
check("... and changes in silence are mixtures of two resting faces", np.abs(mp[quiet] - wp[quiet][:, :6] @ faces).max() < 1e-4 and (wp[quiet].max(1) < 0.95).sum() > 100)
check("... sessions kept aside for the held-out error are in it, but never mixed with others", set(np.unique(sp[~quiet])) <= set(range(30)) and (sp % 10 == RF.HELD_OUT).sum() > 100)
small = RF.plan(Mp, Wp, G, faces, np.random.default_rng(0), 0.1)[0]
check("... --frames_scale 0.1 gives about a tenth", 0.08 < len(small) / len(mp) < 0.13, len(small))
# a stopped bank goes on where it was and ends with the same targets
class SmallNet:
    cfg, left = types.SimpleNamespace(blink_len=10), 10 ** 9

    def __call__(self, m, p):
        self.left -= 1
        if self.left < 0:
            raise KeyboardInterrupt
        return torch.sigmoid(m[:, :3, None, None] + p.view(-1, 1, 1, 1) * 0.1).expand(-1, -1, 64, 64)


class SmallLock:
    on_photo_skin = staticmethod(lambda e, bone=None: (e, np.full((64, 64, 2), e.mean() + (0 if bone is None else np.abs(bone).sum()))))

    def __call__(self, b, x, up, e, flow, own, bone, bone_x):
        return (up * x + (1 - up) * own).astype(np.uint8), np.full((64, 64, 2), up + np.abs(bone).sum() + (bone_x is not None))


_own_teacher, TR.own_teacher = TR.own_teacher, lambda *_: types.SimpleNamespace(render=lambda m, p=None: torch.sigmoid(-m[:, :3, None, None]).expand(-1, -1, 64, 64))
er_s = {"blink": {"closed": [4], "target": 0, "floor": 0}, "range_guard": [[-9.0] * 32, [9.0] * 32], "identity_lock": {"tool": "stage B2"}}
a_s = types.SimpleNamespace(seed=5, frames_scale=0.05, base="", ref="", blink="", part=(1, 2))
Gs, Ms, Ws = G, np.random.default_rng(0).normal(0, 1, (len(G), 32)).astype(np.float32), Wp
_spec_of, RF.own_head_spec = RF.own_head_spec, lambda *_: spec
with tempfile.TemporaryDirectory() as td:
    part, net, say = Path(td) / "partial.npz", SmallNet(), []
    full = RF.make_bank(a_s, net, er_s, SmallLock(), Ms, Ws, Gs, torch.device("cpu"), say.append)
    net.left = 45
    try:
        RF.make_bank(a_s, net, er_s, SmallLock(), Ms, Ws, Gs, torch.device("cpu"), say.append, part)
    except KeyboardInterrupt:
        pass
    net.left = 10 ** 9
    again = RF.make_bank(a_s, net, er_s, SmallLock(), Ms, Ws, Gs, torch.device("cpu"), say.append, part)
TR.own_teacher, RF.own_head_spec = _own_teacher, _spec_of
check("a stopped bank goes on where it was: the same targets, bit for bit", any("goes on after 30" in s for s in say) and len(full["y"]) > 31
      and all(np.array_equal(full[k], again[k]) for k in full), f"{len(full['y'])} targets")
ph = RF.pick_phases(4000, [95, 173, 283], 367, np.random.default_rng(0))
near = np.min([np.abs(ph - c) for c in (95, 173, 283)], 0) <= 8
check("about 40 % of the targets are inside a blink", 0.3 < near.mean() < 0.55 and ph.min() >= 0 and ph.max() < 367, f"{near.mean():.2f}")
torch.manual_seed(0)
R = 64
D = build(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=10)
D.set_base(torch.full((3, R, R), 0.5), torch.zeros(32), torch.ones(32))
m = rng.normal(0, 1, (120, 32)).astype(np.float32)
half = (np.arange(R) < R // 2)[None, :, None, None]                          # motion 0 lights the upper half, motion 1 the lower half
y = np.clip(127 + 70 * np.tanh(2 * np.where(half, m[:, 0, None, None, None], m[:, 1, None, None, None])) * np.ones((1, R, R, 3)), 0, 255).astype(np.uint8)
bk = {"m": m, "p": rng.integers(0, 10, 120), "s": np.repeat(np.arange(30), 4), "y": y, "w": np.eye(7)[rng.integers(0, 6, 120)]}
frozen = TR.frozen_state(D)
emb0 = D.blink_emb.weight.detach().clone()
with tempfile.TemporaryDirectory() as td:
    a = types.SimpleNamespace(out=td, lr=3e-3, batch=3, steps=60, eval_every=30, val_frames=12, seed=5)
    args = (bk, torch.ones(1, 1, R, R), torch.full((1, 3, R, R), 0.5), torch.zeros(1, 32), (torch.full((32,), -9.), torch.full((32,), 9.)), torch.device("cpu"))
    msgs = []
    ema, hist = RF.train(a, D, *args, msgs.append)
    check("the held-out error falls", hist[-1][1] < 0.9 * hist[0][1], f"{hist[0][1]:.2f} -> {hist[-1][1]:.2f}")
    TR.assert_frozen(ema, frozen, "refit test")
    check("base frame, input space and blink table are untouched", torch.equal(ema.blink_emb.weight, emb0))
    a.steps = 90
    _, hist2 = RF.train(a, D, *args, msgs.append)
    check("an interrupted run continues where it stopped", "resumed at step 60" in msgs and [h[0] for h in hist2] == [0, 30, 60, 90], [h[0] for h in hist2])
    check("the log tells the held-out error of every emotion", all(set(h[2]) <= set(range(6)) and abs(np.mean(list(h[2].values())) - h[1]) < 1e-6 for h in hist2)
          and "happy" in msgs[0])
# the flow head: the texture of the photo is moved, not redrawn
torch.manual_seed(1)
D = build(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=10)
D.set_base(torch.full((3, R, R), 0.5), torch.zeros(32), torch.ones(32))
pores = torch.nn.functional.avg_pool2d(torch.randn(1, 1, R + 2, R + 2), 3, 1)[0].expand(3, -1, -1) * 0.12
N = add_skin(D, pores, 16)
mt, pt = torch.from_numpy(m[:4]), torch.zeros(4, dtype=torch.long)
check("add_skin: the frames of before", torch.allclose(D(mt, pt), N(mt, pt), atol=2e-6))
far = torch.full((2, 2, 16, 16), 5.0)
smooth = torch.nn.functional.avg_pool2d(torch.rand(2, 3, R + 16, R + 16), 17, 1)
shows = [static_skin(N, smooth + k * pores, far) for k in (0.0, 0.4, 1.0)]
check("static_skin: how much of the texture a network still draws at the old place", np.allclose(shows, [0, 0.4, 1], atol=0.12)
      and static_skin(N, smooth, 0 * far) == 1.0, np.round(shows, 2))
half = add_skin(D, pores, 16, static=0.25)
check("... only that share is taken out", torch.allclose(half(mt, pt), D(mt, pt) + 0.75 * pores, atol=2e-5))
fl = np.repeat(np.stack([3 * np.tanh(m[:, 0]), -2 * np.tanh(m[:, 1])], 1)[:, :, None, None], 16, 2).repeat(16, 3).astype(np.float32)
with torch.no_grad():
    y2 = (0.5 + N.move_skin(torch.from_numpy(fl)) - 0).clamp(0, 1)
N.set_base((0.5 + pores).clamp(0, 1), torch.zeros(32), torch.ones(32))
bk2 = {**bk, "y": (y2 * 255).round().byte().permute(0, 2, 3, 1).numpy(), "f": fl}
with tempfile.TemporaryDirectory() as td:
    a = types.SimpleNamespace(out=td, lr=1e-3, batch=4, steps=60, eval_every=30, val_frames=12, seed=5)
    msgs = []
    e2, h2 = RF.train(a, N, bk2, torch.ones(1, 1, R, R), (0.5 + pores).clamp(0, 1)[None], *args[3:], msgs.append, torch.ones(1, 1, 16, 16))
err = [float(re.search(r"error ([0-9.]+) -> ([0-9.]+) px", msgs[0])[2]), *(float(x.split("flow error ")[1].split(" px")[0]) for x in msgs if "flow error" in x)]
check("the frames' first layers alone give the flow head's input", torch.equal(16.0 * e2.flow(e2.flow_features(mt, pt)), e2(mt, pt, return_flow=True)[1]))
check("the re-fit teaches the flow", err[-1] < 0.7 * float(np.abs(fl).mean()) and h2[-1][1] < 0.9 * h2[0][1], f"flow error {err} px, frames {h2[0][1]:.2f} -> {h2[-1][1]:.2f}")
with tempfile.TemporaryDirectory() as td:
    RF.save_npz(Path(td) / "x.npz", a=np.arange(3))
    check("a bank file is complete or not there", RF.load_npz(Path(td) / "x.npz")["a"].tolist() == [0, 1, 2] and len(list(Path(td).iterdir())) == 1)

# ---- 10. notebook 04 streams a renderer with one face: the project's own until the repo's is locked, never against an explicit path
cell = next("".join(c["source"]) for c in json.loads((ROOT / "notebooks" / "04_stream_fast.ipynb").read_text(encoding="utf-8"))["cells"]
            if 'header("Section A3b' in "".join(c["source"])[:80])
i, j = cell.index("    _own = PROJECT"), cell.index('    CHECK = r"""')
block = textwrap.dedent(cell[i:j])


def chosen(td, repo_lock, own=True, explicit="", have=True, mine=VERSION):
    td = Path(tempfile.mkdtemp(dir=td))
    (td / "emotion_models").mkdir()
    rend = td / "repo file.pt"
    torch.save({"emotion_renderer": {"identity_lock": repo_lock} if repo_lock else {}}, rend)
    if own:
        torch.save({"emotion_renderer": {"identity_lock": {"tool": "refit_identity", "version": mine}}}, td / "emotion_models" / "renderer_emotion_final.pt")

    def psh(cmd, quiet=False, check=True):                                   # the pod runs it with bash; here the same argv without a shell
        r = subprocess.run([sys.executable, *shlex.split(cmd)[1:]], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    ns = {"PROJECT": td, "EMOTION_RENDERER_PATH": explicit, "rend": rend if have else None, "psh": psh, "shlex": shlex, "info": lambda *_: None}
    exec(block, ns)
    return ns["rend"] and Path(ns["rend"]).parent.name == "emotion_models"


with tempfile.TemporaryDirectory() as td:
    v1, v2, v3 = {"tool": "stage B2"}, {"tool": "stage B2", "version": VERSION}, {"tool": "stage B2", "version": VERSION + 1}
    got = [chosen(td, None), chosen(td, v1), chosen(td, v2), chosen(td, v3), chosen(td, None, own=False), chosen(td, None, explicit="x"), chosen(td, None, have=False)]
check("notebook 04: repo renderer without or with the older lock -> the project's; same or newer / no own file / explicit path -> unchanged; offline -> the project's",
      got == [True, True, False, False, False, False, True], got)

# ---- 11. command lines
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    codes = []
    for f in (RF.main, IC.main):
        try:
            f(["--help"])
        except SystemExit as e:
            codes.append(e.code)
check("both tools have a help text", codes == [0, 0])
print(f"\nALL {n_ok} IDENTITY-LOCK CPU CHECKS PASSED")

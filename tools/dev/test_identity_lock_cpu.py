"""CPU tests of the identity lock (2026-12-27: six emotions, one person). No weights, no network, no GPU.

    python tools/dev/test_identity_lock_cpu.py

Two drawn faces stand for "the avatar" and "the other man of the happy clips": other skin, other light, other brows. The tests prove that
a training target keeps the avatar's skin and background, takes the expression (brow movement, creases, mouth, eyelids) and, for happy,
leaves the upper face alone; and that the read-out, the teacher wrapper, the re-fit loop and the gate do what they say.
"""
import contextlib
import io
import json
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
from qwen_avatar.identity_lock import UPPER, IdentityLock, fit_share, upper_of, usable_cpus      # noqa: E402
from student.renderer import build                                   # noqa: E402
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


def draw(skin=AVATAR, brow_dy=0.0, crease=False, mouth=0.0, shut=False, bg=GREY, light=0.0, teeth=(240, 235, 228)):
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
            cv2.circle(im, c(e.mean(0)), 7, (50, 40, 40), -1, cv2.LINE_AA)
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
skin = IC.skin_mask(lock) & (lock.yy > P[41, 1] + 12)              # cheeks and nose: the thick drawn brows really move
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
      IC.look_drift([base], [tint], skin) > 2.5 and IC.look_drift([base], [lock.on_ref_background(tint)], skin) < 0.3,
      f"{IC.look_drift([base], [tint], skin):.1f} -> {IC.look_drift([base], [lock.on_ref_background(tint)], skin):.1f}")

# ---- 3. happy: the other man's brows and creases must not come in, his mouth must
out0 = lock(base, other, UPPER[1])
check("happy (upper = 0): the brows stay the avatar's", abs(brow_y(out0) - brow_y(base)) < 0.2 * (brow_y(other) - brow_y(base)),
      f"{brow_y(base):.0f} -> {brow_y(out0):.0f}")
check("... no foreign crease", abs(dip(out0) - dip(base)) < 0.25 * (dip(other) - dip(base)), f"{dip(base):.0f} -> {dip(out0):.0f}")
check("... but the mouth is the expression's", out0[mb].mean() > base[mb].mean() + 40)
check("only happy is limited to the lower face", UPPER == {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0})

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
four = [(base, other, 1.0, other), (base, other, 0.0, other), (tint.astype(np.uint8), other, 0.4, other), (base, other, 1.0, shut_o)]
nchw = lambda i: torch.from_numpy(np.stack([f[i] for f in four])).permute(0, 3, 1, 2).float()              # noqa: E731
want = np.stack([lock(*f) for f in four])
n_flow, _real_flow = [], lock._flow
lock._flow = lambda p, q: (n_flow.append(1), _real_flow(p, q))[1]
with ThreadPoolExecutor(3) as ex:
    finish = lock.begin(nchw(0), nchw(1), [f[2] for f in four], nchw(3), run=ex.map)
started = len(n_flow)                                                        # the pool has run dry, finish() was not called yet
got = finish().permute(0, 2, 3, 1).numpy()
lock._flow = _real_flow
d4 = [diff(g, w, slice(None)) for g, w in zip(got, want)]
check("batch = one by one: angry, happy, a fade, a blink", max(d4) < 0.1 and np.abs(got - want.astype(np.float32)).max() < 25, np.round(d4, 3))
check("... the flow runs before the targets are asked for", started == 4 == len(n_flow), started)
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

# ---- 6. the read-out motion -> happy share follows a fade smoothly
rng = np.random.default_rng(0)
C = rng.normal(0, 2, (6, 32))
mot = lambda e, n: C[e] + rng.normal(0, 0.5, (n, 32))                        # noqa: E731
M = np.concatenate([mot(e, 200) for e in range(6)])
share = fit_share(M, np.repeat(np.arange(6) == 1, 200))
u = np.array([upper_of(mot(e, 100), share).mean() for e in range(6)])
check("upper is 0 for happy and 1 for the other five", u[1] < 0.02 and np.delete(u, 1).min() > 0.98, np.round(u, 2))
fade = upper_of(np.stack([(1 - t) * C[2] + t * C[1] for t in np.linspace(0, 1, 18)]), share)
check("... and falls monotonically, without a jump, through a fade sad -> happy", (np.diff(fade) <= 1e-9).all() and np.abs(np.diff(fade)).max() < 0.15,
      f"largest step {np.abs(np.diff(fade)).max():.2f}")
check("the read-out can be stored in a pack", isinstance(share["w"], list) and isinstance(share["b"], float))


# ---- 7. IdentityTeacher: the wrapped stage A teacher keeps its interface and shows the locked frames
def stub(face, closed=()):
    t = types.SimpleNamespace(device=torch.device("cpu"), ref=torch.from_numpy(ref).permute(2, 0, 1)[None] / 255.0, blink_len=10,
                              blink_active=list(closed), ref_x=torch.ones(1, 32), tone="kept")
    fr = lambda s: torch.from_numpy(face(s)).permute(2, 0, 1).float() / 255.0                             # noqa: E731
    t.render = lambda m, phase=None: torch.stack([fr(phase is not None and int(phase[i]) % 10 in closed) for i in range(len(m))])
    return t


ang = dict(brow_dy=16, crease=True, mouth=0.8, bg=(200, 210, 220), light=25)
T = TR.IdentityTeacher(stub(lambda s: draw(OTHER, shut=s, **ang), closed=(4,)), stub(lambda s: base), lock, share, workers=3)
m3 = torch.from_numpy(np.stack([C[3], C[1], C[3]])).float()
fr = (T.render(m3, torch.tensor([0, 0, 14])) * 255).round().byte().permute(0, 2, 3, 1).numpy()
check("the wrapper gives everything else of the teacher", T.tone == "kept" and T.blink_len == 10 and torch.equal(T.ref_x, torch.ones(1, 32)))
check("frame 0 (angry) = the lock of base and expression", diff(fr[0], out, slice(None)) < 1.0, f"{diff(fr[0], out, slice(None)):.2f}")
check("frame 1 (happy) keeps the avatar's brows", abs(brow_y(fr[1]) - brow_y(base)) < 3)
check("frame 2 (phase 14 of a table of 10 = shut) shows the blink", diff(fr[2], shut, slice(None)) < 1.0, f"{diff(fr[2], shut, slice(None)):.2f}")
bank = {"seqs": {c: {"m": [torch.from_numpy(mot(e, 40)).float() for e in range(6)], "emo": list(range(6)), "val": [False] * 6} for c in (0, 1, 2)}}
check("bank_share reads the labelled clips of the B2 bank", np.allclose(upper_of(C, TR.bank_share(bank)), [1, 0, 1, 1, 1, 1], atol=0.05))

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

# ---- 9. the re-fit loop on a tiny renderer: learns, keeps the frozen buffers, resumes
G = np.array([(n, t) for n in range(30) for t in range(68) for _ in range(2)])
pk = RF.pick_frames(G, np.random.default_rng(0))
check("13 different frames of each of the 30 emotion changes are picked", len(pk) == 390 == len(set(pk)) and all((G[pk, 0] == n).sum() == 13 for n in range(30)))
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

# ---- 10. notebook 04 streams a renderer with one face: the project's own until the repo's is locked, never against an explicit path
cell = next("".join(c["source"]) for c in json.loads((ROOT / "notebooks" / "04_stream_fast.ipynb").read_text(encoding="utf-8"))["cells"]
            if 'header("Section A3b' in "".join(c["source"])[:80])
i, j = cell.index("    _own = PROJECT"), cell.index('    CHECK = r"""')
block = textwrap.dedent(cell[i:j])


def chosen(td, repo_lock, own=True, explicit="", have=True):
    td = Path(tempfile.mkdtemp(dir=td))
    (td / "emotion_models").mkdir()
    rend = td / "repo file.pt"
    torch.save({"emotion_renderer": {"identity_lock": repo_lock} if repo_lock else {}}, rend)
    if own:
        torch.save({}, td / "emotion_models" / "renderer_emotion_final.pt")

    def psh(cmd, quiet=False, check=True):                                   # the pod runs it with bash; here the same argv without a shell
        r = subprocess.run([sys.executable, *shlex.split(cmd)[1:]], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    ns = {"PROJECT": td, "EMOTION_RENDERER_PATH": explicit, "rend": rend if have else None, "psh": psh, "shlex": shlex, "info": lambda *_: None}
    exec(block, ns)
    return ns["rend"] and Path(ns["rend"]).parent.name == "emotion_models"


with tempfile.TemporaryDirectory() as td:
    got = [chosen(td, None), chosen(td, {"tool": "stage B2"}), chosen(td, None, own=False), chosen(td, None, explicit="x"), chosen(td, None, have=False)]
check("notebook 04: old repo renderer -> the project's; locked one / no own file / explicit path -> unchanged; offline -> the project's",
      got == [True, False, False, False, True], got)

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

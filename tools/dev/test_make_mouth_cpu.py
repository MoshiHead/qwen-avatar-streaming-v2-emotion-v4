"""CPU test of tools/dev/mouth/make_mouth.py (2026-12-28): does it find the edges of the lips in a picture? No helper models, no network, no GPU.

    python tools/dev/test_make_mouth_cpu.py [own_mouth.pt]

The mouth of this avatar is drawn with many motions, so the true place of both inner edges is known. The landmarks are then falsified the way the
real landmark model errs (slits of up to 9 px are called nearly closed, the lower edge of an open mouth is too low), and openings() has to find
the edges again from the colours. Closed lips must stay closed: a gap that is not there would keep the avatar's mouth open. The same for the teeth:
teeth() has to find both rows in the pictures again, and must not take upper teeth that touch the lower lip for lower ones.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "dev" / "mouth"), str(ROOT / "src" / "niloys")]
import make_mouth as mm                                                # noqa: E402
from qwen_avatar.identity_lock import MOUTH, own_mouth                  # noqa: E402
from qwen_avatar.lip_rest import FILE as REST_FILE                      # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))
path = Path(sys.argv[1] if len(sys.argv) > 1 else MOUTH)
photo = cv2.resize(torch.load(path, map_location="cpu", weights_only=True)["photo2"].numpy(), (512, 512), interpolation=cv2.INTER_AREA)
n = own_mouth(photo, path)[0]
X0, Y0, W, H = n.box
cx, hw = n.center.tolist()
line = n.line.numpy()


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if str(detail) else ""), flush=True)
    if not cond:
        raise SystemExit(1)


def material():
    """478 places on the photo; only those of the mouth are used"""
    q, a = np.full((478, 2), [cx, Y0 + 40.0], np.float32), np.linspace(-0.84, 0.84, 9)
    at = lambda v: np.interp(cx + hw * v, np.arange(X0, X0 + W), line)                                                # noqa: E731
    for ids, h in ((mm.UP_OUT, -13), (mm.LOW_OUT, 17), (mm.UP_IN, 0), (mm.LOW_IN, 0)):
        q[ids] = np.stack([cx + hw * a, at(a) + h * np.sqrt(1 - a * a)], 1)
    q[[61, 291, 78, 308]] = [[cx + hw * v, at(v)] for v in (-1, 1, -0.92, 0.92)]
    return q


def landmarks(c, k):
    """where these places are in every picture: the truth"""
    q = torch.from_numpy(material())[None, None].expand(k, 1, -1, -1)
    up, low = ((q + move(c, q))[:, 0].numpy() for move in (n.move_up, n.move_low))
    L = low.copy()
    L[:, mm.UP_OUT + mm.UP_IN + [61, 291, 78, 308]] = up[:, mm.UP_OUT + mm.UP_IN + [61, 291, 78, 308]]
    return L


g = torch.Generator().manual_seed(4)
torch.manual_seed(0)                                                   # the builder learns the colours of lips and inside from the pictures
rest = torch.tensor(json.loads(REST_FILE.read_text(encoding="utf-8"))["rest"]["motion"], dtype=torch.float32)
w = torch.rand(300, 6, generator=g).pow(3)                             # closed lips: resting faces and what lies between them, as in real speech
quiet = w / w.sum(1, keepdim=True) @ rest + n.std * torch.randn(300, 32, generator=g) * 0.12
M = torch.cat([rest, quiet[n.gap(quiet) == 0][:60], n.mean + n.std * torch.randn(900, 32, generator=g) * 0.7])
gap = n.gap(M).numpy()
bins = [(-1, 0.01), (2.5, 5), (5, 9), (9, 14), (14, 22), (22, 40)]
pick = np.concatenate([np.flatnonzero((gap >= a) & (gap < b))[:40] for a, b in bins])
print("pictures:", {f"{a}..{b} px": int(((gap[pick] >= a) & (gap[pick] < b)).sum()) for a, b in bins})
with torch.no_grad():
    c = n.codes(M[pick])
    true = landmarks(c, len(pick))
    rgb, cov = n(M[pick])
back = torch.from_numpy(photo[Y0:Y0 + H, X0:X0 + W].copy()).permute(2, 0, 1).float()
raw = (rgb * 255 + (1 - cov) * back).clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy()
raw = np.stack([cv2.GaussianBlur(z, (0, 0), 0.8) for z in raw])         # the builder's pictures are a network's, softer than the photo by this much

wrong = true.copy()                                                    # what the landmark model would say
size = true[:, mm.LOW_IN, 1] - true[:, mm.UP_IN, 1]
mid = 0.5 * (true[:, mm.LOW_IN, 1] + true[:, mm.UP_IN, 1])
slit = size.max(1) < 9
wrong[:, mm.UP_IN, 1] = np.where(slit[:, None], mid - 0.08 * size, true[:, mm.UP_IN, 1])
wrong[:, mm.LOW_IN, 1] = np.where(slit[:, None], mid + 0.08 * size, true[:, mm.LOW_IN, 1] + mm.LOW_BIAS * size)
d = SimpleNamespace(raw=raw, L=wrong.astype(np.float32), ref=photo, ref_lm=material())
L = mm.openings(d, line)

middle = slice(2, 7)                                                   # the corners are wedges of a few px
found, want = L[:, mm.LOW_IN, 1] - L[:, mm.UP_IN, 1], size
shut = want.max(1) < 0.01
slot = found[shut][:, middle].max(1)                                   # a few pictures may get a hair of an opening: the mouth is fitted to all of them
opened = slot >= 0.8
check("closed lips stay closed", int(shut.sum()) >= 20 and float(opened.mean()) <= 0.25 and float(slot.mean()) < 0.35 and float(slot.max()) < 2.5,
      f"{int(opened.sum())} of {int(shut.sum())} opened, {float(slot.mean()):.2f} px on average, {float(slot.max()):.1f} px at most")
lip = np.abs(0.5 * (L[:, mm.LOW_IN, 1] + L[:, mm.UP_IN, 1]) - mid)[shut][:, middle]
check("... and their line is found where it is", float(lip.mean()) < 0.7, f"{float(lip.mean()):.2f} px")
for a, b in bins[1:]:
    q = (want[:, 4] >= a) & (want[:, 4] < b)
    if q.sum() < 5:
        continue
    e, old = np.abs(found - want)[q][:, middle], np.abs(wrong[:, mm.LOW_IN, 1] - wrong[:, mm.UP_IN, 1] - want)[q][:, middle]
    check(f"lips {a} to {b} px apart: the opening is read from the picture", float(np.median(e)) < 1.2 and float(np.median(e)) < float(np.median(old)),
          f"{int(q.sum())} pictures, error {float(np.median(old)):.1f} px -> {float(np.median(e)):.1f} px")


# ---- the teeth: both rows of this mouth are drawn into mouths that open wide, and have to be found again where they are. Upper teeth that touch
#      the lower lip look like lower ones: pictures without lower teeth must not be taken for some that show them
x = torch.zeros(1, 32, requires_grad=True)                             # the way to an open mouth, and random motions around it
n.gap(n.mean + n.std * x).sum().backward()
x = x.grad[0] / x.grad[0].norm()
M = n.mean + n.std * (0.5 * torch.randn(3000, 32, generator=g) + torch.linspace(0, 8, 3000)[:, None] * x)
gap = n.gap(M)
M = torch.cat([M[(gap >= a) & (gap < a + 6)][:k] for a, k in ((8, 110), (14, 50), (20, 40), (26, 40))])                # hidden ones: small openings
with torch.no_grad():
    c, pics = n.codes(M), []
    L = landmarks(c, len(M))
    for m in M.split(25):
        rgb, cov = n(m)
        pics.append((rgb * 255 + (1 - cov) * back).clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy())
d = SimpleNamespace(rest=np.concatenate(pics), L=L, m=M.numpy(), motion=M, emo=np.zeros(len(M), int))
bite, k = c["bite"][:, :, 0, 0].numpy(), int(round(cx)) - X0           # x, y of the upper row, x, y of the lower one
rows = [np.flatnonzero(n.teeth[r, 3, :, k].numpy() > 0.5) for r in (0, 1)]
ends = np.stack([rows[0][-1] + bite[:, 1], rows[1][0] + bite[:, 3]], 1) + Y0                        # the biting edges in the middle of every picture
shown = (L[:, 14, 1] - ends[:, 1] > 3) & (ends[:, 1] - ends[:, 0] > 3)                               # lower teeth with a dark gap above them
none = ends[:, 1] > L[:, 14, 1] + 1                                                                  # they are behind the lip
tex, shift, ok = mm.teeth(d, n)
got, no = ok[:, 1] & shown, ok[:, 1] & none
check("lower teeth are found where they show", int(shown.sum()) >= 40 and got.sum() >= 0.9 * shown.sum(), f"{int(got.sum())} of {int(shown.sum())} pictures")
check("... and upper teeth are not taken for them", int(none.sum()) >= 5 and no.sum() == 0, f"{int(no.sum())} of {int(none.sum())} pictures without them")


def gaps_of(t, up):
    """how bright a row is along its biting edge, without what changes slowly: the gaps between the teeth, the fingerprint of a row"""
    x = np.flatnonzero(t[3].max(0) > 0.9)
    y = [np.flatnonzero(t[3, :, i] > 0.9)[-1 if up else 0] for i in x]
    p = np.float32([np.mean([mm.LUM @ t[:3, j - s if up else j + s, i] for s in range(1, 8)]) for i, j in zip(x, y)])
    f = np.zeros(t.shape[2], np.float32)
    f[x] = p / mm.blur(p[None], 5).ravel() - 1
    return f, x


def alike(a, b, best=-1.0):
    (p, x), (q, y) = a, b
    for s in range(-3, 4):                                             # where a row begins is the builder's choice
        k = np.intersect1d(x + s, y)
        k = k[np.abs(k - (cx - X0)) < 20]                              # the front teeth: the outer ones hardly show in these pictures
        best = max(best, float(np.corrcoef(p[k - s], q[k])[0, 1]))
    return best


drawn, seen = ([gaps_of(t[r], r == 0) for r in (0, 1)] for t in (n.teeth.numpy(), tex))
for r, name in enumerate(("upper", "lower")):
    e = (shift - bite)[ok[:, r], 2 * r:2 * r + 2]
    e = np.abs(e - np.median(e, 0))                                      # where a row begins is the builder's choice, how it moves is not
    check(f"the {name} teeth are followed", np.median(e) < 0.3 and np.quantile(e, 0.9) < 0.6, f"{np.median(e):.2f} px, 90 % below {np.quantile(e, 0.9):.2f}")
    same, other = alike(seen[r], drawn[r]), alike(seen[1 - r], drawn[r])
    check("... and are the ones that were drawn: their gaps are at the same places", same > 0.65 and same > other + 0.1,
          f"correlation {same:.2f}, with the other row {other:.2f}")
print("\nMOUTH BUILDER CPU TEST PASSED")

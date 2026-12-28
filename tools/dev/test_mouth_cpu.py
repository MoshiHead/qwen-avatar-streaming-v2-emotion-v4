"""CPU tests of the photo's own mouth, head outline and 1024 px frames (2026-12-28). No weights, no network, no GPU.

    python tools/dev/test_mouth_cpu.py

student/mouth.py (lips and teeth that move instead of being drawn), student/renderer.py (`mouth`, `still`, `hd`), qwen_avatar/head_outline.py
and the two files that belong to this avatar: own_mouth.pt and lip_rest.json. The last part proves what the user sees when nobody speaks: in the
resting face of every emotion, and on the way from any of them to any other, the lips touch along the whole line.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "dev"), str(ROOT / "src" / "niloys")]
from qwen_avatar.head_outline import HeadOutline                       # noqa: E402
from qwen_avatar.identity_lock import MOUTH, IdentityLock, own_mouth    # noqa: E402
from qwen_avatar.lip_rest import FILE as REST_FILE                      # noqa: E402
from student.mouth import Mouth                                        # noqa: E402
from student.renderer import add_hd, add_mouth, add_skin, build, packed  # noqa: E402
from synth_face import template                                       # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))
n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if str(detail) else ""), flush=True)
    if not cond:
        raise SystemExit(1)
    n_ok += 1


class Started(TorchDispatchMode):
    """Counts the operations that a GPU would have to start (a view is none)."""
    VIEWS = {"view", "_unsafe_view", "reshape", "expand", "slice", "select", "permute", "transpose", "unsqueeze", "squeeze", "split", "unbind", "alias", "detach", "as_strided"}
    n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += func._schema.name.split("::")[-1] not in self.VIEWS
        return func(*args, **(kwargs or {}))


# ---- 1. a mouth from a drawn photo: skin, a dark lip line at y = 344, a red lower lip
torch.manual_seed(0)
rng = np.random.default_rng(0)
X0, Y0, W, H = Mouth().box
LINE = 344.0
yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)


def photo(k=1):
    """[512 k, 512 k, 3] 0..1"""
    s = (np.arange(512 * k) + 0.5) / k - 0.5
    y, x = np.meshgrid(s, s, indexing="ij")
    a, d = np.abs(x - 259.5) / 51.5, y - LINE
    z = np.full((512 * k, 512 * k, 3), (0.78, 0.60, 0.52))
    low = np.clip(1.5 * (14 * np.sqrt(np.clip(1 - a * a, 0, 1)) - d) / 3, 0, 1) * (d > 0) * (a < 1)
    z = z * (1 - low[..., None]) + np.array([0.80, 0.42, 0.40]) * low[..., None]
    z *= (1 - 0.75 * np.exp(-((d + 0.5) / 1.2) ** 2) * (a < 1.0))[..., None]
    return (z + 0.03 * np.sin(0.9 * x)[..., None] * low[..., None]).astype(np.float32)


P1, P2 = photo(), photo(2)
win = lambda z, k: torch.from_numpy(z[k * Y0:k * (Y0 + H), k * X0:k * (X0 + W)].transpose(2, 0, 1).copy())              # noqa: E731


def toy_mouth():
    m = Mouth(hd=True)
    m.line.fill_(LINE)
    for s, k, p in (("", 1, P1), ("2", 2, P2)):
        getattr(m, "lips" + s).copy_(win(p, k))
        flat = p.copy()
        flat[int(k * (LINE - 6)):int(k * (LINE + 1))] = (0.62, 0.36, 0.33)
        getattr(m, "parted" + s).copy_(torch.stack([win(flat, k)] * 2))
        y, x = np.meshgrid((np.arange(H * k) + 0.5) / k - 0.5 + Y0, (np.arange(W * k) + 0.5) / k - 0.5 + X0, indexing="ij")
        q = np.clip((np.hypot((x - 259.5) / 58, (y - LINE - 5) / 24) - 1) / 0.18, 0, 1)
        getattr(m, "cover" + s).copy_(torch.from_numpy((1 - q * q * (3 - 2 * q)).astype(np.float32))[None])
        t = np.zeros((2, 4, H * k, W * k), np.float32)
        t[:, :3] = 0.9
        t[0, 3] = (np.abs(x - 259.5) < 36) & (y > LINE - 8) & (y < LINE + 4)
        t[1, 3] = (np.abs(x - 259.5) < 30) & (y > LINE + 9) & (y < LINE + 20)
        getattr(m, "teeth" + s).copy_(torch.from_numpy(t))
    return m


m = toy_mouth()


def say(m, **codes):
    """The mouth always answers with these codes (px or factors), whatever the motion."""
    k = 0
    with torch.no_grad():
        m.net[-1].weight.zero_()
        for name, (a, b, n) in m.GROUPS.items():
            v = torch.as_tensor(codes.get(name, -1.0 if name == "open" else 0.0), dtype=torch.float32) / m.SCALE[name]
            m.net[-1].bias[k:k + a * b * n] = v.expand(a, b, n).reshape(-1) if v.ndim else v
            k += a * b * n
    return m


x1 = torch.zeros(1, 32)
with torch.no_grad():
    rgb, cov = say(m)(x1)
    check("lips closed, nothing moved: the photo itself", float((rgb - m.lips * cov).abs().max()) < 1e-5 and float(m.gap(x1)) == 0.0, f"{255 * float((rgb - m.lips * cov).abs().max()):.4f} of 255")
    rgb2, cov2 = m(x1, fine=2)
    check("... also at 1024 px", rgb2.shape == (1, 3, 2 * H, 2 * W) and float((rgb2 - m.lips2 * cov2).abs().max()) < 1e-5)

    # whatever the network says, an opening is never negative and closed lips meet in the photo's own line
    gap = [float(say(m, open=v).gap(x1)) for v in (-30.0, -0.01, 0.0, 6.0)]
    check("an opening is never negative", gap[:3] == [0, 0, 0] and 5.0 < gap[3] < 6.5, gap)
    c = say(m, up=torch.tensor([3.0, -5.0]).view(2, 1, 1), open=-4.0)(x1, parts=True)
    row = c[2]["wi"][0, 20:60, 70:122]
    check("closed lips moved by (3, -5) px: no gap, nothing of the inside is seen", float(row.max()) == 0.0)
    moved = c[0] / c[1].clamp_min(1e-3)
    want = m.lips[:, 15:60, 30:160]
    check("... and the lip line stands 3 px further right and 5 px higher, as sharp as before", float((moved[0, :, 10:55, 33:163] - want)[:, 5:-5, 40:-40].abs().max()) < 0.02,
          f"{float((moved[0, :, 10:55, 33:163] - want)[:, 5:-5, 40:-40].abs().max()):.4f}")

    # one light on touching lips: no bright thread between them
    y0 = int(LINE) - Y0
    n = say(m, light_up=0.4, light_low=-0.3)
    lit, plain = n(x1)[0][0, 0, :, 95], m.lips[0, :, 95]
    f = (lit / plain)[y0 - 6:y0 + 8]
    check("two lights on closed lips: one change from one to the other across the line, never brighter than the brighter one",
          float(f.max()) < 1.41 and bool((f.diff() <= 1e-4).all()) and abs(float(f[-1]) - 0.7) < 0.02, [round(float(v), 2) for v in f])
    parted = say(m, light_up=0.4, light_low=-0.3, open=8.0)(x1, parts=True)
    below = m.side(parted[2]["ql"])[1][0, :, 95]
    ratio, solid = parted[0][0, 0, :, 95] / m._tex(m.parted[1], parted[2]["ql"])[0, 0, :, 95], parted[2]["wl"][0, :, 95] > 0.99
    k, r = solid & (below > 5) & (below < 11), ratio[solid & (below < 3)]
    check("... lips that are apart each keep their own", int(k.sum()) >= 4 and float((ratio[k] - 0.7).abs().max()) < 0.03, ratio[k].numpy().round(2))
    check("... and get a little darker towards the inside of the mouth, so they look round and not cut out", len(r) >= 2 and bool((r.diff() > 0).all()) and 0.55 < float(r[0]) < 0.67,
          r.numpy().round(2))
    grey = toy_mouth()
    for v in (grey.lips, grey.parted):
        v.fill_(0.5)
    rgb, cov, z = say(grey, open=10.0)(x1, parts=True)
    k = (grey.side(z["qu"])[0].abs() > 0.95)[0] & (cov[0, 0] > 0.5)
    check("... but only where the mouth is open: no line runs on from its corners", int(k.sum()) > 200 and float((rgb / cov.clamp_min(1e-3) - 0.5)[0][:, k].abs().max()) < 0.02,
          f"{255 * float((rgb / cov.clamp_min(1e-3) - 0.5)[0][:, k].abs().max()):.1f} of 255 on {int(k.sum())} pixels")

    # lips that part only in the middle still touch at the sides. The dark line used to be missing next to the opening and to begin again further
    # out with a hard edge, like a box of teeth between two dashes
    mid = torch.tensor([-8.0, -8, 3, 7, 9, 10, 9, 7, 3, -8, -8])
    toy = say(toy_mouth(), open=mid.view(1, 1, 11))
    rgb, cov = toy(x1)
    x = torch.arange(W) + X0 - 259.5
    a, line = x / 51.5, lambda p: p[0, 0, y0 - 5:y0 + 4].amin(0)                                     # the darkest pixel of every column
    end = float(a[toy.opening(toy.codes(x1), a[None, None])[0, 0] > 0].max())
    got, shut = line(rgb / cov.clamp_min(1e-3)), line(toy.lips[None])
    gone = ((got - shut) / (0.6 - shut)).clamp(0, 1)                                                 # 0: as dark as closed lips, 1: no line
    right, step = (a > end) & (a < 0.97), got[(a > end + 0.03) & (a < 0.97)].diff().abs().max()
    check("open only in the middle: beside the opening the dark line of closed lips runs on to the corner",
          0.6 < end < 0.75 and int(right.sum()) > 10 and float(shut[right].max()) < 0.3 and float(gone[right].sum()) < 2.5,
          f"open to {end:.2f}, the line is missing on {float(gone[right].sum()):.1f} of {int(right.sum())} px")
    check("... and begins there without an edge", float(step) < 0.07, f"at most {255 * float(step):.0f} of 255 from pixel to pixel")

    # beyond the corners there is only skin. Each layer used to keep its own light there while the mouth was open: a hard edge longer than the mouth
    c, d, away = say(m, light_up=0.4, light_low=-0.3).codes(x1), torch.arange(-20.0, 21.0)[None, :, None], torch.zeros(1, 41, 1)
    a_, b_ = ([m.light(c, torch.full_like(d, v), d, away, up)[0, 0, :, 0] for up in (True, False)] for v in (1.08, 0.5))
    check("beyond the corners of an open mouth both layers have one light without an edge, inside each its own",
          torch.equal(*a_) and float(a_[0].diff().abs().max()) < 0.12 and abs(float(a_[0][0] - 1.4)) < 0.01 and abs(float(a_[0][-1] - 0.7)) < 0.01
          and float((b_[0] - 1.4).abs().max()) < 1e-3 and float((b_[1] - 0.7).abs().max()) < 1e-3, f"largest step {float(a_[0].diff().abs().max()):.3f} per px")

    # a squeezed lip: one picture pixel covers several of the texture; without their mean the pores would turn into dark hairs
    q = m.grid(1, 2)
    mid = torch.tensor([259.5, LINE])
    tight = (q - mid) * torch.tensor([1 / 0.5, 1.0]) + mid
    lines = torch.sin(torch.arange(2 * W) * 2.2).expand(1, 3, 2 * H, -1) * 0.1 + 0.5
    plain, seen = (f(lines, tight)[..., 60:-60].std() for f in (m._tex, m._lip))
    check("lip lines keep every detail at rest and get calmer where the lips are squeezed", torch.equal(m._lip(m.lips2, q), m._tex(m.lips2, q)) and float(seen) < 0.7 * float(plain),
          f"contrast at half the width {float(plain):.3f} -> {float(seen):.3f}")

    # open: teeth between the lips, sharp
    o = say(m, open=12.0, glow=0.0)
    rgb, cov, z = o(x1, parts=True)
    col, wi = (rgb / cov.clamp_min(1e-3))[0, :, :, 95], z["wi"][0, :, 95]
    check("open by 12 px: teeth and the dark inside are between the lips", 8 < float(wi.sum()) < 14 and float(col[:, wi > 0.99].max()) > 0.6 and float(col[:, wi > 0.99].min()) < 0.2,
          f"{float(wi.sum()):.1f} px, brightness {float(col[:, wi > 0.99].min()):.2f} .. {float(col[:, wi > 0.99].max()):.2f}")
    a, b = o(x1)[0], o(x1, fine=2)[0]
    down = torch.nn.functional.avg_pool2d(b, 2)
    check("1024 px shows the same mouth as 512 px", float((down - a).abs().mean()) < 0.006, f"{255 * float((down - a).abs().mean()):.2f} of 255")

h = toy_mouth()
h.half()
check("half precision does not touch it: the lips would tremble", all(v.dtype == torch.float32 for v in h.state_dict().values()) and h.to(torch.float64).line.dtype == torch.float32)
t = toy_mouth()
t(torch.randn(3, 32))[0].square().mean().backward()
check("it can be trained: every layer of its network gets a gradient", all(p.grad is not None and float(p.grad.abs().sum()) > 0 for k, p in t.named_parameters() if k.startswith("net.4")))

# ---- 2. the renderer with the photo's own parts
FACE = template() * 1.25 + np.array([256, 235])
LM = (FACE / 512).astype(np.float32)
ref = np.full((512, 512, 3), 232, np.uint8)
cv2.ellipse(ref, (256, 262), (150, 205), 0, 0, 360, (196, 160, 140), -1, cv2.LINE_AA)
ref = np.clip(ref + cv2.GaussianBlur(rng.normal(0, 14, (512, 512, 1)).astype(np.float32), (0, 0), 1.2)[..., None] * (cv2.GaussianBlur((ref[..., :1] < 230).astype(np.float32), (0, 0), 2)[..., None] > 0.9), 0, 255).astype(np.uint8)
lock = IdentityLock(ref, LM)
photo2 = cv2.resize(ref, (1024, 1024), interpolation=cv2.INTER_LINEAR)
own = toy_mouth()
own.lips.copy_(win(ref.astype(np.float32) / 255, 1))
own.lips2.copy_(win(photo2.astype(np.float32) / 255, 2))
own.requires_grad_(False)
torch.manual_seed(1)
D = build(motion_dim=32, res=512, out_res=512, base_ch=8, start=8, widths=(8, 8, 8, 8, 8, 8, 8), blink_len=10, detail_widths=(8, 8, 8, 8), detail_from=32)
torch.nn.init.normal_(D.to_rgb.weight, std=0.3)
torch.nn.init.normal_(D.detail_rgb.weight, std=0.1)
D.set_base(torch.from_numpy(ref).permute(2, 0, 1) / 255.0, torch.zeros(32), torch.ones(32))
D = add_skin(D, torch.from_numpy(lock.skin / 255.0).permute(2, 0, 1), 64).eval()
torch.nn.init.normal_(D.flow[-1].weight, std=0.02)
mo, ph = torch.randn(3, 32), torch.tensor([0, 3, 7])
with torch.no_grad():
    before = D(mo, ph)
    N = lock.onto(D, own)
    say(N.mouth, open=9.0)
    got = N(mo, ph)
    out = torch.from_numpy(lock.still[..., 0] == 0)
    want = torch.from_numpy(ref).permute(2, 0, 1) / 255.0
    check("outside of the head and on its outline the photo is shown, whatever the network draws",
          float((before - want).abs()[:, :, out].max()) > 0.05 and float((got - want).abs()[:, :, out].max()) == 0.0)
    deep = torch.from_numpy(lock.still[..., 0] == 1).clone()
    deep[Y0:Y0 + H, X0:X0 + W] = False
    check("... inside, around the mouth's window, the frames are the network's", float((got - before).abs()[:, :, deep].max()) < 1e-6)
    rgb, cov = N.mouth(mo)
    s = got[:, :, Y0:Y0 + H, X0:X0 + W]
    k = cov > 0.99999
    check("the mouth is the mouth part's alone", int(k.sum()) > 10000 and float((s - rgb).abs()[k.expand(-1, 3, -1, -1)].max()) < 2e-4, f"{int(k.sum())} pixels")
    put = N.put_mouth(torch.full((3, 3, 512, 512), 0.25), mo, solid=True)[:, :, Y0:Y0 + H, X0:X0 + W]
    check("training targets get it only where nothing else is seen", bool((put[(cov < 0.97).expand(-1, 3, -1, -1)] == 0.25).all()) and float((put - rgb).abs()[(cov > 0.9999).expand(-1, 3, -1, -1)].max()) < 2e-4)

    M2 = lock.with_hd(N, say(own, open=9.0), photo2)
    check("with the 1024 px textures the 512 px frames stay as they were, bit for bit", torch.equal(M2(mo, ph), got) and M2.size == 512)
    big = M2.set_size(1024)(mo, ph)
    small = torch.nn.functional.avg_pool2d(big, 2)
    check("1024 px frames show the same picture", big.shape == (3, 3, 1024, 1024) and float((small - got).abs().mean()) < 0.012, f"{255 * float((small - got).abs().mean()):.2f} of 255")
    o2 = torch.from_numpy(cv2.resize(lock.still[..., 0], (1024, 1024), interpolation=cv2.INTER_LINEAR) == 0)
    w2 = torch.from_numpy(photo2).permute(2, 0, 1) / 255.0
    check("... and outside of the head the 1024 px photo", float((big - w2).abs()[:, :, o2].max()) < 1e-6)
    try:
        N.set_size(1024)
        ok = False
    except ValueError as e:
        ok = "1024" in str(e)
    check("a renderer without these textures says that it has only 512 px frames", ok)

    # files
    sd = packed(M2)
    L = build(**json.loads(json.dumps({k: v for k, v in vars(M2.cfg).items()})))
    L.load_state_dict(sd)
    L.eval()
    # (this photo's random texture is rounded to half precision here; the avatar's own is stored that way from the start, see part 4)
    off = [float((L.set_size(n)(mo, ph) - M2.set_size(n)(mo, ph)).abs().max()) for n in (512, 1024)]
    check("a saved file is loaded with cfg + weights alone and draws the same", max(off) < 0.003 and sd["photo2"].dtype == torch.float16
          and L.photo2.dtype == torch.float32, f"{255 * off[0]:.2f}, {255 * off[1]:.2f} of 255 at the worst pixel")
    size = sum(v.numel() * v.element_size() for v in sd.values()) / sum(v.numel() * v.element_size() for v in M2.state_dict().values())
    check("... its large textures take half the room", size < 0.7, f"{100 * size:.0f} %")
    half = L.half().set_size(1024)(mo.half(), ph).float()
    check("half precision (live on a GPU) draws the same picture", float((half - big).abs().mean()) < 0.004, f"{255 * float((half - big).abs().mean()):.2f} of 255")

g = lock.onto(D, own)
g.train()
y = g(mo, ph)
y.square().mean().backward()
check("training reaches the network and leaves the photo's own parts alone", g.to_rgb.weight.grad is not None and all(p.grad is None for p in g.mouth.parameters())
      and all(not p.requires_grad for p in g.mouth.parameters()))
with torch.no_grad():
    z = add_hd(add_mouth(D, own, torch.from_numpy(lock.still).permute(2, 0, 1), want), own, w2, torch.zeros(3, 1024, 1024))
    check("the building blocks alone give the same renderer", torch.equal(z(mo, ph)[:, :, out], want[:, out].expand(3, -1, -1)) and z.cfg.hd and tuple(z.cfg.mouth) == own.box)

# ---- 3. the head outline: measured and locked
O = HeadOutline(ref)


def shifted(dx=0.0, dy=0.0, scale=1.0):
    A = np.float32([[scale, 0, 256 * (1 - scale) + dx], [0, scale, 262 * (1 - scale) + dy]])
    return cv2.warpAffine(ref, A, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


s0, s1 = O.summary(O.displacement(ref)), O.summary(O.displacement(shifted(-5.8, 1.0, 1.006)))
check("a head that stands 5.8 px further left and is 0.6 % bigger is measured as such", abs(s1["right"] + 5.8) < 0.3 and abs(s1["down"] - 1.0) < 0.3
      and abs(s1["bigger_pct"] - 0.6) < 0.25 and s0["max_px"] < 0.05, {k: round(v, 2) for k, v in s1.items()})
for args in ((-5.8, 1.0, 1.006), (3.0, -4.0, 0.98), (0.0, 6.0, 1.02)):
    s = O.summary(O.displacement(O.closed(O.lock(shifted(*args)))))
    check(f"... and brought back onto the photo's: {args}", s["max_px"] < 0.6 and abs(s["right"]) < 0.1 and abs(s["bigger_pct"]) < 0.05, {k: round(v, 2) for k, v in s.items()})

# ---- 4. this avatar's own files: the lips really touch when nobody speaks
if not Path(MOUTH).is_file():
    raise SystemExit("FAIL own_mouth.pt is not in the repository")
z = torch.load(MOUTH, map_location="cpu", weights_only=True)
p2 = z["photo2"].numpy()
p1 = cv2.resize(p2, (512, 512), interpolation=cv2.INTER_AREA)
mine = own_mouth(p1)
check("own_mouth.pt is found for this avatar's photo and refused for another one", mine is not None and own_mouth(ref) is None and mine[1].shape == (1024, 1024, 3))
q = mine[0]
check("... and its lips and teeth come out of a renderer file exactly as they are", all(torch.equal(v, v.half().float()) for k, v in q.state_dict().items()
                                                                                    if k.startswith(("lips", "parted", "cover", "teeth"))))
R = torch.tensor(json.loads(REST_FILE.read_text(encoding="utf-8"))["rest"]["motion"], dtype=torch.float32)
g0 = q.gap(R, 81)
check("the resting faces of all six emotions: the lips touch along the whole line", R.shape == (6, 32) and float(g0.max()) == 0.0, [round(float(v), 3) for v in g0])
w = torch.rand(4000, 6, generator=torch.Generator().manual_seed(1)).pow(4)
g1 = q.gap(w / w.sum(1, keepdim=True) @ R, 41)
check("... and on the way from any of them to any other", float(g1.max()) == 0.0, f"{int((g1 > 0).sum())} of 4000 open")
with torch.no_grad():
    c = q.codes(R)
    a = torch.linspace(-0.97, 0.97, 41)[None, None].expand(6, 1, -1)
    raw = q._at(c["open"], a, torch.zeros_like(a))[:, 0, 0]
    check("... with something to spare, so half a pixel of noise does not open them", float(raw.max()) < -0.5, f"at least {-float(raw.max()):.1f} px")

    # speed. A GPU needs 10 to 20 us to start an operation, however few pixels it has: two lips in one batch start half as many
    M = torch.cat([R, q.mean + q.std * torch.randn(6, 32, generator=torch.Generator().manual_seed(2))])
    c = q.codes(M)
    both = q.pull(q.move_both, c, layers=2)
    off = max(float((both[:12] - q.pull(q.move_up, c)).abs().max()), float((both[12:] - q.pull(q.move_low, c)).abs().max()))
    check("both lips in one batch (live) are where each of them is alone (tools/dev/mouth)", off < 1e-3, f"{off:.1e} px")
    with Started() as s:
        q(M[:2], fine=2)
    check("... and a step of the mouth starts no more operations than now", s.n < 540, s.n)
    pics = [q(R, fine=k) for k in (1, 2)]
    lum = [(p[0] / p[1].clamp_min(0.05)).mul(torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1) for p in pics]
check("... drawn without any colour outside 0..1 on the lips", all(float(p[0][(p[1] > 0.99).expand(-1, 3, -1, -1)].min()) > -0.02 and float(p[0].max()) < 1.05 for p in pics))
seam = []
for e in range(6):                                                     # no bright thread: the lip line is darker than both lips
    for x in range(75, 118, 6):
        u = lum[1][e, :, 2 * x]
        i = int(torch.where(pics[1][1][e, 0, :, 2 * x] > 0.9, u, torch.ones(()))[60:130].argmin()) + 60
        seam.append(float(u[i] - torch.minimum(u[i - 14:i - 5].mean(), u[i + 5:i + 14].mean())))
check("the closed line is darker than the lips above and below it, in every resting face", max(seam) < -0.02, f"{255 * max(seam):.0f} of 255 at the faintest place")
print(f"\nALL {n_ok} MOUTH AND OUTLINE CPU CHECKS PASSED")

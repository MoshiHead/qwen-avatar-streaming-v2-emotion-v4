"""The mouth of the live renderer: the photo's own lips and one set of teeth, moved by the motion.

Why (2026-12-28). The renderer's network drew lips, teeth and the inside of the mouth again in every frame, from 8 to 24 channels at 512 px.
The same motion never shows exactly the same teeth in the training pictures, so what it learned is their average: soft lip edges, a grey
grid instead of teeth. Closed lips lost the lines the photo has, and a pose "with closed lips" kept a slit or a pinched mouth, because
nothing in the network knows that two lips touch.

But a mouth is not a new picture 25 times a second. It is a few things that MOVE:

    upper lip   the photo's pixels above its lip line, moved by a smooth field
    lower lip   the photo's pixels below its lip line, moved by the same field at the line + an opening that is never negative
    teeth       two fixed rows: the upper one belongs to the skull, the lower one goes with the jaw
    inside      the dark red-browns between the lips

A small network turns the motion into these fields and into the light on them. The textures are as sharp as the photo in every frame. With
an opening of 0 both lips use the same field, so they meet in the photo's own lip line: no gap and no overlap, whatever the network says.

The fields follow the mouth shapes of 2533 frames of this avatar (478 landmarks each, error 0.3 to 0.5 px), so the lip sync is the motion
model's as before. All positions are pixels of a 512 px frame; the textures may be finer, `fine` = 2 draws the window at 1024 px.
Always float32: half precision knows a position on a 512 px frame only to a quarter pixel, and the lips would tremble.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BOX = (164, 304, 192, 128)            # x, y, width, height of the window in the 512 px frame
REACH = 1.8                           # the fields end this many half mouth widths from the middle
UP_STEP, LOW_STEP = 13.0, 19.0        # px between the rows of the lip fields, from the lip line outwards
JOINED = 0.92                         # the lips are one piece from here to the outer corner (at 1), however wide the mouth is open


def _ease(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Mouth(nn.Module):
    # name = (channels, rows, columns across the mouth) of what the network predicts, and the size of one unit of it
    GROUPS = dict(up=(2, 3, 13), low=(2, 2, 13), slip=(1, 1, 9), open=(1, 1, 11), light_up=(3, 3, 9), light_low=(3, 4, 9),
                  inside=(1, 4, 7), glow=(2, 3, 7), bite=(4, 1, 1))
    SCALE = dict(up=8.0, low=8.0, slip=4.0, open=16.0, light_up=0.2, light_low=0.2, inside=0.2, glow=0.4, bite=4.0)

    leak = 0.0                        # training of the shape only: closed lips can still open

    def __init__(self, motion_dim: int = 32, hidden: int = 256, box=BOX, hd: bool = False):
        super().__init__()
        self.box, self.hd = tuple(int(v) for v in box), bool(hd)
        _, _, w, h = self.box
        self.net = nn.Sequential(nn.Linear(motion_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, sum(a * b * c for a, b, c in self.GROUPS.values())))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        k = 0
        for name, (a, b, n) in self.GROUPS.items():                         # starts a little open: a closed mouth has no gradient to open it
            if name == "open":
                self.net[-1].bias.data[k:k + a * b * n] = 0.2
            k += a * b * n
        self.shade = nn.Parameter(torch.tensor([0.5, 4.0, 0.25, 3.0]))     # shadow of the upper / lower lip on the teeth: depth, px
        self.register_buffer("mean", torch.zeros(motion_dim))
        self.register_buffer("std", torch.ones(motion_dim))
        self.register_buffer("center", torch.tensor([259.5, 51.5]))        # x of the middle of the mouth, half its width
        self.register_buffer("line", torch.zeros(w))                        # y of the photo's lip line (where the lower lip begins)
        for s, k in (("", 1), ("2", 2))[:1 + self.hd]:
            self.register_buffer("lips" + s, torch.zeros(3, k * h, k * w))          # the photo
            self.register_buffer("parted" + s, torch.zeros(2, 3, k * h, k * w))     # upper / lower lip without the shadow between closed lips
            self.register_buffer("cover" + s, torch.zeros(1, k * h, k * w))         # 1 on the lips, fading out on the skin around them
            self.register_buffer("teeth" + s, torch.zeros(2, 4, k * h, k * w))      # upper, lower row: colour + how solid
        self._constants()

    def _constants(self):
        """What does not depend on the motion. Made once and moved to the GPU with the mouth, but no part of a saved file."""
        x0, y0, w, h = self.box
        keep = lambda name, v: self.register_buffer(name, v, persistent=False)          # noqa: E731

        def places(x, y):
            y, x = torch.meshgrid(y, x, indexing="ij")
            return torch.stack([x, y], -1)[None]
        at = lambda a, k, fine: a + (torch.arange(k * fine, dtype=torch.float32) + 0.5) / fine - 0.5                          # noqa: E731
        keep("corner", torch.tensor([float(x0), float(y0)]))
        keep("per_box", torch.tensor([2.0 / w, 2.0 / h]))
        for fine in (1, 2):                                                 # every pixel of a picture at 512 and at 1024 px
            keep(f"place{fine}", places(at(x0, w, fine), at(y0, h, fine)))
        knots = lambda a, k: torch.arange(a - 16, a + k + 17, 2, dtype=torch.float32)                                         # noqa: E731
        keep("knots", places(knots(x0, w), knots(y0, h)))                   # the table of pull(): a point every 2 px, 16 px more on every side
        keep("first", self.knots[0, 0, 0].clone())
        keep("per_px", 2.0 / (torch.tensor([self.knots.shape[2] - 1, self.knots.shape[1] - 1]) * 2.0))
        keep("start", self.place1[:, ::2, ::2] + 0.5)
        a = torch.linspace(-REACH, REACH, 145)                              # the places of around(), and the same a little further inside
        keep("ring", torch.stack([a, (0.82 * a).clamp(-0.8, 0.8)])[None])
        keep("outer", _ease((a.abs() - 0.7) / 0.2))
        k = (1.0 - torch.arange(-8, 9).abs() * (2.0 * REACH / 144) / 0.15).clamp_min(0.0)
        keep("mean_of", (k / k.sum())[None, None])
        keep("lip", torch.tensor([[1.0, 0.8, 0.12], [0.0, 1.5, 0.22]]))     # upper, lower: is it the upper one, px until it looks half parted, dark rim

    def _apply(self, fn, recurse=True):
        """.to(device) moves the mouth, .half() does not change it."""
        def keep(t):
            r = fn(t)
            return t.to(r.device) if t.is_floating_point() and r.dtype != t.dtype else r
        return super()._apply(keep, recurse)

    # -- sampling -----------------------------------------------------------------------------------------------------------------
    def _tex(self, tex, q, mode="bicubic"):
        """The texture (of any size) at the places q [B,H,W,2]."""
        return F.grid_sample(tex.expand(len(q), -1, -1, -1), (q - self.corner + 0.5) * self.per_box - 1.0, mode=mode, padding_mode="border", align_corners=False)

    @staticmethod
    def _at(ctrl, u, v):
        """ctrl [B,C,ny,nx], u, v [B,H,W] in -1..1 -> [B,C,H,W], smooth."""
        if ctrl.shape[2] == 1:
            ctrl = ctrl.expand(-1, -1, 2, -1)
        return F.grid_sample(ctrl, torch.stack([u, v], -1), mode="bicubic", padding_mode="border", align_corners=True)

    def side(self, q):
        """-> a (material place across the mouth, corners at -1 and 1), depth (px below the lip line)."""
        x0, _, w, _ = self.box
        g = (q[..., 0] - x0 + 0.5) * (2.0 / w) - 1.0
        line = F.grid_sample(self.line.view(1, 1, 1, -1).expand(len(q), 1, 2, -1), torch.stack([g, torch.zeros_like(g)], -1), mode="bilinear",
                             padding_mode="border", align_corners=False)[:, 0]
        return (q[..., 0] - self.center[0]) / self.center[1], q[..., 1] - line

    # -- geometry -----------------------------------------------------------------------------------------------------------------
    def codes(self, motion):
        c, out, k = self.net((motion.float() - self.mean) / self.std), {}, 0
        for name, (a, b, n) in self.GROUPS.items():
            out[name] = c[:, k:k + a * b * n].view(-1, a, b, n) * self.SCALE[name]
            k += a * b * n
        return out

    def opening(self, c, a):
        """px between the lips at the material place a: never negative, 0 from the inner corners on. They are wedges: with a rounder end the
        opening would rise by many px within one, and `pull` could not find the place of a pixel there."""
        win = (1.0 - (a / JOINED) ** 2).clamp_min(0.0)
        o = self._at(c["open"], a, torch.zeros_like(a))[:, 0]
        return (F.leaky_relu(o, self.leak) if self.leak else F.relu(o)) * win

    def around(self, c):
        """[B,1,2,145] How far the lips are apart (px) around each of 145 places from -REACH to REACH: this decides how a lip LOOKS, parted or
        closed with the dark line. The mean over some px, because the two looks must not change with a hard edge where an opening ends. The outer
        corners look like the lips next to them: the dark line of the closed mouth would make an open one look slit further than it is."""
        o = self.opening(c, self.ring.expand(len(c["open"]), -1, -1))
        o = torch.lerp(o[:, :1], o[:, 1:], self.outer)
        return F.conv1d(F.pad(o, (8, 8), mode="replicate"), self.mean_of)[:, :, None].expand(-1, -1, 2, -1)

    def gap(self, motion, n: int = 41):
        """[B] the widest opening between the lips in px (0 = they touch along the whole line)."""
        c = self.codes(motion)
        a = torch.linspace(-JOINED, JOINED, n, device=motion.device)[None, None].expand(len(motion), 1, -1)
        return self.opening(c, a).amax((1, 2))

    def _upper(self, c, a, d):
        return self._at(c["up"], a / REACH, (-d / UP_STEP - 1.0).clamp(-1.0, 1.0))

    def _lower(self, c, a, d):
        up = self._at(c["up"], a / REACH, -torch.ones_like(a))
        low = self._at(torch.cat([torch.zeros_like(c["low"][:, :, :1]), c["low"]], 2), a / REACH, (d / LOW_STEP - 1.0).clamp(-1.0, 1.0))
        o = self.opening(c, a)
        slip = self._at(c["slip"], a.clamp(-1, 1), torch.zeros_like(a))[:, 0] * o.clamp_min(0.0) / (o.clamp_min(0.0) + 6.0)
        return up + low + torch.stack([slip, o], 1)

    def move_up(self, c, q):
        return self._upper(c, *self.side(q)).permute(0, 2, 3, 1)

    def move_low(self, c, q):
        return self._lower(c, *self.side(q)).permute(0, 2, 3, 1)

    def move_both(self, c, q):
        """q [2 B,H,W,2]: move_up of the first half, move_low of the second."""
        n, (a, d) = len(q) // 2, self.side(q)
        return torch.cat([self._upper(c, a[:n], d[:n]), self._lower(c, a[n:], d[n:])]).permute(0, 2, 3, 1)

    def pull(self, move, c, fine: int = 1, steps: int = 5, layers: int = 1):
        """The material place q that is seen at every picture place p: q + move(q) = p. Newton's method; field and slope come from a table with
        a point every 2 px. (q = p - move(q) again and again does not converge where a lip is stretched to more than twice its size, which
        every raised upper lip is.) The last step uses the field itself, at full size, and carries the gradient. layers = 2: for move_both."""
        n = layers * len(c["up"])
        p = self.grid(n, fine)
        with torch.no_grad():
            u = move(c, self.knots.expand(n, -1, -1, -1)).permute(0, 3, 1, 2)
            v = F.pad(u, (1, 1, 1, 1), mode="replicate")
            sx, sy = (v[:, :, 1:-1, 2:] - v[:, :, 1:-1, :-2]) / 4.0, (v[:, :, 2:, 1:-1] - v[:, :, :-2, 1:-1]) / 4.0
            det = ((1.0 + sx[:, 0]) * (1.0 + sy[:, 1]) - sy[:, 0] * sx[:, 1]).clamp_min(0.15)
            table = torch.cat([u, torch.stack([1.0 + sy[:, 1], -sy[:, 0], -sx[:, 1], 1.0 + sx[:, 0]], 1) / det[:, None]], 1)      # field, inverse slope

            def at(q):
                t = F.grid_sample(table, (q - self.first) * self.per_px - 1.0, mode="bilinear", padding_mode="border", align_corners=True).permute(0, 2, 3, 1)
                return t[..., :2], t[..., 2:4], t[..., 4:]
            s = self.start.expand(n, -1, -1, -1)
            q = s
            for _ in range(steps):
                u, ix, iy = at(q)
                e = q + u - s
                q = q - torch.stack([(ix * e).sum(-1), (iy * e).sum(-1)], -1).clamp(-8.0, 8.0)
            q = p + F.interpolate((q - s).permute(0, 3, 1, 2), scale_factor=2 * fine, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            _, ix, iy = at(q)
        e = q + move(c, q) - p
        return q - torch.stack([(ix * e).sum(-1), (iy * e).sum(-1)], -1)

    # -- picture ------------------------------------------------------------------------------------------------------------------
    def _lip(self, tex, q):
        """_tex of a lip layer at the material places q [B,H,W,2], as a camera would see it. Where a lip is squeezed (a rounded mouth) one
        picture pixel covers more than one texture pixel: the mean of two samples across it. Where it is squeezed one way and drawn out the
        other way, pores and fine lines would become hairs: there the skin is taken from the texture without them. At rest nothing changes."""
        k = tex.shape[-1] / self.box[2]                                      # texture pixels per px
        x, y = (q[:, :, 2:] - q[:, :, :-2]) * (0.5 * k), (q[:, 2:] - q[:, :-2]) * (0.5 * k)      # from one picture pixel to the next
        x, y = torch.cat([x[:, :, :1], x, x[:, :, -1:]], 2), torch.cat([y[:, :1], y, y[:, -1:]], 1)
        n = x.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        s = x / n * (0.45 / k) * (n.square() - 1.0).clamp(0.0, 8.0).sqrt()
        a, b, c = x.square().sum(-1), y.square().sum(-1), (x * y).sum(-1)
        r = ((a - b).square() + 4.0 * c.square() + 1e-9).sqrt()
        drawn = (((a + b + r) / (a + b - r).clamp_min(1e-3)).sqrt() - 1.35).clamp(0.0, 1.0)      # how much longer than wide a round pore gets
        soft = self._tex(F.avg_pool2d(tex, round(2 * k)), q)
        return torch.lerp(0.5 * (self._tex(tex, q - s) + self._tex(tex, q + s)), soft, (0.75 * drawn * drawn * (3.0 - 2.0 * drawn))[:, None])

    def light(self, c, a, d, shut, upper):
        """[B,3,H,W] what the light multiplies the lip's colour with (the dark line stays dark) at the place a, depth d. Lips that touch
        (shut = 1) are one surface: the shadow line has the upper lip's light and the first bright pixels under it the lower lip's,
        whichever of the two layers draws them (upper: True / False or 1 / 0 per picture). With a light of its own each layer drew a thin
        bright thread between closed lips.
        Towards the corners the lips become one piece of skin: there one light goes over into the other within some px, however wide the
        mouth is open. A hard edge would make the mouth look slit open further than it is."""
        up = self._at(c["light_up"], a / 1.3, (-d / 8.0 - 1.0).clamp(-1, 1))
        low = self._at(c["light_low"], a / 1.3, (d / 14.0 - 1.0).clamp(-1, 1))
        skin = _ease((a.abs() - JOINED + 0.08) / 0.14)
        half = 0.85 + 5.15 * skin                                           # px, half as wide as the way from one light to the other
        k = _ease((d + 0.55 * (1.0 - skin) + half) / (2.0 * half))          # how much of the photo's pixel is lower lip
        shut = torch.maximum(shut, skin)
        k = k * shut + (1.0 - upper) * (1.0 - shut)
        return 1.0 + torch.lerp(up, low, k[:, None])

    @staticmethod
    def rim(d, k):
        """[B,3,H,W] A lip turns away from the light where it goes into the open mouth: its last px (d = px from there) are darker and redder,
        by as much as in pictures of open mouths. Without this the lips look cut out with scissors."""
        r = 1.0 - k * torch.exp(-d.clamp_min(0.0) / 1.2)
        return torch.stack([r, r ** 1.35, r ** 1.4], 1)

    def grid(self, n, fine: int = 1):
        return getattr(self, f"place{fine}").expand(n, -1, -1, -1)

    def textures(self, fine: int):
        s = "2" if fine > 1 and self.hd else ""
        return tuple(getattr(self, k + s) for k in ("lips", "parted", "cover", "teeth"))

    def forward(self, motion, fine: int = 1, parts: bool = False):
        """motion [B,32] raw -> colour times cover [B,3,h,w], cover [B,1,h,w]; the frame is colour + (1 - cover) * what is around."""
        lips, parted, cover, teeth = self.textures(fine)
        c, n, p = self.codes(motion), len(motion), self.grid(len(motion), fine)
        # Both lips go through the same steps, so they are one batch: the upper ones, then the lower ones. On a GPU the pixels cost next to
        # nothing, but every single operation costs the time to start it, and lip after lip there were twice as many.
        q = self.pull(self.move_both, c, fine, layers=2)
        two = {k: c[k].repeat(2, 1, 1, 1) for k in ("open", "light_up", "light_low")}
        upper, half, dark = self.lip.repeat_interleave(n, 0)[:, :, None, None].unbind(1)
        a, d = self.side(q)
        au, (du, dl) = a[:n], d.chunk(2)
        wide = 1.0 + 0.8 / fine                                                                         # px: as sharp as the other edges of the photo
        edge = lambda d: _ease(d / wide + 0.5)                                                          # noqa: E731
        # -- who is seen: the upper lip in front, then the lower lip, then the inside of the mouth
        o = F.grid_sample(self.around(two), torch.stack([a / REACH, torch.zeros_like(a)], -1), mode="bilinear", align_corners=True)[:, 0]
        o = o / (o + half) * (1.0 - _ease((a.abs() - 1.12) / 0.3))                                      # 0 closed .. 1 parted, fades over the skin
        apart = self.opening(two, a)                                                                    # beside the mouth
        slit, slot = apart.chunk(2)
        low = edge(dl + 1.0 - slot / (slot + 1.5))                                                      # closed: the lower lip reaches 1 px under the upper
        wu = 1.0 - edge(du)
        wl = (1.0 - wu) * low
        wi = (1.0 - wu) * (1.0 - low)
        # -- lips: how they look closed and parted, then the light, which goes out over the skin beside them
        x = self._lip(torch.cat([lips[None].expand(2, -1, -1, -1), parted], 1).repeat_interleave(n, 0), q)
        x = torch.lerp(x[:, :3], x[:, 3:], o[:, None]) * self.light(two, a, d, 1.0 - o, upper)
        x = x * self.rim(d * (1.0 - 2.0 * upper), dark * apart / (apart + 1.5))
        # -- inside
        below, above = du.clamp_min(0.0), (-dl).clamp_min(0.0)                                          # px to the upper / lower lip
        v = 2.0 * below / (below + above + 0.5) - 1.0
        r = F.softplus(12.0 * (self._at(c["inside"], au, v) + 0.12)) / 12.0                             # one brightness, only the red-browns of a mouth
        ins = torch.cat([r, r * (0.46 + 0.30 * r), r * (0.38 + 0.26 * r)], 1)
        glow, b, s = 1.0 + self._at(c["glow"], au, v), c["bite"][:, :, 0, 0], self.shade
        dim = (1.0 - s[0] * torch.exp(-below / s[1].clamp_min(0.5))) * (1.0 - s[2] * torch.exp(-above / s[3].clamp_min(0.5)))
        dim = 1.35 * dim * slit / (slit + 3.5)                                                          # little light gets in where the lips nearly touch
        for k, i in ((1, 2), (0, 0)):                                                                   # the upper row is in front
            t = self._tex(teeth[k:k + 1], p - b[:, None, None, i:i + 2])
            solid, light = t[:, 3:].clamp(0, 1), (glow[:, k:k + 1] * dim[:, None]).clamp_min(1e-3)
            ins = ins * (1 - solid) + t[:, :3] * torch.cat([light ** 0.92, light ** 1.06, light ** 1.16], 1) * solid       # shadow in a mouth is warm
        seen = torch.cat([wu, wl]) * self._tex(cover, q, "bilinear")[:, 0]
        (up, lo), (cu, cl) = (x * seen[:, None]).chunk(2), seen.chunk(2)
        rgb, full = up + lo + wi[:, None] * ins, cu + cl + wi
        if parts:
            qu, ql = q.chunk(2)
            return rgb, full[:, None], dict(c=c, wu=wu, wl=wl, wi=wi, qu=qu, ql=ql)
        return rgb, full[:, None]

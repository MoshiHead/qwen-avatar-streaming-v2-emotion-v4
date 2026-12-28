"""Distilled single-identity renderer: 32-D motion -> 512x512 frame.

Design is driven by measurement, not guesswork:
  * 90% of temporal variance lives in 3.8% of pixels -- the frame is nearly
    static, so synthesising 262144 pixels per frame is wasted work.
  * A constant base frame alone already scores 37.2 dB.
  * A PERFECT residual at 256x256 scores 50.7 dB; at 128x128, 45.4 dB.
  * Identity is fixed, so the reference features and the renderer's 6-scale
    cross-attention (27% of its cost) collapse into constants and disappear.

So this predicts a RESIDUAL on a constant base frame instead of running a
full-resolution synthesis network (67% of renderer cost). The class default is a
256-px residual; the SHIPPED renderer_narrow.pt uses res 512, widths ..., 16, 8.

Detail branch (cfg.detail_widths, 2026-12-26). The numbers above hold for the
NEUTRAL face, which hardly moves. Emotions move the eyelids, irises, cheeks and
the jaw line away from the base photo, so its fine texture has to be removed
there and drawn again elsewhere. The shipped network has 8.4 M of its 10.4 M
weights at 8x8 and only ~24 k convolution weights from 128 px up (8 channels at
512). The branch adds wide blocks from the 32-px features up to 512 and its own
zero-initialised RGB output: at the start the frames are bit-identical.

Moving skin (cfg.skin_from, 2026-12-28). Even so only half of the reference photo's fine skin texture survived: pores are noise to a loss,
so a network that has to redraw them draws their average, a blur. But skin does not change, it MOVES. The fine texture of the photo
(buffer `skin`) is therefore taken out of the static base frame, moved by a small flow field that the network predicts from the motion,
and added again. The network draws only what really changes: light, folds, mouth, eyes. A network that was trained to draw a moving face has
mostly erased the static texture already; cfg.skin_static is the share that is still there (static_skin measures it). Taking it out twice
would leave a negative print of the pores at their old place, the rougher the further the face has moved.

Mouth, outline, 1024 px (cfg.mouth, cfg.still, cfg.hd, 2026-12-28). Three things the network can not do well are taken away from it:
  * lips, teeth and the inside of the mouth: student/mouth.py moves the photo's own lips and one set of teeth. The network draws what is
    around them; where the mouth part covers its picture it gets no gradient.
  * the head outline: outside `still` (1 inside the face, 0 from the outline on) the base frame is shown as it is, so no emotion can
    make the head larger or move it. base_frame holds the photo's own pixels there.
  * the finest detail: set_size(1024) draws frames of twice the size. Light and folds come from the 512 px network; skin, brow hairs, lips,
    teeth and everything outside the face come from textures of 1024 px and are moved by the same fields.
All three are off for older checkpoints, which draw exactly the frames they drew before.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RendererConfig:
    motion_dim: int = 32
    res: int = 256          # residual synthesis resolution
    out_res: int = 512
    base_ch: int = 256
    start: int = 8
    widths: tuple = (256, 256, 128, 64, 32, 16)   # 8,16,32,64,128,256
    blink_len: int = 0      # >0 conditions the decoder on blink phase
    detail_widths: tuple = ()   # e.g. (128, 96, 64, 24) = 64, 128, 256, 512 px; () = no detail branch
    detail_from: int = 32       # resolution of the main-branch features the detail branch starts from
    skin_from: int = 0          # resolution of the main-branch features that predict the flow of the photo's skin texture; 0 = off
    skin_static: float = 1.0    # share of the base frame's texture that the network's own frames still show at its old place
    mouth: tuple = ()           # window (x, y, width, height) of student/mouth.py in the 512 px frame; () = the network draws the mouth
    still: bool = False         # the network can not change anything outside the head outline (buffer `still`)
    hd: bool = False            # the textures are there at twice the size as well: set_size(2 * out_res) works


class UpBlock(nn.Module):
    def __init__(self, cin, cout, style_dim):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(min(8, cout), cout)
        self.act = nn.SiLU()
        # FiLM modulation from the motion code: cheap conditioning at every scale
        self.mod = nn.Linear(style_dim, cout * 2)

    def forward(self, x, s, up=True):
        if up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.norm(self.conv(x))
        g, b = self.mod(s).chunk(2, dim=-1)
        x = x * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return self.act(x)


class DistilledRenderer(nn.Module):
    def __init__(self, cfg: RendererConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.widths[0]
        self.style = nn.Sequential(
            nn.Linear(cfg.motion_dim, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
        )
        # Blink is a fixed 367-frame loop, so a lookup table is the natural
        # parameterisation: exact per-phase capacity, no frequency-encoding
        # approximation, and only blink_len x 512 parameters.
        self.blink_emb = nn.Embedding(cfg.blink_len, 512) if cfg.blink_len > 0 else None
        if self.blink_emb is not None:
            nn.init.zeros_(self.blink_emb.weight)
        self.const = nn.Parameter(torch.randn(1, C, cfg.start, cfg.start) * 0.02)
        self.inject = nn.Linear(512, C * cfg.start * cfg.start)
        blocks, cin = [], C
        for i, cout in enumerate(cfg.widths[1:]):
            blocks.append(UpBlock(cin, cout, 512))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.to_rgb = nn.Conv2d(cin, 3, 3, padding=1)
        nn.init.zeros_(self.to_rgb.weight); nn.init.zeros_(self.to_rgb.bias)

        self.detail = self.detail_rgb = None
        if cfg.detail_widths:
            k = int(round(math.log2(cfg.detail_from / cfg.start)))          # main blocks up to detail_from
            if cfg.start * 2 ** k != cfg.detail_from or not 1 <= k <= len(self.blocks) or \
                    cfg.detail_from * 2 ** len(cfg.detail_widths) != cfg.out_res:
                raise ValueError(f"detail_widths {cfg.detail_widths} from {cfg.detail_from} px do not end at {cfg.out_res} px")
            self.detail_at, cin, det = k, cfg.widths[k], []
            for cout in cfg.detail_widths:
                det.append(UpBlock(cin, cout, 512))
                cin = cout
            self.detail = nn.ModuleList(det)
            self.detail_rgb = nn.Conv2d(cin, 3, 3, padding=1)
            nn.init.zeros_(self.detail_rgb.weight); nn.init.zeros_(self.detail_rgb.bias)

        self.flow = None
        if cfg.skin_from:
            k = int(round(math.log2(cfg.skin_from / cfg.start)))
            if cfg.start * 2 ** k != cfg.skin_from or not 1 <= k <= len(self.blocks):
                raise ValueError(f"skin_from {cfg.skin_from}: no main block has that size")
            self.flow_at = k
            self.flow = nn.Sequential(nn.Conv2d(cfg.widths[k], 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 2, 3, padding=1))
            nn.init.zeros_(self.flow[-1].weight); nn.init.zeros_(self.flow[-1].bias)
            self.register_buffer("skin", torch.zeros(3, cfg.out_res, cfg.out_res))

        self.mouth = None
        if cfg.mouth:
            from student.mouth import Mouth
            self.mouth = Mouth(cfg.motion_dim, box=cfg.mouth, hd=cfg.hd)
        if cfg.still:
            self.register_buffer("still", torch.ones(1, cfg.out_res, cfg.out_res))
        if cfg.hd:
            if self.flow is None or self.mouth is None or not cfg.still:
                raise ValueError("hd needs skin_from, mouth and still: a frame of twice the size takes its detail from them")
            self.register_buffer("photo2", torch.zeros(3, 2 * cfg.out_res, 2 * cfg.out_res))     # the photo
            self.register_buffer("skin2", torch.zeros(3, 2 * cfg.out_res, 2 * cfg.out_res))      # what moves with the skin
        self.size = cfg.out_res                                  # of the frames; see set_size

        self.register_buffer("base_frame", torch.zeros(3, cfg.out_res, cfg.out_res))
        self.register_buffer("motion_mean", torch.zeros(cfg.motion_dim))
        self.register_buffer("motion_std", torch.ones(cfg.motion_dim))

    def set_base(self, base, mean, std):
        self.base_frame.copy_(base)
        self.motion_mean.copy_(mean)
        self.motion_std.copy_(std.clamp_min(1e-5))

    def set_size(self, size: int):
        """Side length of the frames: cfg.out_res, or twice as much with cfg.hd. Training and the checks use cfg.out_res."""
        if size not in (self.cfg.out_res,) + ((2 * self.cfg.out_res,) if self.cfg.hd else ()):
            raise ValueError(f"this renderer draws {self.cfg.out_res} px frames" + (f" or {2 * self.cfg.out_res} px" if self.cfg.hd else "") + f", not {size} px")
        self.size = int(size)
        return self

    def move_skin(self, flow, fine: int = 1):
        """flow [B,2,h,w] in px of a cfg.out_res frame (x, y) -> the photo's skin texture, moved. Always float32: half precision knows a
        position on a 512 px frame only to a quarter pixel, and the texture would tremble."""
        n = fine * self.cfg.out_res
        f = F.interpolate(fine * flow.float(), size=(n, n), mode="bilinear", align_corners=False)
        t = torch.arange(n, device=f.device, dtype=torch.float32)
        grid = torch.stack([t[None, None, :] + f[:, 0], t[None, :, None] + f[:, 1]], -1) * (2.0 / (n - 1)) - 1.0
        return F.grid_sample((self.skin2 if fine > 1 else self.skin).float().expand(f.shape[0], -1, -1, -1), grid, mode="bicubic", padding_mode="border", align_corners=True)

    def put_mouth(self, frames, motion, fine: int = 1, solid: bool = False):
        """The mouth of these motions on frames [B,3,H,W] (changed in place). solid: only where nothing but the mouth is seen. That is for
        training targets: the network has to fit the skin around the lips to the mouth itself, and gets no error where it is not seen."""
        rgb, cover = self.mouth(motion, fine)
        x0, y0, w, h = (fine * v for v in self.mouth.box)
        at = (..., slice(y0, y0 + h), slice(x0, x0 + w))
        around = frames[at].float()
        around = around.clone() if torch.is_grad_enabled() else around
        new = rgb + (1.0 - cover) * around
        frames[at] = (torch.where(cover < 0.97, around, new) if solid else new).to(frames.dtype)
        return frames

    def _start(self, motion, phase):
        """-> style code [B,512], features at the start resolution."""
        s = self.style((motion - self.motion_mean) / self.motion_std)
        if self.blink_emb is not None and phase is not None:
            s = s + self.blink_emb(phase)
        return s, self.const.expand(len(s), -1, -1, -1) + self.inject(s).view(len(s), -1, self.cfg.start, self.cfg.start)

    def flow_features(self, motion, phase=None):
        """The input of the flow head only: a small part of the work of a frame."""
        s, x = self._start(motion, phase)
        for blk in self.blocks[:self.flow_at]:
            x = blk(x, s, up=True)
        return x

    def forward(self, motion, phase=None, return_residual=False, return_flow=False):
        """motion [B,32] raw (+ blink phase [B]) -> frame [B,3,size,size] in [0,1]."""
        s, x = self._start(motion, phase)
        h = flow = None
        for i, blk in enumerate(self.blocks):
            x = blk(x, s, up=True)
            if self.flow is not None and i + 1 == self.flow_at:
                flow = 16.0 * self.flow(x)                       # px; the factor lets small weights reach the 10-20 px of a brow
            if self.detail is not None and i + 1 == self.detail_at:
                h = x
        res = self.to_rgb(x)                                     # [B,3,res,res]
        if res.shape[-1] != self.cfg.out_res:
            res = F.interpolate(res, size=(self.cfg.out_res, self.cfg.out_res),
                                mode="bilinear", align_corners=False)
        if h is not None:
            for blk in self.detail:
                h = blk(h, s, up=True)
            res = res + self.detail_rgb(h)
        fine = self.size // self.cfg.out_res
        if flow is not None:
            res = res + ((self.move_skin(flow) if fine == 1 else 0.0) - self.cfg.skin_static * self.skin).to(res.dtype)
        if self.cfg.still:
            res = res * self.still
        out = self.base_frame.unsqueeze(0) + res
        if fine > 1:
            up = lambda z, mode: F.interpolate(z.float(), scale_factor=fine, mode=mode, align_corners=False)       # noqa: E731
            k = up(self.still[None], "bilinear")
            out = (up(out, "bicubic") + self.move_skin(flow, fine)) * k + self.photo2.float() * (1.0 - k)
        if self.mouth is not None:
            out = self.put_mouth(out, motion, fine)
        out = out.clamp(0, 1)
        if return_flow:
            return out, flow
        return (out, res) if return_residual else out

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def build(**kw):
    return DistilledRenderer(RendererConfig(**kw))


def add_detail(D, detail_widths, detail_from: int = 32):
    """A renderer with a new zero-initialised detail branch and all weights of D: draws exactly D's frames until trained."""
    from dataclasses import asdict
    cfg = {**asdict(D.cfg), "detail_widths": tuple(detail_widths), "detail_from": int(detail_from)}
    return _grown(D, cfg, "detail")


def add_skin(D, skin, skin_from: int = 64, static: float = 1.0):
    """A renderer that moves `skin` [3,H,W] (the photo's fine texture in 0..1 units, zero outside the skin; see IdentityLock.skin)
    with the face. Its flow is zero-initialised: with static = 1 it draws D's frames until trained, else D's frames + (1 - static) of the
    texture they have lost."""
    from dataclasses import asdict
    N = _grown(D, {**asdict(D.cfg), "skin_from": int(skin_from), "skin_static": float(static)}, "flow", "skin")
    N.skin.copy_(skin.to(N.skin))
    return N


def add_mouth(D, mouth, still, photo):
    """A renderer that leaves lips, teeth and the inside of the mouth to `mouth` (student/mouth.py) and everything outside `still` [1,H,W] to
    the photo [3,H,W]. Draws D's frames elsewhere."""
    from dataclasses import asdict
    N = _grown(D, {**asdict(D.cfg), "mouth": mouth.box, "still": True}, "mouth", "still")
    sd = mouth.state_dict()
    N.mouth.load_state_dict({k: sd[k] for k in N.mouth.state_dict()})
    N.still.copy_(still)
    N.base_frame.copy_(D.base_frame * N.still + photo.to(D.base_frame) * (1.0 - N.still))
    return N


def add_hd(D, mouth, photo2, skin2):
    """A renderer with the textures at twice the size as well (mouth: built with hd = True); its cfg.out_res frames are D's."""
    from dataclasses import asdict
    N = _grown(D, {**asdict(D.cfg), "hd": True}, "mouth", "photo2", "skin2")
    N.mouth.load_state_dict(mouth.state_dict())
    N.photo2.copy_(photo2)
    N.skin2.copy_(skin2)
    return N


def packed(D) -> dict:
    """D's weights for a file: its textures in half precision (exact to 0.06 grey levels; loading them makes them float32 again)."""
    tex = ("photo2", "skin2") + tuple("mouth." + k for k in ("lips", "parted", "cover", "teeth"))
    return {k: (v.detach().cpu().half() if k.startswith(tex) and v.dtype == torch.float32 else v.detach().cpu()).clone() for k, v in D.state_dict().items()}


@torch.no_grad()
def static_skin(N, frames, flow, far: float = 2.0) -> float:
    """cfg.skin_static for the network that drew `frames` [B,3,H,W] (0..1) of faces that have moved by `flow` [B,2,h,w] px: its fine texture
    is explained by the photo's texture at the new and at the old place, where the two differ by more than `far` px. 1 if nothing moves."""
    def fine(z):
        z = (z.float() * torch.tensor([0.299, 0.587, 0.114], device=z.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
        return (z - F.avg_pool2d(F.pad(z, (2,) * 4, mode="reflect"), 5, 1))[:, 0]
    size, f = frames.shape[-2:], flow.float()
    away = F.interpolate(f.square().sum(1, keepdim=True).sqrt(), size=size, mode="bilinear", align_corners=False)[:, 0] > far
    skin = N.skin.float()[None]
    on = away & (F.max_pool2d(skin.abs().amax(1, keepdim=True), 5, 1, 2)[:, 0] > 0)
    if int(on.sum()) < 1000:
        return 1.0
    A = torch.stack([fine(N.move_skin(f))[on], fine(skin).expand(len(f), -1, -1)[on]], 1).double()
    return float(torch.linalg.solve(A.T @ A + 1e-9 * torch.eye(2, device=A.device, dtype=A.dtype), A.T @ fine(frames)[on].double())[1].clamp(0, 1))


def _grown(D, cfg, *new):
    N = build(**cfg)
    miss, extra = N.load_state_dict(D.state_dict(), strict=False)
    if extra or any(not k.startswith(new) for k in miss):
        raise ValueError(f"the new parts {new} do not fit these weights (missing {miss}, unexpected {extra})")
    return N.to(D.base_frame.device)

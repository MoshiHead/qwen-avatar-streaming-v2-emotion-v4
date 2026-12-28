"""Closed lips after a sentence (live engine).

Why (2026-12-26). In silence an emotion pack settles in a pose with the lips a little apart (clearest on happy, surprise and disgust;
teeth stay visible), and the engine's idle hold then keeps that pose. Nothing in the pipeline knew how open the
lips are. The avatar's motion latent tells it: on 325 full-renderer frames of all six emotions a LINEAR read-out of the 32 raw
motion values gives the landmark lip gap with R2 0.91 on held-out time blocks (correlation 0.94-0.98 on happy / angry / surprise /
disgust when that emotion was left out of the fit).

    gap(m)   = w.m + b                      inner lip distance / face scale
    close(m) = m - max(0, gap(m) - target) * d       d = S w / (w' S w), S = covariance inside the emotions

d is the way the face itself moves when the lips close (jaw and cheeks follow), so brows, eyes and the smile stay. It only ever
CLOSES: a pose with closed lips is returned unchanged. The correction is faded in when silence starts and out before speech is
heard; while the avatar speaks its weight is 0 and the motion is bit-identical to the model's.

A resting face for every emotion (2026-12-28). Shut lips alone are not a relaxed mouth. The clips of the pack are all speech, so in silence the
model stays in the middle of a word: the jaw of surprise is dropped, the lips of happy are drawn back over the teeth. Closing only the
lips from there pinched or pressed them. `rest` therefore holds one motion per emotion that IS this emotion with a quiet mouth: neutral, sad,
angry and disgust with their own brows and eyes, happy as a closed smile with raised cheeks, surprise with raised brows and a loose jaw.
Neutral, sad, angry and disgust were solved on rendered frames (478 landmarks: lips in contact, jaw, mouth width and corners at given places,
skull, eyes and nose where the neutral face has them). Happy and surprise are each the mean of five frames of live speech in which the lips
are closed anyway, loosely and with their full height: a solved mouth was pinched, or had lost the smile. In silence the motion is led to the
resting face of the emotion that is shown:

    out = m + c * (sum over the emotions: share * rest - m)             c 0 while speaking .. 1 in silence

A change of emotion in silence moves on the straight line between two resting faces; the lips are shut on all of it. The original adapter
(label "none") has no such face and gets close(m).

    python -m qwen_avatar.lip_rest --motions m.npy --gaps gap.npy --emotions e.npy --out lip_rest.json      (re-fit for a new avatar)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

FILE = Path(__file__).with_name("lip_rest.json")
TARGET = -0.02            # read-out value of firmly closed lips (its residual is 0.015; at 0.0 happy still showed a thin gap)
CLOSE_FRAMES = 8          # 320 ms from open to closed
OPEN_FRAMES = 4           # = the 2 look-ahead steps: the lips are free again when the first word is heard


def fit(m, gap, emo, ridge: float = 0.1) -> dict:
    m, gap, emo = np.asarray(m, np.float64), np.asarray(gap, np.float64), np.asarray(emo)
    mu, var = m.mean(0), np.diag(np.cov(m.T))
    B = m - mu
    w = np.linalg.solve(B.T @ B / len(B) + ridge * np.diag(var), B.T @ (gap - gap.mean()) / len(B))
    inside = m - np.stack([m[emo == e].mean(0) for e in emo])
    Sw = np.cov(inside.T) @ w
    return {"w": w.tolist(), "b": float(gap.mean() - w @ mu), "d": (Sw / (w @ Sw)).tolist(), "target": TARGET,
            "motion_mean": mu.tolist(), "motion_std": np.sqrt(var).tolist(), "frames": len(m)}


class LipRest:
    def __init__(self, spec: dict, device="cpu", lookahead: int = 2):
        t = lambda k: torch.tensor(spec[k], dtype=torch.float32, device=device)          # noqa: E731
        self.w, self.d, self.b, self.target = t("w"), t("d"), float(spec["b"]), float(spec["target"])
        self.mean, self.std = t("motion_mean"), t("motion_std")
        # the motion shown now belongs to the audio `lookahead` steps ago: start once two silent steps are SHOWN, so a stop
        # consonant or a breath inside a sentence never triggers it
        self.start_quiet, self.c = lookahead + 2, 0.0
        self.rest = torch.tensor(spec["rest"]["motion"], dtype=torch.float32, device=device) if spec.get("rest") else None      # [6,32], emotion ids 0..5

    @classmethod
    def load(cls, path=FILE, device="cpu", lookahead: int = 2):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), device, lookahead)

    def fits(self, motion_mean) -> bool:
        """The read-out belongs to one avatar: its frames must lie around the adapter's own mean pose."""
        z = (motion_mean.to(self.mean).reshape(-1) - self.mean) / self.std
        return bool(z.square().mean().sqrt() < 1.5)

    def reset(self) -> None:
        self.c = 0.0

    def gap(self, m: torch.Tensor) -> torch.Tensor:
        return m.float() @ self.w + self.b

    def apply(self, motion: torch.Tensor, quiet_steps: int, shares=None) -> torch.Tensor:
        """motion [n,32] raw (consecutive 25 fps frames), quiet_steps = silent audio steps in a row up to now, shares [n,>=6] = weights of
        the emotions in the shown face, in the order of their ids (what is missing to 1 is the original adapter; None = all of it)."""
        up = quiet_steps >= self.start_quiet
        if not up and self.c <= 0.0:
            return motion
        c = []
        for _ in range(motion.shape[0]):
            self.c = min(1.0, self.c + 1.0 / CLOSE_FRAMES) if up else max(0.0, self.c - 1.0 / OPEN_FRAMES)
            c.append(self.c * self.c * (3.0 - 2.0 * self.c))
        c = torch.tensor(c, dtype=torch.float32, device=motion.device)[:, None]
        m = motion.float()
        out = m - c * (self.gap(m) - self.target).clamp_min(0.0)[:, None] * self.d
        if self.rest is not None and shares is not None:
            w = shares[:, :len(self.rest)].to(m).clamp(0.0, 1.0)
            known = w.sum(1, keepdim=True).clamp(max=1.0)
            out = (1.0 - known) * out + known * ((1.0 - c) * m) + c * (w @ self.rest)
        return out.to(motion.dtype)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motions", required=True, help="[N,32] raw motion of rendered frames")
    ap.add_argument("--gaps", required=True, help="[N] face_metrics.mouth_opening of those frames")
    ap.add_argument("--emotions", required=True, help="[N] emotion ids")
    ap.add_argument("--out", default=str(FILE))
    a = ap.parse_args(argv)
    s = fit(np.load(a.motions), np.load(a.gaps), np.load(a.emotions))                 # no `rest`: every emotion gets close(m)
    Path(a.out).write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"[lip_rest] fitted on {s['frames']} frames -> {a.out}")


if __name__ == "__main__":
    main()

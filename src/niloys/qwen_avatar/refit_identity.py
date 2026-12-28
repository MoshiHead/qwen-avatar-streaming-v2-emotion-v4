"""Re-fit a finished emotion renderer to ONE identity (no dataset, no stage A checkpoint; runs on a GPU or on a CPU).

The renderer that streams already draws every expression, blink and lip shape, but it also learned the different faces of the emotion
clips (identity_lock.py explains why). This tool keeps the first and removes the second:

    1. sessions  the unchanged live engine speaks dataset / test audio in all 30 ordered emotion changes (speech, fade, rest)
    2. bank      every picked motion is drawn by the untouched IMTalker renderer (the person) and by the renderer itself (the
                 expression, incl. blink phases); IdentityLock combines them into the training target
    3. train     the SAME network, same size and speed, starting from its own weights, learns motion -> target

The emotion adapter, the predictor, the lip-sync and the engine are not touched: only the renderer file changes. A full B2 run
(notebook 05c, --identity_base) does the same with the whole dataset.

    python -m qwen_avatar.refit_identity --renderer renderer_emotion_final.pt --base weights/renderer.ckpt --ref weights/ref.jpeg \
        --student final.pt --emotion_pack emotion_adapter.pt --mimi weights/mimi.safetensors --wavs DIR --out DIR [--steps 1200]

Each step is cached in --out, so an interrupted run continues. Judge the result with qwen_avatar.identity_check.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.identity_lock import UPPER, IdentityLock, fit_share         # noqa: E402

EMOS = ("neutral", "happy", "sad", "angry", "surprise", "disgust")
SPEECH, SWITCH, REST = 52, 26, 16                      # steps of 80 ms: length of the speech, where the emotion changes, silence after it
HELD_OUT = 7                                           # sessions n % 10 == 7 are never trained on


def pick_frames(g, rng, scale: int = 1) -> np.ndarray:
    """g [N,2] (session, step) of every frame -> training frames: first emotion, the fade (densest), second emotion, rest."""
    out = []
    for n in np.unique(g[:, 0]):
        a = np.flatnonzero(g[:, 0] == n)
        for lo, hi, c in ((8, 52, 3), (54, 74, 5), (76, 104, 3), (len(a) - 20, len(a) - 2, 2)):
            hi = min(hi, len(a))
            if hi > lo:
                out += [a[i] for i in rng.choice(np.arange(lo, hi), min(c * scale, hi - lo), replace=False)]
    return np.array(out)


def pick_phases(n: int, closed, length: int, rng, p_blink: float = 0.35) -> np.ndarray:
    ph = rng.integers(0, length, n)
    near = rng.choice(np.asarray(closed), n) + rng.integers(-5, 9, n)
    return np.where(rng.random(n) < p_blink, near, ph) % length


@torch.no_grad()
def sessions(a, log):
    import soundfile as sf
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.timeline import STEP
    W = [sf.read(str(p), dtype="float32", always_2d=True) for p in sorted(Path(a.wavs).glob("*.wav"))]
    W = [x[:, 0] for x, sr in W if sr == 24000 and len(x) >= 20 * STEP]
    if not W:
        raise SystemExit(f"{a.wavs}: no 24 kHz speech .wav files of at least 1.6 s")
    en = AudioMotionEngine(a.student, a.renderer, a.mimi, device=a.device, emotion_pack=a.emotion_pack, emotion="neutral",
                           idle_hold_s=1.0, close_lips=True, warm_emotions=True, warmup=torch.device(a.device).type == "cuda")
    M, L, G, t0 = [], [], [], time.time()
    pairs = [(x, y) for x in range(6) for y in range(6) if x != y] * a.rounds
    for n, (ea, eb) in enumerate(pairs):
        rng = np.random.default_rng(n)
        x = W[n % len(W)]
        i = int(rng.integers(0, max(1, len(x) // STEP - SPEECH))) * STEP
        x = x[i:i + SPEECH * STEP]
        x = np.concatenate([x[: len(x) // STEP * STEP], np.zeros(REST * STEP, np.float32)]).reshape(-1, STEP)
        en.reset()
        with contextlib.redirect_stdout(io.StringIO()):
            en.set_emotion(EMOS[ea], blend=False)
            for t, p in enumerate(x):
                if t == SWITCH:
                    en.set_emotion(EMOS[eb], blend=True)
                M.append(en.step(p).float().cpu().reshape(2, 32).numpy().copy())
                L.append(en.model.rt_weights.float().cpu().numpy().copy())
                G += [(n, t)] * 2
    log(f"sessions: {len(pairs)} emotion changes, {2 * len(M)} frames of live motion in {time.time() - t0:.0f} s")
    return np.concatenate(M), np.concatenate(L), np.array(G)


@torch.no_grad()
def make_bank(a, D, er, lock, M, W, G, dev, log) -> dict:
    from qwen_avatar.train_emotion_renderer import Teacher
    rng = np.random.default_rng(a.seed)
    pick = pick_frames(G, rng, a.frames_scale)
    ph = pick_phases(len(pick), er["blink"]["closed"], D.cfg.blink_len, rng)
    T = Teacher(a.base, a.ref, None, dev, blink_mode="none", tone_fix=True)
    lo, hi = (torch.tensor(x, device=dev) for x in er["range_guard"])
    upper = np.array([UPPER[i] for i in range(6)] + [1.0])                       # the last label = the original adapter
    u8 = lambda x: (x.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()       # noqa: E731
    Y, t0 = [], time.time()
    for i in range(0, len(pick), 3):
        s = pick[i:i + 3]
        m = torch.max(torch.min(torch.from_numpy(M[s]).float().to(dev), hi), lo)
        p = torch.from_numpy(ph[i:i + 3]).long().to(dev)
        b, x, e = u8(T.render(m)), u8(D(m, torch.zeros_like(p))), u8(D(m, p))
        Y += [lock(b[j], x[j], float(W[s[j]] @ upper), e[j]) for j in range(len(s))]
        if i % 60 == 0:
            log(f"bank: {i + len(s)}/{len(pick)} targets, {time.time() - t0:.0f} s")
    return {"m": M[pick], "p": ph, "w": W[pick], "s": G[pick, 0], "y": np.array(Y)}


def loss_fn(pred, y, wmap):
    """Region-weighted L1 on the frame and on its fine texture (two high-pass bands): the starting renderer is sharp and stays sharp."""
    loss, p, t = (wmap * (pred - y).abs()).mean(), pred, y
    for k in (3, 9):
        hp = lambda z: z - F.avg_pool2d(F.pad(z, (k // 2,) * 4, mode="reflect"), k, 1)          # noqa: E731, B023
        loss = loss + (wmap * (hp(p) - hp(t)).abs()).mean()
    return loss


def train(a, D, bank, wmap, ref, ref_x, guard, dev, log):
    """Returns (EMA network, history). The input space, the base frame and the blink table stay frozen."""
    lo, hi = guard
    val = np.flatnonzero(bank["s"] % 10 == HELD_OUT)
    tr = np.flatnonzero(bank["s"] % 10 != HELD_OUT)
    t = lambda i: (torch.max(torch.min(torch.from_numpy(bank["m"][i]).float().to(dev), hi), lo),          # noqa: E731
                   torch.from_numpy(bank["p"][i]).long().to(dev),
                   torch.from_numpy(bank["y"][i]).to(dev).permute(0, 3, 1, 2).float() / 255.0)
    if D.blink_emb is not None:
        D.blink_emb.weight.requires_grad_(False)
    opt = torch.optim.Adam([p for p in D.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.99))
    ema, rng, step, hist = copy.deepcopy(D).eval(), np.random.default_rng(a.seed + 1), 0, []
    st = Path(a.out) / "refit_state.pt"
    if st.exists():
        s = torch.load(st, map_location="cpu", weights_only=True)
        D.load_state_dict(s["D"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        step, hist = int(s["step"]), s["hist"]
        rng = np.random.default_rng(a.seed + 1 + step)
        log(f"resumed at step {step}")

    @torch.no_grad()
    def held_out(net):
        sel = val[np.linspace(0, len(val) - 1, min(len(val), a.val_frames)).astype(int)]
        return float(np.mean([float((wmap * (net(m, p).clamp(0, 1) - y).abs()).mean()) * 255 for m, p, y in (t(sel[i:i + 2]) for i in range(0, len(sel), 2))]))
    if not hist:
        hist.append([0, held_out(ema)])
        log(f"step 0 held-out error {hist[0][1]:.2f} (0-255, region weighted)")
    anchor = (torch.max(torch.min(ref_x.reshape(1, 32).float(), hi), lo), torch.zeros(1, dtype=torch.long, device=dev), ref)
    t0, s0, acc = time.time(), step, []
    while step < a.steps:
        for gr in opt.param_groups:
            gr["lr"] = a.lr * min(1.0, (step + 1) / 20) * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        m, p, y = t(rng.choice(tr, a.batch, replace=False))
        if step % 4 == 0:                                                       # identity anchor: the motion of ref.jpeg draws ref.jpeg
            m, p, y = (torch.cat([u[:-1], v]) for u, v in zip((m, p, y), anchor))
        loss = loss_fn(D(m, p), y, wmap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
        opt.step()
        step += 1
        acc.append(float(loss.detach()) * 255)
        with torch.no_grad():
            d = min(0.99, (1 + step) / (10 + step))
            for pe, pd in zip(ema.parameters(), D.parameters()):
                if pd.requires_grad:                                            # frozen parts stay bit-identical, no rounding
                    pe.mul_(d).add_(pd.detach(), alpha=1 - d)
        if step % a.eval_every == 0 or step == a.steps:
            hist.append([step, held_out(ema)])
            log(f"step {step}/{a.steps} loss {np.mean(acc):.2f} held-out error {hist[-1][1]:.2f} ({(time.time() - t0) / (step - s0):.2f} s/step)")
            acc = []
            tmp = st.with_suffix(".tmp")
            torch.save({"D": D.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, tmp)
            tmp.replace(st)
    return ema, hist


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer", required=True, help="the finished 05c renderer to correct (it is read, never overwritten)")
    ap.add_argument("--base", required=True, help="the untouched IMTalker renderer (weights/renderer.ckpt)")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--emotion_pack", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wavs", required=True, help="folder with 24 kHz speech (.wav) for the sessions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=1, help="how often all 30 emotion changes are played")
    ap.add_argument("--frames_scale", type=int, default=1, help="x 13 training frames per session (GPU: 3 or more)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--val_frames", type=int, default=12)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    from PIL import Image
    from qwen_avatar.renderer_regions import SHARES_LIPS, balanced_map, loss_regions, with_lips
    from qwen_avatar.train import atomic_torch_save
    from qwen_avatar.train_emotion_renderer import assert_frozen, frozen_state, load_student_renderer
    dev, out = torch.device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"[refit] {s}", flush=True)                                                 # noqa: E731
    D, pack = load_student_renderer(a.renderer, dev)
    er = pack.get("emotion_renderer") or {}
    if not (er.get("ref_landmarks") and er.get("range_guard") and (er.get("blink") or {}).get("closed")):
        raise SystemExit(f"{a.renderer} is not a finished renderer of notebook 05c (landmarks, range guard and blinks are needed)")
    if er.get("identity_lock"):
        raise SystemExit(f"{a.renderer} is identity-locked already")
    frozen = frozen_state(D)
    ref = np.asarray(Image.open(a.ref).convert("RGB").resize((512, 512), Image.LANCZOS))
    bank_p = out / "bank.npz"
    if not bank_p.exists():
        D.eval()
        bank = make_bank(a, D, er, IdentityLock(ref, er["ref_landmarks"]), *sessions(a, log), dev, log)
        np.savez(bank_p, **bank)
    with np.load(bank_p) as z:
        bank = {k: z[k] for k in z.files}
    log(f"bank: {len(bank['y'])} targets, {len(np.unique(bank['s']))} sessions")
    lm = np.asarray(er["ref_landmarks"], np.float32)
    wmap = torch.from_numpy(balanced_map(with_lips(loss_regions(ref, lm), lm), SHARES_LIPS))[None, None].to(dev)
    guard = tuple(torch.tensor(x, device=dev) for x in er["range_guard"])
    ref_t = torch.from_numpy(ref.copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0
    from qwen_avatar.train_emotion_renderer import Teacher
    ref_x = Teacher(a.base, a.ref, None, dev, blink_mode="none").ref_x.detach().clone()
    D.train()
    ema, hist = train(a, D, bank, wmap, ref_t, ref_x, guard, dev, log)
    assert_frozen(ema, frozen, "refit")
    pure = bank["w"].max(1) > 0.999                                              # frames of one emotion, no fades
    er = {**er, "gate_pass": False,                                              # the B2 gate judged the old frames, not these
          "identity_lock": {"tool": "refit_identity", "share": fit_share(bank["m"][pure], bank["w"][pure, 1] > 0.5),
                            "from": Path(a.renderer).name, "steps": a.steps, "targets": len(bank["y"]),
                            "held_out_error": [hist[0][1], hist[-1][1]]}}
    er.pop("detail", None)                                                       # those numbers belong to the old frames too
    er.pop("score", None)
    dst = out / "renderer_emotion_final.pt"
    atomic_torch_save({**pack, "model": {k: v.detach().cpu() for k, v in ema.state_dict().items()}, "emotion_renderer": er}, dst)
    log(f"held-out error {hist[0][1]:.2f} -> {hist[-1][1]:.2f}; wrote {dst}. Now judge it: python -m qwen_avatar.identity_check")
    return 0


if __name__ == "__main__":
    sys.exit(main())

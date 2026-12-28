"""Re-fit a finished emotion renderer to ONE person (no dataset, no stage A checkpoint; runs on a GPU or on a CPU).

The renderer that streams already draws every expression, blink and lip shape, but it also learned the different faces of the emotion
clips (identity_lock.py explains why), and it draws lips and teeth as a blur (student/mouth.py explains why). This tool keeps the first and
removes the rest:

    1. sessions  the unchanged live engine speaks dataset / test audio in all 30 ordered emotion changes
    2. bank      poses of these sessions: speech, fades, the way to the resting face of every emotion, resting faces with blinks, emotion changes
                 in silence. Happy and surprise are drawn by the untouched IMTalker renderer, the other emotions by the renderer itself;
                 IdentityLock turns both into training targets with the photo's head (own_head.json), outline and skin
    3. train     the same network, starting from its own weights, with the photo's mouth, outline and skin texture built in as fixed parts
                 (own_mouth.pt, student/renderer.py). The error is measured on the finished picture, so the network draws the skin around the
                 lips to fit them

The emotion adapter, the predictor, the lip-sync and the engine are not touched: only the renderer file changes. A full B2 run
(notebook 05c, --identity_base) does the same with the whole dataset.

    python -m qwen_avatar.refit_identity --renderer renderer_emotion_final.pt --base weights/renderer.ckpt --ref weights/ref.jpeg \
        --blink weights/blink_motion.pt --student final.pt --emotion_pack emotion_adapter.pt --mimi weights/mimi.safetensors --wavs DIR --out DIR [--steps 2400]

Each step is cached in --out, so an interrupted run continues. Judge the result with qwen_avatar.identity_check.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.identity_lock import OWN, VERSION, IdentityLock, fit_shares, own_head_spec, own_mouth             # noqa: E402

EMOS = ("neutral", "happy", "sad", "angry", "surprise", "disgust")
SPEECH, SWITCH, REST = 52, 26, 16                      # steps of 80 ms: length of the speech, where the emotion changes, silence after it
HELD_OUT = 7                                           # sessions n % 10 == 7 are never trained on


def plan(M, W, G, rest, rng, scale: float = 1.0):
    """Poses of the training pictures, as the live engine sends them. M [n,32], W [n,7] emotion weights, G [n,2] (session, step) of the
    sessions, rest [6,32] the resting faces (lip_rest.json) -> motions [N,32], weights [N,7], sessions [N]."""
    pure, e, talk = W.max(1) > 0.999, W.argmax(1), G[:, 1] < SPEECH + 2
    own, one, out = W[:, list(OWN)].sum(1), np.eye(W.shape[1]), []
    n = lambda k: max(1, int(round(k * scale)))                                  # noqa: E731

    def add(which, k):
        i = np.flatnonzero(which)
        out.extend((M[j], W[j], G[j, 0]) for j in rng.choice(i, min(n(k), len(i)), replace=False))
    for k in range(6):
        add(pure & talk & (e == k), 420 if k in OWN else 260)
    add(~pure & talk & (own < 1e-3), 160)
    add(~pure & talk & (own >= 1e-3), 270)
    for k in range(6):                                                           # speech -> resting face, resting face with blinks
        i = np.flatnonzero(pure & talk & (e == k) & (G[:, 1] >= 20))
        for c in np.r_[np.linspace(0.08, 1.0, n(34)), np.ones(n(22))]:
            j = rng.choice(i)
            out.append((M[j] + c * (rest[k] - M[j]), one[k], G[j, 0] if c < 1 else 900 + len(out) % 60))
    for a in range(6):                                                           # changes in silence
        for b in range(a + 1, 6):
            for c in rng.permutation(np.linspace(0.08, 0.92, n(8))):
                out.append(((1 - c) * rest[a] + c * rest[b], (1 - c) * one[a] + c * one[b], 900 + len(out) % 60))
    m, w, s = (np.array(x) for x in zip(*out))
    return m.astype(np.float32), w.astype(np.float32), s.astype(int)


def pick_phases(n: int, closed, length: int, rng, p_blink: float = 0.35) -> np.ndarray:
    ph = rng.integers(0, length, n)
    near = rng.choice(np.asarray(closed), n) + rng.integers(-5, 9, n)
    return np.where(rng.random(n) < p_blink, near, ph) % length


def save_npz(path, **arrays):
    """Complete or not there at all: other processes may be waiting for this file."""
    tmp = Path(path).with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    tmp.replace(path)


def load_npz(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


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
def make_bank(a, D, er, lock, M, W, G, dev, log, partial=None) -> dict:
    """partial: file that receives the finished targets every now and then; an interrupted run goes on from it."""
    from qwen_avatar.lip_rest import FILE
    from qwen_avatar.train_emotion_renderer import own_teacher
    rng, pure = np.random.default_rng(a.seed), W.max(1) > 0.999
    spec = own_head_spec(M[pure], W[pure].argmax(1))
    if spec is None:
        raise SystemExit("own_head.json does not belong to the happy / surprise motions of this emotion pack")
    m, w, ses = plan(M, W, G, np.array(json.loads(FILE.read_text(encoding="utf-8"))["rest"]["motion"]), rng, a.frames_scale)
    own, bones = w[:, list(OWN)].sum(1), np.einsum("ne,ekc->nkc", w[:, list(OWN)], np.array([spec["emotions"][str(e)]["bone"] for e in OWN]))
    ph, k = pick_phases(len(m), er["blink"]["closed"], D.cfg.blink_len, rng), np.random.default_rng(a.seed + 7).permutation(len(m))[a.part[0]::a.part[1]]
    m, w, ses, own, ph, bones = (x[k] for x in (m, w, ses, own, ph, bones))
    T = own_teacher(a.base, a.ref, a.blink, dev, (er["blink"]["target"], er["blink"]["floor"]))
    lo, hi = (torch.tensor(x) for x in er["range_guard"])
    u8 = lambda x: (x.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()       # noqa: E731
    Y, F64, t0, locked = [], [], time.time(), bool(er.get("identity_lock"))
    if partial is not None and partial.exists():
        z = load_npz(partial)
        Y, F64 = list(z["y"]), list(z["f"])
        log(f"bank: goes on after {len(Y)} finished targets")
    for i in range(len(Y), len(m)):
        x = torch.max(torch.min(torch.from_numpy(m[i:i + 1]), hi), lo).to(dev)
        p = torch.from_numpy(ph[i:i + 1]).long().to(dev)
        if own[i] > 0.999:
            y, f = lock.on_photo_skin(u8(T.render(x, p))[0], bones[i])
        elif own[i] < 1e-3 and locked:                                           # its own neutral, sad, angry and disgust stay
            y, f = lock.on_photo_skin(u8(D(x, p))[0])
        else:                                                                    # a renderer that was locked before has the head in its place
            y, f = lock(u8(T.render(x))[0], u8(D(x, torch.zeros_like(p)))[0], 1.0 - float(own[i]), u8(D(x, p))[0], True, u8(T.render(x, p))[0],
                        bones[i], None if locked else bones[i])
        Y.append(y)
        F64.append(small_flow(f))
        if len(Y) % 30 == 0 or len(Y) == len(m):
            log(f"bank: {len(Y)}/{len(m)} targets, {time.time() - t0:.0f} s")
            if partial is not None:
                save_npz(partial, y=np.array(Y), f=np.array(F64, np.float16))
    return {"m": m, "p": ph, "w": w, "s": ses, "y": np.array(Y), "f": np.array(F64, np.float16)}


def small_flow(f, n: int = 64):
    """[H,W,2] px -> [2,n,n] (mean of each cell), what the renderer's flow head predicts."""
    k = f.shape[0] // n
    return f.reshape(n, k, n, k, 2).mean((1, 3)).transpose(2, 0, 1)


def loss_fn(pred, y, wmap):
    """Region-weighted L1 on the frame and on its fine texture (two high-pass bands): the starting renderer is sharp and stays sharp."""
    loss, p, t = (wmap * (pred - y).abs()).mean(), pred, y
    for k in (3, 9):
        hp = lambda z: z - F.avg_pool2d(F.pad(z, (k // 2,) * 4, mode="reflect"), k, 1)          # noqa: E731, B023
        loss = loss + (wmap * (hp(p) - hp(t)).abs()).mean()
    return loss


FLOW_W, FLOW_LR = 0.002, 3.0                           # loss per pixel of flow error; the new head learns faster than the old network


def static_share(D, lock, bank, guard, dev, log, frames: int = 16) -> float:
    """student.renderer.static_skin of the starting renderer, on targets whose faces have moved furthest."""
    from student.renderer import add_skin, static_skin
    i = np.argsort(-np.abs(bank["f"]).mean((1, 2, 3)))[:: max(1, len(bank["f"]) // (4 * frames))][:frames]
    m = torch.max(torch.min(torch.from_numpy(bank["m"][i]).float().to(dev), guard[1]), guard[0])
    with torch.no_grad():
        x = torch.cat([D(m[k:k + 2], torch.from_numpy(bank["p"][i[k:k + 2]]).long().to(dev)) for k in range(0, len(i), 2)])
    N = add_skin(D, torch.from_numpy(lock.skin / 255.0).permute(2, 0, 1))
    s = static_skin(N, x, torch.from_numpy(bank["f"][i]).float().to(dev))
    log(f"the starting renderer still shows {100 * s:.0f} % of the photo's skin texture at its old place")
    return s


def fit_flow(D, bank, tr, guard, mask, dev, log, steps: int = 800, batch: int = 24, lr: float = 2e-3, seed: int = 0) -> list:
    """Teaches the new flow head alone, on the features the trained network has already. These are its small first layers, so this takes a
    minute, while a zero flow in the joint training would first pull the whole network towards wrong places. -> [error px at the start, end]"""
    lo, hi = guard
    with torch.no_grad():
        X = torch.cat([D.flow_features(torch.max(torch.min(torch.from_numpy(bank["m"][i]).float().to(dev), hi), lo), torch.from_numpy(bank["p"][i]).long().to(dev)).half()
                       for i in np.array_split(tr, max(1, len(tr) // 32))])
    Y, rng, hist = torch.from_numpy(bank["f"][tr]).float().to(dev), np.random.default_rng(seed), []
    opt = torch.optim.Adam(D.flow.parameters(), lr=lr)
    for k in range(steps):
        opt.param_groups[0]["lr"] = lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * k / steps)))
        i = rng.choice(len(X), min(batch, len(X)), replace=False)
        err = ((16.0 * D.flow(X[i].float()) - Y[i]).abs() * mask).sum() / (2 * len(i) * mask.sum())
        opt.zero_grad(set_to_none=True)
        err.backward()
        opt.step()
        hist.append(float(err.detach()))
    out = [float(np.mean(h)) for h in (hist[:3], hist[-50:])]
    log(f"skin flow head: error {out[0]:.2f} -> {out[1]:.2f} px on {len(tr)} targets")
    return out


def train(a, D, bank, wmap, ref, ref_x, guard, dev, log, skin_mask=None):
    """Returns (EMA network, history [[step, held-out error, the same per emotion] ...]). The input space, the base frame, the blink table and
    the photo's own parts stay frozen. skin_mask [1,1,64,64]: where the flow of the photo's skin matters (networks with cfg.skin_from)."""
    lo, hi = guard
    val = np.flatnonzero(bank["s"] % 10 == HELD_OUT)
    tr = np.flatnonzero(bank["s"] % 10 != HELD_OUT)
    t = lambda i: (torch.max(torch.min(torch.from_numpy(bank["m"][i]).float().to(dev), hi), lo),          # noqa: E731
                   torch.from_numpy(bank["p"][i]).long().to(dev),
                   torch.from_numpy(bank["y"][i]).to(dev).permute(0, 3, 1, 2).float() / 255.0)

    @torch.no_grad()
    def weight(m):
        """The loss map without the pixels that only the mouth part draws: a constant error there would hide the network's own."""
        if D.mouth is None:
            return wmap
        w, (x0, y0, bw, bh) = wmap.repeat(len(m), 1, 1, 1), D.mouth.box
        w[:, :, y0:y0 + bh, x0:x0 + bw] *= (D.mouth(m)[1] < 0.97).to(w)
        return w
    if D.blink_emb is not None:
        D.blink_emb.weight.requires_grad_(False)
    flows, st = D.flow is not None and "f" in bank, Path(a.out) / "refit_state.pt"
    if flows and not st.exists():
        fit_flow(D, bank, tr, guard, skin_mask, dev, log, seed=a.seed)
    groups = [{"params": [p for n, p in D.named_parameters() if p.requires_grad and n.startswith("flow.") == new], "mult": k}
              for new, k in ((False, 1.0), (True, FLOW_LR))]
    opt = torch.optim.Adam([g for g in groups if g["params"]], lr=a.lr, betas=(0.9, 0.99))
    ema, rng, step, hist = copy.deepcopy(D).eval(), np.random.default_rng(a.seed + 1), 0, []
    if st.exists():
        s = torch.load(st, map_location="cpu", weights_only=True)
        D.load_state_dict(s["D"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        step, hist = int(s["step"]), s["hist"]
        rng = np.random.default_rng(a.seed + 1 + step)
        log(f"resumed at step {step}")

    kind, pure = bank["w"].argmax(1), bank["w"].max(1) > 0.999
    own = bank["w"][:, list(OWN)].sum(1) if bank["w"].shape[1] > max(OWN) else np.zeros(len(kind))
    prob = np.where(own > 0.999, 1.5, 1.0) * np.where(pure, 1.0, 0.7)            # happy and surprise change most
    prob = prob[tr] / prob[tr].sum()

    @torch.no_grad()
    def held_out(net):
        """[mean, {emotion: error}] on poses of sessions that are never trained on."""
        per = {}
        for e in np.unique(kind[val]):
            q = val[kind[val] == e]
            for i in q[np.linspace(0, len(q) - 1, min(len(q), max(1, a.val_frames // 6))).astype(int)]:
                m, p, y = t(np.array([i]))
                per.setdefault(int(e), []).append(float((weight(m) * (net(m, p) - y).abs()).mean()) * 255)
        per = {e: float(np.mean(v)) for e, v in per.items()}
        return [float(np.mean(list(per.values()))), per]
    show = lambda h: f"{h[1]:.2f} (" + " ".join(f"{EMOS[e] if e < 6 else 'original'} {v:.2f}" for e, v in h[2].items()) + ")"      # noqa: E731
    if not hist:
        hist.append([0, *held_out(ema)])
        log(f"step 0 held-out error {show(hist[0])}, 0-255, region weighted")
    anchor = (torch.max(torch.min(ref_x.reshape(1, 32).float(), hi), lo), torch.zeros(1, dtype=torch.long, device=dev), ref)
    t0, s0, acc, err = time.time(), step, [], []
    while step < a.steps:
        for gr in opt.param_groups:
            gr["lr"] = gr["mult"] * a.lr * min(1.0, (step + 1) / 20) * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        pick = rng.choice(tr, a.batch, replace=False, p=prob)
        m, p, y = t(pick)
        f = torch.from_numpy(bank["f"][pick]).float().to(dev) if flows else None
        if step % 4 == 0:                                                       # identity anchor: the motion of ref.jpeg draws ref.jpeg
            m, p, y = (torch.cat([u[:-1], v]) for u, v in zip((m, p, y), anchor))
            f = None if f is None else torch.cat([f[:-1], torch.zeros_like(f[:1])])
        if flows:
            pred, g = D(m, p, return_flow=True)
            fe = ((g - f).abs() * skin_mask).sum() / (2 * len(f) * skin_mask.sum())
            err.append(float(fe.detach()))
            loss = loss_fn(pred, y, weight(m)) + FLOW_W * fe
        else:
            loss = loss_fn(D(m, p), y, weight(m))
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
            hist.append([step, *held_out(ema)])
            log(f"step {step}/{a.steps} loss {np.mean(acc):.2f} held-out error {show(hist[-1])}"
                + (f" skin flow error {np.mean(err):.2f} px" if err else "") + f" ({(time.time() - t0) / (step - s0):.2f} s/step)")
            acc, err = [], []
            tmp = st.with_suffix(".tmp")
            torch.save({"D": D.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, tmp)
            tmp.replace(st)
    return ema, hist


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer", required=True, help="the finished 05c renderer to correct (it is read, never overwritten)")
    ap.add_argument("--base", required=True, help="the untouched IMTalker renderer (weights/renderer.ckpt)")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--blink", required=True, help="weights/blink_motion.pt")
    ap.add_argument("--student", required=True)
    ap.add_argument("--emotion_pack", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wavs", required=True, help="folder with 24 kHz speech (.wav) for the sessions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=1, help="how often all 30 emotion changes are played")
    ap.add_argument("--frames_scale", type=float, default=1.0, help="x about 2800 training pictures")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--val_frames", type=int, default=18)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--part", type=lambda x: tuple(int(v) for v in x.split("/")), default=(0, 1),
                    help="k/n: only build part k of n of the bank and stop: several processes on a CPU; the run without --part joins them")
    ap.add_argument("--bank_only", action="store_true", help="stop after step 2: a new photo's own_mouth.pt is made from the bank (tools/dev/mouth)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    from PIL import Image
    from qwen_avatar.renderer_regions import SHARES_LIPS, balanced_map, loss_regions, with_lips
    from student.renderer import add_skin, packed
    from qwen_avatar.train import atomic_torch_save
    from qwen_avatar.train_emotion_renderer import assert_frozen, frozen_state, load_student_renderer
    dev, out = torch.device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"[refit] {s}", flush=True)                                                 # noqa: E731
    D, pack = load_student_renderer(a.renderer, dev)
    er = pack.get("emotion_renderer") or {}
    if not (er.get("ref_landmarks") and er.get("range_guard") and (er.get("blink") or {}).get("closed")):
        raise SystemExit(f"{a.renderer} is not a finished renderer of notebook 05c (landmarks, range guard and blinks are needed)")
    if (er.get("identity_lock") or {}).get("version", 1) >= VERSION and er.get("identity_lock"):
        raise SystemExit(f"{a.renderer} has the identity lock of this version already")
    ref = np.asarray(Image.open(a.ref).convert("RGB").resize((512, 512), Image.LANCZOS))
    mouth = own_mouth(ref)
    if mouth is None and not a.bank_only:
        raise SystemExit("own_mouth.pt is missing or was made for another photo than " + a.ref)
    bank_p, lock = out / "bank.npz", IdentityLock(ref, er["ref_landmarks"])
    if a.part[1] > 1:
        bank_p = out / f"bank_{a.part[0]}of{a.part[1]}.npz"
    parts = sorted(out.glob("bank_*of*.npz")) if a.part[1] == 1 else []
    if not bank_p.exists() and parts:
        n = int(parts[0].stem.split("of")[1])
        if {p.name for p in parts} != {f"bank_{k}of{n}.npz" for k in range(n)}:
            raise SystemExit(f"{out}: not all {n} parts of the bank are there: {[p.name for p in parts]}")
        parts = [load_npz(p) for p in parts]
        save_npz(bank_p, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    if not bank_p.exists():
        D.eval()
        sess_p = out / "sessions.npz"
        if not sess_p.exists():
            save_npz(sess_p, **dict(zip("MWG", sessions(a, log))))
        s = load_npz(sess_p)
        partial = bank_p.with_name("partial_" + bank_p.name)
        save_npz(bank_p, **make_bank(a, D, er, lock, s["M"], s["W"], s["G"], dev, log, partial))
        partial.unlink(missing_ok=True)
    if a.part[1] > 1 or a.bank_only:
        log(f"wrote {bank_p}")
        return 0
    bank = load_npz(bank_p)
    log(f"bank: {len(bank['y'])} targets, {len(np.unique(bank['s']))} sessions")
    lm = np.asarray(er["ref_landmarks"], np.float32)
    wmap = torch.from_numpy(balanced_map(with_lips(loss_regions(ref, lm), lm), SHARES_LIPS) * lock.still[..., 0])[None, None].to(dev)
    guard = tuple(torch.tensor(x, device=dev) for x in er["range_guard"])
    ref_t = torch.from_numpy(ref.copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0
    from qwen_avatar.train_emotion_renderer import Teacher
    ref_x = Teacher(a.base, a.ref, None, dev, blink_mode="none").ref_x.detach().clone()
    if D.flow is None:
        D = add_skin(D, torch.from_numpy(lock.skin / 255.0).permute(2, 0, 1), static=static_share(D, lock, bank, guard, dev, log))
    D = lock.onto(D, mouth[0])
    frozen = frozen_state(D)
    D.train()
    sm = torch.from_numpy(lock.moves.copy())[None, None].to(dev)
    ema, hist = train(a, D, bank, wmap, ref_t, ref_x, guard, dev, log, F.avg_pool2d(sm, 8))
    assert_frozen(ema, frozen, "refit")
    ema = lock.with_hd(ema, *mouth)
    pure = bank["w"].max(1) > 0.999                                              # frames of one emotion, no fades
    er = {**er, "gate_pass": False,                                              # the B2 gate judged the old frames, not these
          "identity_lock": {"tool": "refit_identity", "version": VERSION,
                            "shares": fit_shares(bank["m"][pure], bank["w"][pure].argmax(1)),
                            "head": own_head_spec(bank["m"][pure], bank["w"][pure].argmax(1)),
                            "from": Path(a.renderer).name, "steps": a.steps, "targets": len(bank["y"]),
                            "held_out_error": [hist[0][1], hist[-1][1]]}}
    er.pop("detail", None)                                                       # those numbers belong to the old frames too
    er.pop("score", None)
    dst = out / "renderer_emotion_final.pt"
    from dataclasses import asdict
    atomic_torch_save({**pack, "cfg": asdict(ema.cfg), "model": packed(ema), "emotion_renderer": er}, dst)
    log(f"held-out error {hist[0][1]:.2f} -> {hist[-1][1]:.2f}; wrote {dst}. Now judge it: python -m qwen_avatar.identity_check")
    return 0


if __name__ == "__main__":
    sys.exit(main())

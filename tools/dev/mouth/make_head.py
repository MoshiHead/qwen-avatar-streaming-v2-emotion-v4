"""Measures src/niloys/qwen_avatar/own_head.json: how far the happy and the surprise motion move and stretch the WHOLE head.

    python tools/dev/mouth/make_head.py --out OUT --landmarker face_landmarker.task --renderer RENDERER.pt --base weights/renderer.ckpt \
        --ref weights/ref.jpeg --student STUDENT.pt --emotion_pack ADAPTER.pt --mimi weights/mimi.safetensors --wavs FOLDER_WITH_SPEECH

identity_lock.py (own head) tells why this is needed. The file belongs to one photo and one set of emotion clips; README.md next to this file tells
when it has to be made again. The untouched IMTalker renderer draws live poses of neutral, happy and surprised speech. The corners of the eyes
and the nose sit on bone: no smile moves them, so where they stand in the mean happy face tells what happened to the head. The rest of the face is
not looked at, it may move as the expression wants.

Every step leaves its result in --out and is skipped while that file exists:

    sessions.npz        live motion of all emotion changes; the same file refit_identity makes, which uses it again
    head_poses.npz      the drawn poses
    head_landmarks.npz  478 landmarks of each
    own_head.json       the result; copy it to src/niloys/qwen_avatar/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
BONE = [33, 133, 263, 362, 168, 6, 197, 195, 122, 351, 4, 1, 5, 2, 94]                # MediaPipe: eye corners, bridge, tip and base of the nose
OWN = {1: "happy", 4: "surprise"}                                                    # the emotions identity_lock.OWN draws with the untouched renderer


def talking(W, G, e):
    """Rows of the sessions that show nothing but emotion e while it speaks (not the first steps, not the silence at the end)."""
    from qwen_avatar.refit_identity import SPEECH
    return np.flatnonzero((W.max(1) > 0.999) & (W.argmax(1) == e) & (G[:, 1] >= 20) & (G[:, 1] < SPEECH))


def poses(a, M, W, G):
    import torch
    from qwen_avatar.train_emotion_renderer import Teacher
    lo, hi = (torch.tensor(v) for v in torch.load(a.renderer, map_location="cpu", weights_only=False)["emotion_renderer"]["range_guard"])
    dev, rng, I, Y = torch.device(a.device), np.random.default_rng(3), [], []
    T = Teacher(a.base, a.ref, None, dev, blink_mode="none")
    for e in (0, *OWN):
        I += list(rng.choice(talking(W, G, e), a.poses, replace=False))
    with torch.no_grad():
        for n, i in enumerate(I):
            x = torch.max(torch.min(torch.from_numpy(M[i:i + 1]).float(), hi), lo).to(dev)
            Y.append((T.render(x)[0].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
            if (n + 1) % 20 == 0:
                print(f"  {n + 1}/{len(I)} poses", flush=True)
    return dict(y=np.array(Y), e=W[I].argmax(1))


def landmarks(a, y):
    import mediapipe as mp
    from mediapipe.tasks import python as T
    from mediapipe.tasks.python import vision as V
    find = V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(
        base_options=T.BaseOptions(model_asset_buffer=Path(a.landmarker).read_bytes()), num_faces=1))
    r = [find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(x))).face_landmarks for x in y]
    return np.array([[[p.x * 512, p.y * 512] for p in f[0]] if f else np.full((478, 2), np.nan) for f in r], np.float32)


def fit(L, e, M, W) -> dict:
    """L [n,478,2] landmarks of poses with the emotions e; M, W: all frames of the sessions."""
    ok, out = np.isfinite(L).all((1, 2)), {}
    neutral = L[ok & (e == 0)][:, BONE].mean(0)
    A, pure, emo = np.c_[np.ones(len(BONE)), (neutral - 256) / 100], W.max(1) > 0.999, W.argmax(1)
    sd = M[pure].std(0)
    for k, name in OWN.items():
        d = L[ok & (e == k)][:, BONE].mean(0) - neutral
        C = np.linalg.lstsq(A, d, rcond=None)[0]
        left = np.abs(A @ C - d)
        out[str(k)] = {"name": name, "bone": np.round(C, 3).tolist(), "left_over_px": {"mean": round(float(left.mean()), 2), "max": round(float(left.max()), 2)},
                       "offset": np.round(M[pure & (emo == k)].mean(0) - M[pure & (emo == 0)].mean(0), 4).tolist()}
    return {"about": f"tools/dev/mouth/make_head.py, {int(ok.sum())} live poses, {len(BONE)} landmarks on bone. bone [3,2]: displacement (x, y) in px = "
                     "[1, (x - 256) / 100, (y - 256) / 100] @ bone against the neutral face, 512 px frame. offset: mean motion of the emotion - mean "
                     "neutral motion, to recognise the clips.", "emotions": out, "motion_std": np.round(sd, 4).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("out", "landmarker", "renderer", "base", "ref", "student", "emotion_pack", "mimi", "wavs"):
        ap.add_argument("--" + k, required=k == "out")
    ap.add_argument("--poses", type=int, default=24, help="per emotion")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def step(name, make):
        p = out / name
        if not p.exists():
            z = make()
            tmp = p.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                np.savez(fh, **z)
            tmp.replace(p)
        with np.load(p) as z:
            return {k: z[k] for k in z.files}

    def sessions():
        from qwen_avatar import refit_identity as RI
        return dict(zip("MWG", RI.sessions(a, lambda s: print(s, flush=True))))
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    s = step("sessions.npz", sessions)
    y = step("head_poses.npz", lambda: poses(a, s["M"], s["W"], s["G"]))
    L = step("head_landmarks.npz", lambda: {"L": landmarks(a, y["y"])})["L"]
    spec = fit(L, y["e"], s["M"], s["W"])
    (out / "own_head.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    for r in spec["emotions"].values():
        print(r["name"], "bone", r["bone"], "left over", r["left_over_px"])
    print("wrote", out / "own_head.json")


if __name__ == "__main__":
    main()

"""Identity gate: do all six emotions show the SAME person? (exit 3 = no)

Every earlier gate compared the renderer with its own teacher, or checked the identity on the NEUTRAL pose only (`identity/anchor`).
The happy face was another man and all of them passed. This gate draws the live engine's own motion of each emotion twice, with the
renderer under test and with the untouched IMTalker renderer on ref.jpeg (the same motion, always the right person), and compares:

    id      ArcFace cosine to ref.jpeg. A strong expression alone costs up to ~0.15, another face costs more (old happy: 0.27)
    look    low-frequency colour / light difference on the skin (0-255), with the untouched frame on ref.jpeg's background colour first
            (that renderer tints whole pictures by up to 3, which is no property of the face). Independent of any network: old renderer
            happy 7.0, sad 6.1, surprise 5.0, disgust 4.7, angry 4.0; identity-locked targets 0.6 - 2.2

    python -m qwen_avatar.identity_check --renderer renderer_emotion_final.pt --base weights/renderer.ckpt --ref weights/ref.jpeg \
        --student final.pt --emotion_pack emotion_adapter.pt --mimi weights/mimi.safetensors --face_id weights/w600k_r50.onnx --out DIR

The avatar never moves its head, so the face alignment is fixed by the landmarks stored in the renderer pack. The face-recognition
model is InsightFace buffalo_l / w600k_r50 (non-commercial research licence); it is only used to MEASURE and is never shipped or
streamed. Without --face_id only `look` is judged, and the report says so.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

EMOS = ("neutral", "happy", "sad", "angry", "surprise", "disgust")
ID_DROP_MAX, LOOK_MAX = 0.18, 3.5
ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


class FaceID:
    """ArcFace embedding with the avatar's fixed alignment. frames: RGB uint8 [512,512,3]."""

    def __init__(self, onnx, lm, threads: int = 2):
        import cv2
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(onnx), o, providers=["CPUExecutionProvider"])
        p = np.asarray(lm, np.float32)[:, :2] * 512.0
        five = np.stack([p[36:42].mean(0), p[42:48].mean(0), p[30], p[48], p[54]]).astype(np.float32)
        self.m, _ = cv2.estimateAffinePartial2D(five, ARC, method=cv2.LMEDS)

    def __call__(self, frame) -> np.ndarray:
        import cv2
        c = cv2.warpAffine(np.ascontiguousarray(frame), self.m, (112, 112)).astype(np.float32)
        e = self.net.run(None, {self.net.get_inputs()[0].name: ((c - 127.5) / 127.5).transpose(2, 0, 1)[None]})[0][0]
        return e / np.linalg.norm(e)


def skin_mask(lock) -> np.ndarray:
    """Forehead, cheeks and nose of an IdentityLock's avatar: no brows' edge, eyes, mouth or moving jaw."""
    return (lock.face * (1 - np.maximum(lock.eyes, lock.mouth)) > 0.8) & (lock.low < 0.999)


def look_drift(frames, base, mask, sigma: float = 14.0) -> float:
    import cv2
    g = lambda x: cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), sigma)          # noqa: E731
    return float(np.mean([np.abs(g(f) - g(b))[mask].mean() for f, b in zip(frames, base)]))


def judge(per: dict) -> dict:
    """per: {emotion: {"id", "id_base", "look"}} (id None = not measured) -> gate json."""
    checks = []
    for e, r in per.items():
        if r.get("id") is not None:
            d = r["id_base"] - r["id"]
            checks.append({"name": f"identity_emotion/{e}/face", "value": d, "ok": d <= ID_DROP_MAX,
                           "limit": f"<= {ID_DROP_MAX} below the untouched renderer ({r['id_base']:.2f})",
                           "cause": "this emotion is drawn with another person's face: the training targets were not identity-locked "
                                    "(train_emotion_renderer --identity_base, identity_lock.py)"})
        checks.append({"name": f"identity_emotion/{e}/look", "value": r["look"], "ok": r["look"] <= LOOK_MAX, "limit": f"<= {LOOK_MAX}",
                       "cause": "the skin colour / light changes with the emotion, which looks like another face or another photo"})
    return {"pass": bool(checks) and all(c["ok"] for c in checks), "checks": checks, "failures": [c for c in checks if not c["ok"]],
            "per_emotion": per}


@torch.no_grad()
def engine_motions(a, frames: int) -> dict:
    """{emotion: motion [frames,32]} of the live engine (guidance, clamp, lips) on one test sentence."""
    import soundfile as sf
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.timeline import STEP
    x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != 24000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 24000, sr).astype(np.float32)
    x = x[: STEP * min(len(x) // STEP, int(a.seconds * 12.5))]
    en = AudioMotionEngine(a.student, a.renderer, a.mimi, device=a.device, emotion_pack=a.emotion_pack, emotion="neutral",
                           idle_hold_s=1.0, close_lips=True, warm_emotions=True, warmup=torch.device(a.device).type == "cuda")
    out = {}
    for e in EMOS:
        en.reset()
        en.set_emotion(e, blend=False)
        m = en.run_clip(x).reshape(-1, 32)
        out[e] = m[np.linspace(min(20, len(m) // 4), len(m) - 1, frames).astype(int)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer", required=True, help="the narrow renderer to judge (it must hold ref_landmarks: any 05c renderer)")
    ap.add_argument("--base", required=True, help="the untouched IMTalker renderer (weights/renderer.ckpt)")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--student", required=True, help="base audio adapter (final.pt)")
    ap.add_argument("--emotion_pack", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", default=str(Path(__file__).resolve().parents[3] / "tools" / "test_question.wav"))
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--frames", type=int, default=6, help="frames per emotion")
    ap.add_argument("--face_id", default="", help="w600k_r50.onnx; empty = judge the skin look only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_gate_exit", action="store_true", help="smoke tests only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    from PIL import Image
    from qwen_avatar.identity_lock import IdentityLock
    from qwen_avatar.train_emotion_renderer import Teacher, load_student_renderer
    dev, out = torch.device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D, pack = load_student_renderer(a.renderer, dev)
    D.eval()
    er = pack.get("emotion_renderer") or {}
    if not er.get("ref_landmarks"):
        raise SystemExit(f"{a.renderer} holds no ref_landmarks: not a renderer of notebook 05c")
    ref = np.asarray(Image.open(a.ref).convert("RGB").resize((512, 512), Image.LANCZOS))
    lock = IdentityLock(ref, er["ref_landmarks"])
    fid = FaceID(a.face_id, er["ref_landmarks"]) if a.face_id else None
    if fid is None:
        print("[identity] NOTE: no --face_id model: faces are not compared, only the skin look is judged", flush=True)
    mot = engine_motions(a, a.frames)
    base = Teacher(a.base, a.ref, None, dev, blink_mode="none", tone_fix=True)
    lo, hi = (torch.tensor(x, device=dev) for x in er["range_guard"]) if er.get("range_guard") else (None, None)
    u8 = lambda x: (x.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()       # noqa: E731
    r, skin, per, rows = fid(ref) if fid else None, skin_mask(lock), {}, [[], []]
    for e, m in mot.items():
        m = torch.from_numpy(np.asarray(m)).float().to(dev)
        if lo is not None:
            m = torch.max(torch.min(m, hi), lo)
        with torch.no_grad():
            s = np.concatenate([u8(D(x, torch.zeros(len(x), dtype=torch.long, device=dev) if D.blink_emb is not None else None))
                                for x in m.split(2)])
            b = np.concatenate([u8(base.render(x)) for x in m.split(2)])
        per[e] = {"look": look_drift(s, [lock.on_ref_background(f) for f in b], skin), "id": float(np.mean([fid(f) @ r for f in s])) if fid else None,
                  "id_base": float(np.mean([fid(f) @ r for f in b])) if fid else None}
        print(f"[identity] {e:9s} " + (f"ArcFace to ref.jpeg {per[e]['id']:.3f} (untouched renderer, same motion: {per[e]['id_base']:.3f})  "
                                       if fid else "") + f"skin look {per[e]['look']:.1f}", flush=True)
        for row, f in zip(rows, (b, s)):
            row.append(f[len(f) // 2])
    g = judge(per)
    g["face_id"] = bool(fid)
    (out / "identity_gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    Image.fromarray(np.vstack([np.hstack(x) for x in rows])).resize((6 * 340, 2 * 340), Image.LANCZOS).save(out / "identity_check.png")
    for c in g["failures"]:
        print(f"[identity] FAIL {c['name']}: {c['value']:.3f} (limit {c['limit']}) -- {c['cause']}", flush=True)
    print(f"[identity] {'PASS: one person in all six emotions' if g['pass'] else 'FAIL'} -> {out / 'identity_gate.json'} "
          "(identity_check.png: top = untouched renderer, bottom = this one)", flush=True)
    return 0 if g["pass"] or a.no_gate_exit else 3


if __name__ == "__main__":
    sys.exit(main())

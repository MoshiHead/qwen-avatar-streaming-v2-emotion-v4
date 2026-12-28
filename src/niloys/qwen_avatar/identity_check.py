"""Identity gate: do all six emotions show the SAME person, with the head in the same place? (exit 3 = no)

Every earlier gate compared the renderer with its own teacher, or checked the identity on the NEUTRAL pose only (`identity/anchor`).
The happy face was another man and all of them passed. This gate draws the live engine's own motion of each emotion twice, with the
renderer under test and with the untouched IMTalker renderer on ref.jpeg (the same motion, always the right person; its picture is brought to
the photo's head as the training targets are), and compares:

    face     ArcFace cosine to ref.jpeg. A strong expression alone costs up to ~0.15, another face costs more (old happy: 0.27)
    look     low-frequency colour / light difference on the skin (0-255). Independent of any network: old renderer happy 7.0, sad 6.1,
             surprise 5.0, disgust 4.7, angry 4.0; identity-locked targets 0.6 - 2.2
    outline  the edge of the head against the photo's (head_outline.py): shift in px at 512, size in %, largest difference. Two versions of
             this gate did not look at it, and passed a smile whose head stood 5.8 px further left and was 0.6 % bigger (2026-12-28)
    place    how far the nose has moved from where the photo has it (px, sideways and up / down). It sits on the skull. Only disgust, which
             wrinkles the nose, pulls it up (by about 10 px, in this renderer as in the ones before it)
    lips     how far they are apart in the silence after the sentence (px; only a renderer with student/mouth.py can tell)

    python -m qwen_avatar.identity_check --renderer renderer_emotion_final.pt --base weights/renderer.ckpt --ref weights/ref.jpeg \
        --student final.pt --emotion_pack emotion_adapter.pt --mimi weights/mimi.safetensors --face_id weights/w600k_r50.onnx --out DIR

The avatar never moves its head, so the face alignment is fixed by the landmarks stored in the renderer pack. The face-recognition
model is InsightFace buffalo_l / w600k_r50 (non-commercial research licence); it is only used to MEASURE and is never shipped or
streamed. Without --face_id the faces are not compared, and the report says so.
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
SHIFT_MAX, SIZE_MAX, EDGE_MAX = 0.5, 0.3, 1.5                 # head outline: px, %, px
# Nose: px sideways, up / down. It moves a little with a smile and with speech: the mean of the gate's frames is 1.0 / 1.7 px for a correct happy, up to
# 1.4 / 2.5 px with some sentences (measured on 199 frames of happy and surprise). A head that was not taken out: 6.0 / 2.2 and 3.7 / 5.3 px.
PLACE_MAX, WRINKLE = (2.0, 3.0), {"disgust": 12.0}           # how far an emotion that wrinkles the nose may lift it
LIPS_MAX, SILENCE = 0.1, 20                                  # px; steps of 80 ms after the sentence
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


def skin_mask(lock, lm) -> np.ndarray:
    """Forehead, cheeks and nose of an IdentityLock's avatar: no brows' edge, eyes, mouth or moving jaw."""
    return (lock.face * (1 - np.maximum(lock.eyes, lock.mouth)) > 0.8) & (lock.yy < 512 * float(lm[33][1]) + 10)


def look_drift(frames, base, mask, sigma: float = 14.0) -> float:
    import cv2
    g = lambda x: cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), sigma)          # noqa: E731
    return float(np.mean([np.abs(g(f) - g(b))[mask].mean() for f, b in zip(frames, base)]))


def outline_drift(frames, lock) -> dict:
    """The largest values over the frames: {"shift" px, "size" %, "edge" px} of the head's outline against the photo's."""
    s = [lock.outline.summary(lock.outline.displacement(lock.outline.tinted(f))) for f in frames]
    return {"shift": max(float(np.hypot(x["right"], x["down"])) for x in s), "size": max(abs(x["bigger_pct"]) for x in s), "edge": max(x["max_px"] for x in s)}


def nose_drift(frames, lock, lm) -> list:
    """[sideways, up / down] px between the nose of the frames and the photo's: mean of the dense flow on it, + = right / down."""
    import cv2
    from qwen_avatar.identity_lock import FLOW_SMOOTH, LUM, _g, _local_norm
    p, k = np.asarray(lm, np.float32)[27:36, :2] * 512, np.zeros((512, 512), np.float32)
    cv2.fillConvexPoly(k, cv2.convexHull(p.round().astype(np.int32)), 1)
    k = cv2.dilate(k, np.ones((7, 7)))
    f = [lock._flow(lock.ref_norm, _local_norm(np.asarray(z, np.float32) @ LUM)) for z in frames]
    return [float(np.mean([(_g(z[..., i], FLOW_SMOOTH) * k).sum() / k.sum() for z in f])) for i in (0, 1)]


def judge(per: dict) -> dict:
    """per: {emotion: {"id", "id_base", "look", "outline", "place", "lips"}} (None = not measured) -> gate json."""
    checks = []

    def add(e, what, value, ok, limit, cause):
        checks.append({"name": f"identity_emotion/{e}/{what}", "value": value, "ok": bool(ok), "limit": limit, "cause": cause})
    for e, r in per.items():
        if r.get("id") is not None:
            d = r["id_base"] - r["id"]
            add(e, "face", d, d <= ID_DROP_MAX, f"<= {ID_DROP_MAX} below the untouched renderer ({r['id_base']:.2f})",
                "this emotion is drawn with another person's face: the training targets were not identity-locked "
                "(train_emotion_renderer --identity_base, identity_lock.py)")
        add(e, "look", r["look"], r["look"] <= LOOK_MAX, f"<= {LOOK_MAX}",
            "the skin colour / light changes with the emotion, which looks like another face or another photo")
        if r.get("outline") is not None:
            for k, m, u in (("shift", SHIFT_MAX, "px"), ("size", SIZE_MAX, "%"), ("edge", EDGE_MAX, "px")):
                add(e, f"outline_{k}", r["outline"][k], r["outline"][k] <= m, f"<= {m} {u}",
                    "the head changes its place, size or edge with the emotion: the renderer has no `still` mask (identity_lock.onto)")
        if r.get("place") is not None:
            for k, v, m in zip(("sideways", "height"), r["place"], PLACE_MAX):
                up = WRINKLE.get(e, m) if k == "height" else m
                add(e, f"nose_{k}", v, -up <= v <= m, f"{-up} .. {m} px",
                    "the face sits at another place than on the photo: the head that this emotion's motion carries was not taken out (identity_lock, own head)")
        if r.get("lips") is not None:
            add(e, "lips_closed", r["lips"], r["lips"] <= LIPS_MAX, f"<= {LIPS_MAX} px",
                "the lips stay open in silence: lip_rest.json does not belong to this renderer's mouth (own_mouth.pt)")
    return {"pass": bool(checks) and all(c["ok"] for c in checks), "checks": checks, "failures": [c for c in checks if not c["ok"]],
            "per_emotion": per}


@torch.no_grad()
def engine_motions(a) -> dict:
    """{emotion: motion [frames,32]} of the live engine (guidance, clamp, lips) on one test sentence and SILENCE steps after it."""
    import soundfile as sf
    from qwen_avatar.engine import AudioMotionEngine
    from qwen_avatar.timeline import STEP
    x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != 24000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 24000, sr).astype(np.float32)
    x = np.concatenate([x[: STEP * min(len(x) // STEP, int(a.seconds * 12.5))], np.zeros(SILENCE * STEP, np.float32)])
    en = AudioMotionEngine(a.student, a.renderer, a.mimi, device=a.device, emotion_pack=a.emotion_pack, emotion="neutral",
                           idle_hold_s=1.0, close_lips=True, warm_emotions=True, warmup=torch.device(a.device).type == "cuda")
    out = {}
    for e in EMOS:
        en.reset()
        en.set_emotion(e, blend=False)
        out[e] = np.asarray(en.run_clip(x)).reshape(-1, 32)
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
    from qwen_avatar.identity_lock import IdentityLock, bones_of, fit_shares, own_head_spec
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
        print("[identity] NOTE: no --face_id model: the faces are not compared", flush=True)
    mot = engine_motions(a)
    talk = {e: m[:-2 * SILENCE] for e, m in mot.items()}
    x, y = np.concatenate(list(talk.values())), np.concatenate([np.full(len(m), i) for i, m in enumerate(talk.values())])
    shares, spec, lm = fit_shares(x, y), own_head_spec(x, y), er["ref_landmarks"]
    base = Teacher(a.base, a.ref, None, dev, blink_mode="none", tone_fix=True)
    lo, hi = (torch.tensor(x, device=dev) for x in er["range_guard"]) if er.get("range_guard") else (None, None)
    u8 = lambda x: (x.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()       # noqa: E731
    r, skin, per, rows = fid(ref) if fid else None, skin_mask(lock, lm), {}, [[], []]
    for e, m in talk.items():
        i = np.linspace(min(20, len(m) // 4), len(m) - 1, a.frames).astype(int)
        m = torch.from_numpy(np.concatenate([m[i], mot[e][-1:]])).float().to(dev)                      # the last one: the face at rest
        if lo is not None:
            m = torch.max(torch.min(m, hi), lo)
        bones = bones_of(m.cpu().numpy(), shares, spec)
        with torch.no_grad():
            s = np.concatenate([u8(D(x, torch.zeros(len(x), dtype=torch.long, device=dev) if D.blink_emb is not None else None))
                                for x in m.split(2)])
            b = [lock.in_place(f, None if bones is None else bones[k]) for k, f in enumerate(np.concatenate([u8(base.render(x)) for x in m.split(2)]))]
            gap = float(D.mouth.gap(m[-1:])) if getattr(D, "mouth", None) is not None else None
        per[e] = {"look": look_drift(s, b, skin), "id": float(np.mean([fid(f) @ r for f in s])) if fid else None,
                  "id_base": float(np.mean([fid(f) @ r for f in b])) if fid else None, "outline": outline_drift(s, lock), "place": nose_drift(s, lock, lm),
                  "lips": gap}
        o, q = per[e]["outline"], per[e]["place"]
        print(f"[identity] {e:9s} " + (f"ArcFace to ref.jpeg {per[e]['id']:.3f} (untouched renderer, same motion: {per[e]['id_base']:.3f})  "
                                       if fid else "") + f"skin look {per[e]['look']:.1f}  head: shift {o['shift']:.2f} px, size {o['size']:.2f} %, edge "
              f"{o['edge']:.2f} px  nose {q[0]:+.1f} / {q[1]:+.1f} px" + (f"  lips at rest {gap:.2f} px apart" if gap is not None else ""), flush=True)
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

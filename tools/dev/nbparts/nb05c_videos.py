"""Comparison-video cell of notebook 05c."""

VIDEOS = r'''
header("Final validation · six-emotion comparison videos (teacher | original narrow | FINAL narrow)")
FINAL = WORK / "renderer_final" / "renderer_emotion_final.pt"
VID = WORK / "videos"
# the test sentence, plus a held-out clip of the dataset's own audio (a second voice)
_idx = json.loads((DATA / "index.json").read_text())
_val = [c for c in _idx["clips"] if c["val"] and c["emotion"] == 0] or [c for c in _idx["clips"] if c["val"]]
WAVS = [TEST]
if _val:
    import wave
    import numpy as np
    _pcm = np.load(DATA / f"{_val[0]['name']}.audio.npy")
    _w = WORK / "heldout_clip.wav"
    with wave.open(str(_w), "wb") as _f:
        _f.setnchannels(1); _f.setsampwidth(2); _f.setframerate(24000); _f.writeframes(_pcm.astype("<i2").tobytes())
    WAVS.append(_w)
    info(f"held-out clip: {_val[0]['name']} (not used for training)")
wav_args = " ".join(f"--wav {shlex.quote(str(w))}" for w in WAVS)
rc, out = psh(f'"$PY" -m qwen_avatar.renderer_videos --base {shlex.quote(str(ADAPTER))} --emotion {shlex.quote(str(PACK))} '
              f'--teacher {shlex.quote(str(FT_CKPT))} --orig "$W/renderer_narrow.pt" --final {shlex.quote(str(FINAL))} '
              f'--identity_base "$W/renderer.ckpt" --ref "$W/ref.jpeg" --blink "$W/blink_motion.pt" --mimi "$W/mimi.safetensors" {wav_args} '
              f'--out {shlex.quote(str(VID))} --seconds {VIDEO_SECONDS}'
              + (f" --cfg {VIDEO_CFG}" if VIDEO_CFG else "") + (" --no_gate_exit --allow_ungated" if SMOKE_TEST else ""),
              check=False)
for p in sorted(VID.glob("*_contact_sheet.png")):
    print(p.name, "(rows: happy, sad, angry, surprise, disgust; columns: teacher | original narrow | FINAL narrow)")
    show_image(p, width=1000)
for p in sorted(VID.glob("*_teacher_original_final.mp4")):
    print(p.name)
    show_video(p, width=1100)
VIDEO_GATE = VID / "video_gate.json"
_vg = json.loads(VIDEO_GATE.read_text()) if VIDEO_GATE.exists() else None
for _stem, _c in (_vg or {}).get("clips", {}).items():
    _fin, _org = _c["gate_final"], _c["gate_original"]
    (ok if _fin["pass"] else warn)(f"{_stem}: FINAL narrow {'PASS' if _fin['pass'] else 'FAIL'} "
                                  f"({len(_fin['failures'])} failing checks) | ORIGINAL narrow for comparison: "
                                  f"{'pass' if _org['pass'] else 'FAIL'} ({len(_org['failures'])} failing checks)")
    for _f in _fin["failures"][:30]:
        info(f"FAIL {_f['name']:46s} value {_f['value']}  (limit {_f['limit']})")
    for _fam in sorted({_f["name"].split("/")[0] for _f in _fin["failures"]}):
        info(f"cause of '{_fam}': " + next(_f["cause"] for _f in _fin["failures"] if _f["name"].split("/")[0] == _fam))
if rc != 0 or not (_vg and _vg.get("pass")):
    if SMOKE_TEST:
        warn("SMOKE: the video gate did not pass (200 steps are not enough); the videos exist to check the mechanics.")
    else:
        fail("VIDEO GATE FAILED: the final renderer does not reproduce the teacher's expressions on the real LoRA output "
             "(failing checks and causes printed above). Do not export or deploy it.")
else:
    ok("Video gate passed on every clip: the final narrow renderer reproduces the teacher's expressions on the LoRA output.")
'''

IDENTITY_MD = r'''
## Identity gate · one person in all six emotions
The emotion clips of the dataset do not all show the avatar: with the smile removed, the happy clips are another man (face-recognition
similarity to `ref.jpeg` 0.48, neutral clips 0.93). Stage A learns those faces, and up to 2026-12-26 the final renderer copied them, so an
emotion change looked like a face swap. B2 now locks every teacher frame to `ref.jpeg` (`qwen_avatar/identity_lock.py`), and this gate proves it
on the **live engine's** motion: per emotion the face similarity and the skin colour / light against the untouched IMTalker renderer, the place,
size and edge of the head and the place of the nose against the photo, and whether the lips are closed in the silence after the sentence.
'''

IDENTITY = r'''
header("Identity gate: do all six emotions show the same person?")
IDC = WORK / "identity_check"
rc, out = psh(f'"$PY" -u -m qwen_avatar.identity_check --renderer {shlex.quote(str(FINAL))} --base "$W/renderer.ckpt" --ref "$W/ref.jpeg" '
              f'--student {shlex.quote(str(ADAPTER))} --emotion_pack {shlex.quote(str(PACK))} --mimi "$W/mimi.safetensors" '
              f'--face_id "$W/w600k_r50.onnx" --wav {shlex.quote(str(TEST))} --out {shlex.quote(str(IDC))} --device cuda'
              + (" --no_gate_exit" if SMOKE_TEST else ""), check=False)
print("top row: untouched IMTalker renderer (always the right person) | bottom row: the final renderer, same motion")
show_image(IDC / "identity_check.png", width=1000)
_ig = show_gate(IDC / "identity_gate.json", "Identity gate")
if rc != 0 or not (_ig and _ig.get("pass")):
    if SMOKE_TEST:
        warn("SMOKE: the identity gate did not pass (200 steps are not enough).")
    else:
        fail("IDENTITY GATE FAILED: at least one emotion shows another face, a moved head or open lips in silence (the failing checks are "
             "printed above). Do not export or deploy this renderer.")
else:
    ok("Identity gate passed: one person in all six emotions, the head never moves, the lips close.")
'''

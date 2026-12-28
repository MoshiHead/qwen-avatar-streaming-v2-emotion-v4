#!/usr/bin/env bash
# scripts/prepare_emotion.sh -- extra assets for the EMOTION renderer training (notebooks/05a, 05c):
#   weights/ref.jpeg          the avatar image            (niloy629/personaplex-parallel-depformer, sha256-checked)
#   weights/blink_motion.pt   the 367-frame blink latents (same repo, sha256-checked)
#   weights/renderer.ckpt     IMTalker's full renderer = the distillation TEACHER (cbsjtu01/IMTalker)
# and, with --landmarks, the identity gate's face-recognition model + onnxruntime, and face-alignment (68-pt landmarks for the eye / mouth / brow loss masks of the
# PersonaPlex renderer fine-tune; without it the trainer falls back to a data-driven face mask).
# Public downloads, no token. Existing files are kept. Run scripts/prepare_student.sh first.
#
#   bash scripts/prepare_emotion.sh [--landmarks]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
OURS_REPO=niloy629/personaplex-parallel-depformer
IMT_REPO=cbsjtu01/IMTalker
die(){ printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
[ -x "$PY" ] || die "no Python env: run scripts/setup_env.sh first"
mkdir -p "$W" "$ROOT/assets"
"$PY" - "$W" "$ROOT/assets" <<PYEOF || die "download failed"
import hashlib, os, sys
from huggingface_hub import hf_hub_download
W, assets = sys.argv[1], sys.argv[2]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()

def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(src, dst)

want = {}
for line in open(hf_hub_download("$OURS_REPO", "avatar_assets/SHA256SUMS", token=False)):
    h, f = line.split()
    want[os.path.basename(f)] = h
for f in ("ref.jpeg", "blink_motion.pt"):
    dst = os.path.join(W, f)
    if os.path.exists(dst) and sha(dst) == want[f]:
        print("    %s present, sha256 OK" % f)
        continue
    src = hf_hub_download("$OURS_REPO", "avatar_assets/" + f, token=False)
    if sha(src) != want[f]:
        raise SystemExit("hash mismatch for " + f)
    link(src, os.path.join(assets, f))
    link(os.path.join(assets, f), dst)
    print("    %s <- $OURS_REPO/avatar_assets (sha256 OK)" % f)

dst = os.path.join(W, "renderer.ckpt")
if os.path.exists(dst) and os.path.getsize(dst) > (1 << 20):
    print("    renderer.ckpt present (kept):", os.path.realpath(dst))
else:
    src = hf_hub_download("$IMT_REPO", "renderer.ckpt", token=False)
    link(src, dst)
    print("    renderer.ckpt <- $IMT_REPO")
print("    renderer.ckpt sha256", sha(dst)[:16])
PYEOF
if [ "${1:-}" = "--landmarks" ]; then
  if "$PY" -c 'import face_alignment' 2>/dev/null; then
    echo "    face-alignment present"
  else
    # --no-deps: never touch the pinned torch / numpy of this environment
    "$PY" -m pip install -q --no-deps face-alignment==1.4.1 || die "face-alignment install failed"
    "$PY" -c 'import skimage' 2>/dev/null || "$PY" -m pip install -q scikit-image || die "scikit-image install failed"
    "$PY" -c 'import numba' 2>/dev/null || "$PY" -m pip install -q numba || die "numba install failed"
    "$PY" -c 'import face_alignment; print("    face-alignment", face_alignment.__version__)' \
      || die "face-alignment does not import"
  fi
  # identity gate (qwen_avatar.identity_check): measures that all six emotions show the same person. InsightFace buffalo_l /
  # w600k_r50, non-commercial research licence: used for measuring only, never part of a trained or streamed model.
  "$PY" -c 'import onnxruntime' 2>/dev/null || "$PY" -m pip install -q --no-deps onnxruntime==1.20.1 || die "onnxruntime install failed"
  "$PY" - "$W" <<'PYEOF' || die "face-recognition model download failed"
import hashlib, os, shutil, sys
from huggingface_hub import hf_hub_download
WANT = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
dst = os.path.join(sys.argv[1], "w600k_r50.onnx")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if not (os.path.exists(dst) and sha(dst) == WANT):
    src = hf_hub_download("public-data/insightface", "models/buffalo_l/w600k_r50.onnx", token=False)
    if sha(src) != WANT:
        raise SystemExit("hash mismatch for w600k_r50.onnx")
    shutil.copyfile(src, dst)
print("    w600k_r50.onnx (identity gate) sha256 OK")
PYEOF
fi
echo "EMOTION ASSETS READY in $W"

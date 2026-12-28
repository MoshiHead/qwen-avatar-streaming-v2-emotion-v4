# The avatar's own mouth and head

Two files in `src/niloys/qwen_avatar/` belong to one avatar photo:

- `own_mouth.pt`: the photo's own lips, two rows of teeth and a small network that moves them. The live renderer draws them in every
  frame (`src/niloys/student/mouth.py` explains why).
- `own_head.json`: how far the happy and the surprise motion move and stretch the whole head. The training pictures are corrected by it
  (`src/niloys/qwen_avatar/identity_lock.py`, "Own head").

**You need this folder only for a new avatar photo.** The files for the present `weights/ref.jpeg` are already in the project, and
notebook 05c uses them as they are. New emotion clips need a new `own_head.json` too.

## Make the files for another photo

Do this after the new photo has a finished 05c renderer, emotion adapter and student. The helper models below need `onnxruntime` and
`mediapipe`. Put them in a separate environment; the live program does not use them. All commands start in the project folder.

1. The head:

   ```bash
   python tools/dev/mouth/make_head.py --out OUT --landmarker face_landmarker.task --renderer RENDERER.pt --base weights/renderer.ckpt \
       --ref weights/ref.jpeg --student STUDENT.pt --emotion_pack ADAPTER.pt --mimi weights/mimi.safetensors --wavs FOLDER_WITH_SPEECH
   cp OUT/own_head.json src/niloys/qwen_avatar/own_head.json
   ```

2. Pictures of the new face, drawn in many expressions and mouth shapes (GPU: some minutes; no mouth file needed yet):

   ```bash
   PYTHONPATH=src/niloys python -m qwen_avatar.refit_identity --bank_only --renderer RENDERER.pt --base weights/renderer.ckpt --ref weights/ref.jpeg \
       --blink weights/blink_motion.pt --student STUDENT.pt --emotion_pack ADAPTER.pt --mimi weights/mimi.safetensors \
       --wavs FOLDER_WITH_SPEECH --out OUT
   ```

3. The mouth:

   ```bash
   python tools/dev/mouth/make_mouth.py --work WORK --ref weights/ref.jpeg --bank OUT/bank.npz --renderer RENDERER.pt \
       --gfpgan gfpgan_1.4.onnx --landmarker face_landmarker.task --esrgan RealESRGAN_x2plus.pth
   cp WORK/own_mouth.pt src/niloys/qwen_avatar/own_mouth.pt
   ```

   Every step stores its result in `WORK`. After an interruption the same command goes on. The text at the top of `make_mouth.py` lists
   the steps.

4. The network around the mouth: the command of step 2 again without `--bank_only` (the bank in `OUT` is used again), or notebook 05c.

Look at the result before you use it: `python -m qwen_avatar.identity_check`.

## Limits

- The photo must show closed lips, looking straight into the camera. The closed mouth *is* the photo.
- The teeth are the median of what the renderer drew, not the person's real teeth. If you have a photo of the same person smiling,
  its teeth would be better.
- Head turns of more than a few degrees are not covered. The live avatar does not turn its head.

## Helper models

They are used here, on your computer, and nowhere in the live program.

| File | What for | Source | Licence |
|---|---|---|---|
| `gfpgan_1.4.onnx` | edges of teeth and lips in the training pictures | huggingface.co/facefusion/models-3.0.0 | GFPGAN: Apache-2.0; its licence file names parts of others with their own terms. Read it before commercial use |
| `face_landmarker.task` | 478 landmarks | storage.googleapis.com/mediapipe-models/face_landmarker | MediaPipe: Apache-2.0 |
| `RealESRGAN_x2plus.pth` | the photo at 1024 px | github.com/xinntao/Real-ESRGAN, release v0.2.1 | BSD-3-Clause |

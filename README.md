# new-qwen-motion-adapter-ready

An audio → motion **adapter** that drives the IMTalker real-time talking-head avatar directly from
**Qwen3-TTS** audio, so the Qwen ("Aiden") voice assistant gets the same lip-synced avatar as the
PersonaPlex + IMTalker system, **without running PersonaPlex at runtime**.

```
runtime (one GPU, ~1-1.5 GB, a few ms per 80 ms step)
  Qwen3-TTS clause audio ──► Mimi encoder latent + 8 sub-frame energies (12.5 Hz, streaming)
                         ──► adapter (CausalMotionStudent, 36.8 M params, 160 ms lookahead)
                         ──► distilled IMTalker renderer ──► JPEG frame + its 40 ms of audio ──► browser

training data (offline only)
  user questions ──► production PersonaPlex 7B + motion student (the teacher)
                 ──► (assistant audio, displayed motion, hidden state) every 80 ms
```

## Quick start on RunPod

1. Push this folder to `https://github.com/MoshiHead/new-qwen-motion-adapter-ready`.
2. Pod: any CUDA GPU with compute capability ≥ 8.0 and ≥ 24 GB (RTX 4090/5090, A100, H100, L40S …),
   one or several GPUs, a `/workspace` network volume with ≥ 100 GB free. Set the pod environment
   variable `HF_TOKEN` (an account that accepted the
   [`nvidia/personaplex-7b-v1`](https://huggingface.co/nvidia/personaplex-7b-v1) licence).
3. Upload and run **`notebooks/01_generate_dataset.ipynb`** top to bottom → `data/teacher/`.
4. Run **`notebooks/02_train_adapter.ipynb`** (same volume) → `runs/adapter/final.pt`, verified
   against the real-time service.
5. **Stream:** run **`notebooks/03_stream_avatar_assistant.ipynb`** on a pod with one ≥ 24 GB GPU
   (or two GPUs), ≥ 80 GB volume and HTTP port 8998 exposed. It installs the Qwen ("Aiden") voice
   assistant and this project, downloads the trained adapter from Hugging Face
   (`Darknsu/qwen-motion-adapter-v1` → `final.pt`, checksum-verified), starts the avatar service,
   checks it with Aiden's own voice, starts Aiden connected to it and prints the URL: you talk, the
   avatar answers with lip-synced video. Manual wiring: `integration/qwen_duplex/README.md`.
6. **Stream fast (everyday use):** **`notebooks/04_stream_fast.ipynb`** does only what streaming needs:
   it installs and downloads what is missing (skipped on later runs on the same volume), starts the
   avatar service and Aiden at the same time, and prints the link to a page that shows **only the
   avatar** with **Start / Stop / Reconnect**. No tests or previews (use notebook 03 for diagnosis).
7. **Emotion (optional), three gated notebooks in this order:** **`05a_emotion_data_and_renderer.ipynb`**
   (data → full-renderer fine-tune = teacher + gate → early narrow renderer + gate), **`05b_train_emotion_lora.ipynb`**
   (12 000-step LoRA, no early stopping → `emotion_adapter_<run>.pt`), **`05c_final_emotion_renderer.ipynb`**
   (final narrow renderer on the real LoRA output + gate, six-emotion comparison videos + gate →
   `renderer_emotion_final.pt`), then notebook 04 with `USE_EMOTION = True`. See [Emotion](#emotion) below.
8. **Automatic emotion (optional):** **`notebooks/07_emotion_predictor_dataset.ipynb`** → dataset,
   **`notebooks/08_train_emotion_predictor.ipynb`** → `emotion_predictor_<run>.pt`, then notebook 04 with
   `USE_EMOTION = True` and `USE_EMOTION_PREDICTOR = True`: the avatar's emotion follows what Aiden says.
   See [Automatic emotion](#automatic-emotion-emotion-predictor) below.
   Notebook 04 has both ON by default and downloads all three trained models (emotion adapter, emotion
   renderer, emotion predictor) from `Darknsu/qwen-avatar-emotions-models-v1` (`EMOTION_MODELS_REPO`; files
   at the repo root, found by their training names).

Notebooks 1 and 2 clone this repository, install everything, use **all GPUs** automatically, log to
`logs/` and resume after any interruption by simply running them again.

## What uses the GPUs, and how

| stage | multi-GPU strategy | resume |
|---|---|---|
| question prompts (Qwen3-TTS) | one TTS process per GPU, questions sharded | existing files kept |
| teacher generation | one PersonaPlex worker per GPU (2 on ≥ 70 GB cards), supervised, global speech-hours target | sessions written atomically; completed ones count; crashed workers restart |
| features | one extraction shard per GPU | only missing sessions |
| adapter training | DistributedDataParallel (torchrun), lr × √N, schedule in samples; a GPU-communication check first picks default NCCL, `NCCL_P2P_DISABLE=1`, gloo or 1 GPU (cloud pods often hang in NCCL P2P) | `checkpoints/latest.pt` every 1000 base steps, also across a different GPU count |
| avatar service | one GPU | – |

## Layout

```
notebooks/01_generate_dataset.ipynb   dataset generation (RunPod)
notebooks/02_train_adapter.ipynb      adapter training + verification (RunPod)
notebooks/03_stream_avatar_assistant.ipynb  Aiden voice assistant + avatar, live, with all checks (RunPod)
notebooks/04_stream_fast.ipynb        Aiden + avatar, start only (avatar-only page, Start/Stop/Reconnect)
notebooks/05a_emotion_data_and_renderer.ipynb  emotion data, stage A (full-renderer fine-tune) + gate, stage B1 (early narrow renderer) + gate (RunPod)
notebooks/05b_train_emotion_lora.ipynb         emotion LoRA, 12 000 steps, early stopping off, evaluated with the full stage A renderer (RunPod)
notebooks/05c_final_emotion_renderer.ipynb     stage B2 (final narrow renderer) + gate, six-emotion comparison videos + gate, export (RunPod)
notebooks/07_emotion_predictor_dataset.ipynb  text emotion predictor: dataset generation with Qwen3 (RunPod, 1-4 GPUs)
notebooks/08_train_emotion_predictor.ipynb    text emotion predictor: training + evaluation + export (RunPod, 1-4 GPUs)
scripts/
  setup_env.sh          Python 3.10 env in ./env (torch 2.8 / CUDA 12.8 + pinned production packages)
  prepare_teacher.sh    PersonaPlex + avatar weights, GPU probe, TensorRT decoder (needs HF_TOKEN)
  prepare_student.sh    Mimi + motion student + renderer (public; enough for training and serving)
  make_prompts.sh       user-question WAVs with Qwen3-TTS in ./env-tts (all GPUs)
  generate.sh           teacher dataset on all GPUs           (qwen_avatar.launch_gen)
  features.sh           features on all GPUs                  (qwen_avatar.launch_features)
  train.sh              adapter training on all GPUs          (torchrun + qwen_avatar.train)
  preview.sh            teacher | adapter MP4s of held-out sessions
  serve.sh              the real-time avatar service for the Qwen assistant (port 8999; AVATAR_EMOTION_* env)
  prepare_emotion.sh    ref.jpeg, blink_motion.pt, IMTalker renderer.ckpt (+ --landmarks: face-alignment, identity-gate model)
  setup_emogen_env.sh   ./env-emogen (Python 3.12, vLLM 0.10.2 or transformers) for the predictor dataset
  train_emotion_predictor.sh  emotion predictor training on all GPUs (torchrun + qwen_avatar.train_emotion_predictor)
  selftest.sh           unit tests + offline-features == runtime-features check
  gpumon.sh             GPU utilisation/memory logger
  run_teacher.sh        the production PersonaPlex + IMTalker configuration (teacher / live server)
  env.sh                shared environment (DATA_DIR, RUN_DIR, LOG_DIR, ADAPTER, PYTHONPATH)
src/niloys/qwen_avatar/ the adapter: data generation, features, training, runtime engine, service
src/niloys/student/     CausalMotionStudent + DistilledRenderer (shipped architectures; the emotion renderer adds the photo's own
                        mouth, skin texture and head outline: mouth.py, renderer.py)
src/niloys/live/        production try19 PersonaPlex + IMTalker server code (the teacher)
src/niloys/*.py         production fast paths (int4 trunk, parallel depformer, Mimi graph, TensorRT)
src/imtalker/           IMTalker live-pipeline code the teacher imports
src/moshi_pkg/          the PersonaPlex moshi package (also provides Mimi)
tools/                  GPU probe, TensorRT builder, prompt synthesis, test question, live-server test
tools/dev/              notebook generators (edit these, not the .ipynb): make_notebooks.py (01, 02),
                        make_stream_notebook.py (03, built from the Qwen repo's aiden_runpod.ipynb),
                        make_fast_stream_notebook.py (04, built from 03; NOTE: regenerating 04 with it
                        drops the emotion cells s4-e01..e04 and the emotion config, re-add them),
                        make_emotion_notebooks.py (05, 06), make_predictor_notebooks.py (07, 08)
tools/dev/mouth/        only for another avatar photo: makes own_mouth.pt and own_head.json (README.md inside)
emotion_models/         renderer_emotion_final.pt, the emotion renderer with one identity (used by notebook 04)
integration/qwen_duplex the Qwen assistant files that talk to the avatar service (+ apply script)
```

Generated (git-ignored): `env/`, `env-tts/`, `env-emogen/`, `.miniforge/`, `weights/`, `assets/`, `hf/`, `models/`,
`data/teacher/`, `data/prompts/`, `runs/`, `logs/`.

## Command line (without the notebooks)

```bash
bash scripts/setup_env.sh
HF_TOKEN=hf_... bash scripts/prepare_teacher.sh
bash scripts/selftest.sh
bash scripts/make_prompts.sh
TARGET_HOURS=8 bash scripts/generate.sh          # all GPUs; re-run to resume
bash scripts/features.sh
bash scripts/prepare_student.sh                  # (already satisfied after prepare_teacher.sh)
bash scripts/train.sh                            # all GPUs; re-run to resume
bash scripts/preview.sh --sessions 3
bash scripts/serve.sh                            # then: python -m qwen_avatar.check_service --wav tools/test_question.wav
```

Locations can be changed with `DATA_DIR`, `PROMPTS_DIR`, `RUN_DIR`, `LOG_DIR`, `ADAPTER`.

## The dataset

`data/teacher/` holds one set of files per teacher session (`s<worker>_<index>`): `.audio.npy`
(int16, 24 kHz), `.motion.npy` (f32 [steps, 2, 32], what the live server shows), `.helium.npy` (f16
hidden state, for distillation), `.speech.npy`, `.user_rms.npy`, `.feats.npy` (f16 [variants, steps,
520]) and `.json` (written last = complete). `features.json` records the variants and the Mimi
checksum; `DATASET_READY.json` is written by Notebook 1 after validation. The held-out split is a
hash of the session name (5 %), stable as data grows.

## Adapter checkpoint format

`final.pt` is a regular motion-student pack (`cfg`, `model`, `eval`, `step`) plus `audio_features`
(feature kind, context, lookahead, padding vector, variants, Mimi sha256) and `suggested_gain`; it
loads with the unchanged try19 `load_student` and runs on the CUDA-graphed `make_student_sampler`.

## Emotion

The PersonaPlex emotion recipe (IMTalker_Personaplex_emotion_train_avatar, `EMOTION_V5`) conditions
the IMTalker **FM generator**. This runtime has no FM generator, so the same ideas are mapped onto
the motion adapter and the distilled renderer instead:

| PersonaPlex (FM generator) | here (CausalMotionStudent + DistilledRenderer) |
|---|---|
| 6 emotions + null id 6, adaLN emotion embedding | zero-init emotion embeddings at the adapter input and in every block |
| LoRA r32 / α64 on the FMT | LoRA r32 / α64 on the adapter blocks and heads (Mimi projection frozen), merged at load |
| CFG dropout 0.2, guidance at sampling | 2-row CUDA graph `[null, emotion]`, `null + cfg·(emotion − null)` every 80 ms |
| clip expression loss, audio swap 0.3, neutral context 0.5, 1/√freq weights, WarmupEMA 0.999 | the same, on retargeted avatar motion (speaker neutral → avatar statistics) |
| — | null row trained to reproduce the original adapter: `none` = the original avatar |
| IMTRenderer avatar fine-tune | Stage A (ported), then Stage B: re-distil `renderer_narrow.pt` from it on emotional motion |

**Voice independence + stability (QWEN_EMOTION_V3, open loop).** The emotion dataset's voice is not the streaming
voice (Qwen3-TTS), and the avatar service receives only PCM audio — there is no speaker/voice conditioning
to reuse. Training therefore uses a residual target (`--target residual`, default): lip sync is the frozen
base adapter's own output on the same audio, and the label adds only the slow (~1 s) expression displacement
with the neutral-clip voice bias removed; swapped-audio rows train the label's data-driven offset.
Stability is structural: at runtime only the frozen base adapter's own (null) trajectory is fed back, so the
emotion row is open loop and an emotion error can never accumulate through the residual head — this is what
broke the V1/V2 packs (the emotion row fed on its own output and diverged, e.g. happy/surprise pinned at the
clamp). Training uses exactly that free-run base trajectory as the motion context (`EmotionLoss.base_context`),
so train == runtime by construction. Free-running on the test voice is
tested (`test_voice_eval`: stability, lip-sync, expression probe at cfg 1.0/default/2.0) on the
**runtime-visible steps only**: the student outputs step t-L for audio step t, so the first L
lookahead outputs are a zero-context warm-up the service never displays (`DelayLine` / `run_clip`
discard them); their maximum is logged as `ood_startup_motion` but never gates. Stability itself is
judged in **raw motion units** (what the renderer receives): the safe limit is the original
adapter's raw maximum on the same audio plus twice the largest data expression offset, because a
large *normalized* value can simply mean a dimension with a small `motion_std`. The service's
`motion_gain` (the base adapter's `suggested_gain`) is applied before denormalisation, so the gate
measures the exact motion the renderer would receive. (This raw limit is
a conservative proxy for the renderer's training distribution; `diagnose_emotion` additionally
counts flat/black/white rendered frames.)
`--select_by stable_score` (default) picks the best checkpoint by that probe gated on stability and lip-sync,
a pack is saved at every evaluation (`runs/<run>/packs/stepNNNNNN.pt`), early stopping ends training when the
score stops improving, and a motion clamp stored in the pack (`motion_clamp`) bounds the shown
motion at runtime as the last safety net (CUDA-graph safe; `none` is still exactly the original adapter).
The clamp bounds **normalized** motion, so it is *not* a stability verdict: when the raw motion is already
inside the renderer-safe range a tight clamp only clips emotional peaks (the V1 pack's clamp of 8 cut
happy/surprise/disgust by 30-55 %, which made the faces look weak). Section 9 therefore previews with
`PREVIEW_CLAMP = 0` and the notebook default is `MOTION_CLAMP = 35` (16 pinned the happy / surprise / disgust mouth dims); an existing pack can be loosened without
retraining via `--clamp` / `--no-clamp` on `emotion_preview` and `diagnose_emotion`, `--emotion_clamp` on the
service, or `reselect_emotion --apply --apply_clamp N` to bake a new value into the exported pack. `qwen_avatar.diagnose_emotion`
traces adapter → guidance → renderer on the test voice (exit 2 = unstable pack; notebook 05b Section 9 refuses
to export it) and, when the clamp clips a raw-safe run, prints the recommended clamp. `qwen_avatar.inspect_emotion_dims` answers the question the pixel
count cannot: whether the label moves the motion dimensions **this renderer draws**. It prints the
displacement per label in raw units with its strongest dims, the cosine against the dataset offset,
the per-dimension rendered response (amplitude the emotions actually use) and the spatial signature
of each label's change (upper face / mid face / mouth-jaw vs "global head-scale-blur", which is what
looks like the same face). Use it when the six panels still look alike: high overlap between the
label's dims and the responsive dims means raise cfg/strength (or train with a larger expression
weight); low overlap means the target itself is wrong for this avatar and the training target must
emphasise the renderer-responsive dims. `qwen_avatar.reselect_emotion` re-scores every per-evaluation pack with the current
metrics and applies the winner — use it to fix the selection of a run trained before a metrics
change without retraining. Old behaviour: `--target full --select_by val_loss`.

### The four-stage pipeline (QWEN_EMOTION_V4): 05a → 05b → 05c

**Display offset = 0 (do not stack the expression twice).** The residual LoRA target is `base + slow(m − base)`, i.e. the
data's **whole** expression; at guidance 1.5 the LoRA alone reaches 1.1-1.2× the data's peak expression. The engine's
display offset (`defaults.offset` × the peak data offset, added after the sampler) is therefore a *second* copy: the old
default 1.0 showed ~2.2× (0.5: ~1.65×) — distorted happy / surprise / disgust, the mouth held in the pose and lip movement
~0.4-0.7× (05b / 05c v1 reports). `DEFAULT_OFFSET = 0` (05b writes it into the pack, `reselect_emotion --apply_offset`),
05c's tuned copy uses `PACK_OFFSET = 0`, `test_emotion` check 9e fails a pack whose runtime expression (LoRA + offset)
exceeds 1.5× the data's, 9f fails a pack whose articulation amplitude drops below 0.7× the original adapter's, and the
engine warns when an offset > 0 is used with a residual pack. Renderer **capability** tests (05a stage test, B1 / B2 gate
"offset" set) still draw talking + 1.0 × the data's peak expression (`RENDER_TEST_OFFSET`, `EVAL_OFFSET`).
**Stale B2:** 05c re-distils B2 when `renderer_emotion_final.pt` was built from different inputs (LoRA pack weights or
defaults, bank options, blink composite, loss mask: `train_emotion_renderer --check_current`, exit 5); the old folder is
kept as `renderer_final_stale_<time>`.

**Articulation-free expression (QWEN_EMOTION_V4).** MEAD actors speak happy / surprise / disgust with a wide-open mouth,
so `slow(m − base)` (the ~1 s average) contains a large *mean jaw / lip opening*; the residual target added it as a
constant on top of the base articulation and the mouth never closed. Landmarks of the 05b v3 test videos (B1 renderer,
mean inner-lip opening shift × the original adapter's std; closed-lip frames): surprise +4.3 (0 %), happy +2.2 (0 %, original
39 %), disgust +1.5 (4 %), angry +1.1 (26 %), sad −0.5 (held shut, articulation corr 0.46), neutral +0.1 — exactly the order
of the visible failures, while the scale-invariant checks (9b velocity correlation, 9f amplitude) passed. B2 reproduces
the teacher (gate passed), so the renderers only drew the motion they were given. Fix: `train_emotion --artic_var`
(05b `ARTIC_VAR = 0.85`, `ARTIC_MAX_RANK = 3`, `ARTIC_KEEP = 0`): the label displacement (label rows *and* audio-swap
offsets) is projected out of the articulation subspace — the principal directions of the base adapter's high-passed
(syllable-rate) motion on neutral voiced speech — so brows / eyes / cheeks / mouth corners carry the emotion and jaw
opening + lip closure stay the base adapter's. The run logs `articulation subspace (QWEN_EMOTION_V4)` with the share of
each emotion's data displacement that was removed; the pack stores it (`articulation`). New checks: `test_emotion` 9g
(articulation-subspace shift ≤ 0.5 × the original's spread on the test voice) and the stage-test issue `MOUTH_HELD`
(landmark opening level vs the same model's neutral video, |shift| > 0.75 std). The run folder is new (`RUN_NAME =
"emotion_v4"`); 05b refuses to resume a run without the V4 log line, and 05c's `--check_current` re-distils B2 for the new pack.

**Rendered lip aperture (QWEN_EMOTION_V5).** emotion_v4 fixed surprise and angry (closures back, landmark lip corr 0.51 /
0.43 vs 0.48) but not happy / disgust / sad: happy and disgust never closed (inner-lip p05 0.033 / 0.029, original 0.000;
stage-test MOUTH_HELD), sad's lips were pressed (lip corr 0.12, LIP_REG high), while 9g passed (0.26 / 0.11 / 0.02). Those
emotions part or press the lips through motion directions speech never uses (smile with parted lips, upper-lip raise,
pressed lips), so the speech articulation subspace cannot contain them; lower guidance alone does not fix it either (cfg 1.0:
closed-lip frames happy 14 %, surprise 15 %, disgust 6 % vs neutral 42 %). V5 measures what the viewer sees: before training
~3000 frames (base free run, dataset motion, V3 targets) are drawn by the gated B1 renderer, the 68-point inner-lip gap is
regressed on the normalized motion (held-out R² logged, `--aperture_min_r2`), and that direction joins the projection
(`train_emotion --aperture_renderer`, 05b `APERTURE = True`). Log line `lip aperture (QWEN_EMOTION_V5)` lists the predicted
lip-gap shift per emotion for the V3 / V4 / V5 targets. New check `test_emotion` 9h (predicted rendered lip-gap shift ≤ 0.5 ×
the base's std); 05b's **mouth gate** (Section 9c) blocks the export on any stage-test `MOUTH_HELD` (≥ medium) or high
`LIP_REG`. Run folder `RUN_NAME = "emotion_v5"`.

**Teacher target (QWEN_EMOTION_V7, the default; supersedes V3-V6).** The emotion rows are distilled from the PersonaPlex emotion
generator (`train_emotion_lora.ipynb`: base generator + live style LoRA + emotion LoRA, audio guidance 3, emotion guidance 4, no
offset), whose videos the user approved. `qwen_avatar.emotion_teacher` (05b Section 7b) writes its motion for every training clip
under all six emotions; `train_emotion --target teacher` learns it frame by frame (minus one constant level offset, so the
teacher's neutral rests where the base adapter rests). The label is independent of the voice, so no audio swap is needed. The null
row, the open loop and the runtime are unchanged. The vendored generator is `src/imtalker_emotion/` (the notebook's patches,
verbatim).

*Why.* Lip-sync was judged by loudness (landmark opening vs the audio envelope, pause opening, d'). That judge is wrong for
emotional speech: the approved videos fail it (corr 0.16-0.24, d' -0.8..0.0, mouth open in the pauses). SyncNet LSE-C (higher = better) agrees with the eye:

| source | neutral | happy | sad | angry | surprise | disgust |
|---|---|---|---|---|---|---|
| approved PersonaPlex video (20 s) | 9.5 | 9.6 | 10.1 | 10.1 | 9.4 | 9.5 |
| 05b v5, cfg 1.5 (12 s) | 7.9 | 5.9 | 6.7 | 7.5 | 8.0 | 6.6 |
| 05b v4, cfg 1.5 (12 s) | 7.9 | 5.5 | 6.9 | 7.5 | 7.6 | 4.8 |

On the two traced happy clips the dataset video scores 8.1 / 8.6, the adapter 9.2 / 7.5 and adapter + offset 4.4 / 4.4: the data is
fine, the added displacement breaks the sync. So 05b's export gate is `qwen_avatar.sync_gate` (every emotion >= 0.90 x the original
adapter on the same audio); `MOUTH_HELD` / `LIP_REG` are reported only, and `trace_05a` no longer calls the dataset broken.
**V7 run 1 (2026-12-25).** Lip-sync passed (every emotion 1.20-1.29 x the original adapter by SyncNet), the faces did not. Two causes,
neither in the training: (1) `reselect_emotion` was called without the run's own rule, so `stable_score` rejected every pack from
step 1500 on and step 1000 (error against the teacher 0.33) was exported instead of step 12000 (0.099); half-trained, it flips
between sad and angry brows. (2) all 05b videos were drawn by B1, distilled without this LoRA's motion and with the `replace` blink composite: a second
pair of brows and neutral eyes on surprise, ragged cheeks / jaw / lips on happy and disgust. Now: re-selection uses the rule stored in
the pack, 05b stops on a wrong checkpoint, 05c refuses such a pack, 05b draws with the full stage A renderer (`load_renderer` accepts
both kinds), and B2's bank uses guidance 1.0 / 1.25. The corrected pack and the new B2 still need a GPU run. Run folder `emotion_v7`.

**Eyes (QWEN_EMOTION_V8, 2026-12-25).** The V7 rerun fixed faces and brows, but sad and angry kept half-shut eyes. Cause: the trained
motion. The PersonaPlex generator blinks when its noise decides, not when the audio does (eyes shut in 35 % of the sad, 34 % of the angry, 3-16 % of
the other frames of the approved video), and a regression learns the average of open and shut. Same renderer, original adapter: open eyes,
so it is not the renderer. Rendering the approved video's own motion, visible eye (open about 2.7): sad mean of all frames 0.59, without the
blink frames 2.46; angry 1.56 / 2.38. Fix: `qwen_avatar.eye_open mask` (05b Section 7b) renders a sample of teacher frames, fits motion ->
visible eye, and marks the blink frames; `train_emotion` gives them no loss. No motion is edited, no loss weight changed; the runtime
keeps adding its blinks. `eye_open gate` (Section 9b3) blocks the export below 0.75 x the teacher's open eye (V7: sad 0.08, angry 0.61,
others >= 1.02; the approved video's motion through this mask: sad 0.91, angry 0.87). On about 400 real frames of that
video the detector finds about 90 % of the shut frames and keeps 98 % of the open ones (held out by time). Needs a new 05b training (the teacher motion is reused) and a GPU check. Run folder `emotion_v8`.

**Joint target (QWEN_EMOTION_V6, never trained; `TARGET = "joint"`).** V3-V5 all *composed* the base adapter's neutral
articulation with an emotion displacement (V4 / V5 only removed more of the displacement's mouth part). The IMTalker motion
latent does not support that composition. Evidence from the rendered videos (68-point landmarks):
- **05a stage test:** the existing adapter's motion plus the constant sad data offset gives landmark lip-sync 0.34 → 0.17
  (best lag −5.5 frames) on *both* full renderers.
- **V3:** happy / surprise / disgust kept the mouth open in the speech pauses (silence opening 0.062 / 0.102 / 0.050 vs
  neutral 0.004-0.017); sad's mouth no longer told speech from silence (d′ −0.31, lip corr 0.11).
- **V5:** the opening level is the base's again, but mouth crops show a fixed smile with teeth (happy), soft / blurred lips
  (surprise), pressed lips (disgust) and articulation visible only on strong syllables. These motions lie outside what the
  renderers were trained on (real emotional frames).

The PersonaPlex emotion LoRA (`IMTalker_Personaplex_emotion_train_avatar/train_emotion_lora.ipynb`) that produced natural
emotional talking never composes: its FM generator is trained *per frame on the real emotional motion*, so emotion and
articulation are learned jointly. `train_emotion --target joint` is that recipe on the causal student:
- label rows: target = dataset motion − neutral voice bias (per frame: mse / l1 / velocity + clip-expression loss);
- null row: the original adapter (preservation);
- audio-swapped rows: the clip-level expression loss only (no per-frame target; PersonaPlex does the same);
- the V3 **open loop** is kept: the context is the base adapter's own free run, so the emotion row is never fed back and
  cannot diverge (the closed-loop V1 / V2 `full` failure).

No articulation / lip-gap projection is used (`ARTIC_VAR = 0`, `APERTURE = False`; both stay available for `--target
residual`). The default guidance is `DEFAULT_CFG = 1.0`: the emotion row itself is the data's emotional motion, and guidance
above 1 also extrapolates its articulation difference to the base adapter (Section 9 still renders cfg 1 / 1.5 / 2 grids).
The runtime is unchanged. The stage-test `MOUTH_HELD` rule now judges what looks wrong: the mouth open **in the pauses**, or a
speech-vs-silence d′ below 0.4× the neutral video's. A wider mouth *while speaking* is no longer flagged, because MEAD's
surprise / happy speech really is wider. `test_emotion` 9g is informational for joint packs; new tests 10q / 10r cover the
joint target. Run folder `RUN_NAME = "emotion_v6"`; 05b refuses to resume a run without the log line
`target=joint (QWEN_EMOTION_V6)`.

`weights/ref.jpeg` is the avatar and the reference of the teacher and of both narrow renderers. The emotion clips do **not** all show
that person (earlier versions of this file said so; see "One person in all six emotions" below). The motion encoder of the full IMTRenderer stays **frozen** in every stage, so all
motion latents, the expression offsets and the LoRA remain valid whatever the renderer stages do.

| stage | notebook | what | gate (must pass before the next step) |
|---|---|---|---|
| **A** | 05a | fine-tune the **full IMTRenderer** on the avatar's real emotional frames (the PersonaPlex recipe, unchanged: `adapt → latent_token_decoder → decode`, motion + appearance encoders frozen, L1 + 10·VGG + 100·face-VGG with brows/forehead, GAN 0.1, lr 2e-5 cosine, EMA 0.999, 30k steps) | `renderer_teacher_check` → `renderer_ft/teacher_gate.json`: brows/forehead error of sad / angry / disgust down ≥ 15 %, eyes / mouth / full not worse by > 5 %; the **real** expression change (real neutral → real emotional frame) reproduced in brows / eyes / mouth; each expression offset on `ref.jpeg` visible and localized in the face; identity (`ref.jpeg` reconstruction) not worse |
| **B1** | 05a | **early narrow distill**: `renderer_narrow.pt` → `renderer_early.pt` from the stage A teacher; needs no LoRA | `renderer_early/gate.json` (below) |
| **LoRA** | 05b | emotion LoRA, **all 12 000 steps, `EARLY_STOP = 0`**, `RETARGET = mean`; every evaluation keeps a pack, `reselect_emotion` picks the best; judged through the full stage A renderer | `test_emotion` + `diagnose_emotion` stability gate |
| **B2** | 05c | **final narrow distill** on the **real LoRA output** (+ real clips, original-adapter talking motion, transitions, strength variation) starting from B1 → `renderer_emotion_final.pt` | `renderer_final/gate.json`, then `videos/video_gate.json` |

**Motion bank of B1 / B2** (raw avatar motion, 25 fps): real retargeted emotion clips (natural onsets / offsets; random
strength 0.6-1.3 around the avatar's neutral mean) · the original adapter's talking motion (keeps neutral quality) ·
smoothstep crossfades neutral ↔ emotion of 0.3-1.5 s · only a small share of synthetic eased peak offsets · (B2)
the real LoRA output for all five emotions at guidance 1-2 through the exact runtime path (guidance → clamp → motion
gain → denorm; display offset 0), verified equal to the real service sampler by `tools/dev/test_renderer_bank_cpu.py`.

**Motion representation / identity.** The narrow renderer takes **raw** avatar motion (`DistilledRenderer.forward`
normalises internally with its own `motion_mean / motion_std`). Both distillations copy `motion_mean / motion_std /
base_frame` from `renderer_narrow.pt` and **freeze** them; the trainer refuses an `--init` / resume whose buffers differ
and re-asserts them at every evaluation. An **identity anchor** (the motion of `ref.jpeg` must draw `ref.jpeg`) and the
talking-motion share keep the avatar and the neutral talking quality; the gate compares both with the original renderer.
A **range guard** (the raw motion range of the bank, +10 %) is stored in the renderer pack and applied by the engine and
the previews before the renderer, so it never sees a motion outside its training range (the suspected cause of the
happy / surprise flicker). Renderers without it (older ones) run unguarded as before.

**Loss.** L1 + 10·VGG + 100·face-VGG + 5·face-L1 (face = eyes + mouth + 1.5 × brows/forehead from `ref.jpeg` landmarks) +
a **temporal-pair loss**: for consecutive frames the student's frame-to-frame change must equal the teacher's. It
compares changes with changes, so natural expressive movement is reproduced (it is not damped) and only extra
student-only flicker is penalised; the gate's *energy* check (student / teacher frame-to-frame energy within 0.8-1.2)
proves it does not suppress movement.

**Loss and network of B2 since 2026-12-26** (`--loss_map balanced --detail_widths 128,96,64,24`; B1 is unchanged). The first
V8 run of 05c passed every gate and still had broken irises, noisy blinks and a ragged face edge on happy. The full renderer
draws the same motion sharply, so LoRA and stage A were not the cause. The renderer had the right *amount* of fine texture but
the wrong one (match with the teacher at 512 px: eyes 0.42-0.48, surprise blink 0.02, sides 0.39-0.71), because
(1) its loss map gave the eyes 2.8 % and the cheeks, under-eyes, sides and jaw edge nothing, and
(2) it has 8-32 channels from 128 px up.
Now `renderer_regions.py` gives every region a fixed share (eyes 25, upper face 20, lower face 25, sides 25, background 5 %),
the pixel and temporal losses are large enough to count, and `student/renderer.py` has an optional high-resolution **detail
branch** that starts as an exact no-op. CPU experiment on 325 real full-renderer frames, held-out scores, same start and
number of steps: only the map changed -> error left / right side 4.65 / 3.80 -> 2.09 / 1.54, nose + cheeks 6.48 -> 2.58, eyes
4.68 -> 3.98, brows and mouth unchanged; only the network changed (eye area) -> error 3.36 -> 2.91, match 0.855 -> 0.892. The gate and the video gate compare the fine texture at 512 px with open eyes **and**
inside blinks (`detail/...` checks; before: 256 px, open eyes only). Only 05c has to run again, not 05a or 05b.

**Live look: closed lips, blinks, disgust eyes, emotion changes (2026-12-26, recordings of all six emotions).** What was wrong and why:

| Seen live | Root cause | Fix |
| --- | --- | --- |
| soft, pale lips after a sentence; soft lips in speech | B2's bank held only speech: no closed lips, no resting face (the full renderer draws them sharply). The lips had no loss share of their own | `runtime_bank.py`: 360 sessions through the real engine go into the bank; `--loss_map balanced_lips` |
| surprise: eyes close half way in every blink (22-37 % still visible) | the `delta` blink adds the NEUTRAL lid movement to the wider eyes | `eye_blink.py`, `--blink_mode motion`: the lids of every emotion really close; only the eye area moves |
| disgust: eyes look blurred | not blur: eyes squint to 55 % of neutral, no light reflection left | a soft limit for squinting (same module) |
| the same three blinks every 14.7 s | fixed loop | the engine continues behind any blink while the eyes are shut (`BlinkOrder`; only with a renderer of this recipe) |
| the face snaps to a new emotion (up to 45 % of the change in one frame) | the bank had neutral <-> emotion only, no emotion -> emotion; 0.48 s fade; the page threw away frames decoded late | all 30 changes in the bank, 0.72 s fade, `page.html` / `avatar_page.html` draw late frames |
| faint dot pattern on the chin | drawn by the full renderer itself | `undot` removes the 1-pixel checkerboard from the teacher frames |

The motion sent to the renderer while Aiden speaks is unchanged, so the timing of the lips stays as it is. Only 05c runs again (it starts from the finished V8 renderer);
the emotion pack and the emotion predictor stay. New gates: `blink_closed/...` (<= 15 % of the open eye left in a blink) and
`rest_lips/...` (closed lips at least as sharp as the renderer it started from). Before training, 05c checks that the full renderer
itself shuts the eyes in all emotions and stops if not.

**One person in all six emotions (identity lock, 2026-12-27).** Live, an emotion change looked like another face being put over the
avatar. It was not the switching: the renderer drew what it had been taught. Face recognition (ArcFace, similarity to `ref.jpeg`):

| | neutral | happy | sad | angry | surprise | disgust |
|---|---|---|---|---|---|---|
| dataset clips | 0.90 | **0.52** | 0.75 | 0.67 | 0.74 | 0.63 |
| same live motion, untouched IMTalker renderer | 0.91 | 0.80 | 0.90 | 0.86 | 0.77 | 0.81 |
| same live motion, renderer of 2026-12-26 | 0.92 | **0.53** | 0.77 | 0.73 | 0.73 | 0.63 |

The happy clips show another man (with the smile removed still 0.48; neutral clips 0.93), and all emotion clips have their own light and
skin tone. Stage A learns `ref.jpeg + motion -> that frame`, so the motion became a switch for the face, and B1 / B2 copied it. Every gate
compared the renderer with its own teacher or checked the neutral pose only, so all of them passed. Going back to the untouched renderer is no
way out: it keeps the person but draws sad / angry / disgust too weakly.

* `identity_lock.py` corrects the **training targets**: the untouched renderer's frame (the person) is moved by a small dense flow to where the
  expression has its brows, cheeks and jaw, and gets its furrows, mouth and eyelids. For happy only the lower face may follow the clip.
  These are training pictures only. While streaming nothing is corrected or blended: the renderer draws every frame from the motion alone.
* **05c / B2** always trains on such targets (`--identity_base weights/renderer.ckpt`); a renderer without it counts as stale.
  The targets are made on the GPU; only the optical flow runs on the CPU, one step ahead, while the GPU trains. (The first version did all of
  it on the CPU: 0.17 s per frame, 13 frames per step, 0.9 it/s. Same targets, so such a run can be stopped and resumed with this code.)
* `refit_identity.py` corrects a finished renderer without the dataset and without stage A (also on a CPU, a few hours).
  **`emotion_models/renderer_emotion_final.pt` is made this way** (now with version 3 of the lock, see below); notebook 04
  uses it until the renderer of `EMOTION_MODELS_REPO` has the same version. Motion, lip timing, emotion pack and predictor are unchanged.
* `identity_check.py` is the new gate (05c, before the export): it fails if an emotion shows another face or another skin colour.

| live engine, same motion | neutral | happy | sad | angry | surprise | disgust |
|---|---|---|---|---|---|---|
| face vs `ref.jpeg`: untouched renderer | 0.96 | 0.82 | 0.92 | 0.86 | 0.78 | 0.82 |
| 2026-12-26 renderer | 0.95 | 0.54 | 0.78 | 0.72 | 0.73 | 0.66 |
| **identity-locked** | 0.95 | 0.72 | 0.78 | 0.74 | 0.72 | 0.69 |
| skin colour / light shift: 2026-12-26 renderer | 2.0 | 6.8 | 5.7 | 4.0 | 5.1 | 4.7 |
| **identity-locked** (limit 3.5) | 0.8 | 0.9 | 1.9 | 2.2 | 2.0 | 2.3 |

A strong expression alone lowers the face value a little (see the untouched renderer). In an 87 s conversation with 11 automatic
emotion changes the skin changes 5.0 instead of 7.8 grey levels per change. Lip movement, blinks and flicker stay as they were, eyes and
mouth keep their sharpness within 5 %, skin texture is up to 8 % softer.

Recordings: `output_log/streaming_recorded_videos_v2/` (`before_after/` = old | new with identical motion and audio).
The face-recognition model (InsightFace `w600k_r50`) has a **non-commercial research licence**. It only measures; no trained or streamed
file contains it. Without it (`--face_id ""`) the gate still judges the skin look.

**Happy, surprise and real skin (identity lock version 2, 2026-12-28; recordings v5).** Compared: the recordings, notebooks and models `v3`
(re-fit) and `v4` (new 05c run). Only the renderer differs between them; sad, angry and disgust are fine in both and are left alone. The first
two rows did not go far enough, and the gate did not see it: version 3 (next section) replaces them.

| seen live | cause | fix |
|---|---|---|
| happy slightly changes the whole face | clips without a speaker name are retargeted with one common neutral pose, so the other man's face shape (brows 5 px higher, nose 10 px wider, eyes 5-8 px higher) is part of the happy **motion**. Version 1 of the lock took "the right person" from the untouched renderer driven by that motion, which draws exactly this shape | a constant part was taken out of the motion before the training targets were drawn. It put brows, eyes and nose back, but not the outline of the head |
| surprise: pinched mouth when muted | `lip_rest` closed only the lips while the jaw stayed dropped | for surprise it led jaw, mouth width, corners and lips together to a closed mouth; version 3 has a resting face for every emotion |
| surprise: staring eyes | copied from the clips | the avatar's own eyes and blinks, drawn by the untouched renderer |
| happy / surprise changes look rushed | they move the face about twice as far as the others in the same 0.72 s | 0.88-1.2 s for these two (`FADE_LONG`); every other change keeps its 0.72 s |
| skin looks soft, not HD | pores are noise to a loss, a network that redraws them draws a blur: half of the photo's fine texture was left | the renderer **moves** the photo's own texture with a small flow field it predicts from the motion (`skin_from`, `student/renderer.py`); one network, no overlay |

`identity_check.py` could not see the first one (it compared with the same untouched renderer), so it now also measures where brows, eyes and
nose are. (Not the outline of the head: that came with version 3.)

| live engine, same motion and audio, v4 -> new | neutral | happy | sad | angry | surprise | disgust |
|---|---|---|---|---|---|---|
| brows / eyes / nose away from the avatar's own, px (limit 2.0) | - | 8.2 -> **0.9** | - | - | 3.8 -> **0.6** | - |
| face vs `ref.jpeg` (ArcFace) | 0.95 -> 0.94 | 0.73 -> **0.80** | 0.77 -> 0.77 | 0.73 -> 0.73 | 0.74 -> **0.78** | 0.68 -> 0.69 |
| skin colour / light shift, 0-255 (limit 3.5) | 0.8 -> 0.8 | 5.7 -> **0.7** | 1.9 -> 1.9 | 2.2 -> 2.1 | 2.0 -> **0.4** | 2.4 -> 2.3 |
| fine skin texture (photo = 1) | 0.56 -> **0.97** | 0.59 -> **0.96** | 0.55 -> **0.95** | 0.57 -> **0.97** | 0.56 -> **0.95** | 0.57 -> **0.94** |
| change of the picture without its fine texture, 0-255 | 0.4 | 11.4 | 0.5 | 0.6 | 5.1 | 0.6 |

Changes into and out of happy move the brows 0.0-0.4 px (v4: 3.4-4.7 px). Lip opening over time agrees with v4 (correlation 0.997 or more), so the
lip sync is the same. Flicker of the shading is that of v4 (within 0.1 of 255); the pores add up to 0.7 of 255 per frame because they move with
the skin, less than in the training targets. One frame costs about 11 % more on a CPU; the speed on the GPU was not measured here. A raised
brow and a half closed eyelid (one or two frames of a blink) stay a little softer than the rest of the face, as they were in v4.

Recordings: `output_log/streaming_recorded_videos_v5/` (six emotions, an 87 s conversation with 11 emotion changes, the audio and the emotion
timing of the two v4 recordings played again; `before_after/` = v4 renderer | new, both with the new motion). They were drawn offline by the
live engine's code on a CPU, not recorded from a running GPU service.

**Same head, own mouth, 1024 px (identity lock version 3, 2026-12-28; recordings v6).** Seen in the v5 recordings, and what was behind it:

| seen in v5 | cause | fix |
|---|---|---|
| happy: the whole head grows and moves to the left | the people of the happy and surprise clips have no neutral clip, so the retargeting calls their longer head "happy": the **motion** moves the eyes 9 px and the nose 5 px up and lowers the chin. Version 2 of the lock put brows, eyes and nose back in part, the outline stayed 5.8 px further left and 0.6 % bigger, and no gate measured it | the untouched renderer draws the emotion from its own motion, and exactly this stretch (measured on eye corners and nose, `own_head.json`) is taken out of the training pictures. Smile, cheeks, folds, brows and lids stay. On and outside of the head's outline every frame **is** the photo (`head_outline.py`, `still` in `student/renderer.py`), so no motion can move or resize the head |
| surprise: pinched, stretched, more attentive than surprised | the same stretch, and a correction of the motion that also changed the expression. In the clips the upper lids stop at the rim of the iris; v5's eyes only looked large because they were stretched with the head | drawn from its own motion, as above: raised brows, a jaw that drops. The lids open about 3 px further than in the clips, until a trace of white shows above the iris (`wide` in `eye_blink.json`); no other emotion reaches the range where this starts |
| lips and teeth soft, no clear edges | the network drew them again in every frame from 8 to 24 channels. The same motion shows different teeth in the training pictures, so it learned their average | `student/mouth.py`: the photo's own lips and two rows of teeth are **moved** by the motion. The network draws the skin around them and was trained to fit them |
| muted: a slit, or pressed lips | nothing in the renderer knew that two lips touch; the resting faces of happy and surprise were solved, not seen | the opening between the lips can not be negative and both lips meet in the photo's own lip line. Resting faces that close completely (`lip_rest.json`), for happy and surprise the mean of real closed frames |
| everything a little soft on the page | the page enlarges 512 px frames to about 950 px | frames of 1024 px (`--frame_size`) |

The mouth is a part of the renderer, not an effect on a finished picture: one file, one call, driven by the same 32 motion values. The lip timing is
that of the motion model as before. `own_mouth.pt` and `own_head.json` belong to `weights/ref.jpeg` and to these emotion clips; `tools/dev/mouth/README.md`
tells how to make them for another photo.

**1024 px frames** need about 12 Mbit/s instead of 5. `AVATAR_FRAME_SIZE=0` (default) sends the largest size the renderer can draw and goes on with 512 px
when the connection is too slow for it (frames wait in the service, or the sound runs dry in the browser) or the machine is (more than 64 of the 80 ms
per step); `/health` shows `frame_size`. `512` or `1024` fixes the size.
`AVATAR_JPEG_QUALITY=0` (default) is 90 for 512 px and 85 for 1024 px. The photo has 512 px: the finer lines of the 1024 px picture are the work of an enlarger
(Real-ESRGAN, used once, offline). A larger photo would bring real detail.

Measured on the finished recordings, v5 and new with the same speech. Positions are px of a 512 px frame; the mouth was compared at 1024 px.

| v5 -> new | neutral | happy | sad | angry | surprise | disgust |
|---|---|---|---|---|---|---|
| edge of the head against the photo, worst frame: shift, px | 0.8 -> **0.1** | 6.2 -> **0.1** | 2.1 -> **0.1** | 1.2 -> **0.1** | 3.9 -> **0.1** | 1.7 -> **0.0** |
| ... size, % | 0.2 -> **0.0** | 1.1 -> **0.0** | 0.6 -> **0.0** | 0.6 -> **0.0** | 1.8 -> **0.0** | 0.2 -> **0.0** |
| nose against the photo, sideways / up and down, px (the gate allows 2.0 / 3.0) | 0.1 / 0.4 -> 0.1 / 0.4 | 6.0 / 2.2 -> **1.1 / 1.6** | 0.5 / 0.7 -> 0.5 / 0.6 | 0.2 / 0.5 -> 0.2 / 0.5 | 3.7 / 5.3 -> **1.0 / 1.1** | 0.3 / 8.8 -> 0.3 / 8.8 (wrinkled nose) |
| face against `ref.jpeg` (ArcFace) | 0.95 -> 0.95 | 0.79 -> **0.84** | 0.77 -> 0.78 | 0.73 -> 0.74 | 0.78 -> 0.78 | 0.68 -> 0.68 |
| skin colour / light, 0-255 (the gate allows 3.5) | 0.8 -> 0.8 | 4.6 -> **0.4** | 2.0 -> 2.0 | 2.3 -> 2.3 | 6.4 -> **0.6** | 2.4 -> 2.4 |
| opening of the eyes, px | 15.2 -> 15.8 | 16.6 -> 14.7 | 15.6 -> 15.5 | 15.3 -> 15.0 | 22.2 -> **23.6** | 14.3 -> 14.3 |
| closed lips: fine lines (photo = 1) | 0.26 -> **0.92** | 0.19 -> **1.07** | 0.27 -> **0.92** | 0.27 -> **0.92** | 0.25 -> **0.92** | 0.18 -> **0.93** |
| teeth: fine contrast, 0-255 | 5.0 -> **12.8** | 6.3 -> **13.1** | 6.5 -> **15.7** | 5.6 -> **15.4** | 5.3 -> **15.1** | 5.4 -> **16.6** |
| edge between upper lip and teeth, px wide | 6.2 -> **2.5** | 5.9 -> 5.0 | 4.6 -> **1.8** | 6.1 -> **1.9** | 4.6 -> **3.0** | 6.3 -> **3.9** |

* **Emotion changes:** the edge of the head stays within 0.06 px (v5: up to 6.0). The chin moves at most 3.4 px per frame (99 % of the frames; v5: 5.1).
* **Muted:** the lips touch along the whole line in all six emotions, until 0.1 to 0.2 s before the next word is heard: then they part, as in v5.
* **Lip timing** agrees with v5 in every recording: opening over time correlated 0.98 to 0.99, delay 0 ms.
* **Flicker:** with closed lips as in v5. While he speaks the lips change 3 to 21 % more from frame to frame, because there is detail that moves.
* **Gate:** `identity_check.py` measures the head's edge, the nose and the resting lips now. v5 fails it (22 limits), this renderer passes.
* **Speed:** on a CPU a frame takes 1.3 times as long as in v5, 2.1 times at 1024 px. On the GPU pods the renderers up to v4 needed 3.3 to 6.4
  of the 80 ms a step has (notebook 04's logs). The new one starts 623 GPU operations per step instead of 101, most of them tiny, and writes
  twice as many pixels at 1024 px: about 12 to 22 ms, plus 6 ms for the JPEGs. That is an estimate, not a measurement; `/health` shows the real
  time (`gpu_step_ms_p50`, `jpeg_ms_p50`).

`emotion_models/renderer_emotion_final.pt` was re-fitted from the v5 renderer; notebook 04 uses the newer of this file and the one in `EMOTION_MODELS_REPO`.
Emotion pack, predictor, 05a, 05b, 07 and 08 are unchanged. A new 05c run trains the same targets with the same mouth on the whole dataset and is not needed for
these fixes.

Recordings: `output_log/streaming_recorded_videos_v6/` (six emotions, `all_six_emotions_conversation` with every emotion and two ways into surprise and
back, the 87 s conversation with 11 emotion changes, the two v4 sessions played again, `before_after/` = v5 | new, with the same speech). They were drawn offline by the live engine's code on a CPU, not recorded from a running GPU
service; the speed on a GPU was not measured here.

**Lips in silence (live service, 2026-12-26).** With an emotion pack the lips started to move by themselves in long pauses: the
student remembers 10.24 s, the emotion clips are all speech, and a memory full of silence was never trained. The service now
freezes the student's state after `--idle_hold_s` (`AVATAR_IDLE_HOLD_S`, default 1 s, 0 = off) of silence; blinks go on. No
retraining. Test: `tools/dev/test_idle_hold_cpu.py`.

The emotion packs also rest with the lips a little apart, and the hold kept that. `qwen_avatar/lip_rest.py` reads the lip gap
from the 32 motion values (`lip_rest.json`, fitted on real rendered frames of this avatar) and closes the lips when a sentence
ends: closed about 0.3-0.5 s after the last word, free again before the next word is heard; frames of speech are bit-identical.
Since 2026-12-28 it does not only shut the lips but leads every emotion to its own resting face, a relaxed closed mouth with the brows, eyes and
cheeks of the emotion.
`--close_lips` (`AVATAR_CLOSE_LIPS`, default 1, 0 = off). Another avatar needs a re-fit: `python -m qwen_avatar.lip_rest --help`.

**Gates** (`qwen_avatar.renderer_gate`; thresholds in `DEFAULT_THRESHOLDS`): per emotion and region (brows, eyes,
mouth) *transfer* (the student's change relative to the teacher's, 0.7-1.6) and *shape* (cosine ≥ 0.7); teacher
visibility; neutral-talking PSNR and the identity anchor vs the original renderer; frame-to-frame *spike*, *jerk*
(flicker) and *energy* ratios student / teacher. A stage that fails writes **no renderer file**, exits with code 3 and
prints the failing checks with the actual cause (`gate.json`); the next stage and the next notebook refuse to start
behind it. Pod-side smoke runs (`SMOKE_TEST = True`) only print gate results.

**Final deliverable.** `05c` renders every emotion with the **same audio and the same motion** through the teacher, the
original narrow renderer and the final narrow renderer: `videos/<clip>_<emotion>_teacher_original_final.mp4` (three
panels), contact sheets, and the numeric gate on exactly those frames.

**Resume.** Stage A resumes from `checkpoints/last.pt`; B1 / B2 from `latest_state.pt` (model, EMA, optimiser, RNG,
step, bank hash — a changed bank refuses to resume); the LoRA from its own checkpoint; one pack per evaluation
(`packs/`), `eval_history.json`, `baseline.json`, `gate.json` are kept for every stage.

**Tests that need no GPU** (`python tools/dev/<file>`): `test_renderer_gate.py` (metric math),
`test_renderer_train_cpu.py` (sampler, temporal loss, evaluator, prerequisites), `test_renderer_bank_cpu.py` (bank ==
the live runtime path), `test_renderer_main_cpu.py` (whole `main()` incl. gating, exit codes, resume),
`test_live_look_cpu.py` (blinks, live motions in the bank, their gates), `node tools/dev/test_player_page.js` (no frame is lost in the browser),
`test_identity_lock_cpu.py` (one person in all emotions: targets, re-fit, gate, notebook 04's choice),
`test_mouth_cpu.py` (the renderer's own mouth, head outline and 1024 px frames), `test_make_mouth_cpu.py` (does the mouth builder find the lips' edges),
`test_renderer_detail_cpu.py` (detail branch, loss map, 512-px detail check), `test_b2_start_cell_cpu.py` (05c start cell),
`check_notebooks.py` (the three notebooks: syntax, names, flags, cross-notebook paths and requirements),
`test_stage_analysis_cpu.py` (stage-test metrics, issue detection, report), `test_stage_videos_cpu.py` (stage-test generation for
05a / 05b / 05c, missing checkpoints, GPU out-of-memory retry, never-raise guarantee) and `test_stage_notebook_cells_cpu.py` (the
generated stage-test notebook cells are executed with stubbed helpers).

**Automatic stage tests (test videos + quality analysis).** Every notebook ends its main task with a read-only test cell, one
shared template (`tools/dev/nbparts/stage_tests.py`) calling `python -m qwen_avatar.stage_test_videos --stage 05a|05b|05c`. It uses
the **same test audio** (`TEST_WAV` + one held-out dataset clip) and the exact runtime motion path, renders **A (baseline)** and
**B (trained)** with identical inputs, and writes `WORK_DIR/test_reports/<stage>/`:

| stage | notebook cell | A (baseline) vs B (trained) | output folder |
|---|---|---|---|
| 05a | Stage A5, after A2, before the A3 / A4 gate | original `renderer.ckpt` vs the stage A fine-tune (identical motion) | `test_reports/05a_full_renderer/` |
| 05b | Section 9b, after the evaluation, before the export | original adapter vs the trained emotion adapter, six emotions (same full stage A renderer) | `test_reports/05b_emotion_lora/` |
| 05c | Stage B2b, after B2, before the video gate | B1 `renderer_early.pt` vs final `renderer_emotion_final.pt`, six emotions (identical motion) | `test_reports/05c_final_renderer/` |

Each folder holds `test_analysis.md` (summary, configuration with checkpoint fingerprints, per-emotion results, detected issues with
severity / evidence / possible causes / recommended fixes, improvements and regressions, run log, hand-off for Claude Code),
`test_config.json`, `metrics/metrics.json` + `metrics/issues.json`, `videos/*.mp4` (A left, B right, audio included) and
`grids/*_contact_sheet.png`. Measured per video: emotion visibility (brows / eyes / mouth), lip-sync (68-point landmarks when
face-alignment is installed, else the mouth-box proxy), facial movement, smoothness / flicker, pop frames, frozen / blank / non-finite
frames, sharpness, colour drift. All are **pixel-level proxies** with heuristic thresholds (written into the report), not ground truth.
The cell never raises: a missing checkpoint gives a `SKIPPED` report, a failing video `PARTIAL` / `FAILED`, a GPU out-of-memory is
retried with a smaller chunk. Switch it off / redo it with `STAGE_A_TEST_VIDEOS` / `LORA_TEST_VIDEOS` / `FINAL_TEST_VIDEOS` (and
`*_TEST_FORCE`) in each notebook's Section 0. In 05b a failed stability gate is deferred until the videos exist (Section 9c stops
the notebook before the export); the teacher / B2 / video gates are unchanged.

* **Smoke test:** 05a / 05b / 05c each have `SMOKE_TEST = True` in Section 0 (tiny data, a few hundred steps, outputs in
  `WORK_DIR_smoke`, no upload; gates only print). Run them in order, then set it back to `False` for the real run.
* **05a** needs the emotion dataset with audio (`wav/…` or the audio track of `videos_512/*.mp4`), the motion labels
  and the `videos_512/` frames; **05b** output `export/emotion_adapter_<run>.pt`; **05c** output
  `export/renderer_emotion_final.pt` (+ gate reports, videos, optional HF upload).
* **04** with `USE_EMOTION = True` (paths or HF repo/file for both) starts the service with:

```bash
AVATAR_RENDERER=/path/renderer_emotion_final.pt AVATAR_EMOTION_PACK=/path/emotion_adapter.pt \
AVATAR_EMOTION=happy AVATAR_EMOTION_CFG=1.5 AVATAR_EMOTION_STRENGTH=1.0 bash scripts/serve.sh
```

Live control while streaming (no restart, no graph re-capture, crossfaded):
`GET /emotion`, `POST /emotion {"emotion":"sad","cfg":1.5,"strength":1.0}`, or the websocket message
`{"type":"emotion",...}`. Emotions: `none` (original avatar), `neutral`, `happy`, `sad`, `angry`,
`surprise`, `disgust`. With none of the `AVATAR_EMOTION_*` variables set, the service runs exactly as before.

## Automatic emotion (emotion predictor)

```text
user ─► Whisper ─► Qwen3.5 (Aiden) ─► clause text ─┬─► Qwen-TTS ─► QSPK audio ─────────────┐
                                                   └─► {"type":"text"} ─► emotion predictor ┴─► service: set_emotion when
                                                                                                 that clause's audio starts
```

**Why text + context (not audio).** Every reply clause exists as text before its audio
(`live_session.speak`: clause → TTS → avatar), so a text classifier decides while Qwen-TTS synthesises:
zero added latency. Qwen-TTS speaks one fixed voice without emotion control, so the audio would not carry
the intended emotion anyway. The label is **the emotion Aiden intends**, never a copy of the user's mood:
(1) Aiden's words are clearly emotional -> that emotion; (2) polite but vague reply ("I'm sorry to hear that") -> the user's
message tells what Aiden reacts to (death = sad, stolen deposit = angry on the user's behalf, rat in the soup = disgust);
(3) the user is rude to Aiden and Aiden stays calm -> neutral; (4) only calm, practical help or facts -> neutral. Datasets
made with an older rule must not be reused (notebook 08 refuses them). Decided from
`A = Aiden's reply so far` and `B = "User: …"` (`qwen_avatar.emotion_text.model_inputs`,
the same function in training and at runtime).

* **07** (`qwen_avatar.emo_pred_data` / `emo_pred_build`, env `./env-emogen`): Qwen3-4B/8B/14B (chosen by
  GPU memory, thinking off, vLLM or transformers) writes conversations in Aiden's style per planned
  scenario (about 200 kinds of conversation, 70 domains + 6 held out, 24 personas, confusable wording, topic ≠ tone,
  context-only replies, unfinished sentences, mood changes inside a reply, sarcasm, flawed speech recognition; the beginnings of
  the replies get their own labels); the same LLM, **blind to the target**, judges which emotion Aiden intends (two option orders); only
  agreeing, confident, deduplicated, balanced examples are kept. Default 5 000 per emotion + 250 per
  emotion from unseen domains, 1-3 rounds, one process per GPU (1-4), resumable chunks, distribution report.
* **08** (`qwen_avatar.train_emotion_predictor`, project env): RoBERTa classifier (6 layers, 82 M) from
  `j-hartmann/emotion-english-distilroberta-base` (its model card states no licence; `distilroberta-base`
  is the Apache-2.0 alternative), trained on the data of 07 + the hand-written v6 data,
  clause prefixes + soft labels, single GPU or DDP, resumable; first a copy of the dataset is cleaned (`emotion_starter --clean`: only
  labels that v6 confirms, no neutral beginnings of emotional replies; the first v7 without this lost against v6, 22 mistakes
  to 14); at the end the new predictor is compared with v6 and only a better one is exported;
  evaluation on val / test / unseen domains / the hand-written challenge set (`emotion_challenge.jsonl`)
  for the full reply, the first clause and every prefix (accuracy, macro P/R/F1, confusion matrices, ECE);
  temperature calibration and decision thresholds (non-neutral decisions ≥ 85 % precise); export
  `emotion_predictor.pt` (weights + tokenizer + calibration + thresholds) with a runtime parity check.
* **Runtime** (`qwen_avatar.emotion_auto`): the Qwen side sends `{"type":"text","epoch","seq","text","user",
  "prev","code"}` before each clause's TTS (only to a service whose hello reports `emotion_auto`). A worker
  thread predicts on the cumulative reply; per-reply hysteresis (first clause: ≥ `min_conf` else neutral;
  later: switch only at ≥ `switch_conf` with a `margin`). The producer applies the decision on the 80 ms
  step where that clause's first audio enters the adapter (`FLAG_FIRST`), with the live fade below;
  a late prediction applies at once; after `rest_s` of silence the face returns to neutral.
  Code-spoken lines ("I'll check the web.", search notices, "Here's what I found: …") keep the emotion.
  Barge-in / new session drop pending decisions. A failing predictor never affects audio or lip-sync.

**Switching (warm emotions, 2026-12-26).** The student remembers 10 s, so after a switch the old label stayed in its memory and
the new face needed 1-2 s; the crossfade also started from a frozen pose. The service now runs all six emotions side by side
(`EmotionMotionStudent.enable_warm`; possible because only the base row is fed back) and fades between them over 0.72 s
(`engine.FADE_FRAMES`). Both faces follow the speech during the fade; with one emotion shown the motion is unchanged.
`--warm_emotions` (`AVATAR_WARM_EMOTIONS`, default 1). Test: `tools/dev/test_auto_emotion_cpu.py`.

**Starter predictor.** Without a trained predictor, notebook 04 trains a small one itself, once (`qwen_avatar.emotion_starter`:
base classifier + hand-written messages and replies in `emotion_seed.jsonl` / `emotion_seed_replies.json`; about 45 min on a
CPU). Checks, never trained on: `emotion_challenge_live.jsonl` (120, polite replies) and `emotion_challenge_rules.jsonl` (63,
rules 1, 3 and 4) and `emotion_conversations.jsonl` (three live conversations + 17 multi-turn ones, every clause judged) and `emotion_challenge_cutoff.jsonl` (117 replies around unfinished speech: a few words without an event stay neutral, a clear event keeps its emotion); test any
pack with `python -m qwen_avatar.emotion_starter --check PACK --device cpu`. Aiden's previous reply is not an input: live, its
mood leaked into the next reply. An emotion whose probability falls below 1/6 (chance) returns to neutral. Search order in notebook 04:
`EMOTION_PREDICTOR_PATH` / `_REPO` / `_FILE`, notebook 08's export on the volume, `EMOTION_MODELS_REPO`, starter. The Emotion cell lists the
last clauses with the predicted and the shown emotion (`GET /emotion` -> `auto_history`).

```bash
AVATAR_EMOTION_PACK=/path/emotion_adapter.pt AVATAR_RENDERER=/path/renderer_emotion_final.pt \
AVATAR_EMOTION_PREDICTOR=/path/emotion_predictor.pt bash scripts/serve.sh
# optional: AVATAR_EMOTION_AUTO=0|1  AVATAR_EMOTION_AUTO_MIN_CONF  AVATAR_EMOTION_AUTO_SWITCH_CONF
#           AVATAR_EMOTION_AUTO_MARGIN  AVATAR_EMOTION_AUTO_REST_S=2.5  AVATAR_EMOTION_AUTO_NEUTRAL=neutral|none
#           AVATAR_EMOTION_PREDICTOR_DEVICE=cpu
```

Live: `POST /emotion {"auto": false|true}`; a manual `{"emotion": ...}` pauses auto mode until
`{"auto": true}`. `/health` and `GET /emotion` report `emotion_auto` (state, last decision, changes,
late decisions, predict latency); Aiden's log prints `AVATAR_EMOTION <emotion> reason=… p=…` per change.
Tests (CPU, no models): `python -m unittest qwen_avatar.test_emotion_text qwen_avatar.test_emo_pred_pipeline`
(from `src/niloys`) and `test_avatar_sink` in the Qwen repo.

## Real-time protocol (service ⇄ Qwen server)

* Qwen → service: `b"QSPK" | u32 epoch | u32 seq | u32 rate | PCM16` per TTS clause;
  JSON `{"type":"cancel","epoch":E}` on barge-in; `{"type":"viewer","on":bool}`;
  `{"type":"slow_link"}` when the sound runs dry in the browser: 512 px frames until the next browser session;
  `{"type":"text","epoch":E,"seq":S,"text":…,"user":…,"prev":…,"code":bool}` before a clause's audio
  (automatic emotion; ignored by a service without a predictor).
* service → Qwen: `{"type":"emotion_auto","emotion":…,"reason":…,"p":…,"epoch":E,"seq":S,"late":bool}`
  after each automatic emotion change (logged as `AVATAR_EMOTION`).
* service → Qwen → browser: `b"ADAV" | u32 epoch | AV01 header (44 bytes) | JPEG | 960 PCM16 samples`
  every 40 ms; flags 1 first / 2 last packet of a clause / 4 speech; epoch 0 = idle motion.
* `python -m qwen_avatar.check_service` verifies a running service end to end.

## Tests run while building this project

On CPU (no GPU available while building): plumbing unit tests; offline features == streaming
features (rel. diff 3e-6); feature extraction; training with warm start, checkpoints, resume, and
2-process DDP resuming a 1-process run; learnability (held-out free-running correlation 0.96, lag 0
on a synthetic task); runtime engine + renderer + previews; the avatar service against the
protocol check (sample-exact audio, cancel) and against the Qwen server's real `AvatarSink`;
the multi-worker generation supervisor (restart, global target, resume) with stand-in workers.
The PersonaPlex teacher itself needs the GPU pod (Notebook 1 runs it).


just push check
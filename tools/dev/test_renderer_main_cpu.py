"""CPU end-to-end test of train_emotion_renderer.main() (stub teacher / face mask / VGG, tiny real students).

    python tools/dev/test_renderer_main_cpu.py

Runs the REAL main(): bank building from a synthetic base adapter + LoRA pack + data, the gated evaluations, the
per-evaluation packs, latest_state.pt, resume after an interruption, the gate / exit-code logic, the frozen-buffer
guard, the prerequisite gates and the output files. The teacher is a smooth stub, the VGG loss a stub (torchvision and
VGG weights are not available off the pod), so the numbers mean nothing: this proves the control flow, files and
failure behaviour, not image quality.
"""
import contextlib
import copy
import io
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "dev"))
with contextlib.redirect_stdout(io.StringIO()):                     # reuse the synthetic base / pack / data fixture
    import test_renderer_bank_cpu as FX
import qwen_avatar.identity_lock as IL                               # noqa: E402
import qwen_avatar.train_emotion_renderer as TR                      # noqa: E402
from student.mouth import Mouth                                      # noqa: E402
from student.renderer import add_hd, add_mouth, build                # noqa: E402

n_ok = 0
R, BL = 64, 10
tmp = Path(FX.tmp)


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


# ---- stubs for what needs the pod (IMTRenderer, landmarks, VGG)
class StubTeacher:
    def __init__(self, ckpt, ref, blink, device, imtalker_dir, blink_mode, tone_fix=False):
        self.tone, self.tone_fix = torch.zeros(1, 3, 1, 1), bool(tone_fix)
        self.blink_mode, self.blink_maps, self.blink_active, self.open_idx, self.blink_len = "none", None, [], 0, 0
        self.ref_x = torch.zeros(1, 32)
        self.ref = torch.full((1, 3, R, R), 0.5)
        self.W = torch.randn(32, 3, R, R, generator=torch.Generator().manual_seed(3)) * 0.004

    def render(self, motion, phase=None):
        return (0.5 + torch.einsum("bd,dchw->bchw", torch.tanh(motion.float().cpu() / 4), self.W)).clamp(0, 1)


def stub_face_mask(ref, teacher, probe, w, device, log, lower_weight=0.0, mouth_weight=1.0):
    face = torch.zeros(R // 2, R // 2, dtype=torch.bool)
    face[4:28, 4:28] = True
    brows = torch.zeros_like(face)
    brows[4:12, 4:28] = True
    return torch.ones(1, 1, R, R), {"face": face.numpy(), "brows": brows.numpy()}, None


class StubVGG(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()

    def forward(self, p, t, m):
        d = (p - t).abs()
        return d.mean(), (d * m).mean()


sys.modules["train_renderer_avatar"] = types.SimpleNamespace(_patch_torchvision_vgg=lambda: None)
sys.modules["vgg19_mask"] = types.SimpleNamespace(VGGLoss_mask=StubVGG)
TR.Teacher, TR.face_mask = StubTeacher, stub_face_mask


def tiny_pack(path, seed, same_as=None):
    torch.manual_seed(seed)
    cfg = dict(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=BL)
    D = build(**cfg)
    if same_as is None:
        D.set_base(torch.full((3, R, R), 0.5), torch.randn(32) * 0.3, torch.rand(32) + 0.5)
    else:
        D.load_state_dict(same_as.state_dict())
    torch.save({"cfg": cfg, "model": D.state_dict(), "step": 1, "val_psnr": 30.0}, path)
    return D


orig = tiny_pack(tmp / "renderer_narrow.pt", 0)
tiny_pack(tmp / "init_same.pt", 1, same_as=orig)                     # same frozen buffers, different weights
bad = tiny_pack(tmp / "init_bad.pt", 2)                              # a different input space / identity
(tmp / "teacher.ckpt").write_bytes(b"x")


def run(out, stage, steps, init, extra=()):
    argv = ["x", "--stage", stage, "--emotion_data", str(FX.data), "--base", str(FX.base_path), "--orig", str(tmp / "renderer_narrow.pt"),
            "--init", str(init), "--teacher", str(tmp / "teacher.ckpt"), "--ref", "none", "--out", str(out), "--steps", str(steps),
            "--batch", "2", "--eval_every", "20", "--log_every", "10", "--warmup", "5", "--gen_clips", "0", "--n_trans", "6",
            "--n_offset_bank", "4", "--eval_frames", "6", "--eval_window", "12", "--device", "cpu", "--blink_mode", "none",
            *( ["--emotion_pack", str(FX.pack_path)] if stage == "final" else []), *extra]
    sys.argv = argv
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = TR.main()
        except SystemExit as e:
            rc = e.code
    return rc, buf.getvalue()


# ---- 1. a frozen-buffer mismatch must stop the run before any training
rc, out = run(tmp / "o_bad", "early", 20, tmp / "init_bad.pt")
check("main() refuses an --init whose motion_mean / motion_std / base_frame differ from the original",
      isinstance(rc, str) and "motion_mean" in rc or "differs" in str(rc), str(rc)[:80])

# ---- 2. early stage: 40 steps, 2 gated evaluations; the tiny stub student cannot pass -> exit 3, NO renderer file
o1 = tmp / "o_early"
rc, log1 = run(o1, "early", 40, tmp / "init_same.pt")
check("early stage runs end to end and trains 40 steps", "step 40/40" in log1 and (o1 / "latest_state.pt").exists(), str(rc))
check("a per-evaluation pack and eval_history are saved for every evaluation",
      sorted(p.name for p in (o1 / "packs").glob("*.pt")) == ["step000020.pt", "step000040.pt"] and (o1 / "eval_history.json").exists())
g1 = json.loads((o1 / "gate.json").read_text())
check("gate.json lists failing checks with cause text when the gate fails",
      g1["pass"] is False and g1["failures"] and all(c.get("cause") for c in g1["failures"]))
check("a failed gate -> exit code 3 and NO renderer_early.pt (the next stage must not start)",
      rc == 3 and not (o1 / "renderer_early.pt").exists() and "GATE FAILED" in log1)
check("the failing attempt is kept for diagnosis only (best_any.pt) and the baseline is reported",
      (o1 / "best_any.pt").exists() and (o1 / "baseline.json").exists() and "BASELINE" in log1)
pk = torch.load(o1 / "best_any.pt", map_location="cpu", weights_only=False)
er = pk["emotion_renderer"]
check("the pack records marker / stage / teacher / frozen buffers / range guard / gate_pass=False",
      er["marker"] == "QWEN_EMOTION_V4" and er["stage"] == "early" and er["gate_pass"] is False and
      er["frozen"] == ["motion_mean", "motion_std", "base_frame"] and len(er["range_guard"]) == 2)
D = build(**pk["cfg"])
D.load_state_dict(pk["model"])
check("the saved student keeps the ORIGINAL renderer's motion_mean / motion_std / base_frame bit for bit",
      all(torch.equal(getattr(D, k), getattr(orig, k)) for k in ("motion_mean", "motion_std", "base_frame")))

# ---- 3. resume: interrupt after 40, continue to 60 with the same bank; the second run starts at 40
rc, log2 = run(o1, "early", 60, tmp / "init_same.pt")
check("resume continues from latest_state.pt (step 40) with the same bank", "resumed from" in log2 and "at step 40" in log2
      and "step 60/60" in log2 and "step 10/60" not in log2, str(rc))
check("resume does not rebuild the bank", "motion bank from" in log2)
hist = json.loads((o1 / "eval_history.json").read_text())
check("eval history continues across the resume (steps 20, 40, 60)", [e["step"] for e in hist["evals"]] == [20, 40, 60])

# ---- 4. a different bank (changed option) must not silently resume
rc, log3 = run(o1, "early", 80, tmp / "init_same.pt", ["--n_trans", "7"])
check("a changed bank refuses to resume into old state", isinstance(rc, str) and "different inputs" in rc, str(rc)[:90])

# ---- 5. smoke path: --no_gate_exit -> exit 0, ungated renderer clearly marked
o2 = tmp / "o_smoke"
rc, log4 = run(o2, "early", 20, tmp / "init_same.pt", ["--no_gate_exit"])
check("--no_gate_exit (smoke) exits 0, writes an UNGATED renderer and says so",
      rc == 0 and (o2 / "renderer_early.pt").exists() and "UNGATED" in log4)
pk2 = torch.load(o2 / "renderer_early.pt", map_location="cpu", weights_only=False)
check("... whose pack says gate_pass = False (it can never be mistaken for a real result)",
      pk2["emotion_renderer"]["gate_pass"] is False)

# ---- 6. final stage: needs the LoRA, uses the 'gen' set, and refuses to start behind a failed gate
rc, log5 = run(tmp / "o_final_blocked", "final", 20, tmp / "init_same.pt", ["--require_gate", str(o1 / "gate.json")])
check("the final stage refuses to start while the early-stage gate failed", isinstance(rc, str) and "failed" in rc, str(rc)[:90])
rc, log6 = run(tmp / "o_final", "final", 20, tmp / "init_same.pt", ["--no_gate_exit", "--require_gate", str(o1 / "gate.json")])
check("smoke: the final stage runs behind a failed gate when explicitly allowed", rc == 0 and "SMOKE" in log6 and "LoRA pack step" in log6, str(rc))
check("the final stage evaluates the real-LoRA 'gen' set", "gen/" in log6 or "[gen]" in log6)
# ---- 6b. the sharper B2 recipe (balanced loss map + detail branch + 512-px detail check) through the real main()
_t = np.linspace(0, np.pi, 17)
_ring = lambda c, y, rx, ry, n: np.stack([c - rx * np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)),      # noqa: E731
                                          y - ry * np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))], 1)
_lm = np.concatenate([np.stack([.5 - .3 * np.cos(_t), .4 + .4 * np.sin(_t)], 1), np.stack([np.linspace(.28, .72, 10), np.full(10, .32)], 1),
                      np.stack([np.full(4, .5), np.linspace(.4, .5, 4)], 1), np.stack([np.linspace(.44, .56, 5), np.full(5, .54)], 1),
                      _ring(.37, .41, .06, .02, 6), _ring(.63, .41, .06, .02, 6), _ring(.5, .68, .1, .04, 20)])
TR.face_mask = lambda *a, **k: (*stub_face_mask(*a, **k)[:2], _lm.tolist())
_new = ["--no_gate_exit", "--loss_map", "balanced", "--detail_widths", "8", "--detail_lr", "5e-4"]
rc, log_d = run(tmp / "o_detail", "final", 40, tmp / "init_same.pt", _new)
check("final stage with the balanced map and the detail branch runs end to end",
      rc == 0 and "loss map balanced" in log_d and "detail branch 8" in log_d and "detail match with the teacher" in log_d, str(rc) + log_d[-300:])
pk_d = torch.load(tmp / "o_detail" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)
Dd = build(**pk_d["cfg"])
Dd.load_state_dict(pk_d["model"])
check("... the pack rebuilds with its branch, the branch was trained, the detail numbers are in the pack",
      Dd.detail is not None and float(Dd.detail_rgb.weight.detach().abs().sum()) > 0 and bool(pk_d["emotion_renderer"]["detail"])
      and pk_d["emotion_renderer"]["loss_map"] == "balanced")
check("... and every loader (service, previews) opens it with cfg + model alone", tuple(pk_d["cfg"]["detail_widths"]) == (8,))
rc, log_e = run(tmp / "o_detail", "final", 60, tmp / "init_same.pt", _new)
check("... an interrupted run resumes with the branch", rc == 0 and "at step 40" in log_e and "step 60/60" in log_e, str(rc))
rc, log_f = run(tmp / "o_detail", "final", 60, tmp / "init_same.pt", ["--no_gate_exit", "--check_current"])
check("--check_current: a renderer of another recipe (map / branch) is STALE", rc == 5, str(rc))
# ---- 6c. one identity (--identity_base): the teacher is wrapped, the pack says so, and a renderer without it is stale
_seen, BOX = {}, (16, 36, 32, 16)
_mouth = Mouth(box=BOX, hd=True)
for _k, _v in dict(center=torch.tensor([32.0, 10.0]), line=torch.tensor(44.0), lips=torch.tensor(0.6), lips2=torch.tensor(0.6)).items():
    getattr(_mouth, _k).copy_(_v)
_mouth.cover[:, 5:11, 8:24] = 1
_mouth.cover2[:, 10:22, 16:48] = 1


def stub_mouth(ref_u8, path=None):
    return copy.deepcopy(_mouth).eval().requires_grad_(False), np.full((2 * R, 2 * R, 3), 128, np.uint8)


class StubLock:
    skin, moves = np.random.default_rng(0).normal(0, 8, (R, R, 3)).astype(np.float32), np.ones((R, R), np.float32)

    def onto(self, D, mouth):
        N = add_mouth(D, mouth, (torch.arange(R) > 2).float().expand(1, R, R), torch.full((3, R, R), 0.5))
        N.mouth.requires_grad_(False)
        return N

    def with_hd(self, D, mouth, photo2):
        return add_hd(D, mouth, torch.from_numpy(photo2 / 255.0).permute(2, 0, 1), torch.zeros(3, 2 * R, 2 * R))


IL.own_mouth = stub_mouth


def stub_identity(teacher, base_ckpt, ref_path, lm, shares, device, imtalker_dir=None, spec=None, blink=None):
    _seen.update(base=base_ckpt, shares=shares, lm=np.shape(lm), rendered=0)
    w = types.SimpleNamespace(**vars(teacher), spec=spec, lock=StubLock())
    w.render = lambda m, phase=None: (_seen.update(rendered=_seen["rendered"] + len(m)), teacher.render(m, phase) * 0.9)[1]
    return w


TR.identity_teacher = stub_identity
_id = [*_new, "--identity_base", "untouched.ckpt"]
rc, log_i = run(tmp / "o_identity", "final", 40, tmp / "init_same.pt", _id)
check("--identity_base: B2 learns from the identity-locked teacher and runs end to end",
      rc == 0 and "identity lock ON" in log_i and _seen["base"] == "untouched.ckpt" and _seen["lm"] == (68, 2) and _seen["rendered"] > 80, f"{rc} {_seen.get('rendered')}")
_il = torch.load(tmp / "o_identity" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)["emotion_renderer"].get("identity_lock")
check("... the pack is marked and holds the read-outs the video gate needs", _il["tool"] == "stage B2" and _il["version"] == IL.VERSION
      and [len(_il["shares"][k]["w"]) for k in ("1", "4")] == [32, 32], _il["tool"])
_pi = torch.load(tmp / "o_identity" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)
_di = build(**_pi["cfg"])
_di.load_state_dict(_pi["model"])
_m0 = _mouth.state_dict()                                                     # the file holds the textures in half precision
check("... mouth and head outline are the photo's own and were not trained", _pi["cfg"]["mouth"] == BOX and _pi["cfg"]["still"]
      and all(torch.allclose(v, _m0[k], rtol=0, atol=0 if k.startswith("net.") else 5e-4) for k, v in _di.mouth.state_dict().items()) and float(_di.still.min()) == 0)
IL.own_mouth = lambda *_: None
rc, _ = run(tmp / "o_nomouth", "final", 20, tmp / "init_same.pt", _id)
IL.own_mouth = stub_mouth
check("... without a mouth for this photo the run stops and says how to make one", "own_mouth.pt" in str(rc) and "tools/dev/mouth" in str(rc), str(rc)[:70])
check("... the log says how long the teacher frames of one step take", "teacher frames of one step take" in log_i)
# the photo's moving skin (--skin_from): the student gets the branch, learns the lock's flow, and the pack says how to build it


def stub_skin(*x, **k):
    w = stub_identity(*x, **k)
    w.begin = lambda m, phase=None, flow=False: lambda: (w.render(m, phase), torch.full((len(m), 2, R, R), 1.5)) if flow else w.render(m, phase)
    return w


TR.identity_teacher = stub_skin
rc, log_s = run(tmp / "o_skin", "final", 40, tmp / "init_same.pt", [*_id, "--skin_from", "16", "--flow_weight", "5"])
TR.identity_teacher = stub_identity
_ps = torch.load(tmp / "o_skin" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)
_fp = [float(v) for v in re.findall(r"flow_px=([0-9.]+)", log_s)]
_ds = build(**_ps["cfg"])
_ds.load_state_dict(_ps["model"])
check("--skin_from: the moving skin is added, its flow is learnt, the pack rebuilds it", rc == 0 and "moving skin" in log_s and _ps["cfg"]["skin_from"] == 16
      and float(_ds.skin.abs().max()) > 0.03 and _fp[-1] < 0.8 * _fp[0] and _ps["emotion_renderer"]["identity_lock"]["version"] == TR.LOCK_VERSION, f"{rc} flow error {_fp[:1]} -> {_fp[-1:]} px")
_gate0 = TR.RG.check_gate
TR.RG.check_gate = lambda m, base, th=None, **kw: {**_gate0(m, base, th, **kw), "pass": True, "failures": []}
TR.identity_teacher = stub_skin
rc, _ = run(tmp / "o_hd", "final", 20, tmp / "init_same.pt", [*_id, "--skin_from", "16"])
TR.RG.check_gate, TR.identity_teacher = _gate0, stub_identity
_ph, _pb = (torch.load(tmp / "o_hd" / f, map_location="cpu", weights_only=False) for f in ("renderer_emotion_final.pt", "best_pass.pt"))
_dh, _db = build(**_ph["cfg"]).eval(), build(**_pb["cfg"]).eval()
_dh.load_state_dict(_ph["model"])
_db.load_state_dict(_pb["model"])
_xh = torch.randn(3, 32, generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    _f1, _f0 = _dh(_xh), _db(_xh)
    _f2 = _dh.set_size(2 * R)(_xh)
check("a renderer that passed its gate also draws frames of twice the size; the others are the judged ones", rc == 0 and _ph["cfg"]["hd"] and not _pb["cfg"]["hd"]
      and _f2.shape[-1] == 2 * R and float((_f1 - _f0).abs().max()) < 1e-3, f"{rc} {float((_f1 - _f0).abs().max()):.1e}")
rc, _ = run(tmp / "o_skin2", "final", 20, tmp / "init_same.pt", [*_new, "--skin_from", "16"])
check("... it needs the identity lock", "identity_base" in str(rc), str(rc)[:60])
# the teacher works one batch ahead (CPU flow while the GPU trains): same batches, and an interrupted run skips none
_ev = []


def stub_ahead(cut):
    def make(*x, **k):
        w = stub_identity(*x, **k)

        def begin(m, phase=None):
            _ev.append("begin")
            if _ev.count("begin") == cut:
                raise SystemExit("pod stopped")
            return lambda: (_ev.append("frames"), w.render(m, phase))[1]
        w.begin = begin
        return w
    return make


TR.identity_teacher = stub_ahead(32)
rc_cut, _ = run(tmp / "o_ahead", "final", 40, tmp / "init_same.pt", _id)
_first, _ev[:] = list(_ev), []
TR.identity_teacher = stub_ahead(0)
rc, log_a = run(tmp / "o_ahead", "final", 40, tmp / "init_same.pt", _id)
TR.identity_teacher = stub_identity
_sa, _si = (torch.load(tmp / o / "latest_state.pt", map_location="cpu", weights_only=False) for o in ("o_ahead", "o_identity"))
check("the next batch is begun before this one is trained on", _first[:5] == ["begin", "frames", "begin", "frames", "begin"], _first[:5])
check("cut off at step 30 and resumed at 20 = never interrupted, bit for bit",
      rc_cut == "pod stopped" and rc == 0 and "at step 20" in log_a and _sa["step"] == _si["step"] == 40
      and all(torch.equal(v, _si["D"][k]) for k, v in _sa["D"].items()) and torch.equal(_sa["rng_torch"], _si["rng_torch"]), f"{rc_cut} / {rc}")
_ep = torch.load(tmp / "o_identity" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)
_ep["emotion_renderer"]["gate_pass"] = True
torch.save(_ep, tmp / "o_identity" / "renderer_emotion_final.pt")
rc1, _ = run(tmp / "o_identity", "final", 40, tmp / "init_same.pt", [*_id, "--check_current"])
rc2, _ = run(tmp / "o_identity", "final", 40, tmp / "init_same.pt", [*_new, "--check_current"])
_ed = torch.load(tmp / "o_detail" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)
_ed["emotion_renderer"]["gate_pass"] = True
torch.save(_ed, tmp / "o_detail" / "renderer_emotion_final.pt")
rc3, _ = run(tmp / "o_detail", "final", 60, tmp / "init_same.pt", [*_id, "--check_current"])
check("... it is current for the same command, and a renderer with six faces is STALE for the new one", (rc1, rc2, rc3) == (0, 5, 5), f"{rc1} {rc2} {rc3}")
rc, _ = run(tmp / "o_id_early", "early", 20, tmp / "init_same.pt", ["--identity_base", "untouched.ckpt"])
check("... and it belongs to the final stage only", isinstance(rc, str) and "final" in rc, str(rc)[:80])
TR.face_mask = stub_face_mask
rc, log_g = run(tmp / "o_nolm", "final", 20, tmp / "init_same.pt", _new)
check("the balanced map without face landmarks stops at once instead of training on a wrong map", "landmarks" in str(rc), str(rc)[:90])

# ---- 7. the PASS path: a gated checkpoint is promoted to the stage's renderer, exit 0, gate.json PASS
_real_gate = TR.RG.check_gate


def _pass_at_40(m, base, th=None, **kw):
    g = _real_gate(m, base, th, **kw)
    if m.get("vs_orig") is not None and kw.get("stage") == "early":
        g = {**g, "pass": True, "failures": []}
    return g


TR.RG.check_gate = _pass_at_40
o3 = tmp / "o_pass"
rc, log7 = run(o3, "early", 40, tmp / "init_same.pt")
TR.RG.check_gate = _real_gate
check("a passing gate: exit 0, renderer_early.pt written from best_pass.pt, gate.json PASS",
      rc == 0 and (o3 / "renderer_early.pt").exists() and json.loads((o3 / "gate.json").read_text())["pass"] is True
      and "GATE PASSED" in log7, str(rc))
pk3 = torch.load(o3 / "renderer_early.pt", map_location="cpu", weights_only=False)
check("... and its pack says gate_pass = True with the selected step",
      pk3["emotion_renderer"]["gate_pass"] is True and json.loads((o3 / "renderer_info.json").read_text())["gate"] == "PASS")
rc, log8 = run(tmp / "o_final2", "final", 20, tmp / "init_same.pt", ["--require_gate", str(o3 / "gate.json")])
check("the next stage starts behind a passed gate (and still fails its own gate with this stub: exit 3)",
      rc == 3 and "prerequisite gate passed" in log8, str(rc))

# ---- 8. --check_current: the notebook must not reuse a renderer distilled from other inputs (05c v1 reused a B2 renderer
#         from an older LoRA pack because only the file's existence was checked)
rc, log9 = run(o3, "early", 40, tmp / "init_same.pt", ["--check_current"])
check("--check_current: a gated renderer built from exactly these inputs is CURRENT (exit 0, nothing trained)",
      rc == 0 and "CURRENT" in log9 and "stage early (" not in log9, str(rc))
rc, log10 = run(o3, "early", 40, tmp / "init_same.pt", ["--check_current", "--n_trans", "7"])
check("--check_current: changed bank options -> STALE (exit 5)", rc == TR.EXIT_STALE == 5 and "STALE" in log10, str(rc))
rc, log11 = run(o2, "early", 20, tmp / "init_same.pt", ["--check_current"])
check("--check_current: an UNGATED (smoke) renderer is never current", rc == 5 and "did not pass" in log11, str(rc))
rc, log12 = run(tmp / "o_missing", "early", 20, tmp / "init_same.pt", ["--check_current"])
check("--check_current: no renderer -> exit 5", rc == 5 and "does not exist" in log12, str(rc))
from qwen_avatar.pack_defaults import main as _pdm                    # noqa: E402
_retuned = tmp / "emotion_adapter_retuned.pt"
_pdm(["--pack", str(FX.pack_path), "--out", str(_retuned), "--offset", "0"])
_er = torch.load(tmp / "o_final" / "renderer_emotion_final.pt", map_location="cpu", weights_only=False)
_er["emotion_renderer"]["gate_pass"] = True                            # pretend the smoke B2 had passed its gate
torch.save(_er, tmp / "o_final" / "renderer_emotion_final.pt")
_fin = ["--require_gate", str(o1 / "gate.json"), "--no_gate_exit"]
rc, log13 = run(tmp / "o_final", "final", 20, tmp / "init_same.pt", [*_fin, "--check_current"])
check("--check_current (final): the B2 renderer of THIS pack is current", rc == 0, f"{rc} {log13[-160:]}")
argv = ["x", "--stage", "final", "--emotion_data", str(FX.data), "--base", str(FX.base_path), "--orig", str(tmp / "renderer_narrow.pt"),
        "--init", str(tmp / "init_same.pt"), "--teacher", str(tmp / "teacher.ckpt"), "--ref", "none", "--out", str(tmp / "o_final"),
        "--steps", "20", "--batch", "2", "--eval_every", "20", "--log_every", "10", "--warmup", "5", "--gen_clips", "0",
        "--n_trans", "6", "--n_offset_bank", "4", "--eval_frames", "6", "--eval_window", "12", "--device", "cpu",
        "--blink_mode", "none", "--emotion_pack", str(_retuned), *_fin, "--check_current"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = TR.main(argv[1:])
check("--check_current (final): the same B2 renderer is STALE for a pack with other runtime defaults (offset 1 -> 0)",
      rc == 5 and "STALE" in buf.getvalue(), str(rc))
print(f"\nALL {n_ok} MAIN() END-TO-END CPU CHECKS PASSED")

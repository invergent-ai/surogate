"""dispatch-PP with replicated LoRA adapters on two GPUs: a checkpoint saves and resumes.

With replicated adapters only GPU 0 runs the optimizer, so only GPU 0 holds optimizer state until a checkpoint load.
The checkpoint's optimizer file was written by a writer that is a collective of every GPU; GPU 0 entered it alone and
the save crashed (SIGSEGV in save_lora_checkpoint). One pipeline (dp_worker.py --size 1 --replicated --gpus 2) trains
9 steps with a checkpoint after step 5, reloads it and replays steps 6-9: the replay must be bitwise equal, and the
checkpoint must hold the optimizer state (one shared file plus its metadata).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

pytestmark = [pytest.mark.gpu]


def test_replicated_two_gpu_checkpoint_saves_and_resumes(tmp_path):
    vis = [c.strip() for c in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if c.strip()]
    if len(vis) < 2 or not torch.cuda.is_available() or torch.cuda.device_count() != len(vis):
        pytest.skip("needs CUDA_VISIBLE_DEVICES with 2 GPUs reserved for this test")
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=",".join(vis[:2]),
               PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""))
    work = tmp_path / "ref"
    with open(tmp_path / "ref.log", "w") as log:
        p = subprocess.Popen([sys.executable, "-B", str(HERE / "dp_worker.py"), "--work", str(work), "--gpus", "2",
                              "--plan", "2,2", "--size", "1", "--replicated"], env=env, stdout=log,
                             stderr=subprocess.STDOUT, cwd=str(ROOT))
        try:
            rc = p.wait(1800)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(60)
    assert rc == 0, (tmp_path / "ref.log").read_text()[-4000:]
    res = json.loads((work / "result.json").read_text())
    assert res["replay_bitwise_equal"], res["replay"]
    ckpt = work / "ckpt"
    opt = [f.name for f in ckpt.rglob("lora_optimizer*")]
    assert "lora_optimizer.safetensors" in opt and "lora_optimizer.json" in opt, sorted(opt)

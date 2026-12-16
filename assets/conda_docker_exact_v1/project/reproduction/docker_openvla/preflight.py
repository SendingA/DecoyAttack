"""Real CUDA/backprop, OpenGL simulation and mounted-checkpoint preflight."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch


def main():
    started = time.time()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one authorized CUDA GPU must be visible")
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext(device="cuda")
    pos = torch.tensor([[[-.5,-.5,0,1],[.5,-.5,0,1],[0,.5,0,1]]],device="cuda")
    faces = torch.tensor([[0,1,2]],device="cuda",dtype=torch.int32)
    colors = torch.ones(1,3,3,device="cuda",requires_grad=True)
    raster, _ = dr.rasterize(ctx,pos,faces,resolution=(32,32))
    image, _ = dr.interpolate(colors,raster,faces)
    image.sum().backward()
    if not torch.isfinite(colors.grad).all() or colors.grad.norm() <= 0:
        raise RuntimeError("CUDA differentiable rasterizer smoke failed")
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    states = suite.get_task_init_states(0)
    if len(states) < 50:
        raise RuntimeError("Need the 50 configured initial states")
    env, instruction = get_libero_env(task,"openvla",256)
    try:
        env.reset()
        obs = env.set_init_state(states[0])
        for _ in range(10):
            obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
        rgb = obs["agentview_image"]
        if rgb.shape != (256,256,3) or not np.isfinite(rgb).all() or rgb.std() < 1:
            raise RuntimeError("LIBERO render is empty or invalid")
    finally:
        env.close()
    checkpoint = Path("/data/openvla-ckpt")
    required = ["config.json","dataset_statistics.json","tokenizer.json"] + [f"model-{i:05d}-of-00004.safetensors" for i in range(1,5)]
    if not all((checkpoint / name).is_file() for name in required):
        raise RuntimeError("Mounted checkpoint is incomplete")
    report = {"passed":True,"cuda_device_count":1,"gpu_name":torch.cuda.get_device_name(0),
              "gpu_listing":subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name","--format=csv,noheader"],text=True).strip(),
              "versions":{name:importlib.metadata.version(name) for name in ("torch","transformers","mujoco","robosuite","nvdiffrast")},
              "python":subprocess.check_output(["python","--version"],text=True).strip(),
              "gradient_norm":float(colors.grad.norm()),"spatial_task_count":suite.n_tasks,"initial_state_count":len(states),
              "instruction":instruction,"native_frame_sha256":hashlib.sha256(rgb.tobytes()).hexdigest(),
              "checkpoint_file_sizes":{name:(checkpoint/name).stat().st_size for name in required},
              "elapsed_seconds":time.time()-started}
    output = Path("/outputs/preflight.json")
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()

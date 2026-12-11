"""Golden data for the engine's image / video path from the libraries the model uses (transformers
5.27: AutoImageProcessor / AutoVideoProcessor from the checkpoint's preprocessor configs, and
Qwen4MoeVisionModel), no custom model code. Run with a Python that has torch + torchvision + PyAV
and transformers >= 5.27 on sys.path (--tf adds a directory in front).

  python vision_hf_check.py <meta dir> <myllm dir> --image a.png --out dir
  python vision_hf_check.py <meta dir> <myllm dir> --video v.mp4 --out dir
  python vision_hf_check.py --make-video v.mp4          (test clip: shapes and text changing every 2 s)

Writes pixels.bin (the processor's pixel_values, float32 [patches][3*2*16*16]), grid.txt (t h w),
embeds.bin (float32 [tokens][2048], vision model in float32) and, for a video, frames.txt (the sampled
frame indices, the video fps and the per-group timestamps).
Videos are decoded with PyAV (transformers' read_video_pyav) because the default torchcodec backend
may be unavailable; the processor samples the frames itself (do_sample_frames, fps 2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def make_video(path: str):
    import av
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    W, H, FPS, SEC = 640, 360, 30, 8
    f_big = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 44)
    scenes = [
        ("STEP 1", "circle", (220, 30, 30), 110),
        ("STEP 2", "triangle", (30, 170, 60), 320),
        ("STEP 3", "square", (30, 60, 220), 530),
        ("END 7429", None, None, 0),
    ]
    out = av.open(path, "w")
    st = out.add_stream("libx264", rate=FPS)
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    for i in range(FPS * SEC):
        text, shape, col, x = scenes[min(i // (2 * FPS), 3)]
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        d.text((30, 20), text, fill="black", font=f_big)
        if shape == "circle":
            d.ellipse((x - 70, 140, x + 70, 280), fill=col)
        elif shape == "triangle":
            d.polygon([(x, 130), (x - 80, 290), (x + 80, 290)], fill=col)
        elif shape == "square":
            d.rectangle((x - 70, 140, x + 70, 280), fill=col)
        fr = av.VideoFrame.from_ndarray(np.asarray(im), format="rgb24")
        for p in st.encode(fr):
            out.mux(p)
    for p in st.encode():
        out.mux(p)
    out.close()
    print("wrote", path)


def vision_model(myllm: str):
    import numpy as np
    import torch
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    h = json.load(open(os.path.join(myllm, "vision.json")))
    vc = {k: v for k, v in h["vision_config"].items() if k not in ("rope_theta", "model_type")}
    cfg = Qwen4MoeVisionConfig(**vc)
    cfg._attn_implementation = "eager"
    m = Qwen4MoeVisionModel(cfg).float().eval()
    raw = np.memmap(os.path.join(myllm, "vision.bin"), dtype=np.uint8, mode="r")
    sd = {}
    for n, t in h["tensors"].items():
        cnt = int(np.prod(t["shape"]))
        b = raw[t["offset"] : t["offset"] + 2 * cnt].view(np.uint16).astype(np.uint32) << 16
        sd[n] = torch.from_numpy(b.view(np.float32).reshape(t["shape"]).copy())
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "inv_freq" not in k]
    if missing or unexpected:
        raise SystemExit(f"weights: missing {missing} unexpected {unexpected}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta", nargs="?")
    ap.add_argument("myllm", nargs="?")
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--out")
    ap.add_argument("--tf", help="directory with transformers >= 5.27 (put first on sys.path)")
    ap.add_argument("--make-video")
    ap.add_argument("--no-model", action="store_true", help="preprocessing only")
    ap.add_argument("--max-pixels", type=int, help="override size.longest_edge (the engine's --image-max-pixels / --video-max-pixels)")
    o = ap.parse_args()
    if o.tf:
        sys.path.insert(0, o.tf)
    if o.make_video:
        make_video(o.make_video)
        return
    import numpy as np
    import torch
    from transformers import AutoImageProcessor, AutoVideoProcessor

    os.makedirs(o.out, exist_ok=True)
    if o.image:
        from PIL import Image

        proc = AutoImageProcessor.from_pretrained(o.meta)
        kw = {"size": {"shortest_edge": proc.size["shortest_edge"], "longest_edge": o.max_pixels}} if o.max_pixels else {}
        r = proc(images=[Image.open(o.image).convert("RGB")], return_tensors="pt", **kw)
        pv, grid = r["pixel_values"], r["image_grid_thw"]
        print(type(proc).__name__, "grid", grid.tolist())
    else:
        import av
        from transformers.video_utils import VideoMetadata

        proc = AutoVideoProcessor.from_pretrained(o.meta)
        c = av.open(o.video)
        s = c.streams.video[0]
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
        fps = float(s.average_rate)
        md = VideoMetadata(total_num_frames=len(frames), fps=fps, duration=len(frames) / fps, video_backend="pyav",
                           height=frames.shape[1], width=frames.shape[2])
        kw = {"size": {"shortest_edge": proc.size["shortest_edge"], "longest_edge": o.max_pixels}} if o.max_pixels else {}
        r = proc(videos=[frames], video_metadata=[md], do_sample_frames=True, return_metadata=True,
                 cap_pixels_per_frame=False, return_tensors="pt", **kw)
        pv, grid = r["pixel_values_videos"], r["video_grid_thw"]
        meta = r["video_metadata"][0]
        idx = list(map(int, meta.frames_indices))
        # processing_qwen4._calculate_timestamps (midpoint of each temporal pair)
        tp = proc.temporal_patch_size
        ii = idx + [idx[-1]] * (-len(idx) % tp)
        ts = [(ii[i] / meta.fps + ii[i + tp - 1] / meta.fps) / 2 for i in range(0, len(ii), tp)]
        with open(os.path.join(o.out, "frames.txt"), "w") as f:
            f.write(f"total {len(frames)} fps {meta.fps}\nindices {' '.join(map(str, idx))}\n")
            f.write("timestamps " + " ".join(f"{t:.1f}" for t in ts) + "\n")
        print(type(proc).__name__, "frames", len(frames), "fps", meta.fps, "sampled", idx, "grid", grid.tolist(), "ts", ts)
    pv.float().numpy().astype(np.float32).tofile(os.path.join(o.out, "pixels.bin"))
    with open(os.path.join(o.out, "grid.txt"), "w") as f:
        f.write(" ".join(map(str, grid[0].tolist())) + "\n")
    if o.no_model:
        return
    m = vision_model(o.myllm)
    with torch.no_grad():
        e = m(pv.float(), grid_thw=grid).pooler_output
    e.numpy().astype(np.float32).tofile(os.path.join(o.out, "embeds.bin"))
    print("embeds", tuple(e.shape), "rms", float(e.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()

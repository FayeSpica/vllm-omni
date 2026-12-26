import requests, time, base64, io, os
from PIL import Image, ImageStat

base = "http://127.0.0.1:18469/v1"
model = requests.get(base + "/models").json()["data"][0]["id"]
for side in (2048, 4096):
    for name, prompt in [
        (
            "generate",
            "Studio photograph of a glossy red ceramic teapot with a curved spout on a light oak table, soft daylight, plain cream background.",
        ),
        (
            "edit",
            "Change the red teapot to cobalt blue. Keep the shape, wooden table and background unchanged.",
        ),
    ]:
        stem = f"prbench{side}{name}"
        if os.path.isfile(stem + ".png"):
            continue
        data = dict(
            prompt=prompt,
            model=model,
            size=f"{side}x{side}",
            seed=42,
            num_inference_steps=6,
            response_format="b64_json",
        )
        print(stem, "start", time.time(), flush=True)
        t = time.perf_counter()
        if name == "generate":
            r = requests.post(base + "/images/generations", json=data)
        else:
            with open(f"prbench{side}generate.png", "rb") as f:
                r = requests.post(
                    base + "/images/edits", data=data, files={"image": ("input.png", f, "image/png")}
                )
        print(stem, r.status_code, round(time.perf_counter() - t, 3), flush=True)
        if not r.ok:
            print(r.text[:600], flush=True)
            r.raise_for_status()
        raw = base64.b64decode(r.json()["data"][0]["b64_json"])
        im = Image.open(io.BytesIO(raw))
        assert im.size == (side, side) and min(ImageStat.Stat(im.convert("RGB")).stddev) > 2
        open(stem + ".png", "wb").write(raw)
        im.thumbnail((240, 240))
        im.save(stem + "-thumb.png")

"""Animate the committed PPO policy next to the tuned heuristic on the same seeds.

Seeds are the first N evaluation seeds, not hand-picked, so failures show up too.
"""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

from policies import NumpyPolicy, load_tuned_heuristic
from rocket_env import PAD_HALF_WIDTH, LanderEnv
from rollout import EVAL_SEED0, run_episode

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 360, 320
X_SPAN, Y_SPAN = 10.0, 15.0
SKY, GROUND, PAD = (16, 22, 38), (90, 82, 74), (240, 200, 60)
BODY, FLAME, TEXT = (225, 230, 240), (255, 140, 40), (230, 230, 230)


def to_pixel(x, y):
    return (WIDTH / 2 + x / X_SPAN * WIDTH / 2, HEIGHT - 24 - y / Y_SPAN * (HEIGHT - 60))


def draw_panel(episode, index, title):
    frame = episode["frames"][min(index, len(episode["frames"]) - 1)]
    image = Image.new("RGB", (WIDTH, HEIGHT), SKY)
    draw = ImageDraw.Draw(image)
    ground = to_pixel(0, 0)[1]
    draw.rectangle([0, ground, WIDTH, HEIGHT], fill=GROUND)
    draw.line([to_pixel(-PAD_HALF_WIDTH, 0), to_pixel(PAD_HALF_WIDTH, 0)], fill=PAD, width=5)
    path = [to_pixel(f["x"], f["y"] + 0.3) for f in episode["frames"][: index + 1]]
    if len(path) > 1:
        draw.line(path, fill=(80, 100, 150), width=1)
    cx, cy = to_pixel(frame["x"], frame["y"] + 0.45)
    s, c = math.sin(frame["theta"]), math.cos(frame["theta"])

    def body(dx, dy):  # body coordinates (pixels) rotated by the tilt angle
        return (cx + dx * c + dy * s, cy + dx * s - dy * c)

    if frame["main"]:
        draw.polygon([body(-4, -11), body(4, -11), body(0, -26)], fill=FLAME)
    if frame["side"]:
        side = -frame["side"]
        draw.polygon([body(5 * side, 8), body(5 * side, 4), body(14 * side, 6)], fill=FLAME)
    draw.polygon([body(-6, -11), body(6, -11), body(6, 8), body(0, 15), body(-6, 8)], fill=BODY)
    draw.text((8, 6), title, fill=TEXT)
    draw.text((8, 20), f"vx {frame['vx']:+.2f}  vy {frame['vy']:+.2f}  "
                       f"fuel {frame['fuel']:.1f}", fill=TEXT)
    if index >= len(episode["frames"]) - 1:
        good = episode["success"]
        draw.text((8, 34), episode["outcome"].upper().replace("_", " "),
                  fill=(90, 230, 120) if good else (240, 90, 90))
    return image


def make_gif(policies, seeds, out, every=2):
    env = LanderEnv()
    images = []
    for seed in seeds:
        runs = [(name, run_episode(env, p, seed, record=True)) for name, p in policies]
        length = max(len(r["frames"]) for _, r in runs)
        indexes = list(range(0, length - 1, every)) + [length - 1] * 8  # hold the result
        for i in indexes:
            canvas = Image.new("RGB", (WIDTH * len(runs) + 4 * (len(runs) - 1), HEIGHT), TEXT)
            for column, (name, episode) in enumerate(runs):
                title = f"{name}  seed {seed}"
                canvas.paste(draw_panel(episode, i, title), (column * (WIDTH + 4), 0))
            images.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=32))
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(100 * every),
                   loop=0, optimize=True)
    return len(images)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--out", default=str(ROOT / "results" / "demo.gif"))
    args = p.parse_args()
    if not 1 <= args.episodes <= 20:
        p.error("--episodes must be between 1 and 20")
    frames = make_gif([("PPO", NumpyPolicy.load()), ("Tuned heuristic", load_tuned_heuristic())],
                      range(EVAL_SEED0, EVAL_SEED0 + args.episodes), args.out)
    print(f"wrote {args.out} ({frames} frames)")


if __name__ == "__main__":
    main()

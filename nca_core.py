"""Shared code for 'What Can't a Neural Network Heal?'.

Builds on the PyTorch reproduction of Growing Neural Cellular Automata
(github.com/chenmingxiang110/Growing-Neural-Cellular-Automata): its CAModel and
SamplePool are reused unchanged. The training loop follows the official
Distill notebook: Adam, lr 2e-3 dropping to 2e-4 after 2000 steps, per-parameter
gradient normalisation, batch 8, pool 1024, 64-96 CA steps per update.

Note on the repo's CAModel:
  * the state layout is channels-last: (batch, height, width, channels);
  * it updates a cell when rand > fire_rate, i.e. with probability 1 - fire_rate.
    With fire_rate = 0.5 (the paper's value) this is the same thing.
"""
import os, json, time
import numpy as np
import torch
import torch.nn.functional as F
import imageio.v2 as imageio
from lib.CAModel import CAModel
from lib.utils_vis import SamplePool, to_rgb, make_seed, make_circle_masks

CHANNEL_N = 16          # 4 visible (RGBA) + 12 hidden channels
TARGET_SIZE = 40
TARGET_PADDING = 16
CELL_FIRE_RATE = 0.5    # each cell updates with probability 0.5 at every step
BATCH_SIZE = 8
POOL_SIZE = 1024
LR, LR_DROP_STEP = 2e-3, 2000
EXPERIMENTS = {"Growing": (False, 0), "Persistent": (True, 0), "Regenerating": (True, 3)}
EMOJI_NAMES = ["lizard", "smiley", "explosion", "eye", "fish",
               "butterfly", "ladybug", "web", "pretzel", "tree"]   # order in data/emoji.png
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data
def load_emoji(index, path="data/emoji.png"):
    im = imageio.imread(path)
    return im[:, index * 40:(index + 1) * 40].astype(np.float32) / 255.0   # (40, 40, 4), premultiplied RGBA


def make_target(index):
    p = TARGET_PADDING
    t = np.pad(load_emoji(index), [(p, p), (p, p), (0, 0)])
    return torch.from_numpy(t[None]).to(DEVICE)                              # (1, 72, 72, 4)


def loss_per_sample(x, target):                                             # MSE on the visible RGBA channels
    return ((x[..., :4] - target) ** 2).mean(dim=(1, 2, 3))


def safe_log10(v):
    """log10 that survives an exploded model (inf / nan) when plotting."""
    v = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=1e3, posinf=1e3)
    return np.log10(np.clip(v, 1e-8, None))


# ------------------------------------------------------------------ damage types
def _grid(h, w):
    y = np.linspace(-1, 1, h)[:, None]
    x = np.linspace(-1, 1, w)[None, :]
    return y, x


def damage_circle(x, rng, r=None):
    """Baseline (the damage used in the paper): one random circular hole, all channels zeroed."""
    n, h, w, _ = x.shape
    y, xx = _grid(h, w)
    for i in range(n):
        cy, cx = rng.uniform(-0.5, 0.5, 2)
        rad = r if r is not None else rng.uniform(0.1, 0.4)
        x[i][((xx - cx) ** 2 + (y - cy) ** 2) < rad ** 2] = 0
    return x


def damage_stripe(x, rng, width=8):
    """A straight cut: a horizontal or vertical band of dead cells."""
    n, h, w, _ = x.shape
    for i in range(n):
        if rng.random() < 0.5:
            s = rng.integers(h // 2 - 12, h // 2 + 12); x[i, s:s + width] = 0
        else:
            s = rng.integers(w // 2 - 12, w // 2 + 12); x[i, :, s:s + width] = 0
    return x


def damage_scattered(x, rng, frac=0.3):
    """Scattered dead cells: each cell is killed independently with probability frac."""
    keep = (rng.random(x.shape[:3]) >= frac)[..., None]
    return (x * keep).astype(np.float32)


def damage_multi(x, rng, k=3):
    """Several small holes at once."""
    for _ in range(k):
        x = damage_circle(x, rng, r=0.15)
    return x


def damage_hidden(x, rng, r=0.3, sigma=1.0):
    """'Invisible' damage: a circular region where only the 12 hidden channels are replaced by noise.
    The RGBA picture is untouched, so the creature looks perfect immediately after damage."""
    n, h, w, c = x.shape
    y, xx = _grid(h, w)
    for i in range(n):
        cy, cx = rng.uniform(-0.3, 0.3, 2)
        m = ((xx - cx) ** 2 + (y - cy) ** 2) < r ** 2
        x[i][m, 4:] = rng.normal(0, sigma, (m.sum(), c - 4))
    return x


def damage_seed(x, rng, half=5):
    """Remove the centre, where the seed cell started."""
    _, h, w, _ = x.shape
    x[:, h // 2 - half:h // 2 + half, w // 2 - half:w // 2 + half] = 0
    return x


def damage_half(x, rng):
    """Cut away the right or left half."""
    _, h, w, _ = x.shape
    for i in range(x.shape[0]):
        if rng.random() < 0.5: x[i, :, w // 2:] = 0
        else: x[i, :, :w // 2] = 0
    return x


DAMAGES = {"circle": damage_circle, "stripe": damage_stripe, "scattered": damage_scattered,
           "multi": damage_multi, "hidden": damage_hidden, "seed": damage_seed, "half": damage_half}
TRAIN_MIX = ["circle", "stripe", "scattered"]    # used by the 'mixed' training recipe; the rest stay unseen


def apply_damage(x_np, kind, rng):
    if kind == "none":
        return x_np.copy()
    if kind == "mixed":
        out = x_np.copy()
        for i in range(len(out)):
            out[i:i + 1] = DAMAGES[rng.choice(TRAIN_MIX)](out[i:i + 1], rng)
        return out
    return DAMAGES[kind](x_np.copy(), rng)


# ------------------------------------------------------------------ training
def run_name(emoji, experiment, train_damage="circle", seed=0):
    tag = f"_{train_damage}" if experiment == "Regenerating" else ""
    return f"emoji{emoji}_{experiment}{tag}_s{seed}"


def _warm_pool(ca, seed_x, n, rng):
    """After resuming, refill the pool with states grown by the current model
    (the pool itself is ~340 MB, too big to checkpoint every 1000 steps)."""
    out = []
    with torch.no_grad():
        for i in range(0, n, 64):
            x = torch.from_numpy(np.repeat(seed_x[None], min(64, n - i), 0)).to(DEVICE)
            out.append(ca(x, steps=int(rng.integers(64, 97))).cpu().numpy())
    return np.concatenate(out)


def train_nca(emoji, experiment="Regenerating", train_damage="circle", n_steps=8000,
              seed=0, out_dir="results", log_every=500, ckpt_every=1000):
    """Train one NCA. experiment: Growing | Persistent | Regenerating.
    train_damage: 'circle' (paper) or 'mixed' (circle + stripe + scattered) for Regenerating.
    Saves a checkpoint every `ckpt_every` steps and resumes from it automatically."""
    os.makedirs(out_dir, exist_ok=True)
    name = run_name(emoji, experiment, train_damage, seed)
    ckpt_path = f"{out_dir}/{name}_ckpt.pt"
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    use_pool, damage_n = EXPERIMENTS[experiment]
    target = make_target(emoji)
    h, w = target.shape[1:3]
    seed_x = make_seed((h, w), CHANNEL_N)
    ca = CAModel(CHANNEL_N, CELL_FIRE_RATE, DEVICE).to(DEVICE)
    opt = torch.optim.Adam(ca.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[LR_DROP_STEP], gamma=0.1)
    loss_log, start = [], 0
    pool = SamplePool(x=np.repeat(seed_x[None], POOL_SIZE, 0))

    if os.path.exists(ckpt_path):                            # resume after a disconnect
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        ca.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        loss_log, start = list(ck["loss_log"]), ck["step"] + 1
        rng = np.random.default_rng(seed + start)
        if use_pool:
            pool = SamplePool(x=_warm_pool(ca, seed_x, POOL_SIZE, rng))
        print(f"resumed {name} from step {start}")

    t0 = time.time()
    for step in range(start, n_steps + 1):
        if use_pool:
            batch = pool.sample(BATCH_SIZE)
            x0 = batch.x.copy()
            with torch.no_grad():
                l = loss_per_sample(torch.from_numpy(x0).to(DEVICE), target).cpu().numpy()
            x0 = x0[np.argsort(l)[::-1]]          # worst first
            x0[:1] = seed_x                        # replace the worst sample with a fresh seed
            if damage_n:
                x0[-damage_n:] = apply_damage(x0[-damage_n:], train_damage, rng)   # damage the best ones
        else:
            x0 = np.repeat(seed_x[None], BATCH_SIZE, 0)
        x = ca(torch.from_numpy(x0).to(DEVICE), steps=int(rng.integers(64, 97)))
        loss = loss_per_sample(x, target).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss became {loss.item()} at step {step}; try another seed")
        opt.zero_grad(); loss.backward()
        for p in ca.parameters():                  # per-parameter gradient normalisation (as in the paper)
            if p.grad is not None:
                p.grad.data /= (p.grad.data.norm() + 1e-8)
        opt.step(); sched.step()
        if use_pool:
            batch.x[:] = x.detach().cpu().numpy(); batch.commit()
        loss_log.append(loss.item())
        if log_every and (step % log_every == 0 or step == start + 20):
            done = step - start + 1
            eta = (time.time() - t0) / done * (n_steps - step) / 60
            print(f"[{experiment}/{train_damage} emoji={emoji} seed={seed}] step {step:5d}  "
                  f"loss {loss.item():.5f}  (ETA {eta:.0f} min)")
        if ckpt_every and step > 0 and step % ckpt_every == 0 and step < n_steps:
            torch.save({"model": ca.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "loss_log": loss_log, "step": step}, ckpt_path)

    torch.save(ca.state_dict(), f"{out_dir}/{name}.pth")
    np.save(f"{out_dir}/{name}_loss.npy", np.array(loss_log))
    with open(f"{out_dir}/{name}_config.json", "w") as f:
        json.dump(dict(emoji=emoji, experiment=experiment, train_damage=train_damage, n_steps=n_steps,
                       seed=seed, lr=LR, lr_drop_step=LR_DROP_STEP, batch=BATCH_SIZE, pool=POOL_SIZE,
                       channels=CHANNEL_N, fire_rate=CELL_FIRE_RATE, device=str(DEVICE),
                       minutes=round((time.time() - t0) / 60, 1)), f, indent=1)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return ca, np.array(loss_log)


def load_nca(path):
    ca = CAModel(CHANNEL_N, CELL_FIRE_RATE, DEVICE).to(DEVICE)
    ca.load_state_dict(torch.load(path, map_location=DEVICE))
    ca.eval()
    return ca


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def grow(ca, emoji, steps, n=1, seed=0, angle=0.0):
    torch.manual_seed(seed)
    target = make_target(emoji)
    h, w = target.shape[1:3]
    x = torch.from_numpy(np.repeat(make_seed((h, w), CHANNEL_N)[None], n, 0)).to(DEVICE)
    if steps:
        x = ca(x, steps=steps, angle=angle)
    return x, target


@torch.no_grad()
def rollout(ca, x, target, steps, every=1):
    """Run the CA and record the loss to the target (and frames) every `every` steps."""
    losses, frames = [], []
    for t in range(0, steps, every):
        x = ca(x, steps=every)
        losses.append(loss_per_sample(x, target).cpu().numpy())
        frames.append(x[0].cpu().numpy())
    return x, np.array(losses), frames


@torch.no_grad()
def long_run(ca, emoji, steps=2000, every=10, seed=0):
    """Grow from the seed for many more steps than training used, recording the loss."""
    x, target = grow(ca, emoji, 0, seed=seed)
    _, losses, frames = rollout(ca, x, target, steps, every)
    return losses[:, 0], frames


@torch.no_grad()
def damage_test(ca, emoji, kind, n_trials=16, grow_steps=300, heal_steps=300, seed=0):
    """Grow, damage, let it heal. An undamaged twin of every trial is run for the same
    number of steps as a control, so a model that degrades on its own is not mistaken for
    one that failed to heal.
    'recovered' = final loss within 2x of the undamaged control's final loss."""
    rng = np.random.default_rng(seed)
    x, target = grow(ca, emoji, grow_steps, n=n_trials, seed=seed)
    before = loss_per_sample(x, target).cpu().numpy()
    xd = torch.from_numpy(apply_damage(x.cpu().numpy(), kind, rng)).to(DEVICE)
    after_dmg = loss_per_sample(xd, target).cpu().numpy()
    x_end, curve, _ = rollout(ca, xd, target, heal_steps, every=10)
    healed = loss_per_sample(x_end, target).cpu().numpy()
    x_ctrl, _, _ = rollout(ca, x.clone(), target, heal_steps, every=heal_steps)
    control = loss_per_sample(x_ctrl, target).cpu().numpy()
    recovered = np.nan_to_num(healed, nan=np.inf) < 2 * np.median(control)
    return {"before": before, "after_damage": after_dmg, "after_heal": healed, "control": control,
            "recovered_pct": 100 * recovered.mean(), "curve": curve, "final": x_end.cpu().numpy()}


def save_gif(frames, path, fps=20, scale=4):
    imgs = [(np.repeat(np.repeat(to_rgb(f), scale, 0), scale, 1) * 255).astype(np.uint8) for f in frames]
    imageio.mimsave(path, imgs, duration=1000 / fps, loop=0)   # imageio >= 2.28: duration is in milliseconds
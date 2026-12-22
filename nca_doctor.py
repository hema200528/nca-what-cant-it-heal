"""Layers 1-5 of 'What Can't a Neural Network Heal?'.

Built on nca_core.py (our reproduction of Mordvintsev et al., Growing Neural Cellular Automata,
Distill 2020). Everything here is OUR experiment, not part of the paper:

  1. Failure atlas   - damage type x damage size -> healed %
  2. Explain         - where the error is (error maps) and why it failed (named causes)
  3. Treat           - an outside 'doctor': detect the cause, apply the matched fix
  4. Cure            - 'vaccinated' NCAs trained with the damage they failed on
  5. Learned doctor  - a small CNN that predicts heal/fail from the damaged state, with saliency maps
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import nca_core as C

DEV = C.DEVICE

# ------------------------------------------------------------------ damage with a size knob
# Every damage is centred on a random LIVING cell, so it always hits the body.
# Sizes are in pixels (the emoji is 40 px wide inside a 72 x 72 grid).

def _centres(x, rng):
    out = []
    for i in range(len(x)):
        ys, xs = np.nonzero(x[i, ..., 3] > 0.1)
        if len(ys) == 0:
            out.append((x.shape[1] // 2, x.shape[2] // 2))
        else:
            j = rng.integers(len(ys)); out.append((ys[j], xs[j]))
    return out

def _disc(h, w, cy, cx, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2

def dmg_circle(x, rng, r):                 # a round hole of radius r (all 16 channels zeroed)
    for i, (cy, cx) in enumerate(_centres(x, rng)):
        x[i][_disc(*x.shape[1:3], cy, cx, r)] = 0
    return x

def dmg_stripe(x, rng, width):             # a straight cut through the body
    for i, (cy, cx) in enumerate(_centres(x, rng)):
        a = int(width) // 2
        if rng.random() < 0.5: x[i, max(cy - a, 0):cy - a + int(width)] = 0
        else:                  x[i, :, max(cx - a, 0):cx - a + int(width)] = 0
    return x

def dmg_scattered(x, rng, frac):           # a fraction of all cells killed at random
    keep = (rng.random(x.shape[:3]) >= frac)[..., None]
    return x * keep

def dmg_hidden(x, rng, r, sigma=1.0):      # INVISIBLE: only the 12 hidden channels replaced by noise
    for i, (cy, cx) in enumerate(_centres(x, rng)):
        m = _disc(*x.shape[1:3], cy, cx, r) & (x[i, ..., 3] > 0.1)
        x[i][m, 4:] = rng.normal(0, sigma, (m.sum(), x.shape[-1] - 4))
    return x

def dmg_fragment(x, rng, k):               # keep ONLY a k x k piece of the body, erase the rest
    k = int(k)
    for i, (cy, cx) in enumerate(_centres(x, rng)):
        keep = np.zeros(x.shape[1:3], bool)
        keep[max(cy - k // 2, 0):cy - k // 2 + k, max(cx - k // 2, 0):cx - k // 2 + k] = True
        x[i][~keep] = 0
    return x

DMG = {"circle": dmg_circle, "stripe": dmg_stripe, "scattered": dmg_scattered,
       "hidden": dmg_hidden, "fragment": dmg_fragment}

# sizes ordered from MILD to SEVERE damage
SWEEPS = {"circle":    [4, 8, 12, 16, 20],          # hole radius (px)
          "stripe":    [2, 4, 8, 12, 16],           # cut width (px)
          "scattered": [0.1, 0.3, 0.5, 0.7, 0.9],   # fraction of cells killed
          "hidden":    [3, 6, 9, 12, 16],           # radius of the invisible damage (px)
          "fragment":  [25, 15, 9, 5, 3]}           # side of the piece that is KEPT (px)
SIZE_LABEL = {"circle": "hole radius (px)", "stripe": "cut width (px)", "scattered": "fraction killed",
              "hidden": "invisible-damage radius (px)", "fragment": "piece kept (px, smaller = worse)"}

def damage(x_np, kind, size, rng):
    return DMG[kind](x_np.copy(), rng, size)

# ------------------------------------------------------------------ layer 4: vaccination recipes
# 'circle' is the paper's recipe and uses nca_core's own damage_circle, so it is identical to the
# models trained in notebook 01. Vaccines add the damage the circle model failed on.
RECIPES = {
    "vac_hidden":   [("paper_circle", None), ("hidden", (3, 14))],
    "vac_fragment": [("paper_circle", None), ("fragment", (7, 25))],
    "vac_all":      [("paper_circle", None), ("hidden", (3, 14)), ("fragment", (7, 25)), ("scattered", (0.1, 0.6))],
    # CONTROL: same kind of damage as the paper (round holes) but much BIGGER, up to the size of the
    # tissue lost in the fragment damage. Tells us whether vaccines work because of the damage TYPE
    # or simply because the damage is larger.
    "big_circle":   [("paper_circle", None), ("circle", (4, 29))],
}

def apply_recipe(x_np, recipe, rng):
    out = x_np.copy()
    for i in range(len(out)):
        kind, rngsz = RECIPES[recipe][rng.integers(len(RECIPES[recipe]))]
        if kind == "paper_circle":
            out[i:i + 1] = C.damage_circle(out[i:i + 1], rng)
        elif kind == "hidden":
            out[i:i + 1] = dmg_hidden(out[i:i + 1], rng, rng.uniform(*rngsz), sigma=rng.uniform(0.3, 1.0))
        else:
            out[i:i + 1] = DMG[kind](out[i:i + 1], rng, rng.uniform(*rngsz))
    return out

def install_recipes():
    """Teach nca_core.train_nca the vaccine recipes (train_damage='vac_hidden' etc.)."""
    orig = C.apply_damage
    def patched(x_np, kind, rng):
        return apply_recipe(x_np, kind, rng) if kind in RECIPES else orig(x_np, kind, rng)
    C.apply_damage = patched

# ------------------------------------------------------------------ measurements
def loss(x, target):
    return C.loss_per_sample(x, target).cpu().numpy()

@torch.no_grad()
def surprise(ca, x, reps=4):
    """How much each cell 'wants to change' in one step (mean of `reps` random draws).
    In a healthy, finished pattern this is ~0; damaged cells light up. This is our 'where' map."""
    return torch.stack([(ca(x.clone(), steps=1) - x).norm(dim=-1) for _ in range(reps)]).mean(0)

@torch.no_grad()
def calibrate(ca, emoji, n=32, seed=0, grow=300, heal=500):
    """Learn what 'healthy' looks like for THIS model: thresholds the doctor uses."""
    x, target = C.grow(ca, emoji, grow, n=n, seed=seed)
    ctrl = loss(ca(x.clone(), steps=heal), target)
    alive = x[..., 3] > 0.1
    s = surprise(ca, x)[alive]
    nrm = x.norm(dim=-1)[alive]
    return dict(healthy=x, target=target, emoji=emoji,
                thr=float(2 * np.median(ctrl)),                       # healed = loss < 2x undamaged control
                s_cut=float(torch.quantile(s, 0.999)),                # 'surprised' cell
                n_cut=float(torch.quantile(nrm, 0.999) * 1.5),        # 'overgrown' cell
                alive=float(alive.sum((1, 2)).float().mean()))

def _dilate(mask, k=3):
    return F.max_pool2d(mask[:, None].float(), k, 1, k // 2)[:, 0] > 0

@torch.no_grad()
def heal_run(ca, x, steps, hook=None, every=25):
    """Run the model; optionally apply `hook` every `every` steps. Records over-growth."""
    max_alive = (x[..., 3] > 0.1).sum((1, 2)).float()
    for t in range(0, steps, every):
        if hook is not None: x = hook(x)
        x = ca(x, steps=min(every, steps - t))
        max_alive = torch.maximum(max_alive, (x[..., 3] > 0.1).sum((1, 2)).float())
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), max_alive.cpu().numpy()

# ------------------------------------------------------------------ layer 2: diagnosis (before the outcome is known)
CAUSES = ["ordinary wound", "too little tissue", "corrupted memory", "runaway growth"]

@torch.no_grad()
def diagnose(ca, xd, cal, probe=60):
    """Name the likely cause for each damaged sample, using only what a doctor could see now."""
    alive = xd[..., 3] > 0.1
    alive_frac = (alive.sum((1, 2)).float() / cal["alive"]).cpu().numpy()
    s = surprise(ca, xd)
    # only cells deep inside intact tissue count: cells at the edge of a hole are SUPPOSED to be busy regrowing
    interior = -F.max_pool2d(-alive[:, None].float(), 7, 1, 3)[:, 0] > 0.5
    n_surprised = ((s > cal["s_cut"]) & interior).sum((1, 2)).cpu().numpy()
    xp, max_alive = heal_run(ca, xd.clone(), probe)
    overgrown = (max_alive > 1.25 * cal["alive"]) | (xp.norm(dim=-1).amax((1, 2)).cpu().numpy() > cal["n_cut"])
    cause = np.array(["ordinary wound"] * len(xd), dtype=object)
    cause[overgrown] = "runaway growth"
    cause[n_surprised > 10] = "corrupted memory"
    cause[alive_frac < 0.35] = "too little tissue"
    return cause, dict(alive_frac=alive_frac, n_surprised=n_surprised, overgrown=overgrown, surprise=s)

# ------------------------------------------------------------------ layer 3: treatments
def fix_erase_surprised(ca, x, cal):
    """Corrupted memory -> erase the surprised cells once, turning invisible damage into a normal hole."""
    bad = _dilate(surprise(ca, x) > cal["s_cut"])
    x = x.clone(); x[bad] = 0; return x, None

def fix_reseed(ca, x, cal):
    """Too little tissue -> turn the middle of what is left back into a 'stem' seed cell."""
    x = x.clone()
    for i in range(len(x)):
        ys, xs = torch.nonzero(x[i, ..., 3] > 0.1, as_tuple=True)
        if len(ys): x[i, int(ys.float().mean()), int(xs.float().mean()), 3:] = 1.0
    return x, None

def fix_prune(ca, x, cal):
    """Runaway growth -> repeatedly remove cells whose state blows past the healthy range."""
    def hook(z):
        z = z.clone(); z[z.norm(dim=-1) > cal["n_cut"]] = 0; return z
    return x, hook

def fix_restart(ca, x, cal):
    """Reference only: wipe everything and regrow from one seed in the centre (always regrows)."""
    h, w = x.shape[1:3]
    s = torch.from_numpy(np.repeat(C.make_seed((h, w), C.CHANNEL_N)[None], len(x), 0)).to(x.device)
    return s, None

FIXES = {"erase surprised cells": fix_erase_surprised, "reseed": fix_reseed,
         "prune overgrowth": fix_prune, "restart (reference)": fix_restart}
POLICY = {"corrupted memory": "erase surprised cells", "too little tissue": "reseed",
          "runaway growth": "prune overgrowth"}          # the doctor's cause -> fix map

# ------------------------------------------------------------------ one experimental condition
@torch.no_grad()
def run_condition(ca, cal, kind, size, n=32, seed=0, heal=500, with_fixes=True, keep_states=0):
    rng = np.random.default_rng(seed)
    x = cal["healthy"][:n]
    xd = torch.from_numpy(damage(x.cpu().numpy(), kind, size, rng)).to(DEV)
    T = cal["target"]
    end, _ = heal_run(ca, xd.clone(), heal)
    base_loss = loss(end, T); healed = base_loss < cal["thr"]
    cause, feats = diagnose(ca, xd, cal)
    row = dict(kind=kind, size=size, n=n, healed=healed, cause=cause, base_loss=base_loss,
               after_damage=loss(xd, T), alive_frac=feats["alive_frac"], n_surprised=feats["n_surprised"],
               err_map=(end[..., :4] - T).abs().mean(-1)[~torch.from_numpy(healed).to(DEV)].mean(0).cpu().numpy()
                       if (~healed).any() else None)
    if with_fixes:
        fixed = {}
        for name, fn in FIXES.items():
            x2, hook = fn(ca, xd.clone(), cal)
            e2, _ = heal_run(ca, x2, heal, hook=hook)
            fixed[name] = loss(e2, T) < cal["thr"]
        row["fixed"] = fixed
        doc = healed.copy()                                # the doctor only treats a diagnosed cause
        for i, c in enumerate(cause):
            if c in POLICY: doc[i] = fixed[POLICY[c]][i]
        row["doctor"] = doc
    if keep_states:
        row["states"] = xd[:keep_states].half().cpu().numpy()
    return row

# ------------------------------------------------------------------ layer 5: learned doctor
class TinyDoctor(nn.Module):
    """Looks at the damaged 16-channel state and predicts: will it heal on its own?"""
    def __init__(self, ch=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
    def forward(self, x):                      # x: (B, H, W, C)
        return self.net(x.permute(0, 3, 1, 2)).squeeze(1)

def train_doctor(X, y, epochs=30, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    m = TinyDoctor(X.shape[-1]).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt = torch.from_numpy(X).float().to(DEV); yt = torch.from_numpy(y.astype(np.float32)).to(DEV)
    pos = yt.mean().clamp(0.05, 0.95); w = torch.where(yt > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), device=DEV)
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            l = (F.binary_cross_entropy_with_logits(m(Xt[b]), yt[b], reduction="none") * w[b]).mean()
            opt.zero_grad(); l.backward(); opt.step()
    return m.eval()

@torch.no_grad()
def predict(m, X):
    return torch.cat([torch.sigmoid(m(torch.from_numpy(X[i:i + 256]).float().to(DEV)))
                      for i in range(0, len(X), 256)]).cpu().numpy()

def saliency(m, x):
    """Gradient of 'will heal' w.r.t. every cell: where does the doctor look?"""
    x = torch.from_numpy(x).float().to(DEV).requires_grad_(True)
    m(x).sum().backward()
    return (x.grad * x).abs().sum(-1).detach().cpu().numpy()

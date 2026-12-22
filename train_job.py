"""Train ONE model. Used by the job queue so two models train at once (one per T4 GPU)."""
import argparse, nca_core as C, nca_doctor as D
p = argparse.ArgumentParser()
p.add_argument("--emoji", type=int); p.add_argument("--recipe"); p.add_argument("--seed", type=int)
p.add_argument("--steps", type=int, default=8000); p.add_argument("--out")
a = p.parse_args()
D.install_recipes()
C.train_nca(a.emoji, "Regenerating", train_damage=a.recipe, n_steps=a.steps, seed=a.seed,
            out_dir=a.out, log_every=250)

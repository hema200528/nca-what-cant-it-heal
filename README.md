# What Can't a Neural Network Heal?
### Mapping the limits of regeneration in Neural Cellular Automata

Deep Learning course project, IIT Madras Zanzibar — Hemamalini Kamaladhasan & Anuj

**Paper:** A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata.* Distill, 2020. <https://distill.pub/2020/growing-ca/>
**Code we build on:** PyTorch reproduction by chenmingxiang110 — <https://github.com/chenmingxiang110/Growing-Neural-Cellular-Automata> (cloned at commit `9150dac`; its `lib/CAModel.py` and `data/emoji.png` are used unchanged).

## 1 · Reproduction (from the paper)
The network is a tiny MLP shared by every pixel: 16 channels per cell (RGB, alpha, 12 hidden) → Sobel perception (48) → dense 128 + ReLU → dense 16, stochastic update (p = 0.5), alive if alpha > 0.1. **8,320 trainable parameters**, trained from scratch on one 40×40 emoji (pool 1024, batch 8, 64–96 steps per update, Adam 2e-3 → 2e-4, 8000 steps).

| Experiment | Our result (Kaggle T4, paper settings) | Paper |
|---|---|---|
| Growing | explodes past its training length (error ≈ 4×10⁷ at step 2000) | ✓ |
| Persistent | sharp lizard after 2000 steps | ✓ |
| Regenerating | heals 69–88% of round holes (lizard, smiley, explosion) | ✓ |
| Rotation | grows rotated lizards with no retraining | ✓ |

## 2 · Our experiments (not in the paper)
33 models: 3 emojis × 3 training seeds × {paper recipe, vaccine, big-circle control} + 2 single-seed ablations. Every model: 5 damage types × 5 sizes × 32 trials. *Healed* = loss within 2× of an undamaged twin after 500 steps.

| Finding | Result |
|---|---|
| What it can't heal | visible wounds ~93% when small; **invisible (hidden-channel) damage 26% → 0%**; **small piece left 26% → 0%** |
| Where / why | surprise map: 41× higher inside the damage; 83% of invisible failures = corrupted memory, 91% of piece failures = too little tissue |
| Outside doctor (unseen emojis) | invisible damage **6% → 59%**; no effect on visible wounds; no fix for pieces |
| Vaccine (retrained on failures) | invisible **6% → 93%** (9/9 paired runs), pieces 7% → 25% |
| Control (bigger circles only) | invisible 21% → vaccine beats control by 72 points (9/9): the damage **type** matters |
| Cost | vaccinated lizard **17× blurrier**; vs a *sharp* lizard the vaccine heals invisible damage 20%, the doctor 59% |
| Predicting failure (unseen emoji) | rules 80.2% [78.0, 82.3] vs majority 59.4%; CNN 62.0% [59.0, 64.6], AUC 0.86 |

**Limits:** 3 emojis, one network size, 3 training seeds.

## Files
| File | What |
|---|---|
| `nca_core.py` | training loop and evaluation (paper settings) |
| `nca_doctor.py` | damage types with size, diagnosis (surprise map, causes), fixes, vaccine recipes, learned doctor |
| `train_job.py` | trains one model (used by the GPU job queue) |
| `notebooks/01_reproduction_kaggle.ipynb` | reproduction of the paper's experiments (Kaggle T4) |
| `notebooks/03_train_models.ipynb`, `04_doctor_analysis.ipynb` | first run: 3 emojis × 1 seed |
| `notebooks/05_train_final.ipynb`, `06_final_analysis.ipynb` | final run: 3 seeds + control, statistics |
| `figures/` | figures used in the presentation |

Run on Kaggle: GPU T4 ×2, Internet on; notebook 05/06 take the earlier notebooks' outputs as inputs.

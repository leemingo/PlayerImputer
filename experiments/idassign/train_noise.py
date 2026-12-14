"""PlayerImputer with id noise: fine-tune a trained Phase 2 model on its train matches twice, once with the true 360 ids and once with
the ids an assignment model gave to the anonymous points (realistic errors: wrong player, point lost), labels unchanged (tracking).
The model then learns not to over-trust an assigned point (e.g. a point far from the player's trajectory).

usage: train_noise.py --base_run RUN --data_dir ROOT --assign PREFIX --out DIR [--epochs 15] [--lr 5e-5] [--noisy_only | --control]
  RUN: trained run dir (best_model.ckpt, params.json, phase2_stats.json; its match_ids are reused, statistics kept fixed)
  PREFIX: assignment files PREFIX<match_id>.parquet (column `assigned`, index = row index of a non-anchor observed row of the
  match's players table), e.g. assignnet.py predict output `.../assign_nn_`
Valid (early stopping / best checkpoint) = the base run's valid matches with true ids, as for the base run; evaluation with
assigned ids is done separately (eval_assign.py / cmp_prod.py) on E1 / E2.
"""
import os, sys, json, argparse, shutil

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--base_run", required=True); ap.add_argument("--data_dir", required=True); ap.add_argument("--assign", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--noisy_only", action="store_true", help="train on the assigned-id copy only (default: true-id + assigned-id copies)")
ap.add_argument("--control", action="store_true", help="matched control: two true-id copies (same samples / steps as the default mix, no assigned ids)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ["MLFLOW_TRACKING_URI"] = "file:" + os.path.join(a.out, "mlruns")
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(REPO)

import torch, mlflow, numpy as np, pandas as pd, pytorch_lightning as pl
from torch.utils.data import ConcatDataset
from imputer import phase2 as P
import imputer.components.model as M
import train as T
import lib

mlflow.pytorch.autolog(disable=True)
bp = json.load(open(os.path.join(a.base_run, "params.json"))); stats = json.load(open(os.path.join(a.base_run, T.PHASE2_STATS_FILE)))
M.LOSS_W_ACC = bp.get("w_acc", 2.0)
ids = bp["match_ids"]
params = {k: bp[k] for k in ("ModelConfig", "DataConfig", "TrainerConfig", "OptimizerConfig", "EarlyStopConfig", "ModelCheckpoint")}
params["save_path"] = a.out
params["OptimizerConfig"] = dict(params["OptimizerConfig"]); params["OptimizerConfig"]["optimizer_params"] = dict(params["OptimizerConfig"]["optimizer_params"], lr=a.lr)
params["TrainerConfig"] = dict(params["TrainerConfig"], max_epochs=a.epochs, min_epochs=1)
params["EarlyStopConfig"] = dict(params["EarlyStopConfig"], patience=max(3, a.epochs))   # keep all epochs; best by val_loss
pl.seed_everything(a.seed, workers=True)

# assigned-id copy of the train matches
NOISY = os.path.join(a.out, "_noisy"); os.makedirs(os.path.join(NOISY, "out", "players"), exist_ok=True)
shutil.copy(os.path.join(a.data_dir, "out", "splits.csv"), os.path.join(NOISY, "out", "splits.csv"))
acc, have = [], []
for m in ids["train"]:
    f = f"{a.assign}{m}.parquet"
    if not os.path.exists(f):
        continue
    d = pd.read_parquet(os.path.join(a.data_dir, "out", "players", f"{m}.parquet"))
    s = pd.read_parquet(f).assigned.astype(str)
    pts = d[d.observed & ~lib.anchors(d)]
    acc.append(float((s.reindex(pts.index).to_numpy() == pts.object_id.astype(str).to_numpy()).mean())); have.append(m)
    o = os.path.join(NOISY, "out", "players", f"{m}.parquet")
    if not os.path.exists(o):
        lib.build_input(d, s).to_parquet(o, index=False)
print(f"assigned-id copy: {len(have)}/{len(ids['train'])} train matches, non-anchor id acc mean {np.mean(acc):.3f}", flush=True)

parts = [] if a.noisy_only else [P.Phase2Windows("train", 5, stats=stats, match_ids=ids["train"], root=a.data_dir)]
parts.append(P.Phase2Windows("train", 5, stats=stats, match_ids=have, root=a.data_dir if a.control else NOISY))
tr = ConcatDataset(parts)
va = P.Phase2Windows("valid", 5, stats=stats, match_ids=ids["valid"], root=a.data_dir)
model = M.SetTransformerModel(parts[0], params["ModelConfig"], params["OptimizerConfig"])
ck = torch.load(os.path.join(a.base_run, "best_model.ckpt"), map_location="cpu", weights_only=False)
model.load_state_dict(ck["state_dict"])
json.dump(dict(params, base_run=a.base_run, assign=a.assign, noisy_only=a.noisy_only, control=a.control, lr=a.lr, epochs=a.epochs, w_acc=M.LOSS_W_ACC, seed=a.seed,
               data=a.data_dir, match_ids=ids, noisy_train=have, noisy_acc=float(np.mean(acc))), open(os.path.join(a.out, "params.json"), "w"), indent=1)
json.dump(stats, open(os.path.join(a.out, T.PHASE2_STATS_FILE), "w"), indent=1)
print(f"train samples {len(tr)} ({'assigned only' if a.noisy_only else 'true + true (control)' if a.control else 'true + assigned'}) | valid {len(va)} | lr {a.lr} | epochs {a.epochs}", flush=True)

trainer = T._phase2_trainer(argparse.Namespace(devices=1), params)
trainer.validate(model, T._phase2_loader(va, params, False))   # base model's val_loss on the same valid set, for reference
trainer.fit(model, T._phase2_loader(tr, params, True), T._phase2_loader(va, params, False))

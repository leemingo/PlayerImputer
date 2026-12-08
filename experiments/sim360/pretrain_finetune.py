"""Pretrain on simulated 360 inputs, then fine-tune on real 360 (Phase 2 format for both).

pretrain: python pretrain_finetune.py pretrain --data_dir SIM_ROOT --out DIR [--comps 9,10] [--max_epochs 8] [--val_interval 0.25]
          [--patience 4] [--batch 64] [--lr 1e-4] [--w_acc 2.0] [--seed 0]
          Normalisation statistics are fitted on the simulated train matches and saved to DIR/phase2_stats.json.
          Early stopping on the simulated valid matches, checked every val_interval of an epoch.
finetune: python pretrain_finetune.py finetune --data_dir REAL_ROOT --init PRETRAIN_DIR --out DIR [--comps 9,10] [--w_acc 2.0] [--seed 0]
          Starts from PRETRAIN_DIR/best_model.ckpt and reuses PRETRAIN_DIR/phase2_stats.json (the pretrained weights expect that
          input scaling). Trainer settings are those of the real-data baseline (imputer_params.json: min 100 / max 200 epochs,
          patience 5, batch 32, lr 1e-4), so the only difference from the baseline is the initialisation and the statistics.
Test is never read here.
"""
import os, sys, json, argparse

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["pretrain", "finetune"])
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--init")
ap.add_argument("--comps", default="9,10")
ap.add_argument("--max_epochs", type=int, default=8)
ap.add_argument("--val_interval", type=float, default=0.25)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--w_acc", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ["MLFLOW_TRACKING_URI"] = "file:" + os.path.join(a.out, "mlruns")
sys.path.insert(0, REPO); os.chdir(REPO)

import torch, mlflow, pandas as pd, pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from imputer import phase2 as P
import imputer.components.model as M
import train as T

mlflow.pytorch.autolog(disable=True)
M.LOSS_W_ACC = a.w_acc
params = json.load(open(os.path.join(REPO, "imputer_params.json")))["transformer"]
params["save_path"] = a.out
comps = [int(c) for c in a.comps.split(",")]
sp = pd.read_csv(os.path.join(a.data_dir, "out", "splits.csv"))
ids = {s: sorted(sp[sp.competition.isin(comps) & (sp.split == s)].match_id.astype(int).tolist()) for s in ("train", "valid")}
pl.seed_everything(a.seed, workers=True)

if a.mode == "pretrain":
    tr = P.Phase2Windows("train", 5, match_ids=ids["train"], root=a.data_dir)
    stats = tr.stats
    params["DataConfig"]["batch_size"] = a.batch
    params["OptimizerConfig"]["optimizer_params"]["lr"] = a.lr
else:
    stats = json.load(open(os.path.join(a.init, T.PHASE2_STATS_FILE)))
    tr = P.Phase2Windows("train", 5, stats=stats, match_ids=ids["train"], root=a.data_dir)
json.dump(stats, open(os.path.join(a.out, T.PHASE2_STATS_FILE), "w"), indent=1)
va = P.Phase2Windows("valid", 5, stats=stats, match_ids=ids["valid"], root=a.data_dir)
model = M.SetTransformerModel(tr, params["ModelConfig"], params["OptimizerConfig"])
if a.mode == "finetune":
    ck = torch.load(os.path.join(a.init, "best_model.ckpt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
json.dump(dict(params, mode=a.mode, comps=comps, w_acc=a.w_acc, seed=a.seed, data=a.data_dir, init=a.init,
               batch=params["DataConfig"]["batch_size"], match_ids=ids), open(os.path.join(a.out, "params.json"), "w"), indent=1)
print(f"{a.mode} | train {len(ids['train'])} matches {len(tr)} samples | valid {len(ids['valid'])} matches {len(va)} samples"
      f" | batch {params['DataConfig']['batch_size']} lr {model.optimizer_params} | init {a.init}", flush=True)

ckpt = ModelCheckpoint(monitor="val_loss", dirpath=a.out, filename="best_model", **params["ModelCheckpoint"])
if a.mode == "pretrain":
    es = EarlyStopping(monitor="val_loss", patience=a.patience, min_delta=1e-5, mode="min", strict=False, verbose=True)
    trainer = pl.Trainer(callbacks=[ckpt, es], enable_progress_bar=False, logger=True, devices=1, accelerator="gpu",
                         max_epochs=a.max_epochs, min_epochs=1, gradient_clip_val=5.0, val_check_interval=a.val_interval)
else:
    trainer = T._phase2_trainer(argparse.Namespace(devices=1), params)
trainer.fit(model, T._phase2_loader(tr, params, True), T._phase2_loader(va, params, False))
print(trainer.test(model, T._phase2_loader(va, params, False), ckpt_path="best"))

"""Score several runs on the same real VALID matches (Phase 2 format, labels as stored in DATA_DIR, e.g. p21o2).
Each run is scored with its own phase2_stats.json and best_model.ckpt. Test is never read.
Optional --dfl: a directory of per-match parquet files snap_<match>.parquet with snap_idx, object_id, dfl_a (signed along-motion
acceleration from the tracking provider) for an independent acceleration check.
Per-match paired comparison against --ref (acceleration correlation and hidden position error).
usage: eval_runs.py --data_dir ROOT --out DIR --run NAME=RUN_DIR [--run ...] [--comps 9,10] [--ref NAME] [--dfl DIR]"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--run", action="append", required=True); ap.add_argument("--comps", default="9,10")
ap.add_argument("--ref"); ap.add_argument("--dfl")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ["MLFLOW_TRACKING_URI"] = "file:" + os.path.join(a.out, "mlruns_eval")
sys.path.insert(0, REPO); os.chdir(REPO)
import mlflow
from imputer import phase2 as P
from imputer.components.model import SetTransformerModel
mlflow.pytorch.autolog(disable=True)
L, Wd = 105.0, 68.0
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sp = pd.read_csv(os.path.join(a.data_dir, "out", "splits.csv"))
ids = sorted(sp[sp.competition.isin([int(c) for c in a.comps.split(",")]) & (sp.split == "valid")].match_id.astype(int).tolist())
COLS = ["snap_idx", "object_id", "observed", "has_label", "lbl_x", "lbl_y", "lbl_vx", "lbl_vy", "lbl_ax", "lbl_ay", "keeper", "actor"]
truth = pd.concat([pd.read_parquet(os.path.join(a.data_dir, "out/players", f"{m}.parquet"), columns=COLS).assign(match_id=m) for m in ids], ignore_index=True)
truth["object_id"] = truth.object_id.astype(str)
if a.dfl:
    dfl = pd.concat([pd.read_parquet(os.path.join(a.dfl, f"snap_{m}.parquet"), columns=["snap_idx", "object_id", "dfl_a"]).assign(match_id=m) for m in ids])
    dfl["object_id"] = dfl.object_id.astype(str)
    truth = truth.merge(dfl, on=["match_id", "snap_idx", "object_id"], how="left")


def collate(samples):
    b = P.collate_phase2(samples)
    b["oid"] = [s["object_ids"] for s in samples]; b["snap"] = [int(s["snap_idx_window"][2]) for s in samples]
    return b


def predict(lm, ds):
    mid_of = np.repeat([m.match_id for m in ds.matches], np.diff(ds.offsets)); rows, i0 = [], 0
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate, num_workers=4):
            out = lm(b["features"].to(dev), b["obs_xy"].to(dev), b["visible"].to(dev), b["valid"].to(dev))[:, 2].cpu().numpy()
            val = b["valid"][:, 2].numpy()
            for j in range(out.shape[0]):
                n = len(b["oid"][j]); ok = val[j, :n]; o = out[j, :n][ok]
                rows.append(pd.DataFrame({"match_id": mid_of[i0 + j], "snap_idx": b["snap"][j], "object_id": np.array(b["oid"][j])[ok],
                                          "p_vx": o[:, 0], "p_vy": o[:, 1], "p_x": o[:, 2] * L, "p_y": o[:, 3] * Wd, "p_ax": o[:, 4], "p_ay": o[:, 5]}))
            i0 += out.shape[0]
    return pd.concat(rows, ignore_index=True)


def metrics(g):
    pa, ta = np.r_[g.p_ax, g.p_ay], np.r_[g.lbl_ax, g.lbl_ay]
    tA, pA = np.hypot(g.lbl_ax, g.lbl_ay), np.hypot(g.p_ax, g.p_ay)
    tv, pv = np.hypot(g.lbl_vx, g.lbl_vy), np.hypot(g.p_vx, g.p_vy)
    ea = np.hypot(g.p_ax - g.lbl_ax, g.p_ay - g.lbl_ay); ev = np.hypot(g.p_vx - g.lbl_vx, g.p_vy - g.lbl_vy)
    r = {"n": len(g), "pos_median": float(np.median(np.hypot(g.p_x - g.lbl_x, g.p_y - g.lbl_y))),
         "vel_rmse": float(np.sqrt(np.mean(ev ** 2))), "speed_rmse": float(np.sqrt(np.mean((pv - tv) ** 2))),
         "vel_corr": float(np.corrcoef(np.r_[g.p_vx, g.p_vy], np.r_[g.lbl_vx, g.lbl_vy])[0, 1]),
         "acc_corr": float(np.corrcoef(pa, ta)[0, 1]), "acc_gain_pct": float(100 * (1 - np.sqrt(np.mean(ea ** 2)) / np.sqrt(np.mean(tA ** 2)))),
         "acc_slope": float(np.cov(ta, pa)[0, 1] / pa.var()), "acc_std_ratio": float(pa.std() / ta.std()),
         "|a|_ratio_true>2": float(pA[tA > 2].mean() / tA[tA > 2].mean()), "hs_ratio_true>=5.5": float(pv[tv >= 5.5].mean() / tv[tv >= 5.5].mean())}
    if "dfl_a" in g:
        mv = (tv > 1).to_numpy() & g.dfl_a.notna().to_numpy()
        pt = (g.p_ax.to_numpy()[mv] * g.lbl_vx.to_numpy()[mv] + g.p_ay.to_numpy()[mv] * g.lbl_vy.to_numpy()[mv]) / tv.to_numpy()[mv]
        r["dfl_tan_corr"] = float(np.corrcoef(pt, g.dfl_a.to_numpy()[mv])[0, 1])
    return r


rows, per = [], []
for spec in a.run:
    name, rdir = spec.split("=", 1)
    stats = json.load(open(os.path.join(rdir, "phase2_stats.json"))); params = json.load(open(os.path.join(rdir, "params.json")))
    ck = torch.load(os.path.join(rdir, "best_model.ckpt"), map_location="cpu", weights_only=False)
    ds = P.Phase2Windows("valid", 5, stats=stats, match_ids=ids, root=a.data_dir)
    lm = SetTransformerModel(ds, params["ModelConfig"], params["OptimizerConfig"]); lm.load_state_dict(ck["state_dict"]); lm.eval(); lm.to(dev)
    t = time.time(); pr = predict(lm, ds); pr["object_id"] = pr.object_id.astype(str)
    d = truth.merge(pr, on=["match_id", "snap_idx", "object_id"], how="inner", validate="one_to_one")
    d = d[d.has_label]
    pr.to_parquet(os.path.join(a.out, f"preds_{name}.parquet"), index=False)
    for vis, g in d.groupby("observed"):
        rows.append({"run": name, "epoch": int(ck["epoch"]), "task": "visible" if vis else "hidden", **metrics(g)})
        for m, gm in g.groupby("match_id"):
            mm = metrics(gm); per.append({"run": name, "task": "visible" if vis else "hidden", "match_id": m, "acc_corr": mm["acc_corr"], "pos_median": mm["pos_median"], "vel_rmse": mm["vel_rmse"]})
    print(f"{name}: epoch {ck['epoch']}, {len(d):,} rows, {time.time() - t:.0f}s", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "summary.csv"), index=False)
Pm = pd.DataFrame(per); Pm.to_csv(os.path.join(a.out, "per_match.csv"), index=False)
pd.set_option("display.width", 250)
for task in ("visible", "hidden"):
    print(f"\n=== {task}\n" + R[R.task == task].drop(columns="task").set_index("run").round(3).to_string())
if a.ref:
    print("\n=== per-match paired vs", a.ref)
    for task in ("visible", "hidden"):
        ref = Pm[(Pm.run == a.ref) & (Pm.task == task)].set_index("match_id")
        for name in Pm.run.unique():
            if name == a.ref:
                continue
            o = Pm[(Pm.run == name) & (Pm.task == task)].set_index("match_id").loc[ref.index]
            da, dp = o.acc_corr - ref.acc_corr, o.pos_median - ref.pos_median
            print(f"{task:8s} {name:6s} acc_corr diff mean {da.mean():+.4f} (better in {int((da > 0).sum())}/{len(da)})"
                  f" | pos_median diff mean {dp.mean():+.3f} m (better in {int((dp < 0).sum())}/{len(dp)})")

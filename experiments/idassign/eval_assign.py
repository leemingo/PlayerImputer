"""Downstream check of identity assignments: PlayerImputer position / velocity / acceleration error when its input ids come from an
assignment (deployment mode: every assigned point is used, no leave-target-out masking) instead of the true ids.
Rows are split by TRUE visibility (the player really is a 360 point in that snapshot) -> visible / hidden.
--cond NAME=oracle      true ids for every point
--cond NAME=anchors     anchors only (actor + keeper-flag points), all other points dropped
--cond NAME=DIR:PREFIX  assignment files DIR/PREFIX<match>.parquet (index = row of the true point, column `assigned`)
usage: eval_assign.py --data_dir ROOT --run RUN_DIR --out DIR --cond ... [--cond ...] [--comps 9,10] [--ref NAME]"""
import os, sys, json, time, argparse, shutil
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cond", action="append", required=True); ap.add_argument("--comps", default="9,10"); ap.add_argument("--ref"); ap.add_argument("--matches", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ["MLFLOW_TRACKING_URI"] = "file:" + os.path.join(a.out, "mlruns_eval")
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(REPO)
import mlflow
from imputer import phase2 as P
from imputer.components.model import SetTransformerModel
import lib
mlflow.pytorch.autolog(disable=True)
L, Wd = 105.0, 68.0
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sp = pd.read_csv(os.path.join(a.data_dir, "out", "splits.csv"))
ids = sorted(sp[sp.competition.isin([int(c) for c in a.comps.split(",")]) & (sp.split == "valid")].match_id.astype(int).tolist())
if a.matches:
    ids = ids[:a.matches]
TRUE = {m: pd.read_parquet(os.path.join(a.data_dir, "out/players", f"{m}.parquet")) for m in ids}
for m in ids:
    TRUE[m]["object_id"] = TRUE[m].object_id.astype(str)
COLS = ["snap_idx", "object_id", "observed", "has_label", "lbl_x", "lbl_y", "lbl_vx", "lbl_vy", "lbl_ax", "lbl_ay"]
truth = pd.concat([TRUE[m][COLS].assign(match_id=m) for m in ids], ignore_index=True)
stats = json.load(open(os.path.join(a.run, "phase2_stats.json"))); params = json.load(open(os.path.join(a.run, "params.json")))
ck = torch.load(os.path.join(a.run, "best_model.ckpt"), map_location="cpu", weights_only=False)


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
    pr = pd.concat(rows, ignore_index=True); pr["object_id"] = pr.object_id.astype(str)
    return pr


def metrics(g):
    pa, ta = np.r_[g.p_ax, g.p_ay], np.r_[g.lbl_ax, g.lbl_ay]
    tA, pA = np.hypot(g.lbl_ax, g.lbl_ay), np.hypot(g.p_ax, g.p_ay)
    tv, pv = np.hypot(g.lbl_vx, g.lbl_vy), np.hypot(g.p_vx, g.p_vy)
    ea = np.hypot(g.p_ax - g.lbl_ax, g.p_ay - g.lbl_ay); ev = np.hypot(g.p_vx - g.lbl_vx, g.p_vy - g.lbl_vy)
    return {"n": len(g), "pos_median": float(np.median(np.hypot(g.p_x - g.lbl_x, g.p_y - g.lbl_y))),
            "pos_mean": float(np.mean(np.hypot(g.p_x - g.lbl_x, g.p_y - g.lbl_y))),
            "vel_rmse": float(np.sqrt(np.mean(ev ** 2))), "speed_rmse": float(np.sqrt(np.mean((pv - tv) ** 2))),
            "vel_corr": float(np.corrcoef(np.r_[g.p_vx, g.p_vy], np.r_[g.lbl_vx, g.lbl_vy])[0, 1]),
            "acc_corr": float(np.corrcoef(pa, ta)[0, 1]), "acc_gain_pct": float(100 * (1 - np.sqrt(np.mean(ea ** 2)) / np.sqrt(np.mean(tA ** 2)))),
            "|a|_ratio_true>2": float(pA[tA > 2].mean() / tA[tA > 2].mean()), "hs_ratio_true>=5.5": float(pv[tv >= 5.5].mean() / tv[tv >= 5.5].mean())}


def assignment(spec, m):
    d = TRUE[m]
    if spec == "anchors":
        return None, np.nan
    pts = d[d.observed & ~lib.anchors(d)]
    if spec == "oracle":
        return pts.object_id, 1.0
    dirn, pref = spec.split(":", 1)
    s = pd.read_parquet(os.path.join(dirn, f"{pref}{m}.parquet")).assigned.astype(str)
    acc = float((s.reindex(pts.index).to_numpy() == pts.object_id.to_numpy()).mean())
    return s, acc


lm = None; rows, per = [], []
for c in a.cond:
    name, spec = c.split("=", 1)
    t0 = time.time()
    TMP = os.path.join(a.out, "_input"); shutil.rmtree(TMP, ignore_errors=True); os.makedirs(os.path.join(TMP, "out", "players"))
    sp.to_csv(os.path.join(TMP, "out", "splits.csv"), index=False)
    accs = []
    for m in ids:
        s, acc = assignment(spec, m); accs.append(acc)
        lib.build_input(TRUE[m], s).to_parquet(os.path.join(TMP, "out", "players", f"{m}.parquet"), index=False)
    ds = P.Phase2Windows("valid", 5, stats=stats, match_ids=ids, root=TMP)
    if lm is None:
        lm = SetTransformerModel(ds, params["ModelConfig"], params["OptimizerConfig"]); lm.load_state_dict(ck["state_dict"]); lm.eval(); lm.to(dev)
    pr = predict(lm, ds)
    pr.to_parquet(os.path.join(a.out, f"preds_{name}.parquet"), index=False)
    d = truth.merge(pr, on=["match_id", "snap_idx", "object_id"], how="inner", validate="one_to_one"); d = d[d.has_label]
    for vis, g in d.groupby("observed"):
        rows.append({"cond": name, "id_acc": float(np.nanmean(accs)), "task": "visible" if vis else "hidden", **metrics(g)})
        for m, gm in g.groupby("match_id"):
            mm = metrics(gm); per.append({"cond": name, "task": "visible" if vis else "hidden", "match_id": m, **{k: mm[k] for k in ("acc_corr", "pos_median", "vel_rmse", "speed_rmse")}})
    print(f"{name}: {len(d):,} rows, {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "summary.csv"), index=False); pd.DataFrame(per).to_csv(os.path.join(a.out, "per_match.csv"), index=False)
shutil.rmtree(os.path.join(a.out, "_input"), ignore_errors=True)
R = pd.DataFrame(rows); Pm = pd.DataFrame(per)
pd.set_option("display.width", 250)
for task in ("visible", "hidden"):
    print(f"\n=== {task}\n" + R[R.task == task].drop(columns="task").set_index("cond").round(3).to_string())
if a.ref:
    print("\n=== per-match paired vs", a.ref)
    for task in ("visible", "hidden"):
        ref = Pm[(Pm.cond == a.ref) & (Pm.task == task)].set_index("match_id")
        for name in Pm.cond.unique():
            if name == a.ref:
                continue
            o = Pm[(Pm.cond == name) & (Pm.task == task)].set_index("match_id").loc[ref.index]
            dv, dp, da = o.vel_rmse - ref.vel_rmse, o.pos_median - ref.pos_median, o.acc_corr - ref.acc_corr
            print(f"{task:8s} {name:8s} vel_rmse {dv.mean():+.3f} (better {int((dv < 0).sum())}/{len(dv)}) | pos_med {dp.mean():+.3f} m "
                  f"(better {int((dp < 0).sum())}/{len(dp)}) | acc_corr {da.mean():+.4f} (better {int((da > 0).sum())}/{len(da)})")

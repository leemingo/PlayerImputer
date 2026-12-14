"""Iterative identity assignment on Phase 2 VALID matches with ids removed (anchors = actor + keeper-flag points).
iteration 0: model input = anchors only; predict all players; Hungarian per (snapshot, side) on distance -> ids for non-anchor points.
iteration k>0: input = anchors + the previous assignment; each target snapshot is predicted leave-target-out (non-anchor points at
the target time are masked, so a point never votes for its own assignment); reassign.
--method tracklet: points of consecutive snapshots are linked into tracklets (gap <= max_dt s, distance <= max_d m); the assignment
cost is averaged over the tracklet and anchors inside a tracklet propagate their identity.
usage: run_iter.py --data_dir ROOT --run RUN_DIR --out DIR [--iters 3] [--comps 9,10] [--matches N] [--method frame|tracklet]"""
import os, sys, json, time, argparse, shutil
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=3); ap.add_argument("--comps", default="9,10"); ap.add_argument("--matches", type=int, default=0)
ap.add_argument("--method", choices=["frame", "tracklet"], default="frame")
ap.add_argument("--max_dt", type=float, default=3.0); ap.add_argument("--max_d", type=float, default=6.0)
ap.add_argument("--keep_q", type=float, default=0.0, help="next-iteration input uses only assignments whose margin is above this quantile")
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
I_ACT, I_KEEP = P.FEATURES.index("actor"), P.FEATURES.index("keeper")
sp = pd.read_csv(os.path.join(a.data_dir, "out", "splits.csv"))
ids = sorted(sp[sp.competition.isin([int(c) for c in a.comps.split(",")]) & (sp.split == "valid")].match_id.astype(int).tolist())
if a.matches:
    ids = ids[:a.matches]
stats = json.load(open(os.path.join(a.run, "phase2_stats.json"))); params = json.load(open(os.path.join(a.run, "params.json")))
ck = torch.load(os.path.join(a.run, "best_model.ckpt"), map_location="cpu", weights_only=False)
TRUE = {m: pd.read_parquet(os.path.join(a.data_dir, "out/players", f"{m}.parquet")) for m in ids}
for m in ids:
    TRUE[m]["object_id"] = TRUE[m].object_id.astype(str)
TMP = os.path.join(a.out, "_input")
TRK = {m: lib.tracklets(TRUE[m], a.max_dt, a.max_d) for m in ids} if a.method == "tracklet" else {}


def collate(samples):
    b = P.collate_phase2(samples)
    b["oid"] = [s["object_ids"] for s in samples]; b["snap"] = [int(s["snap_idx_window"][2]) for s in samples]
    return b


def predict(lm, ds):
    mid_of = np.repeat([m.match_id for m in ds.matches], np.diff(ds.offsets)); rows, i0 = [], 0
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate, num_workers=4):
            f, vis, obs, val = b["features"], b["visible"].clone(), b["obs_xy"].clone(), b["valid"]
            same = (f[..., P.I_DT_REL] == 0) & val                       # target time (incl. other snapshots at the same time)
            nonanc = ~((f[..., I_ACT] > 0.5) | (f[..., I_KEEP] > 0.5))
            m = same & nonanc
            vis[m] = False; obs[m] = 0.0
            out = lm(f.to(dev), obs.to(dev), vis.to(dev), val.to(dev))[:, 2].cpu().numpy()
            v2 = val[:, 2].numpy()
            for j in range(out.shape[0]):
                n = len(b["oid"][j]); ok = v2[j, :n]; o = out[j, :n][ok]
                rows.append(pd.DataFrame({"match_id": mid_of[i0 + j], "snap_idx": b["snap"][j], "object_id": np.array(b["oid"][j])[ok],
                                          "p_x": o[:, 2] * L, "p_y": o[:, 3] * Wd, "p_vx": o[:, 0], "p_vy": o[:, 1], "p_ax": o[:, 4], "p_ay": o[:, 5]}))
            i0 += out.shape[0]
    pr = pd.concat(rows, ignore_index=True); pr["object_id"] = pr.object_id.astype(str)
    return pr


def metrics(df, pred, asg):
    d = df.merge(pred, on=["snap_idx", "object_id"], how="left", validate="one_to_one"); d.index = df.index
    anc = lib.anchors(d)
    pts = d[d.observed & ~anc]
    hit = asg.reindex(pts.index).astype(str).to_numpy() == pts.object_id.to_numpy()
    # after matching: an assigned player's position becomes the point's position
    fx, fy = d.p_x.to_numpy().copy(), d.p_y.to_numpy().copy()
    pos = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_arrays([d.snap_idx.to_numpy(), d.object_id.to_numpy()]))
    aa = asg.dropna(); src = aa.index.to_numpy()
    tgt = pos.reindex(pd.MultiIndex.from_arrays([d.snap_idx.to_numpy()[src], aa.astype(str).to_numpy()])).to_numpy().astype(int)
    fx[tgt] = d.obs_x.to_numpy()[src]; fy[tgt] = d.obs_y.to_numpy()[src]
    ax_, ay_ = np.where(anc, d.obs_x, fx), np.where(anc, d.obs_y, fy)
    lab = d.has_label.to_numpy()
    e0 = np.hypot(d.p_x - d.lbl_x, d.p_y - d.lbl_y).to_numpy(); e1 = np.hypot(ax_ - d.lbl_x, ay_ - d.lbl_y)
    vis = d.observed.to_numpy()
    return {"points": int(len(pts)), "acc_nonanchor": float(hit.mean()), "n_hit": int(hit.sum()),
            "pe_mean_before": float(e0[lab].mean()), "pe_mean_after": float(e1[lab].mean()),
            "pe_med_vis_before": float(np.median(e0[lab & vis])), "pe_med_vis_after": float(np.median(e1[lab & vis])),
            "pe_med_hid_before": float(np.median(e0[lab & ~vis])), "pe_med_hid_after": float(np.median(e1[lab & ~vis]))}


asg = {m: None for m in ids}
CONF = []
lm, summary = None, []
for it in range(a.iters + 1):
    t0 = time.time()
    shutil.rmtree(TMP, ignore_errors=True); os.makedirs(os.path.join(TMP, "out", "players"))
    sp.to_csv(os.path.join(TMP, "out", "splits.csv"), index=False)
    for m in ids:
        lib.build_input(TRUE[m], asg[m]).to_parquet(os.path.join(TMP, "out", "players", f"{m}.parquet"), index=False)
    ds = P.Phase2Windows("valid", 5, stats=stats, match_ids=ids, root=TMP)
    if lm is None:
        lm = SetTransformerModel(ds, params["ModelConfig"], params["OptimizerConfig"]); lm.load_state_dict(ck["state_dict"]); lm.eval(); lm.to(dev)
    pr = predict(lm, ds)
    per = []
    for m in ids:
        pm = pr[pr.match_id == m].drop(columns="match_id")
        lib.MARGIN.clear()
        full = lib.assign_tracklet(TRUE[m], pm, TRK[m]) if a.method == "tracklet" else lib.assign(TRUE[m], pm)
        mg = pd.Series(lib.MARGIN).reindex(full.index)
        truth_oid = TRUE[m].object_id.reindex(full.index).to_numpy()
        hit = full.astype(str).to_numpy() == truth_oid
        for q in (0.0, 0.25, 0.5, 0.75):
            thr = mg.quantile(q)
            sel = (mg >= thr).to_numpy()
            CONF.append(dict(iter=it, match_id=m, q=q, kept=int(sel.sum()), hit=int(hit[sel].sum())))
        thr = mg.quantile(a.keep_q) if a.keep_q > 0 else -np.inf
        asg_full = full
        full = full.where(mg >= thr)
        asg[m] = full
        r = metrics(TRUE[m], pm, asg_full); r.update(match_id=m, iter=it); per.append(r)
        asg[m].to_frame("assigned").to_parquet(os.path.join(a.out, f"assign_it{it}_{m}.parquet"))
    per = pd.DataFrame(per); per.to_csv(os.path.join(a.out, f"per_match_it{it}.csv"), index=False)
    w = per.points / per.points.sum()
    s = {"iter": it, "acc_nonanchor": float(per.n_hit.sum() / per.points.sum()), "acc_match_min": float(per.acc_nonanchor.min()),
         **{k: float((per[k] * w).sum()) for k in per.columns if k.startswith("pe_")}, "sec": round(time.time() - t0)}
    summary.append(s); print(json.dumps(s), flush=True)
pd.DataFrame(summary).to_csv(os.path.join(a.out, "summary.csv"), index=False)
cf = pd.DataFrame(CONF).groupby(["iter", "q"])[["kept", "hit"]].sum(); cf["acc"] = cf.hit / cf.kept
cf.to_csv(os.path.join(a.out, "confidence.csv")); print(cf.round(3).to_string(), flush=True)
shutil.rmtree(TMP, ignore_errors=True)

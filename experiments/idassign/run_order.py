"""Order experiment for identity assignment of anonymous 360 points (ids removed; anchors = actor + keeper-flag points).

--order pi_first (= current pipeline, option 1): PlayerImputer predicts all players from anchors only -> assign every non-anchor point
    with a learned cost -> feed ids back -> predict again (leave-target-out) -> reassign, for --iters rounds.
--order id_first (option 2): assign from priors only (role, own heatmap, nearest sightings; no PlayerImputer) -> commit the most
    confident fraction (--commit) -> PlayerImputer with the committed ids -> assign the remaining points with priors + PlayerImputer
    (committed ids stay fixed) -> iterate.
Costs are combined by a conditional logit fitted with 2-fold cross-fitting over matches (weights for a match are fitted on the
other fold), tracklets carry the per-point log-probabilities (sum) and anchors propagate along a tracklet.
--feat_set pi: only the PlayerImputer distance terms (control for the scoring change).
usage: run_order.py --data_dir ROOT --run RUN_DIR --train_dir ROOT --out DIR [--order id_first] [--iters 2] [--commit 0.5]"""
import os, sys, json, time, argparse, shutil, pickle
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--train_dir", required=True, help="Phase 2 root whose train matches (ids) fit the role model")
ap.add_argument("--order", choices=["pi_first", "id_first"], default="id_first")
ap.add_argument("--feat_set", choices=["all", "pi"], default="all")
ap.add_argument("--iters", type=int, default=2); ap.add_argument("--commit", type=float, default=0.5)
ap.add_argument("--comps", default="9,10"); ap.add_argument("--matches", type=int, default=0)
ap.add_argument("--max_dt", type=float, default=3.0); ap.add_argument("--max_d", type=float, default=6.0)
ap.add_argument("--agg", choices=["sum", "mean"], default="sum")
ap.add_argument("--score", choices=["logp", "raw"], default="logp", help="raw: unnormalised linear score -X.w (keeps absolute distance information)")
ap.add_argument("--feats", default="", help="comma list overriding the feature set")
ap.add_argument("--pred0", default="", help="cached anchors-only prediction parquet (it0) to skip the GPU pass")
ap.add_argument("--team", action="store_true", help="add team-shape role terms (role_t, xrank, yrank)")
ap.add_argument("--nn_dir", default="", help="AssignNet predict dir (lp_nn_<match>.parquet) -> cost feature nn = -log p")
ap.add_argument("--no_gk", action="store_true", help="drop goalkeepers (pos_id 1) from the candidates of non-keeper-flag points")
ap.add_argument("--prior_only", action="store_true", help="id_first stage 0 (+ one prior-only commit round) only; no GPU")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ["MLFLOW_TRACKING_URI"] = "file:" + os.path.join(a.out, "mlruns_eval")
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(REPO)
import lib, priors as PR
PR.NO_GK_CAND = a.no_gk
L, Wd = 105.0, 68.0

sp = pd.read_csv(os.path.join(a.data_dir, "out", "splits.csv"))
ids = sorted(sp[sp.competition.isin([int(c) for c in a.comps.split(",")]) & (sp.split == "valid")].match_id.astype(int).tolist())
if a.matches:
    ids = ids[:a.matches]
FOLD = {m: i % 2 for i, m in enumerate(ids)}
TRUE = {m: pd.read_parquet(os.path.join(a.data_dir, "out/players", f"{m}.parquet")) for m in ids}
for m in ids:
    TRUE[m]["object_id"] = TRUE[m].object_id.astype(str)
TRK = {m: lib.tracklets(TRUE[m], a.max_dt, a.max_d) for m in ids}
INP0 = {m: lib.build_input(TRUE[m], None) for m in ids}

rp = os.path.join(a.out, "role_model.pkl")
if not os.path.exists(rp):
    st = pd.read_csv(os.path.join(a.train_dir, "out", "splits.csv"))
    tr = st[st.competition.isin([9, 10]) & (st.split == "train")].match_id.astype(int).tolist()
    ROLE = PR.fit_role(pd.read_parquet(os.path.join(a.train_dir, "out/players", f"{m}.parquet")) for m in tr)
    pickle.dump(ROLE, open(rp, "wb")); print(f"role model fitted on {len(tr)} train matches, {len(ROLE)} groups", flush=True)
ROLE = pickle.load(open(rp, "rb"))
TEAM = None
if a.team:
    tp = os.path.join(a.out, "team_model.pkl")
    if not os.path.exists(tp):
        st = pd.read_csv(os.path.join(a.train_dir, "out", "splits.csv"))
        tr = st[st.competition.isin([9, 10]) & (st.split == "train")].match_id.astype(int).tolist()
        pickle.dump(PR.fit_team(pd.read_parquet(os.path.join(a.train_dir, "out/players", f"{m}.parquet")) for m in tr), open(tp, "wb"))
    TEAM = pickle.load(open(tp, "rb"))

LOG = []


def add_nn(lt, m):
    if not a.nn_dir or "nn" in lt:
        return lt
    q = pd.read_parquet(os.path.join(a.nn_dir, f"lp_nn_{m}.parquet")); q["object_id"] = q.object_id.astype(str)
    lt = lt.merge(q.rename(columns={"pt": "pt"}), on=["pt", "object_id"], how="left")
    lt["nn"] = -lt.nn_lp.fillna(-20.0).clip(lower=-20.0); return lt.drop(columns="nn_lp")


def crossfit_assign(LT, feats, tag, fixed=None):
    """LT: dict match -> candidate table. Fit weights on the other fold, assign each match. Returns asg, margins dicts."""
    if "nn" in feats:
        for m in ids:
            LT[m] = add_nn(LT[m], m)
    W = {}
    for f in (0, 1):
        tr = pd.concat([LT[m].assign(pt=LT[m].pt.astype(np.int64) + (k << 32)) for k, m in enumerate(ids) if FOLD[m] != f],
                       ignore_index=True)
        w, _ = PR.fit_clogit(tr, feats); W[f] = w
    json.dump({str(f): dict(zip(feats, map(float, W[f]))) for f in W}, open(os.path.join(a.out, f"weights_{tag}.json"), "w"), indent=1)
    asg, mg = {}, {}
    for m in ids:
        lp = PR.logp(LT[m], feats, W[FOLD[m]]) if a.score == "logp" else -(LT[m][feats].to_numpy(np.float64) @ W[FOLD[m]])
        asg[m], mg[m] = PR.assign_scores(TRUE[m], LT[m], lp, TRK[m], None if fixed is None else fixed[m], agg=a.agg)
    return asg, mg


def score(tag, asg, mg=None, committed=None, extra=None):
    hits = pts = 0; rows = []
    for m in ids:
        d = TRUE[m]; anc = lib.anchors(d)
        p = d[d.observed & ~anc]
        full = asg[m]
        if committed is not None:
            full = pd.concat([committed[m], full])
        h = full.reindex(p.index).astype(str).to_numpy() == p.object_id.to_numpy()
        hits += h.sum(); pts += len(p)
        rows.append(dict(match_id=m, points=len(p), hit=int(h.sum())))
        if committed is not None and len(committed[m]):
            c = committed[m]; hc = c.astype(str).to_numpy() == d.object_id.reindex(c.index).to_numpy()
            rows[-1].update(commit_n=len(c), commit_hit=int(hc.sum()))
    r = pd.DataFrame(rows); r.to_csv(os.path.join(a.out, f"per_match_{tag}.csv"), index=False)
    s = dict(stage=tag, acc_nonanchor=float(hits / pts), acc_match_min=float((r.hit / r.points).min()))
    if "commit_n" in r:
        s.update(commit_frac=float(r.commit_n.sum() / pts), commit_acc=float(r.commit_hit.sum() / r.commit_n.sum()))
    if mg is not None:
        for q in (0.25, 0.5, 0.75):
            hs = ns = 0
            for m in ids:
                g = mg[m]; thr = g.quantile(q); sel = g.index[g >= thr]
                hs += (asg[m].reindex(sel).astype(str).to_numpy() == TRUE[m].object_id.reindex(sel).to_numpy()).sum(); ns += len(sel)
            s[f"acc_top{int(round((1 - q) * 100))}"] = float(hs / ns)
    if extra:
        s.update(extra)
    LOG.append(s); print(json.dumps(s), flush=True)
    # final assignment of every non-anchor point (row index of the true point -> assigned object_id), for downstream evaluation
    for m in ids:
        full = asg[m] if committed is None else pd.concat([committed[m], asg[m]])
        out = full.astype(str).to_frame("assigned")
        if mg is not None:   # assignment margin (2nd best - chosen tracklet score; larger = more confident), for calibration / filtering
            out["margin"] = mg[m].reindex(out.index).astype(float).to_numpy()
        out.to_parquet(os.path.join(a.out, f"assign_{tag}_{m}.parquet"))
    pd.DataFrame(LOG).to_csv(os.path.join(a.out, "summary.csv"), index=False)


def top_fraction(asg, mg, frac):
    out = {}
    for m in ids:
        g = mg[m]; thr = g.quantile(1 - frac)
        out[m] = asg[m][g >= thr]
    return out


# ---------------- PlayerImputer ----------------
_lm = {}


def pi_predict(state, tag):
    """state: dict match -> Series point row -> object_id (assigned ids fed to the model) or None. Leave-target-out prediction."""
    from imputer import phase2 as P
    from imputer.components.model import SetTransformerModel
    import mlflow
    mlflow.pytorch.autolog(disable=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    I_ACT, I_KEEP = P.FEATURES.index("actor"), P.FEATURES.index("keeper")
    stats = json.load(open(os.path.join(a.run, "phase2_stats.json"))); params = json.load(open(os.path.join(a.run, "params.json")))
    TMP = os.path.join(a.out, "_input"); shutil.rmtree(TMP, ignore_errors=True); os.makedirs(os.path.join(TMP, "out", "players"))
    sp.to_csv(os.path.join(TMP, "out", "splits.csv"), index=False)
    INP = {}
    for m in ids:
        INP[m] = lib.build_input(TRUE[m], state[m]); INP[m].to_parquet(os.path.join(TMP, "out", "players", f"{m}.parquet"), index=False)
    ds = P.Phase2Windows("valid", 5, stats=stats, match_ids=ids, root=TMP)
    if "lm" not in _lm:
        ck = torch.load(os.path.join(a.run, "best_model.ckpt"), map_location="cpu", weights_only=False)
        lm = SetTransformerModel(ds, params["ModelConfig"], params["OptimizerConfig"]); lm.load_state_dict(ck["state_dict"]); lm.eval(); lm.to(dev)
        _lm["lm"] = lm
    lm = _lm["lm"]

    def collate(samples):
        b = P.collate_phase2(samples)
        b["oid"] = [s["object_ids"] for s in samples]; b["snap"] = [int(s["snap_idx_window"][2]) for s in samples]
        return b
    mid_of = np.repeat([mm.match_id for mm in ds.matches], np.diff(ds.offsets)); rows, i0 = [], 0
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate, num_workers=4):
            f, vis, obs, val = b["features"], b["visible"].clone(), b["obs_xy"].clone(), b["valid"]
            msk = ((f[..., P.I_DT_REL] == 0) & val) & ~((f[..., I_ACT] > 0.5) | (f[..., I_KEEP] > 0.5))
            vis[msk] = False; obs[msk] = 0.0
            out = lm(f.to(dev), obs.to(dev), vis.to(dev), val.to(dev))[:, 2].cpu().numpy()
            v2 = val[:, 2].numpy()
            for j in range(out.shape[0]):
                n = len(b["oid"][j]); ok = v2[j, :n]; o = out[j, :n][ok]
                rows.append(pd.DataFrame({"match_id": mid_of[i0 + j], "snap_idx": b["snap"][j], "object_id": np.array(b["oid"][j])[ok],
                                          "p_x": o[:, 2] * L, "p_y": o[:, 3] * Wd, "p_vx": o[:, 0], "p_vy": o[:, 1], "p_ax": o[:, 4], "p_ay": o[:, 5]}))
            i0 += out.shape[0]
    pr = pd.concat(rows, ignore_index=True); pr["object_id"] = pr.object_id.astype(str)
    pr.to_parquet(os.path.join(a.out, f"pred_{tag}.parquet"), index=False)
    shutil.rmtree(TMP, ignore_errors=True)
    return {m: pr[pr.match_id == m].drop(columns="match_id") for m in ids}, INP


def pos_err(pred, asg, committed=None):
    """median position error of hidden rows (not observed) and mean over labelled rows after replacing assigned players by points"""
    eh, ea = [], []
    for m in ids:
        d = TRUE[m].merge(pred[m], on=["snap_idx", "object_id"], how="left"); d.index = TRUE[m].index
        lab = d.has_label.to_numpy() & d.p_x.notna().to_numpy()
        e = np.hypot(d.p_x - d.lbl_x, d.p_y - d.lbl_y).to_numpy()
        eh.append(e[lab & ~d.observed.to_numpy()])
    return dict(pe_med_hid_before=float(np.median(np.concatenate(eh))))


FEATS = PR.FEATS_PI if a.feat_set == "all" else ["pi", "pi_lin"]
if a.feats:
    FEATS = a.feats.split(",")
t0 = time.time()
if a.order == "id_first":
    LT = {m: PR.features(TRUE[m], INP0[m], ROLE, team_model=TEAM) for m in ids}
    asg0, mg0 = crossfit_assign(LT, PR.FEATS_PRIOR, "s0_prior")
    score("s0_prior_only", asg0, mg0, extra=dict(sec=round(time.time() - t0)))
    committed = top_fraction(asg0, mg0, a.commit)
    # prior-only refinement: committed ids become sightings; assign the rest
    inp = {m: lib.build_input(TRUE[m], committed[m]) for m in ids}
    LT = {m: PR.features(TRUE[m], inp[m], ROLE, exclude=committed[m], team_model=TEAM) for m in ids}
    rest, mgr = crossfit_assign(LT, PR.FEATS_PRIOR, "s0b_prior", fixed=committed)
    score("s0b_prior_commit", rest, committed=committed, extra=dict(sec=round(time.time() - t0)))
    if not a.prior_only:
        state = committed
        for it in range(1, a.iters + 1):
            pred, inp = pi_predict(state, f"it{it}")
            LT = {m: PR.features(TRUE[m], inp[m], ROLE, pred=pred[m], exclude=committed[m], team_model=TEAM) for m in ids}
            rest, mgr = crossfit_assign(LT, FEATS, f"it{it}", fixed=committed)
            score(f"it{it}_id_first", rest, committed=committed, extra=dict(**pos_err(pred, rest), sec=round(time.time() - t0)))
            state = {m: pd.concat([committed[m], rest[m]]) for m in ids}
else:
    state = {m: None for m in ids}
    for it in range(0, a.iters + 1):
        if it == 0 and a.pred0:
            pr0 = pd.read_parquet(a.pred0); pr0["object_id"] = pr0.object_id.astype(str)
            pred, inp = {m: pr0[pr0.match_id == m].drop(columns="match_id") for m in ids}, INP0
        else:
            pred, inp = pi_predict(state, f"it{it}")
        LT = {m: PR.features(TRUE[m], inp[m], ROLE, pred=pred[m], team_model=TEAM) for m in ids}
        asg, mg = crossfit_assign(LT, FEATS, f"it{it}")
        score(f"it{it}_pi_first_{a.feat_set}", asg, mg, extra=dict(**pos_err(pred, asg), sec=round(time.time() - t0)))
        state = asg
print("done", flush=True)

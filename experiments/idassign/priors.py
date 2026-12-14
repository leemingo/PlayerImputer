"""Prior cost terms for identity assignment of anonymous 360 points (no PlayerImputer needed).

Frame: Phase 2 snapshot coordinates are normalised so that the actor's team attacks +x. The actor is always visible, so the ball
position of a snapshot is the actor's point.

Terms for a (point, candidate player) pair of the same team side in one snapshot:
- role:   Gaussian NLL of the point under a per-(pos_id, in-possession) linear model of position given the ball position, fitted on
          training matches (identified 360 points).
- heat:   -log of the player's own heatmap, a kernel density of the positions where this player was the event actor in the same
          match (own-team attacking frame), mixed with a uniform floor.
- prev / next: Gaussian NLL of the point around the player's latest sighting strictly before / earliest strictly after the snapshot
          (anchors, plus assigned points when given), with sd growing with the time gap.
- pi:     squared distance to the PlayerImputer prediction (optional).
A conditional-logit model combines the terms (softmax over the candidates of each point); weights are fitted on labelled points.
"""
import numpy as np, pandas as pd, torch
from scipy.optimize import linear_sum_assignment

L, W = 105.0, 68.0
FEATS_PRIOR = ["role", "heat", "prev", "noprev", "next", "nonext"]
FEATS_PI = FEATS_PRIOR + ["pi", "pi_lin"]


def ball(df):
    a = df[df.observed & df.actor][["snap_idx", "obs_x", "obs_y"]]
    return a.drop_duplicates("snap_idx").rename(columns={"obs_x": "bx", "obs_y": "by"})


def _design(bx, by):
    return np.c_[np.ones(len(bx)), bx, by, np.abs(by)]


def fit_role(dfs, min_n=300):
    """dfs: iterable of true Phase 2 player tables (ids present). Returns dict of linear models keyed by (pos_id, teammate) and by
    (pos_group, teammate) as fallback."""
    rows = []
    for d in dfs:
        o = d[d.observed & ~d.actor & ~d.keeper & d.pos_id.notna()][["snap_idx", "pos_id", "pos_group", "teammate", "obs_x", "obs_y"]]
        rows.append(o.merge(ball(d), on="snap_idx"))
    r = pd.concat(rows, ignore_index=True)
    model = {}
    for key_cols in (["pos_id", "teammate"], ["pos_group", "teammate"]):
        for k, g in r.groupby(key_cols):
            if len(g) < min_n:
                continue
            X = _design(g.bx.to_numpy(), g.by.to_numpy())
            cx, *_ = np.linalg.lstsq(X, g.obs_x.to_numpy(), rcond=None); cy, *_ = np.linalg.lstsq(X, g.obs_y.to_numpy(), rcond=None)
            sx = float(np.std(g.obs_x.to_numpy() - X @ cx)); sy = float(np.std(g.obs_y.to_numpy() - X @ cy))
            model[(key_cols[0],) + tuple(str(v) for v in k)] = (cx, cy, max(sx, 2.0), max(sy, 2.0))
    return model


def role_nll(rows, model):
    """rows: DataFrame with pos_id, pos_group, teammate, bx, by, px, py (the point). Returns NLL array."""
    out = np.full(len(rows), np.nan)
    X = _design(rows.bx.to_numpy(), rows.by.to_numpy())
    px, py = rows.px.to_numpy(), rows.py.to_numpy()
    done = np.zeros(len(rows), bool)
    for kc in ("pos_id", "pos_group"):
        keys = rows[kc].astype(str).to_numpy(); tm = rows.teammate.astype(str).to_numpy()
        for k in pd.unique(pd.Series(keys + "|" + tm)):
            kk, tt = k.split("|")
            m = (keys == kk) & (tm == tt) & ~done
            mod = model.get((kc, kk, tt))
            if mod is None or not m.any():
                continue
            cx, cy, sx, sy = mod
            out[m] = ((px[m] - X[m] @ cx) / sx) ** 2 + ((py[m] - X[m] @ cy) / sy) ** 2 + 2 * np.log(sx * sy)
            done |= m
    return np.where(np.isnan(out), np.nanmedian(out) if np.isfinite(out).any() else 0.0, out)


def heat_nll(df, cand, bw=8.0, floor=0.3):
    """cand: long table with object_id, teammate, px, py. Player heatmap from the same match's actor points (own-team frame)."""
    a = df[df.observed & df.actor]
    out = np.full(len(cand), -np.log(1.0 / (L * W)))
    oid = cand.object_id.to_numpy()
    sgn = np.where(cand.teammate.to_numpy(), 1.0, -1.0)
    qx, qy = cand.px.to_numpy() * sgn, cand.py.to_numpy() * sgn
    for p, g in a.groupby("object_id"):
        m = oid == p
        if not m.any():
            continue
        n = len(g); w = n / (n + 10.0)
        ax, ay = g.obs_x.to_numpy(), g.obs_y.to_numpy()
        idx = np.flatnonzero(m); dens = np.zeros(len(idx))
        for s in range(0, len(idx), 20000):
            j = idx[s:s + 20000]
            d2 = (qx[j, None] - ax[None, :]) ** 2 + (qy[j, None] - ay[None, :]) ** 2
            dens[s:s + 20000] = np.exp(-d2 / (2 * bw * bw)).mean(1) / (2 * np.pi * bw * bw)
        p_ = w * (1 - floor) * dens + (1 - w * (1 - floor)) / (L * W)
        out[idx] = -np.log(p_)
    return out


# ---------------- team-shape context (visible teammates of the point's side in the same snapshot) ----------------
def team_ctx(df):
    """Per observed row: centroid (cx, cy), x extent (xmin, xmax) of the visible same-side points (anchors included, the point
    itself included), number n, and the point's rank fractions xr, yr (0 = lowest x / y, 1 = highest) among them."""
    o = df[df.observed][["snap_idx", "teammate", "obs_x", "obs_y"]].copy()
    g = o.groupby(["snap_idx", "teammate"])
    o["cx"], o["cy"] = g.obs_x.transform("mean"), g.obs_y.transform("mean")
    o["xmin"], o["xmax"], o["n"] = g.obs_x.transform("min"), g.obs_x.transform("max"), g.obs_x.transform("size")
    den = (o.n - 1).clip(lower=1)
    o["xr"] = np.where(o.n > 1, (g.obs_x.rank(method="average") - 1) / den, 0.5)
    o["yr"] = np.where(o.n > 1, (g.obs_y.rank(method="average") - 1) / den, 0.5)
    return o[["cx", "cy", "xmin", "xmax", "n", "xr", "yr"]]


def _tdesign(r):
    return np.c_[np.ones(len(r)), r.bx, r.by, np.abs(r.by), r.cx, r.cy, r.xmin, r.xmax]


def fit_team(dfs, min_n=300):
    """Team-shape role model per (pos_id | pos_group, teammate): linear position model on ball + visible-team centroid/extent, and
    Gaussian of the x / y rank fractions among visible teammates."""
    rows = []
    for d in dfs:
        o = d[d.observed & ~d.actor & ~d.keeper & d.pos_id.notna()][["snap_idx", "pos_id", "pos_group", "teammate", "obs_x", "obs_y"]]
        o = o.join(team_ctx(d)).merge(ball(d), on="snap_idx")
        rows.append(o)
    r = pd.concat(rows, ignore_index=True)
    model = {}
    for key_cols in (["pos_id", "teammate"], ["pos_group", "teammate"]):
        for k, g in r.groupby(key_cols):
            if len(g) < min_n:
                continue
            X = _tdesign(g)
            cx, *_ = np.linalg.lstsq(X, g.obs_x.to_numpy(), rcond=None); cy, *_ = np.linalg.lstsq(X, g.obs_y.to_numpy(), rcond=None)
            sx = float(np.std(g.obs_x.to_numpy() - X @ cx)); sy = float(np.std(g.obs_y.to_numpy() - X @ cy))
            model[(key_cols[0],) + tuple(str(v) for v in k)] = dict(cx=cx, cy=cy, sx=max(sx, 2.0), sy=max(sy, 2.0),
                mxr=float(g.xr.mean()), sxr=max(float(g.xr.std()), 0.08), myr=float(g.yr.mean()), syr=max(float(g.yr.std()), 0.08))
    return model


def team_nll(rows, model):
    """rows: candidate table with pos_id, pos_group, teammate, bx, by, px, py and the point's cx, cy, xmin, xmax, xr, yr.
    Returns (role_t, xrank, yrank) NLL arrays."""
    out = {k: np.full(len(rows), np.nan) for k in ("role_t", "xrank", "yrank")}
    X = _tdesign(rows); px, py = rows.px.to_numpy(), rows.py.to_numpy(); xr, yr = rows.xr.to_numpy(), rows.yr.to_numpy()
    done = np.zeros(len(rows), bool)
    for kc in ("pos_id", "pos_group"):
        keys = rows[kc].astype(str).to_numpy(); tm = rows.teammate.astype(str).to_numpy()
        for k in pd.unique(pd.Series(keys + "|" + tm)):
            kk, tt = k.split("|")
            m = (keys == kk) & (tm == tt) & ~done
            mod = model.get((kc, kk, tt))
            if mod is None or not m.any():
                continue
            out["role_t"][m] = ((px[m] - X[m] @ mod["cx"]) / mod["sx"]) ** 2 + ((py[m] - X[m] @ mod["cy"]) / mod["sy"]) ** 2 + 2 * np.log(mod["sx"] * mod["sy"])
            out["xrank"][m] = ((xr[m] - mod["mxr"]) / mod["sxr"]) ** 2 + 2 * np.log(mod["sxr"])
            out["yrank"][m] = ((yr[m] - mod["myr"]) / mod["syr"]) ** 2 + 2 * np.log(mod["syr"])
            done |= m
    return {k: np.where(np.isnan(v), np.nanmedian(v) if np.isfinite(v).any() else 0.0, v) for k, v in out.items()}


def _gauss(dx, dy, dt):
    s = np.minimum(1.5 + 3.0 * np.maximum(dt, 0), 50.0)
    return (dx * dx + dy * dy) / (s * s) + 2 * np.log(s)


NO_GK_CAND = False   # set by run_order --no_gk


def features(df, inp, role_model, pred=None, exclude=None, team_model=None):
    """Long table of (point, candidate) pairs with feature columns.
    df: true rows (owner of each observed row = its object_id); inp: build_input() output for the current id state (gives prev/next
    sightings from anchors + assigned points; strictly-before/after rule so a point never sees its own assignment);
    pred: PlayerImputer predictions (snap_idx, object_id, p_x, p_y) or None; exclude: set of row indices of points already fixed
    (committed): Series row index -> assigned object_id; those players are removed from the candidates of that snapshot."""
    anc = (df.observed & (df.actor | df.keeper)).to_numpy()
    fixed = np.zeros(len(df), bool)
    blocked = [df[anc][["snap_idx", "object_id"]]]
    if exclude is not None and len(exclude):
        fixed[exclude.index.to_numpy(int)] = True
        blocked.append(pd.DataFrame({"snap_idx": df.snap_idx.to_numpy()[exclude.index.to_numpy(int)],
                                     "object_id": exclude.astype(str).to_numpy()}))
    blocked = pd.concat(blocked).drop_duplicates()
    pts = df[df.observed.to_numpy() & ~anc & ~fixed][["snap_idx", "teammate", "obs_x", "obs_y", "object_id"]].reset_index()
    pts = pts.rename(columns={"index": "pt", "obs_x": "px", "obs_y": "py", "object_id": "owner"})
    # candidates: same-side players that are not anchors at this snapshot and not owners of fixed points at this snapshot
    cand = df[["snap_idx", "teammate", "object_id", "pos_id", "pos_group"]]
    cand = cand.merge(blocked.assign(_b=1), on=["snap_idx", "object_id"], how="left")
    cand = cand[cand._b.isna()].drop(columns="_b")
    if NO_GK_CAND:   # 360 flags every goalkeeper point (keeper flag recall 100 %, 0 false flags), so a non-keeper point is never a GK
        cand = cand[cand.pos_id.fillna(0).astype(int) != 1]
    lt = pts.merge(cand, on=["snap_idx", "teammate"])
    lt = lt.merge(ball(df), on="snap_idx", how="left")
    lt["role"] = role_nll(lt, role_model)
    lt["heat"] = heat_nll(df, lt)
    if team_model is not None:
        tc = team_ctx(df)
        lt = lt.merge(tc, left_on="pt", right_index=True, how="left")
        for k, v in team_nll(lt, team_model).items():
            lt[k] = v
        lt = lt.drop(columns=["cx", "cy", "xmin", "xmax", "n", "xr", "yr"])
    pv = inp[["snap_idx", "object_id", "has_prev", "prev_dt", "prev_x", "prev_y", "has_next", "next_dt", "next_x", "next_y"]]
    lt = lt.merge(pv, on=["snap_idx", "object_id"], how="left")
    hp = lt.has_prev.fillna(False).to_numpy(bool); hn = lt.has_next.fillna(False).to_numpy(bool)
    lt["prev"] = np.where(hp, _gauss(lt.px - lt.prev_x, lt.py - lt.prev_y, lt.prev_dt), 0.0)
    lt["next"] = np.where(hn, _gauss(lt.px - lt.next_x, lt.py - lt.next_y, lt.next_dt), 0.0)
    lt["noprev"], lt["nonext"] = (~hp).astype(float), (~hn).astype(float)
    if pred is not None:
        lt = lt.merge(pred[["snap_idx", "object_id", "p_x", "p_y"]], on=["snap_idx", "object_id"], how="left")
        dpi = np.hypot(lt.px - lt.p_x, lt.py - lt.p_y).fillna(50.0)
        lt["pi"], lt["pi_lin"] = dpi ** 2 / 16.0, dpi
    lt["y"] = (lt.object_id.astype(str) == lt.owner.astype(str)).astype(np.int8)
    return lt.drop(columns=["has_prev", "has_next", "prev_dt", "prev_x", "prev_y", "next_dt", "next_x", "next_y"], errors="ignore")


def _pack(lt, feats):
    g = lt.pt.to_numpy()
    order = np.argsort(g, kind="stable"); lt = lt.iloc[order]; g = g[order]
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]; n = np.diff(np.r_[starts, len(g)])
    K = n.max(); G = len(starts)
    pos = np.arange(len(g)) - np.repeat(starts, n)
    X = np.zeros((G, K, len(feats)), np.float32); M = np.zeros((G, K), bool); Y = np.zeros((G, K), np.float32)
    gi = np.repeat(np.arange(G), n)
    X[gi, pos] = lt[feats].to_numpy(np.float32); M[gi, pos] = True; Y[gi, pos] = lt.y.to_numpy()
    return X, M, Y, lt


def fit_clogit(lt, feats, max_groups=300000, seed=0):
    """Conditional logit: score = -X @ w (costs), softmax over candidates. Returns weights (numpy)."""
    rng = np.random.default_rng(seed)
    pts = lt.pt.unique()
    if len(pts) > max_groups:
        lt = lt[lt.pt.isin(rng.choice(pts, max_groups, replace=False))]
    X, M, Y, _ = _pack(lt, feats)
    keep = Y.sum(1) == 1
    X, M, Y = torch.tensor(X[keep]), torch.tensor(M[keep]), torch.tensor(Y[keep])
    mu, sd = X[M].mean(0), X[M].std(0) + 1e-6
    Xn = (X - mu) / sd
    w = torch.zeros(len(feats), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = -(Xn @ w); s = s.masked_fill(~M, -1e9)
        loss = -(torch.log_softmax(s, 1) * Y).sum(1).mean() + 1e-4 * (w * w).sum()
        loss.backward(); return loss
    opt.step(closure)
    return (w.detach() / sd).numpy(), float((w.detach() / sd) @ mu)


def logp(lt, feats, w):
    s = -(lt[feats].to_numpy(np.float64) @ w)
    lt = lt.assign(_s=s)
    mx = lt.groupby("pt")._s.transform("max")
    lse = mx + np.log(np.exp(lt._s - mx).groupby(lt.pt).transform("sum"))
    return (lt._s - lse).to_numpy()


def assign_scores(df, lt, lp, trk, fixed=None, miss_pen=10.0, anchor_bonus=1e3, agg="sum"):
    """Tracklet-level assignment from per-point log-probabilities. lt/lp: candidate long table and log-prob per row.
    trk: Series row index -> tracklet id over observed rows. fixed: Series row index -> object_id of committed points (act as
    anchors inside tracklets). Returns (Series point -> object_id, Series point -> margin)."""
    t = lt[["pt", "snap_idx", "teammate", "object_id"]].copy(); t["lp"] = lp
    t["trk"] = trk.reindex(t.pt.to_numpy()).to_numpy()
    S = t.groupby(["trk", "object_id"]).lp.sum()
    npts = t.groupby("trk").pt.nunique()
    cnt = t.groupby(["trk", "object_id"]).size()
    # missing-candidate penalty: snapshots of the tracklet where the player was not a candidate
    S = S - miss_pen * (npts.reindex(S.index.get_level_values(0)).to_numpy() - cnt.to_numpy())
    if agg == "mean":   # per-point average over the tracklet (as the distance-mean baseline)
        S = S / npts.reindex(S.index.get_level_values(0)).to_numpy()
    anc = df.observed & (df.actor | df.keeper)
    ap = df[anc][["object_id"]].assign(trk=trk.reindex(df.index[anc]).to_numpy())
    if fixed is not None and len(fixed):
        ap = pd.concat([ap, pd.DataFrame({"object_id": fixed.astype(str).to_numpy(), "trk": trk.reindex(fixed.index).to_numpy()})])
    bon = ap.groupby(["trk", "object_id"]).size().mul(anchor_bonus)
    res, mg = {}, {}
    for (si, side), g in t.groupby(["snap_idx", "teammate"], sort=False):
        P_ = g.pt.unique(); C_ = g.object_id.unique()
        tk = trk.reindex(P_).to_numpy()
        idx = pd.MultiIndex.from_arrays([np.repeat(tk, len(C_)), np.tile(C_, len(P_))])
        sc = S.reindex(idx).to_numpy().reshape(len(P_), len(C_))
        sc = np.where(np.isnan(sc), -1e3, sc) + bon.reindex(idx).fillna(0).to_numpy().reshape(len(P_), len(C_))
        C = -sc
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            res[P_[i]] = C_[j]
            row = C[i]; mg[P_[i]] = float(np.delete(row, j).min() - row[j]) if len(row) > 1 else np.inf
    return pd.Series(res, dtype=object), pd.Series(mg)

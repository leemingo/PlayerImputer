"""Identity assignment for anonymous 360 points (past-season setting), evaluated on Phase 2 data whose 360 points carry true ids.

Setting: in every snapshot the visible points are anonymous except the anchors: the event actor (identity from the event) and a
point with the keeper flag (identity = that team's goalkeeper from the lineup). Non-anchor points must be assigned to players.
Rows of the Phase 2 players table are players; `observed` rows are the 360 points (true owner = that row's object_id).
"""
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment


MARGIN = {}   # row index of a point -> cost margin of its assignment (filled by assign / assign_tracklet; caller resets)


def _margin(row, j):
    """second-best cost in the point's row minus the chosen cost (inf if the row has a single candidate)"""
    if len(row) < 2:
        return np.inf
    o = np.delete(row, j)
    return float(o.min() - row[j])


def anchors(df):
    return df.observed & (df.actor | df.keeper)


def strict_prev_next(df):
    """Recompute has_prev/prev_dt/prev_x/prev_y and next_* from `observed`/`obs_*` with the Phase 2 rule: latest sighting strictly
    before t_s / earliest strictly after, same object and period, ties at one time -> lowest snap_idx; coordinates expressed in the
    current snapshot's attack-normalised frame (atk_flip = 180 degree rotation)."""
    d = df.sort_values(["object_id", "period", "t_s", "snap_idx"])
    s = np.where(d.atk_flip.to_numpy(), -1.0, 1.0)
    rx, ry = d.obs_x.to_numpy() * s, d.obs_y.to_numpy() * s
    out = {c: np.full(len(d), np.nan) for c in ("prev_dt", "prev_x", "prev_y", "next_dt", "next_x", "next_y")}
    hp, hn = np.zeros(len(d), bool), np.zeros(len(d), bool)
    key = (d.object_id.astype(str) + "|" + d.period.astype(str)).to_numpy()
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(d)]
    t_all, ob_all = d.t_s.to_numpy(), d.observed.to_numpy()
    for a, b in zip(starts[:-1], starts[1:]):
        t, ob = t_all[a:b], ob_all[a:b]
        if not ob.any():
            continue
        ot, ox, oy = t[ob], rx[a:b][ob], ry[a:b][ob]
        _, fi = np.unique(ot, return_index=True)
        ut, ux, uy = ot[fi], ox[fi], oy[fi]
        jp = np.searchsorted(ut, t, side="left") - 1; jn = np.searchsorted(ut, t, side="right")
        p_, n_ = jp >= 0, jn < len(ut)
        idx = np.arange(a, b)
        hp[idx[p_]] = True; out["prev_dt"][idx[p_]] = t[p_] - ut[jp[p_]]; out["prev_x"][idx[p_]] = ux[jp[p_]]; out["prev_y"][idx[p_]] = uy[jp[p_]]
        hn[idx[n_]] = True; out["next_dt"][idx[n_]] = ut[jn[n_]] - t[n_]; out["next_x"][idx[n_]] = ux[jn[n_]]; out["next_y"][idx[n_]] = uy[jn[n_]]
    d = d.copy()
    d["has_prev"], d["has_next"] = hp, hn
    d["prev_dt"] = np.where(hp, out["prev_dt"], -1.0).astype(np.float32); d["next_dt"] = np.where(hn, out["next_dt"], -1.0).astype(np.float32)
    for c in ("prev_x", "prev_y", "next_x", "next_y"):
        d[c] = (out[c] * s).astype(np.float32)
    return d.sort_values(["snap_idx", "object_id"]).reset_index(drop=True)


def build_input(df, owner_to_assigned=None):
    """Player rows as the model would see them after assignment. owner_to_assigned: Series indexed by the row index of a non-anchor
    observed row (true owner) -> assigned object_id (or NaN = left unassigned). None = anchors only."""
    d = df.copy()
    anc = anchors(d).to_numpy()
    obs_x, obs_y = d.obs_x.to_numpy().copy(), d.obs_y.to_numpy().copy()
    new_obs = anc.copy(); nx = np.where(anc, obs_x, np.nan); ny = np.where(anc, obs_y, np.nan)
    if owner_to_assigned is not None:
        a = owner_to_assigned.dropna()
        pos = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_arrays([d.snap_idx.to_numpy(), d.object_id.astype(str).to_numpy()]))
        src = a.index.to_numpy()
        tgt = pos.reindex(pd.MultiIndex.from_arrays([d.snap_idx.to_numpy()[src], a.astype(str).to_numpy()])).to_numpy()
        ok = ~np.isnan(tgt); src, tgt = src[ok], tgt[ok].astype(int)
        new_obs[tgt] = True; nx[tgt] = obs_x[src]; ny[tgt] = obs_y[src]
    d["observed"] = new_obs; d["obs_x"] = nx.astype(np.float32); d["obs_y"] = ny.astype(np.float32)
    return strict_prev_next(d)


def assign(df, pred, cost="dist"):
    """Hungarian assignment per (snapshot, team side) of non-anchor points to non-anchor players.
    df: true Phase 2 rows; pred: DataFrame with snap_idx, object_id, p_x, p_y (attack-normalised frame) for every row.
    Returns Series indexed by the row index of each non-anchor point -> assigned object_id."""
    d = df.merge(pred[["snap_idx", "object_id", "p_x", "p_y"]], on=["snap_idx", "object_id"], how="left", validate="one_to_one")
    d.index = df.index
    anc = anchors(d)
    res = {}
    for (si, side), g in d.groupby(["snap_idx", "teammate"], sort=False):
        pts = g[g.observed & ~anc[g.index]]
        cand = g[~anc[g.index]]
        if len(pts) == 0 or len(cand) == 0:
            continue
        C = np.hypot(pts.obs_x.to_numpy()[:, None] - cand.p_x.to_numpy()[None, :], pts.obs_y.to_numpy()[:, None] - cand.p_y.to_numpy()[None, :])
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            res[pts.index[i]] = cand.object_id.iloc[j]
            MARGIN[pts.index[i]] = _margin(C[i], j)
    return pd.Series(res, dtype=object)


def tracklets(df, max_dt=2.0, max_d=5.0):
    """Link the points of consecutive snapshots (same period, same side, in the static frame) with a Hungarian assignment on
    distance; keep a link only if the time gap <= max_dt and the distance <= max_d. Returns Series row index -> tracklet id (int),
    over all observed rows (anchors included: an anchor in a tracklet identifies the whole tracklet)."""
    o = df[df.observed].copy()
    s = np.where(o.atk_flip.to_numpy(), -1.0, 1.0)
    o["X"], o["Y"] = o.obs_x.to_numpy() * s, o.obs_y.to_numpy() * s
    o["side"] = o.is_home.astype(int)
    parent = {i: i for i in o.index}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    snaps = o.groupby("snap_idx")
    keys = sorted(snaps.groups.keys())
    meta = df.drop_duplicates("snap_idx").set_index("snap_idx")[["period", "t_s"]]
    for k1, k2 in zip(keys[:-1], keys[1:]):
        if meta.period[k1] != meta.period[k2] or meta.t_s[k2] - meta.t_s[k1] > max_dt:
            continue
        a, b = snaps.get_group(k1), snaps.get_group(k2)
        for side in (0, 1):
            A, B = a[a.side == side], b[b.side == side]
            if len(A) == 0 or len(B) == 0:
                continue
            C = np.hypot(A.X.to_numpy()[:, None] - B.X.to_numpy()[None, :], A.Y.to_numpy()[:, None] - B.Y.to_numpy()[None, :])
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] <= max_d:
                    parent[find(B.index[j])] = find(A.index[i])
    return pd.Series({i: find(i) for i in o.index})


def assign_tracklet(df, pred, trk, anchor_bonus=1e3):
    """Per-snapshot Hungarian as in assign(), but the cost of (point, player) is the mean distance between the player's predicted
    position and the tracklet's points over all snapshots of the point's tracklet. If the tracklet contains anchor points, the
    anchored identity costs -anchor_bonus per anchor point (identity propagates along the tracklet)."""
    d = df.merge(pred[["snap_idx", "object_id", "p_x", "p_y"]], on=["snap_idx", "object_id"], how="left", validate="one_to_one")
    d.index = df.index
    anc = anchors(d)
    pts = d[d.observed].copy(); pts["trk"] = trk.reindex(pts.index).to_numpy()
    # long table: every point x every same-side player of its snapshot (anchors included as candidates for cost aggregation)
    cand = d[["snap_idx", "teammate", "object_id", "p_x", "p_y"]].rename(columns={"object_id": "cand"})
    lt = pts[["snap_idx", "teammate", "obs_x", "obs_y", "trk"]].reset_index().rename(columns={"index": "pt"}).merge(cand, on=["snap_idx", "teammate"])
    lt["dist"] = np.hypot(lt.obs_x - lt.p_x, lt.obs_y - lt.p_y)
    agg = lt.groupby(["trk", "cand"]).dist.mean()
    # anchors inside tracklets
    ap = pts[anc[pts.index]]
    abon = ap.groupby(["trk", "object_id"]).size().mul(anchor_bonus)
    res = {}
    for (si, side), g in d.groupby(["snap_idx", "teammate"], sort=False):
        P_ = g[g.observed & ~anc[g.index]]
        cand_g = g[~anc[g.index]]
        if len(P_) == 0 or len(cand_g) == 0:
            continue
        tk = pts.trk.reindex(P_.index).to_numpy()
        idx = pd.MultiIndex.from_arrays([np.repeat(tk, len(cand_g)), np.tile(cand_g.object_id.to_numpy(), len(P_))])
        C = agg.reindex(idx).to_numpy().reshape(len(P_), len(cand_g))
        C = np.where(np.isnan(C), 1e3, C) - abon.reindex(idx).fillna(0).to_numpy().reshape(len(P_), len(cand_g))
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            res[P_.index[i]] = cand_g.object_id.iloc[j]
            MARGIN[P_.index[i]] = _margin(C[i], j)
    return pd.Series(res, dtype=object)


def tracklets_gap(df, max_dt=2.0, max_d=5.0, lookback=4, speed=7.0):
    """tracklets() plus gap closing: a point not linked to the previous snapshot may link to the end of a tracklet that ended in one
    of the previous `lookback` snapshots (same period, side), if gap <= max_dt and distance <= max_d + speed * (gap - 0.0)."""
    o = df[df.observed].copy()
    s = np.where(o.atk_flip.to_numpy(), -1.0, 1.0)
    o["X"], o["Y"] = o.obs_x.to_numpy() * s, o.obs_y.to_numpy() * s
    o["side"] = o.is_home.astype(int)
    meta = df.drop_duplicates("snap_idx").set_index("snap_idx")[["period", "t_s"]]
    keys = sorted(o.snap_idx.unique())
    groups = {k: g for k, g in o.groupby("snap_idx")}
    parent = {i: i for i in o.index}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    # open ends: per side, dict tracklet-root -> (last row index, t, period)
    ends = {0: {}, 1: {}}
    for k in keys:
        g = groups[k]; tk, pk = meta.t_s[k], meta.period[k]
        for side in (0, 1):
            B = g[g.side == side]
            if len(B) == 0:
                continue
            E = [(r, i, t) for r, (i, t, p) in ends[side].items() if p == pk and 0 <= tk - t <= max_dt]
            if E:
                A = o.loc[[i for _, i, _ in E]]; gaps = np.array([tk - t for _, _, t in E])
                C = np.hypot(A.X.to_numpy()[:, None] - B.X.to_numpy()[None, :], A.Y.to_numpy()[:, None] - B.Y.to_numpy()[None, :])
                lim = (max_d + speed * np.maximum(gaps - 1.0, 0))[:, None]
                Cm = np.where(C <= lim, C, 1e6)
                r, c = linear_sum_assignment(Cm)
                for i, j in zip(r, c):
                    if Cm[i, j] < 1e6:
                        parent[find(B.index[j])] = find(E[i][1])
            for idx in B.index:   # every point becomes the end of its tracklet
                root = find(idx)
                ends[side] = {r: v for r, v in ends[side].items() if find(r) != root}
                ends[side][root] = (idx, tk, pk)
        # drop stale ends
        for side in (0, 1):
            ends[side] = {r: v for r, v in ends[side].items() if v[2] == pk and tk - v[1] <= max_dt}
    return pd.Series({i: find(i) for i in o.index})

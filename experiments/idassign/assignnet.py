"""AssignNet: learned identity assignment for anonymous 360 points.

One sample = a window of W consecutive snapshots of one period. Tokens:
- point tokens: every visible 360 point in the window (static frame, time offset, team side, actor / keeper flags, ball position,
  rank of the point among its visible teammates). Anchor points (actor = event player, keeper flag = team goalkeeper) carry the
  embedding of their player, which is how identity enters the model.
- player tokens: every lineup player of the match (side, position, own-team heatmap summary of his event-actor locations, the last
  anchor before the window and the first one after it).
Blocks: point self-attention over the whole window (temporal + spatial), point->player and player->point cross-attention.
Head: score(point j, player i) = <Wp h_j, Wq g_i>; softmax over the candidate players of the point (same side, on the pitch at that
snapshot, not the anchor player of that snapshot). Loss: cross-entropy on non-anchor points (labels = true ids; for past seasons
the tracking-derived ids, optionally weighted by truth_margin).
Inference: sliding windows (stride W/2), per-point log-probabilities averaged over windows, per (snapshot, side) Hungarian.

usage:
  train:   assignnet.py train --data ROOT[,ROOT2] --splits train --out RUN [--valid_frac 0.08] [--epochs 30]
  predict: assignnet.py predict --data ROOT --splits valid --run RUN --out DIR [--comps 9,10]
"""
import os, sys, json, time, math, argparse, zlib
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L, W = 105.0, 68.0
NPOS = 26
NO_GK = False   # set from --no_gk (train and predict)


# ---------------------------------------------------------------- data
def load_match(path, min_margin=0.0):
    """Phase 2 player table -> compact arrays (points, players, roster). min_margin > 0: points whose tracking-derived truth
    margin (truth_<match>.parquet next to players/) is below it get loss weight 0 (they stay as input)."""
    d = pd.read_parquet(path, columns=["snap_idx", "period", "t_s", "object_id", "is_home", "pos_id", "teammate", "actor", "keeper",
                                       "observed", "obs_x", "obs_y", "atk_flip"])
    d["object_id"] = d.object_id.astype(str)
    players = sorted(d.object_id.unique()); pidx = {p: i for i, p in enumerate(players)}
    d["pi"] = d.object_id.map(pidx).astype(np.int32)
    snaps = d.drop_duplicates("snap_idx").sort_values("snap_idx")[["snap_idx", "period", "t_s", "atk_flip"]].reset_index(drop=True)
    sidx = {s: k for k, s in enumerate(snaps.snap_idx)}
    d["si"] = d.snap_idx.map(sidx).astype(np.int32)
    sgn = np.where(d.atk_flip.to_numpy(), -1.0, 1.0)
    d["X"], d["Y"] = d.obs_x.to_numpy() * sgn, d.obs_y.to_numpy() * sgn          # static frame
    o = d[d.observed].copy()
    # ball = actor point
    ball = o[o.actor].drop_duplicates("si").set_index("si")[["X", "Y"]]
    bx = ball.X.reindex(np.arange(len(snaps))).to_numpy(); by = ball.Y.reindex(np.arange(len(snaps))).to_numpy()
    g = o.groupby(["si", "is_home"])
    n = g.X.transform("size").to_numpy()
    xr = np.where(n > 1, (g.obs_x.rank(method="average").to_numpy() - 1) / np.maximum(n - 1, 1), 0.5)   # attack-normalised ranks
    yr = np.where(n > 1, (g.obs_y.rank(method="average").to_numpy() - 1) / np.maximum(n - 1, 1), 0.5)
    pts = dict(si=o.si.to_numpy(np.int32), X=o.X.to_numpy(np.float32), Y=o.Y.to_numpy(np.float32), home=o.is_home.to_numpy(bool),
               actor=o.actor.to_numpy(bool), keeper=o.keeper.to_numpy(bool), owner=o.pi.to_numpy(np.int32),
               xr=xr.astype(np.float32), yr=yr.astype(np.float32), n=n.astype(np.float32), row=o.index.to_numpy(np.int64),
               teammate=o.teammate.to_numpy(bool))
    pts["anchor"] = pts["actor"] | pts["keeper"]
    pts["w"] = np.ones(len(o), np.float32)
    tf = os.path.join(os.path.dirname(os.path.dirname(path)), "truth_" + os.path.basename(path))
    if min_margin > 0 and os.path.exists(tf):
        t = pd.read_parquet(tf, columns=["snap_idx", "object_id", "truth_margin"]); t["object_id"] = t.object_id.astype(str)
        mg = o[["snap_idx", "object_id"]].merge(t.drop_duplicates(["snap_idx", "object_id"]), on=["snap_idx", "object_id"], how="left").truth_margin.to_numpy()
        pts["w"] = np.where(np.nan_to_num(mg, nan=np.inf) >= min_margin, 1.0, 0.0).astype(np.float32)
    # players
    P = len(players)
    meta = d.drop_duplicates("pi").set_index("pi").sort_index()
    pos = d.groupby("pi").pos_id.agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else 0).reindex(range(P)).fillna(0).astype(int)
    a = o[o.actor]                                   # own-team frame = snapshot frame for the actor (actor team attacks +x)
    hs = a.groupby("pi").agg(mx=("obs_x", "mean"), my=("obs_y", "mean"), sx=("obs_x", "std"), sy=("obs_y", "std"), na=("obs_x", "size")).reindex(range(P))
    heat = np.c_[hs.mx.fillna(0) / 52.5, hs.my.fillna(0) / 34, hs.sx.fillna(15) / 30, hs.sy.fillna(15) / 30, np.log1p(hs.na.fillna(0)) / 5].astype(np.float32)
    roster = np.zeros((len(snaps), P), bool); roster[d.si.to_numpy(), d.pi.to_numpy()] = True
    # anchor times per player (snapshot index) for outside-window context
    anc = o[o.actor | o.keeper]
    anc_list = {i: (g_.si.to_numpy(), g_.X.to_numpy(), g_.Y.to_numpy()) for i, g_ in anc.groupby("pi")}
    return dict(players=players, home=meta.is_home.to_numpy(bool), pos=pos.to_numpy(np.int64).clip(0, NPOS - 1), heat=heat,
                roster=roster, snaps=snaps, t=snaps.t_s.to_numpy(np.float32), period=snaps.period.to_numpy(np.int8),
                bx=np.nan_to_num(bx).astype(np.float32), by=np.nan_to_num(by).astype(np.float32), pts=pts, anc=anc_list,
                margin=None)


def window(m, s0, Wn, rng=None, mask_anchor_id=0.0):
    """Tensors for snapshots [s0, s0+Wn) of one period."""
    s1 = s0 + Wn
    p = m["pts"]; sel = (p["si"] >= s0) & (p["si"] < s1)
    si = p["si"][sel]; tc = m["t"][(s0 + s1) // 2 if (s0 + s1) // 2 < len(m["t"]) else s0]
    trel = (m["t"][si] - tc) / 30.0
    bx, by = m["bx"][si], m["by"][si]
    feat = np.c_[p["X"][sel] / 52.5, p["Y"][sel] / 34, trel, np.sin(trel * 3), np.cos(trel * 3), p["home"][sel], p["actor"][sel],
                 p["keeper"][sel], bx / 52.5, by / 34, (p["X"][sel] - bx) / 52.5, (p["Y"][sel] - by) / 34, p["xr"][sel], p["yr"][sel],
                 p["n"][sel] / 11, p["teammate"][sel]].astype(np.float32)
    owner = p["owner"][sel].astype(np.int64); anchor = p["anchor"][sel].copy()
    if rng is not None and mask_anchor_id > 0:      # augmentation: drop some anchor identities
        anchor &= rng.random(len(anchor)) >= mask_anchor_id
    # candidates: same side, on the pitch at that snapshot, not the anchor player of that snapshot
    P = len(m["players"])
    cand = (m["home"][None, :] == p["home"][sel][:, None]) & m["roster"][si]
    if anchor.any():
        a_si, a_ow = si[anchor], owner[anchor]
        blocked = np.zeros((s1 - s0, P), bool); blocked[a_si - s0, a_ow] = True
        cand &= ~blocked[si - s0]
        cand[np.flatnonzero(anchor), owner[anchor]] = True
    if NO_GK:   # 360 flags every goalkeeper point: a point without the keeper flag is never a goalkeeper's
        cand &= ~((m["pos"][None, :] == 1) & ~p["keeper"][sel][:, None])
    # player context: last anchor before s0 and first after s1 (static frame, gap in s / 30), heat, side, position
    pc = np.zeros((P, 8), np.float32)
    for i, (asi, ax, ay) in m["anc"].items():
        k = np.searchsorted(asi, s0) - 1
        if k >= 0 and m["period"][asi[k]] == m["period"][s0]:
            pc[i, 0:4] = [1, ax[k] / 52.5, ay[k] / 34, min((m["t"][s0] - m["t"][asi[k]]) / 30, 10)]
        k = np.searchsorted(asi, s1)
        if k < len(asi) and m["period"][asi[k]] == m["period"][min(s1 - 1, len(m["t"]) - 1)]:
            pc[i, 4:8] = [1, ax[k] / 52.5, ay[k] / 34, min((m["t"][asi[k]] - m["t"][s1 - 1]) / 30, 10)]
    onp = m["roster"][s0:s1].any(0)
    pf = np.c_[m["home"], m["heat"], pc, onp].astype(np.float32)
    return dict(pf=pf, pos=m["pos"], feat=feat, owner=owner, anchor=anchor, cand=cand, rows=p["row"][sel], si=si, w=p["w"][sel])


def collate(ws, dev):
    B = len(ws); N = max(len(w["feat"]) for w in ws); P = max(len(w["pf"]) for w in ws)
    out = dict(feat=torch.zeros(B, N, ws[0]["feat"].shape[1]), pmask=torch.zeros(B, N, dtype=torch.bool),
               owner=torch.zeros(B, N, dtype=torch.long), anchor=torch.zeros(B, N, dtype=torch.bool),
               cand=torch.zeros(B, N, P, dtype=torch.bool), pf=torch.zeros(B, P, ws[0]["pf"].shape[1]),
               pos=torch.zeros(B, P, dtype=torch.long), plmask=torch.zeros(B, P, dtype=torch.bool), w=torch.ones(B, N))
    for b, w in enumerate(ws):
        n, p = len(w["feat"]), len(w["pf"])
        out["feat"][b, :n] = torch.from_numpy(w["feat"]); out["pmask"][b, :n] = True
        out["owner"][b, :n] = torch.from_numpy(w["owner"]); out["anchor"][b, :n] = torch.from_numpy(w["anchor"])
        out["cand"][b, :n, :p] = torch.from_numpy(w["cand"]); out["pf"][b, :p] = torch.from_numpy(w["pf"])
        out["pos"][b, :p] = torch.from_numpy(w["pos"]); out["plmask"][b, :p] = True
        out["w"][b, :n] = torch.from_numpy(w["w"])
    return {k: v.to(dev, non_blocking=True) for k, v in out.items()}


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.pp = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.px = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.xp = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.ll = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(6)])
        self.f1 = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.f2 = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))

    def forward(self, h, g, pm, lm):
        x = self.n[0](h); h = h + self.pp(x, x, x, key_padding_mask=~pm, need_weights=False)[0]
        x = self.n[1](h); y = self.n[2](g); h = h + self.px(x, y, y, key_padding_mask=~lm, need_weights=False)[0]
        y = self.n[3](g); x = self.n[1](h); g = g + self.xp(y, x, x, key_padding_mask=~pm, need_weights=False)[0]
        y = self.n[4](g); g = g + self.ll(y, y, y, key_padding_mask=~lm, need_weights=False)[0]
        h = h + self.f1(self.n[5](h)); g = g + self.f2(self.n[3](g))
        return h, g


class AssignNet(nn.Module):
    def __init__(self, fp, fpl, d=128, h=4, layers=4, drop=0.1):
        super().__init__()
        self.pe = nn.Sequential(nn.Linear(fp, d), nn.GELU(), nn.Linear(d, d))
        self.le = nn.Sequential(nn.Linear(fpl, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(NPOS, d)
        self.bind = nn.Linear(d, d)                  # player embedding added to anchor point tokens
        self.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(layers)])
        self.qp, self.ql = nn.Linear(d, d), nn.Linear(d, d)
        self.d = d

    def forward(self, b):
        g = self.le(b["pf"]) + self.pos(b["pos"])
        h = self.pe(b["feat"])
        own = torch.gather(g, 1, b["owner"].clamp(min=0).unsqueeze(-1).expand(-1, -1, self.d))
        h = h + self.bind(own) * b["anchor"].unsqueeze(-1).float()
        for blk in self.blocks:
            h, g = blk(h, g, b["pmask"], b["plmask"])
        s = torch.einsum("bnd,bpd->bnp", self.qp(h), self.ql(g)) / math.sqrt(self.d)
        return s.masked_fill(~b["cand"], -1e4)


def loss_fn(s, b):
    tgt = b["pmask"] & ~b["anchor"] & torch.gather(b["cand"], 2, b["owner"].unsqueeze(-1)).squeeze(-1)
    lp = F.log_softmax(s, -1)
    nll = -torch.gather(lp, 2, b["owner"].unsqueeze(-1)).squeeze(-1)
    acc = (s.argmax(-1) == b["owner"]).float()
    w = b["w"] * tgt
    return (nll * w).sum() / w.sum().clamp(min=1), (acc * tgt).sum() / tgt.sum().clamp(min=1)


# ---------------------------------------------------------------- train / predict
def match_list(roots, splits, comps=None, min_agree=0.0):
    """roots: Phase 2 roots, each optionally ROOT@split1+split2 to override `splits` for that root. min_agree > 0: drop matches whose
    tracking-derived truth agrees with the event actor on fewer than this share of actor points (out/upstream_stats.csv)."""
    out = []
    for r in roots:
        r, sps = (r.split("@", 1)[0], r.split("@", 1)[1].split("+")) if "@" in r else (r, splits)
        sp = pd.read_csv(os.path.join(r, "out", "splits.csv"))
        sp = sp[sp.split.isin(sps)]
        if comps:
            sp = sp[sp.competition.isin(comps)]
        uf = os.path.join(r, "out", "upstream_stats.csv")
        if min_agree > 0 and os.path.exists(uf):
            u = pd.read_csv(uf, index_col=0)
            bad = set(u.index[u.actor_truth_agree < min_agree].astype(int))
            print(f"{r}: drop {len(bad & set(sp.match_id.astype(int)))} matches with actor_truth_agree < {min_agree}", flush=True)
            sp = sp[~sp.match_id.astype(int).isin(bad)]
        out += [os.path.join(r, "out", "players", f"{int(m)}.parquet") for m in sp.match_id]
    return [f for f in out if os.path.exists(f)]


def period_starts(m, Wn, stride):
    st = []
    for per in np.unique(m["period"]):
        idx = np.flatnonzero(m["period"] == per); a, z = idx[0], idx[-1] + 1
        if z - a <= Wn:
            st.append((a, z - a)); continue
        s = list(range(a, z - Wn + 1, stride))
        if s[-1] != z - Wn:
            s.append(z - Wn)
        st += [(x, Wn) for x in s]
    return st


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    files = match_list(a.data.split(","), a.splits.split(","), [int(c) for c in a.comps.split(",")] if a.comps else None, a.min_agree)
    va = [f for f in files if zlib.crc32(os.path.basename(f).encode()) % 1000 < a.valid_frac * 1000]
    tr = [f for f in files if f not in va]
    if a.match_subset:
        tr = list(np.random.default_rng(1234).choice(tr, min(a.match_subset, len(tr)), replace=False))
    if a.max_matches:
        tr = tr[:a.max_matches]; va = va[:max(2, a.max_matches // 10)]
    t0 = time.time()
    TR = [load_match(f, a.min_margin) for f in tr]; VA = [load_match(f, a.min_margin) for f in va]
    print(f"loaded {len(TR)} train / {len(VA)} valid matches in {time.time() - t0:.0f}s on {dev}", flush=True)
    w0 = window(TR[0], 0, 8)
    net = AssignNet(w0["feat"].shape[1], w0["pf"].shape[1], a.d, a.heads, a.layers, a.drop).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * a.steps_per_epoch
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    vwin = [(m, s0, n) for m in VA for s0, n in period_starts(m, a.W, a.W)]
    best, log = -1, []
    for ep in range(a.epochs):
        net.train(); tl = ta = 0.0
        for it in range(a.steps_per_epoch):
            ws = []
            for _ in range(a.batch):
                m = TR[rng.integers(len(TR))]; per = rng.choice(np.unique(m["period"]))
                idx = np.flatnonzero(m["period"] == per)
                s0 = int(rng.integers(idx[0], max(idx[0] + 1, idx[-1] + 2 - a.W)))
                ws.append(window(m, s0, min(a.W, idx[-1] + 1 - s0), rng, a.mask_anchor))
            b = collate(ws, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s = net(b)
            loss, acc = loss_fn(s.float(), b)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tl += loss.item(); ta += acc.item()
        net.eval(); vl = va_ = vn = 0.0
        with torch.no_grad():
            for k in range(0, len(vwin), a.batch):
                b = collate([window(m, s0, n) for m, s0, n in vwin[k:k + a.batch]], dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    s = net(b)
                l_, ac_ = loss_fn(s.float(), b); nn_ = (b["pmask"] & ~b["anchor"]).sum().item()
                vl += l_.item() * nn_; va_ += ac_.item() * nn_; vn += nn_
        r = dict(epoch=ep, train_loss=tl / a.steps_per_epoch, train_acc=ta / a.steps_per_epoch, valid_loss=vl / max(vn, 1),
                 valid_point_acc=va_ / max(vn, 1), sec=round(time.time() - t0))
        log.append(r); print(json.dumps(r), flush=True); pd.DataFrame(log).to_csv(os.path.join(a.out, "log.csv"), index=False)
        if r["valid_point_acc"] > best:
            best = r["valid_point_acc"]; torch.save({"state": net.state_dict(), "fp": w0["feat"].shape[1], "fpl": w0["pf"].shape[1],
                                                     "args": vars(a), "epoch": ep}, os.path.join(a.out, "best.pt"))


def predict(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location="cpu", weights_only=False); ra = ck["args"]
    net = AssignNet(ck["fp"], ck["fpl"], ra["d"], ra["heads"], ra["layers"], 0.0).to(dev); net.load_state_dict(ck["state"]); net.eval()
    Wn = ra["W"]; os.makedirs(a.out, exist_ok=True)
    files = match_list(a.data.split(","), a.splits.split(","), [int(c) for c in a.comps.split(",")] if a.comps else None)
    if a.max_matches:
        files = files[:a.max_matches]
    summ = []
    for f in files:
        m = load_match(f); p = m["pts"]; npt = len(p["si"]); P = len(m["players"])
        acc_lp = np.zeros((npt, P), np.float64); cnt = np.zeros(npt)
        row_pos = {r: k for k, r in enumerate(p["row"])}
        wins = period_starts(m, Wn, Wn // 2)
        with torch.no_grad():
            for k in range(0, len(wins), a.batch):
                ws = [window(m, s0, n) for s0, n in wins[k:k + a.batch]]
                b = collate(ws, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    s = net(b)
                lp = F.log_softmax(s.float(), -1).cpu().numpy()
                for j, w in enumerate(ws):
                    idx = np.array([row_pos[r] for r in w["rows"]]); n = len(idx)
                    acc_lp[idx] += lp[j, :n, :P]; cnt[idx] += 1
        lpm = acc_lp / np.maximum(cnt, 1)[:, None]
        # per (snapshot, side) Hungarian over non-anchor points and their candidates
        asg = np.full(npt, -1); conf = np.zeros(npt)
        nonanc = ~p["anchor"]
        for (si, hm), grp in pd.DataFrame({"si": p["si"], "h": p["home"], "k": np.arange(npt)})[nonanc].groupby(["si", "h"]):
            ks = grp.k.to_numpy()
            cands = np.flatnonzero((m["home"] == hm) & m["roster"][si])
            anc_here = p["owner"][(p["si"] == si) & p["anchor"]]
            cands = np.setdiff1d(cands, anc_here)
            if NO_GK:
                cands = cands[m["pos"][cands] != 1]
            if len(cands) == 0:
                continue
            C = -lpm[np.ix_(ks, cands)]
            r_, c_ = linear_sum_assignment(C)
            asg[ks[r_]] = cands[c_]
            for i_, j_ in zip(r_, c_):
                row = C[i_]; conf[ks[i_]] = (np.delete(row, j_).min() - row[j_]) if len(row) > 1 else np.inf
        mid = int(os.path.basename(f).split(".")[0])
        ok = nonanc & (asg >= 0)
        acc = float((asg[nonanc] == p["owner"][nonanc]).mean())
        players = np.array(m["players"])
        out = pd.DataFrame({"assigned": np.where(asg >= 0, players[np.maximum(asg, 0)], None), "margin": conf}, index=p["row"])[nonanc]
        out.index.name = None
        out[["assigned"]].to_parquet(os.path.join(a.out, f"assign_nn_{mid}.parquet"))
        out[["margin"]].to_parquet(os.path.join(a.out, f"margin_nn_{mid}.parquet"))
        # per-point log-prob table for stacking: (row of point, object_id, lp)
        rr, cc = np.nonzero(np.isfinite(lpm) & (lpm > -50))
        pd.DataFrame({"pt": p["row"][rr], "object_id": players[cc], "nn_lp": lpm[rr, cc].astype(np.float32)}).to_parquet(os.path.join(a.out, f"lp_nn_{mid}.parquet"), index=False)
        summ.append(dict(match_id=mid, points=int(nonanc.sum()), acc=acc)); print(json.dumps(summ[-1]), flush=True)
    s = pd.DataFrame(summ); s.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    print("overall acc", float((s.acc * s.points).sum() / s.points.sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--data", required=True); ap.add_argument("--splits", default="train"); ap.add_argument("--comps", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--run", default="")
    ap.add_argument("--W", type=int, default=64); ap.add_argument("--d", type=int, default=128); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4); ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--steps_per_epoch", type=int, default=1000)
    ap.add_argument("--valid_frac", type=float, default=0.08); ap.add_argument("--mask_anchor", type=float, default=0.1)
    ap.add_argument("--max_matches", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_margin", type=float, default=0.0, help="past-season truth: drop points with truth_margin below this from the loss")
    ap.add_argument("--no_gk", action="store_true", help="goalkeepers are never candidates of non-keeper-flag points")
    ap.add_argument("--min_agree", type=float, default=0.0, help="train: drop matches with actor_truth_agree below this")
    ap.add_argument("--match_subset", type=int, default=0, help="train on a random subset of this many matches (fixed by seed)")
    a = ap.parse_args()
    NO_GK = a.no_gk
    train(a) if a.mode == "train" else predict(a)

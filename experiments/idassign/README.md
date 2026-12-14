# Identity assignment for anonymous 360 points (past seasons)

Past-season StatsBomb 360 freeze frames have player points without player ids. Only the event actor (from the event) and the
point with the keeper flag (the team's goalkeeper) are known ("anchors"). This experiment assigns ids to the other points so that
PlayerImputer can reconstruct all 22 players (positions, velocity, acceleration) for those seasons.

Evaluation question: how reliably can imputed snapshots with assigned ids be used for past leagues / seasons that only have
anonymous 360? Every method is compared with the deployment reference (real ids + model) and the anchors-only floor.

## Pipeline
1. **PlayerImputer first** (anchors only) → predicted positions of all players.
2. **Prior pipeline** (`priors.py`, `run_order.py`): cost terms per (point, candidate player) of the same team side
   - role prior (position id x in-possession linear model of position given the ball), team-shape role term (ball + visible-team
     centroid / extent) and x/y rank Gaussians, own-match heatmap (actor events), previous / next anchored sighting,
     PlayerImputer distance; combined by a conditional logit (2-fold cross-fit over matches);
   - tracklets (same-team points linked across snapshots, gap <= 3 s, <= 6 m), mean score over the tracklet, per (snapshot, side)
     Hungarian; iterate prediction <-> assignment (leave-target-out), 3 iterations.
   - `--no_gk`: goalkeepers are never candidates of points without the keeper flag (360 flags every goalkeeper point).
3. **AssignNet** (`assignnet.py`): learned pair scores. Window of 64 snapshots; point tokens (static-frame position, flags, time,
   ball, rank among visible teammates) and player tokens (position id, side, anchor context, heatmap); anchors bind a player to a
   point; blocks of point self-attention, point <-> player cross-attention and player self-attention; score = dot product masked to
   candidates; cross-entropy on non-anchor points. Inference: sliding windows, averaged log-probabilities, Hungarian.
   Training labels: real 360 ids, or ids derived from tracking (each 360 point matched to the nearest tracked player of its team at
   the time-aligned frame; ~96 % correct; `--min_margin` drops ambiguous points from the loss, `--min_agree` drops badly aligned
   matches). Roots can be given as `ROOT@train+valid` to choose splits per root.
4. **Stacking**: AssignNet -log p as one more cost term in step 2 (`run_order.py --nn_dir`).
5. **PlayerImputer with assigned ids** (`eval_assign.py`), optionally fine-tuned with id noise (`train_noise.py`: true-id and
   assigned-id copies of the train matches, labels unchanged).

`lib.py`: anchors, input building (`build_input`), tracklets and the baseline assignment; `run_iter.py`: the paper-style baseline
(frame / tracklet matching with PlayerImputer distances).

## Data
Phase 2 format (`out/players/<match>.parquet`, `out/snapshots/<match>.parquet`, `out/splits.csv`; see `imputer/phase2.py`).
For tracking-derived truth: `out/truth_<match>.parquet` (`snap_idx`, `object_id`, `truth_margin`) and `out/upstream_stats.csv`
(`actor_truth_agree`). Building these sets needs licensed event / 360 / tracking data and is not part of this repository.

## Usage (examples)
```
# AssignNet
python experiments/idassign/assignnet.py train --data "$PAST_BL@train+valid,$PAST_L3@train" --splits train --out RUN \
    --W 64 --epochs 30 --steps_per_epoch 1000 --batch 16 --min_margin 1.0 --min_agree 0.8 --no_gk
python experiments/idassign/assignnet.py predict --data $EVAL --comps 9,10 --splits valid --run RUN --out RUN/pred --no_gk
# priors + AssignNet stack (role / team models are fitted on --train_dir train matches)
python experiments/idassign/run_order.py --data_dir $EVAL --train_dir $TRAIN --run $PLAYERIMPUTER_RUN --out OUT --order pi_first \
    --feats role,role_t,heat,prev,noprev,next,nonext,pi_lin,nn --team --score raw --agg mean --iters 3 --nn_dir RUN/pred --no_gk
# downstream PlayerImputer check (oracle / anchors / assigned ids)
python experiments/idassign/eval_assign.py --data_dir $EVAL --run $PLAYERIMPUTER_RUN --out DOWN \
    --cond oracle=oracle --cond anchors=anchors --cond stack=OUT:assign_it3_pi_first_all_ --ref stack
# id-noise fine-tune
python experiments/idassign/train_noise.py --base_run $PLAYERIMPUTER_RUN --data_dir $TRAIN --assign RUN/pred_train/assign_nn_ --out NOISE
```

## Results so far (non-anchor id accuracy; single seed)
| method | 26/27 BL1/BL2 (ids removed) | past BL1/BL2 25/26 | past 3. Liga | UCL/UEL 25/26 |
|---|---|---|---|---|
| paper-style frame matching | 55.9 % | – | – | – |
| + tracklets, iterated | 66.2 % | 65.3 % | – | – |
| + priors / team shape | 71.7 % | 70.6 % | – | – |
| AssignNet (1.8k past matches) + priors | 81.1 % | 80.4 % | 74.8 % | 83.8 % |
| AssignNet (3.0k, + 3. Liga / UEFA) + priors | 81.5 % | 80.5 % | 75.0 % | 84.0 % |

The most confident half of the points is 92-97 % correct. With these ids, player-match aggregates (mean speed, average
position) and team / pressure metrics close 80-95 % of the gap between anchors only and real ids.

## Final configuration (2026-12-10)
Used for the past-season generation and as the baseline of every further experiment. Of the 5,251 past Big-5 matches
(2023/24-2025/26), 1,826 (Premier League 2023/24-2025/26, La Liga 2023/24, Ligue 1 2023/24) were first generated with the
previous imputer (`v1-phase5-B`) and regenerated with this configuration in production on 2026-12-14; since then every past
Big-5 match uses it:
1. **AssignNet alone** (`assignnet.py predict --no_gk`, model trained on ~3.0k tracking-labelled matches); the priors stack
   (`run_order.py`) adds only 0.2-0.7 pt and is not used at generation time.
2. **Id confidence**: isotonic calibration of the Hungarian margin (fitted on the 26/27 proxy set and UCL/UEL); points with
   confidence >= 0.9 (about half) are 96-97 % correct.
3. **PlayerImputer fine-tuned with id noise** (`train_noise.py`, default mix of true-id and assigned-id copies, 15 epochs, lr 5e-5),
   then the deployed Kalman/RTS smoothing.

Id-noise fine-tune vs the deployed model and vs a matched control (`train_noise.py --control`: same samples and steps, true ids
only); hidden players, median position error with assigned ids, Kalman:

| set | deployed | control | id noise |
|---|---|---|---|
| 26/27 BL1/BL2 (ids removed) | 3.29 m | 3.27 m | 3.22 m |
| past BL1/BL2 25/26 | 3.49 m | 3.45 m | 3.39 m |
| past 3. Liga | 4.14 m | 4.14 m | 4.05 m |
| UCL/UEL 25/26 | 3.45 m | 3.39 m | 3.33 m |

The gain over the control (1.5-2 %) comes from the id noise, not from the extra training; hidden-player acceleration correlation
rises by about 0.03 and there is no loss with real ids. Not adopted: a two-pass re-assignment against the first imputation
(+0.6 pt id accuracy for twice the imputation cost) and position-disagreement signals (no gain over the calibrated confidence).

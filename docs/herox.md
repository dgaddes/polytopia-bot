# heroX: plan token, value token and WDL critic on Plato

heroX extends Plato (`transformer-v3-p2-h4`, 6×128) with three things:

- a **plan (macro) token** that chooses one of 16 strategies per turn and conditions every action that turn;
- a **value token** with win/draw/loss, score-margin, turns-remaining and ownership heads, read from the
  player's own view (usable at play time, unlike the privileged critic);
- a **WDL privileged critic**, replacing the scalar critic output.

Code: [`src/polytopia_bot/rl/herox.py`](../src/polytopia_bot/rl/herox.py). Tests:
[`tests/test_herox.py`](../tests/test_herox.py). Conversion: [`scripts/herox.py`](../scripts/herox.py).

## Architecture

```
board [14,14,151] + global [525]
  conv stem + 4 residual conv blocks                 (Plato, unchanged)
  2×2 patches → 49 tokens; + GLOBAL                  (Plato, unchanged)
  + PLAN, VALUE tokens                               → 52 tokens
  FiLM(e_z): x ← x·(1+γ) + β on every token          (zero-initialized)
  6 transformer blocks                               (Plato's weights; readout mask, below)
  ├─ GLOBAL, tiles → head FiLM(e_z) → family / source / target heads
  │                  (Plato's heads; family logits + family_bias[z]; target query + gate·e_z)
  ├─ PLAN  → LayerNorm → Linear 128→16               macro logits
  ├─ VALUE → WDL (LN → 128→128 → SiLU → 128→3), score margin (21 buckets), turns remaining (20 buckets)
  ├─ VALUE → belief (LN → 128→256 → SiLU): opponent tech (128 yes/no, 41 real ids) and economy
  │          (stars, income, cities, total city level, units: 16 buckets each)
  └─ tiles → ownership (tanh per tile)
privileged critic: Plato's branch on the 50 public tokens + opponent view → 3 WDL logits (training only)
```

**Head-side plan conditioning.** `head_film` (128→256, zero-initialized) scales and shifts `g` and `tiles` before
the action heads only, and `family_bias` (16×17, zero) shifts the family logits per plan. The value and ownership heads
read the unmodulated outputs. Stage B trains these instead of input FiLM (below).

**Readout mask.** PLAN and VALUE attend to all 52 tokens, but Plato's 50 tokens cannot attend to them: those
keys get a −1e9 attention bias. This is a deliberate change from full attention, so the new tokens can never alter
what Plato's tokens compute. The plan reaches the policy only through FiLM and the gated target-query term.

**Exact start from Plato.** FiLM and `plan_query_gate` start at zero, so `from_plato` gives a network that chooses
Plato's moves with Plato's probabilities for every plan (tested on the released weights to 1e-4; softmax sums over
52 instead of 50 keys round slightly differently). `plan_embedding` starts small and random: if it were zero too,
FiLM and the embedding would block each other's gradients.

**Choosing a plan.** At the first action of a turn, `choose_plan` reads the macro head from a pass conditioned on
the previous plan (0 at game start) and samples the new plan; `act` then uses it for every action of the turn.

**Critic conversion.** Plato's scalar output v becomes logits (win, draw, loss) = (v, −4, −v), so
p(win) − p(loss) ≈ tanh(v). It needs a short warm-up against real outcomes.

## Parameters (14×14, width 128)

| Part | Parameters |
|---|---|
| Plato policy (unchanged) | 3,212,922 |
| PLAN + VALUE tokens | 256 |
| Plan embedding (16×128) + FiLM (128→256) + query gate | 37,121 |
| Head FiLM (128→256) + family bias (16×17) | 33,296 |
| Macro head | 2,320 |
| WDL head | 17,155 |
| Score-margin + turns-remaining + ownership heads | 21,930 |
| Belief heads (opponent tech + economy) | 86,736 |
| **heroX policy** | **3,409,688** |
| WDL critic (training only) | 401,063 |

**Belief heads.** Auxiliary targets for the scoring copy: the opponent's hidden state, labelled from the true state
during collection (`players.tech`, `players.stars`, engine income, `cities.owner/level`, `units.owner`), predicted
from the mover's own view through the VALUE token, so they shape the representation the WDL head reads. They are
also a learned replacement for `belief.py`'s rules (enemy tech = own tech; enemy stars = own stars − own income),
which the collection labels as baselines. Older checkpoints load with these heads freshly initialized.

## Losses available now

`herox.head_loss` trains the new heads with supervised targets:

| Term | Target |
|---|---|
| `wdl` | cross-entropy to the game outcome; a game reaching the round cap is a **draw** here (PPO still scores it −1 for both) |
| `distill` | KL from the critic's WDL (stop-gradient) to the value token's |
| `critic` | the critic's cross-entropy to the outcome |
| `score`, `turns` | cross-entropy to the final score-margin bucket (1,000 points each, ±10,000) and turns-remaining bucket (10 turns each) |
| `ownership` | mean squared error to the final owner of each tile (+1 own, 0 none, −1 opponent) |
| `macro` | cross-entropy to a plan label (e.g. clustered next-turns statistics); rows with label −1 are skipped |
| `tech`, `economy` | opponent tech: binary cross-entropy over the real tech ids; economy: mean cross-entropy over the five bucketed targets (rows without labels are masked) |

For step 1 of the plan (frozen trunk), differentiate with respect to `params['heads']` only. A test checks that
this leaves Plato's weights bit-identical.

## Frozen-trunk training (stages A and B, 2026-11-26)

Data: Plato self-play through heroX on CPU (`experiments/herox_smoke.py collect`): positions sampled per decision,
the first decision of every turn always kept, and a summary of every turn (action count per family, move advance
toward the opponent's territory). Validation is always on held-out games.

**Stage A: value heads only** (`herox_smoke.py train --stage value`; FiLM, plan embedding, gate, macro and Plato
bit-identical afterwards, so the policy is still exactly Plato's). 1,000 games (228,794 positions), 3,000 steps × 64,
CPU 8 min:

| Validation (200 games) | Before | After |
|---|---|---|
| WDL cross-entropy (outcome-frequency baseline 0.962) | 1.102 | **0.200** |
| WDL accuracy | 6% | **91.7%** |
| Critic WDL cross-entropy | 0.766 | 0.218 |
| Score / turns cross-entropy | 3.04 / 3.00 | 1.49 / 1.17 |
| Ownership MSE | 0.625 | 0.426 |

**Stage B: hindsight plans** (`experiments/herox_plans.py`). New 1,000 games (75,042 turns); k-means on the turn
summaries gives 16 recognizable modes: openings (plans 1, 12), economy (2, 8, 13: forest, harvest, research), large
offensives (3, 5, 9), holding/passive turns (4, 6, 7, 14), and the stalemate shuffle of capped games (15, round 94).
Then `herox.plan_loss` (-log π(a | s, label) plus macro cross-entropy), 3,000 steps × (64 rows + 64 turn starts),
lr 1e-3, CPU 7 min.

| Validation (200 games) | Before | After |
|---|---|---|
| NLL per action under the turn's label (Plato: 2.373) | 2.373 | 2.375 |
| NLL under a wrong label | 2.373 | **2.409** |
| NLL of the macro-weighted mixture over plans (same rows: label 2.378) | 2.377 | 2.379 |
| Macro cross-entropy (label-frequency baseline 2.532) | 2.773 | **1.013** |
| Macro accuracy | 4% | **65%** |
| Value WDL cross-entropy | 0.259 | **0.259** (unchanged, by construction) |

Readings:

- **Faithful.** Sampling the plan from the macro head reproduces Plato (+0.003 nats per action).
- **The macro head works**: it predicts the mode of the coming turn from its first position, 65% of the time.
- **Plans steer behaviour only weakly.** A wrong plan costs 0.034 nats per action. Forcing a plan moves the family
  distribution by 1–13% (total variation) on the same positions: the holding plan 4 halves attacks (0.134 → 0.067)
  and adds moves, plans 1, 6 and 7 move it 9–10%, while the offensive and economy plans stay within 2–4% of Plato.
  The labels are mostly predictable from the position, which Plato already sees, so imitating Plato's own play can
  only teach the plans the little that the position does not decide.
- **Input FiLM was the wrong lever.** The first stage-B run trained input FiLM (before the six frozen pre-norm
  blocks): γ reached 0.5 but the family distribution moved 0.6% (TV), and value cross-entropy rose 0.259 → 0.304
  because FiLM changes every token. That run is why stage B trains the head-side parameters (`HEAD_SIDE_PLAN_HEADS`).

To make plans matter, they need a signal tied to outcomes (plan-level search with the value token, or PPO on the
plan parameters), or more diverse behaviour to imitate (several Plato snapshots, temperatures, multi-turn labels).

## Search scored by the value token (2026-11-27)

Plato's policy has no value head (`network.trunk` returns 0 for transformer-v3), so `TurnSearcher` on Plato alone
scores every lane 0 and keeps the greedy turn, except for lanes that end the game. With `value_params` = a heroX
checkpoint, `search._value` scores lanes with the value token's p(win) − p(loss) instead.

`experiments/herox_search.py`: Plato + plain d=1 search (16 lanes, temperature 1, one opponent reply at temperature 1,
scored at the searcher's next decision by stage A's value token) against raw greedy Plato, 100 maps (seeds
6,000,000+) × both seats, the same games for both arms. Raw Plato vs itself is exactly 0.5 on these pairs.

| Arm | W–L–D | Score | Elo vs raw Plato | s per searched turn (7 games on 14 cores) |
|---|---|---|---|---|
| leak-free (`determinize=True`) | 120–78–2 | 0.605 [0.562, 0.650] | **+74 [+44, +108]** | 4.9 |
| leaky (true state: perfect belief) | 117–81–2 | 0.590 [0.537, 0.640] | +63 [+26, +100] | 3.6 |
| **leaky − leak-free (paired by map)** | | | **−11 [−56, +35]** | |

- The frozen-trunk value token makes search work on Plato: +74 Elo, in the range of the older bots (+56 to +104).
- **A perfect belief adds nothing measurable here.** The older bots lost 58–148 Elo to the crude sampler (most of it
  with robust search, which averages 64 replies, and on classic maps); for Plato with plain d=1 the gap is −11, with
  a CI excluding a gain above +35. A learned belief network is not worth building for this search; recheck if robust
  search becomes the default (its gain depended most on real replies).

### A scoring copy with the last two blocks unfrozen

Search uses Plato for the candidate turns and the heroX checkpoint only to score them, so the scorer's trunk can be
fine-tuned for value without touching the policy search samples from. `herox_smoke.py train --unfreeze-blocks 2`
trains the last 2 of 6 transformer blocks and the final norm with the value heads and critic (the saved checkpoint
is marked `scoring_only`: its policy is no longer Plato's). From stage A, on both datasets (2,000 games, 435,214
positions), 8,000 steps × 64, lr 1e-4, validation every 1,000 steps on 4,096 positions of 400 held-out games
(best kept: the last), CPU ~35 min:

| Validation | Stage A | Unfrozen 2 blocks |
|---|---|---|
| WDL cross-entropy | 0.2153 | **0.2059** |
| WDL accuracy | 90.8% | 91.4% |
| Ownership MSE / score CE / turns CE | 0.432 / 1.547 / 1.215 | 0.362 / 1.483 / 1.096 |

Search with it, same 100 maps × both seats as above (`--herox runs/herox/scorer-u2.npz`):

| Scorer | W–L–D | Elo vs raw Plato | s per searched turn |
|---|---|---|---|
| stage A | 120–78–2 | +74 [+44, +108] | 4.9 |
| **unfrozen 2 blocks** | 128–69–3 | **+106 [+69, +145]** | 5.5 |
| **difference (paired by map)** | better on 20 games, worse on 11 | **+32 [−9, +70]** (positive in 93% of resamples) | |

A 4% lower WDL cross-entropy is worth about +30 Elo in search: the scorer's quality is the lever, not the belief.
Not significant at 100 maps; more data and more unfrozen blocks are the next steps.

### Four blocks, 7,000 games and belief heads (2026-11-27)

`belief5000`: 5,000 more Plato self-play games (seeds 4,000,000+, 1 decision in 25 kept, opponent-state labels),
plus the earlier 2,000 games at half their rows: 574,247 positions. From the 2-block scorer, the last 4 blocks, the
final norm, the value, belief and critic heads trained 16,000 steps × 64 (lr 1e-4), best of 8 validations kept
(step 12,000). Validation: 4,096 positions of 1,400 held-out games.

| Belief head (held-out) | heroX | belief.py rule | most common bucket |
|---|---|---|---|
| opponent tech (per tech) | **97.3%** | 91.9% (own tech) | 91.5% |
| stars (5-star buckets) | **66.8%** | 57.2% (own stars − own income) | 63.3% |
| income (2-star buckets) | **35.3%** | 13.7% (own income) | 9.5% |
| cities | **58.2%** | — | 18.7% |
| total city level (3-level buckets) | **56.4%** | — | 12.4% |
| units (2-unit buckets) | **49.9%** | — | 9.4% |

WDL cross-entropy on this held-out set: 0.219 at the start (the 2-block scorer), 0.210 after.

Search, same 100 maps × both seats:

| Scorer | W–L–D | Elo vs raw Plato |
|---|---|---|
| stage A | 120–78–2 | +74 [+44, +108] |
| 2 blocks (2,000 games) | 128–69–3 | +106 [+69, +145] |
| 4 blocks + belief (7,000 games) | 118–80–2 | +67 [+28, +106] |

Paired by map: 4 blocks + belief − 2 blocks = **−39 [−79, −2]** (worse on 22 games, better on 10); − stage A =
−7 [−51, +36].

- The belief heads work as predictors: they beat every rule `belief.py` uses, by 3× fewer tech errors and 3–5× the
  frequency baseline on the economy targets.
- **But the scorer got worse for search, while its outcome cross-entropy got better** (0.219 → 0.210 on the same
  held-out positions). Predicting the final result of a game from a position is not the same as ranking 16
  candidate turns from one position: the outcome loss rewards features that say who is ahead (economy, cities),
  which barely differ between candidate turns. The offline WDL metric does not predict search strength.
- Two changes were made at once (4 blocks + 3.5× data, and the belief losses), so which one hurt is not known; and
  the 2-block scorer's +106 is the best of three arms on the same maps, so part of its lead may be luck.

### Re-test of the 2-block scorer on fresh maps

Same search, 100 new maps (seeds 6,100,000+) × both seats: 114–81–5, **+58 [+26, +94]** Elo vs raw Plato
(5.0 s per searched turn). Pooled with the original 100 maps: **+81 [+58, +108]** over 200 maps.

So the 2-block scorer's +106 on the first maps was partly luck (it was the best of three arms on those maps), and
its "+32 over stage A" is not supported. Every scorer so far (stage A +74, 2 blocks +58 to +106, 4 blocks + belief
+67) is consistent with the same gain, about +60 to +80 Elo for leak-free d=1 search on Plato. A 100-map arm resolves
differences of about ±40 Elo, so smaller scorer improvements need either several hundred maps per arm or a cheaper
offline measure that tracks search strength (ranking recorded candidate turns), which the outcome cross-entropy does
not.

### Offline ranking test (`experiments/herox_rank.py`)

Rebuilds search's decision once, with ground truth, so a scorer is measured in minutes instead of 1.6 h of games:
300 start-of-turn roots from Plato self-play (rounds 1–35), 16 candidate turns each (lane 0 Plato's greedy turn, the
rest sampled at temperature 1, as search), 6 rollouts per candidate (Plato at temperature 1 for both sides, 3 of the
searcher's turns). Rollout 0's position at the searcher's next decision is what each scorer scores (what search
sees); rollouts 1–5 give the ground truth: the outcome, or Plato's privileged critic (both views, never trained here)
at the horizon. 28,800 rollouts, 42 min on CPU, built once (`runs/herox/rank-gt.npz`).

Gain = ground truth of the scorer's pick − ground truth of the greedy turn, per searched turn (critic units):

| Scorer | Gain | Pair accuracy (truths differ > 0.05) |
|---|---|---|
| stage A | +0.011 [−0.001, +0.023] | 0.606 |
| 2 blocks | +0.009 [−0.002, +0.019] | 0.607 |
| 4 blocks + belief | +0.003 [−0.009, +0.014] | 0.606 |
| untrained heads (`init.npz`) | −0.026 [−0.043, −0.010] | 0.465 |
| random candidate | −0.009 | |
| best in hindsight (upper bound, inflated by ground-truth noise) | +0.080 | 1.0 |

- The test separates trained from untrained scorers (+0.03 [+0.01, +0.05] paired) and orders the trained ones as the
  games did (4 blocks + belief last; stage A ≈ 2 blocks).
- Every trained scorer orders clearly different candidates correctly only 61% of the time, and the three are equal
  on that despite 1,000 → 7,000 games and 0 → 4 trained blocks: outcome training does not improve ranking.
- Plato is nearly deterministic in the opening: in rounds 1–10 about half of 16 sampled turns equal its greedy turn;
  from round 11 on all 16 differ.
- Caveat: the ground truth is Plato's critic 3 turns ahead; a scorer trained toward that critic would be graded on
  its own target, so such a scorer still needs a games check.

### Belief heads on the frozen stage A scorer

Stage A stays the scorer (best or equal on games and on the ranking test, and its trunk is exactly Plato's, so one
forward pass can serve both the policy and the score). `herox_smoke.py train --stage belief` trains only the four
belief heads on it: 5,000 labelled games (`belief5000`), 8,000 steps × 64, lr 1e-3, 20 min CPU; kept by validation
tech + economy cross-entropy. Plato, the value heads and the critic are bit-identical to stage A (validation WDL 0.2145
before and after; the ranking test picks the same candidate on all 300 roots).
`runs/herox/stageA-belief.npz`.

| Held-out (1,000 games) | frozen stage A + belief | 4 blocks + belief | belief.py rule | most common bucket |
|---|---|---|---|---|
| opponent tech (per tech) | **97.3%** | 97.3% | 91.8% | 91.5% |
| stars | **69.2%** | 66.8% | 57.3% | 66.5% |
| income | 31.9% | 35.3% | 13.0% | 9.3% |
| cities | 51.0% | 58.2% | — | 15.7% |
| total city level | 51.7% | 56.4% | — | 13.9% |
| units | 45.4% | 49.9% | — | 9.3% |

The frozen trunk already carries the tech and stars information; unfreezing 4 blocks bought 4–7 points on the
counts (cities, levels, units) at the cost of a worse scorer. Next: sample the opponent's tech, stars and units in
`belief.py` from these heads instead of its rules; expected to be worth little on today's single-tribe 14×14 games
(the leaky test), but it is the part that should matter with tribes and bigger maps.

### Averaged rollouts and a pull toward Plato (offline, `herox_rank.py pick`)

Ideas from Ataraxos (Stratego): average the value over several rollouts per candidate, and regularize the pick
toward the policy. Tested on `rank-gt.npz` with no new games: picks use rollouts 0–3, grading uses rollouts 4–5
only (critic units, vs the greedy turn on the same rollouts); τ and margins chosen on half the roots and reported on
the other half.

| Pick | Gain | vs current search (paired) |
|---|---|---|
| current: Stage A scorer, 1 rollout, argmax | +0.0155 [+0.0012, +0.0303] | — |
| Stage A scorer, mean of 4 rollouts, argmax | +0.0225 [+0.0069, +0.0389] | +0.0070 [−0.0040, +0.0186] |
| critic 3 turns ahead, mean of 3 rollouts (upper bound) | +0.0326 [+0.0179, +0.0485] | +0.0171 [+0.0038, +0.0318] |
| softmax(score / τ) over the 16 candidates, τ tuned | +0.0141 (1 rollout), +0.0210 (4) | −0.0014, +0.0055 |
| override greedy only past a margin, tuned | +0.0131 (1), +0.0159 (4) | −0.0024, +0.0004 |
| Plato's own sampled turn (τ → ∞) | −0.0073 | |

- **Averaging rollouts helps in the right direction** (+45% gain with 4 rollouts, not significant); with a better
  evaluator (the privileged critic) averaging 3 rollouts doubles the gain, significantly. Score noise is a large
  part of what limits search.
- **Pulling toward Plato does not help here.** The best τ is the smallest tried (the argmax); every larger τ is
  worse, and τ → ∞ (Plato's sampled turn) is worse than greedy. The paper's failure mode, search exploiting the
  network's quirks, comes from searching far beyond the policy; our candidates are already Plato's own samples.

**Cost** (`TurnSearcher(replies=64, halving=False)`: 16 candidates × 4 replies each, evenly; one process, leak-free,
Stage A scorer): 2.1 s per searched turn vs 1.4 s for plain d=1.

### Scorer improvements: critic targets, and Plato's critic on sampled worlds

- **Value heads distilled from the privileged critic** (frozen trunk, outcome loss weight 0.1, critic KL 1,
  6,000 steps): ranking gain +0.008 vs stage A's +0.011 (paired +0.003 [−0.003, +0.011]); the heads barely moved
  toward the teacher, and that critic was no better at outcomes than the value head (CE 0.231 vs 0.223). Every
  scorer trained so far ranks clearly different candidates correctly about 61% of the time.
- Stage A's ranking is worst in balanced positions (pair accuracy 0.578 where |score| < 0.5; 55% of the informative
  pairs). Half of all roots are already decided (|score| > 0.95), where candidates barely differ in truth either.
- **Plato's own privileged critic as the scorer, on the sampled worlds of leak-free search** (`--privileged
  weights/plato/final-critic.npz`; it reads both seats' views of each lane, where the other view is the sampler's
  guess, so nothing leaks; `search_arena` refuses it without `determinize`). Same 100 maps × both seats:
  126–71–3, **+98 [+61, +135]** Elo vs raw Plato, 6.4 s per searched turn. Paired: +24 [−19, +69] over stage A
  (better on 26 games, worse on 19), −8 [−54, +37] vs the 2-block scorer, +31 [−13, +77] vs 4 blocks + belief.
  Not significant; with the 2-block scorer's +106 falling to +58 on fresh maps, these maps flatter strong arms.
- **Plato's critic + 4 averaged replies per candidate** (`--replies 64 --no-halving`: 16 candidates × 4 opponent
  replies, scores averaged), on 100 fresh maps (seed base 6,200,000) × both seats: 137–62 (1 truncation),
  **+137 [+98, +179]** Elo vs raw Plato, 13.4 s per searched turn, overrides 78%. The best result so far, and on
  fresh maps. Not paired with any other arm (different maps); against the 2-block scorer's +58 [+26, +94] on its own
  fresh maps the gap is about +79, roughly ±55, so averaging very likely helps, consistent with the offline test.
- **2-block scorer + 4 averaged replies**, same fresh maps (stopped at 52 games: the paired gap to the critic was
  near zero and 200 games would only resolve about ±50 Elo): 0.712, **+157 [+89, +243]** vs raw Plato. Paired vs
  the critic run on the same 52 games: 0.712 vs 0.721, −0.01 [−0.15, +0.14] in score; 15 games differed. With
  averaging, the trained scorer and Plato's critic score alike.
- **8 candidates × 8 replies** (2-block scorer, `--lanes 8 --replies 64 --no-halving`, same 64 replies per turn),
  same fresh maps (stopped at 140 games): 0.608, about **+76** vs raw Plato, 7–8 s per searched turn. Paired vs the
  critic's 16 × 4 on the same 139 games: −0.094 [−0.162, −0.021] in score (about −65 Elo, significant); vs the
  2-block 16 × 4 on its 52 games: −0.048 [−0.147, +0.049]. At a fixed budget, 16 candidates × 4 replies beats 8 × 8:
  candidate breadth matters, and 4 replies already removes most of the score noise.
- **Plato's critic, 16 candidates × 8 replies** (`--replies 128 --no-halving`, twice the 16 × 4 budget), same fresh
  maps × both seats, 200 games: 146–51–3, **+179 [+129, +238]** Elo vs raw Plato, about 20–35 s per searched turn.
  Paired vs the critic's 16 × 4 on the same 200 games (+137 there): +0.050 [+0.003, +0.098] in score (about +35
  Elo), just significant. More replies still help once breadth is held at 16; the best result so far, at twice the
  compute.

## Not built yet

- **PPO integration** (`rl/ppo.py`, `rl/gpu_resident.py`): the macro head's per-turn advantage, the plan stored
  with each row, and the WDL critic's scalar value for GAE.
- **Plan pseudo-rewards**; multi-turn plan labels.
- **Test-time search** over plans and sampled worlds using `act`'s `value` output.
- Studio and arena support for heroX checkpoints.

## Usage

```bash
.venv/bin/python scripts/herox.py convert --out runs/herox/init.npz   # from weights/plato/final*.npz
.venv/bin/python scripts/herox.py info runs/herox/init.npz
.venv/bin/python -m pytest tests/test_herox.py

# stage A, then stage B
.venv/bin/python experiments/herox_smoke.py collect --init runs/herox/init.npz --games 1000 --lanes 32 --keep 0.125 \
    --out runs/herox/k1000.npz
.venv/bin/python experiments/herox_smoke.py train --stage value --init runs/herox/init.npz --data runs/herox/k1000.npz \
    --steps 3000 --batch 64 --val-rows 4096 --out runs/herox/stageA.npz
.venv/bin/python experiments/herox_smoke.py collect --init runs/herox/init.npz --games 1000 --lanes 32 --keep 0.08 \
    --seed-base 2000000 --out runs/herox/plans1000.npz
.venv/bin/python experiments/herox_plans.py label --data runs/herox/plans1000.npz
.venv/bin/python experiments/herox_plans.py train --init runs/herox/stageA.npz --data runs/herox/plans1000.npz \
    --steps 3000 --lr 1e-3 --out runs/herox/stageB.npz

# play against Plato + averaged search in studio (16 candidates x 4 replies, scored by weights/plato/final-critic.npz;
# about 0.5-5 s per searched turn on 12 cores). --search-scorer runs/herox/scorer-u2.npz uses the 2-block scorer.
.venv/bin/python -m polytopia_bot.studio.server --search
```

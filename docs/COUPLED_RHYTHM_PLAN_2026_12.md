# Coupled rhythm estimators: the plan (2026-12-02)

**Owner direction (2026-12-02):** we over-estimate how reliable tempo, phase and pattern detection are. These estimators should assist and correct each other; none is independent. The chip should track reliability and repetition itself, something like `repS`: the more times a pattern has repeated recently, the more likely it is to happen again. New signals live beside the proven mechanisms, reported only, until they are shown to be reliable. Only then may they influence the pattern bias or anything else, and the owner decides each such step.

**Inputs:**
- `RHYTHM_ESTIMATOR_MAP_2026_12.md`: every estimator, edge and confidence today.
- `COUPLED_RHYTHM_LITERATURE_2026_12.md`: the verified literature.
- `COUPLED_RHYTHM_RESEARCH_2026_12.md`: the summary.
- `ONSET_VERIFIER_DESIGN_2026_12.md`: the verifier, a shadow signal that joins this scheme.

**What done looks like:**
- At every moment the chip carries a measured answer to "how much should tempo, phase and pattern be trusted right now?".
- It also tracks how predictable the kick pattern has been over the last few seconds.
- Each coupling between estimators is one-way, bounded and justified by a measurement on the owner's reviews.
- The LEDs use beat-synced effects only when that trust is earned.

Phases 0–3 change no device behaviour. Phase 4 changes it one owner-approved step at a time.

---

## 1. Ground rules

| # | Rule | Source |
|---|---|---|
| R1 | Every new signal ships **reported only**: stream and harness fields, no edge into picking, period, phase, the bias or the LEDs. Influence is a separate change the owner approves. | Owner, 2026-12-02 |
| R2 | **Truth is only the complete human reviews** (`blinky-corpus edm/drums_human/`, `complete: true`; 11 tracks today). **Kicks are the primary target. Snares are measured separately. Hats are never a target.** | Owner, 2026-12-02 |
| R3 | **No estimator updates from evidence its own output shaped.** In particular, picked onsets (which the pattern bias shapes) never feed the pattern, repetition counts, tempo or agreement. Those use an **un-biased kick-band event stream** (§3.0). | Literature §6: self-reinforcement is never measured anywhere, and the published systems avoid it by design |
| R4 | **Confidence never reaches certainty.** Counts are leaky, priors are capped, and a similarity drop triggers a partial reset. | Large & Jones b = 0.95; IDyOM escape; Krebs 2015 collapse |
| R5 | **Time constants are in seconds; pattern positions are slots of whatever period is locked.** Periods related by ×2 or ×4 count as agreeing (the octave is not an issue); stability of the held multiple is what matters. | Owner, 2026-11-30 |
| R6 | **Budgets:** under 1 KB new RAM on the nRF52840 (about 25 KB free; every 71 B costs one LED of the ceiling), well under 0.2 ms per frame on average, and nothing new in the render path. `frames_late` stays 0. The same code runs on both chips. | HARDWARE.md; LED 60 fps rule |
| R7 | **A confidence is judged only by whether it predicts correctness on the reviews.** Never by `repS`, and never by agreement with another of our own signals. | Literature §3 (Holzapfel asymmetry); repS is consistency, not correctness |
| R8 | **One influence change at a time**, each behind a setting, each with its own before/after on the reviews. | CLAUDE.md root-cause rule |

## 2. The systems, today and planned

| System | Today (map ref) | Problem | Plan |
|---|---|---|---|
| **Onset picker + pattern bias** | SuperFlux → Böck picker; δ × (1 + 0.3·conf·(1 − pattern)) above conf 0.3 (B4, B5) | Gated by `plpConfidence_`, which measures nothing about correctness. The bias is measured as neutral (before #178). | Unchanged in phases 0–3. In phase 4d it may be scaled by measured trust and shaped by repetition. |
| **ACF tempo + period decision** | 3 sources → candidates → best period applied every 100 ms (B6–B8) | Applied blindly: no strength floor, no margin, no cross-source agreement, no hysteresis. | It becomes the memoryless **general estimator** under a **period supervisor** (S1). Reported in phase 3; in control in phase 4c. |
| **Phase / accent** | Fold-derived target, gain 0.3, or a snap on a > 10% period change (B8, B10) | Corrected unconditionally; the accent is accepted at a 1e-6 margin. | Unchanged. It inherits the supervisor's stability and is scored by T2 (§5). |
| **PLP pattern fold** | Bass-flux fold, ≤ 12 epochs, at the chosen period (B9) | Folded from un-biased evidence (good), but its confidence ignores repetition. | Unchanged. It becomes the input to the trust measurements. `plpMeanReliability_` is measured as an existing repetition signal. |
| **Slot cache** | 4 × 16-bin patterns; recall/reinforce/new/seed (B11) | Recall raises confidence from stored evidence (a self-reinforcing loop). Seeding is permanent. The BPM reset can't fire on a tempo decrease. | Becomes the **section memory**: on recall it seeds the repetition counts as a weak prior and never raises confidence. It resets on a supervisor lock change (phase 4b). |
| **Fixed templates** | 8 templates seeded into slots | Permanent writes into slots. | Becomes the **long-term prior**, weakest of the three (§4.3). |
| **Confidences** | `periodicityStrength_` (LEDs), `plpConfidence_` (bias, slots), `plpMeanReliability_`, `beatStability_`, `plpNNAgreement_` (unused or telemetry only) | None has been tested against correctness. | Phase 1 measures all of them. Those that predict get a vote; the rest are retired. |
| **LED gates** | Generators gate `beatCount` and `plpPulse` on `rhythmStrength` = ACF height × onset recency (B10) | ACF height read 0.45–0.77 in room noise. | Phase 4a: gate on the measured trust **Q** (§4.2). |
| **Onset verifier** | Designed, shadow only | — | One more reported signal: its score per onset, measured beside the rest. |
| **New: period supervisor** | — | — | S1 |
| **New: agreement** | — | — | S2 |
| **New: kick repetition tracker** | — | — | S3 (the owner's on-chip "repS-like" tracker) |
| **New: novelty** | — | — | S4 |

## 3. The new signals (all reported only until phase 4)

### 3.0 The shared input: un-biased kick-band events

Several signals need "where did kick-band hits land", and R3 forbids taking that from the picked onsets.

- **Detector:** a second, cheap Böck online picker on the bass flux that already feeds rhythm source 0 (bins 1–6, about 62–375 Hz, so hats are excluded by construction). It has its own fixed δ and **no pattern bias**.
- **Windows in milliseconds:** look back about 30 ms, average over about 100 ms, minimum gap about 50 ms. These are SuperFlux's online settings (Böck & Widmer 2013) converted at 62.5 fps.
- **δ** is fitted once against the human kicks on the reviews (phase 2), the one detector parameter fitted to truth.
- **Cost:** about 6 floats of history and O(1) per frame.
- **Output:** event times (frame index plus sub-frame time) and strengths.
- **Not** a new onset path: it never reaches the LEDs or `control.onset`.

### S1. Period supervisor (Davies & Plumbley 2007; Krebs 2015)

- **Purpose:** stop trusting each 100 ms decision blindly, and hold the period stable.
- **Input:** today's decision, unchanged, as the general estimate `g` each decision.
- **State:** a lock `L` (period in frames), a challenger `C` with its held time, and a support history.
- **Relation test, octave-free (R5):**
  - `g` and `L` are in the **same family** if g/L or L/g is within ±4% of 1, 2 or 4.
  - ±4% is the tempo metric's tolerance.
  - A ratio of 3 or 3/2 counts as a different family: a 4/4 pattern does not fold the same on a 3-beat cycle.
  - Verify this choice on the reviews; all 11 are 4/4 material.
- **Update rule, at each decision:**
  - **Same family with ratio 1:** track it, `L ← g` (fine tempo tracking as today).
  - **Same family with ratio 2 or 4:** keep `L`. The multiple is held, because the pattern folds the same.
  - **Different family:** count it toward the challenger `C`; restart the count if `g` leaves `C`'s family.
  - **Switch** once `C` has held for `T_switch` seconds. Apply it **at the next cycle boundary**, then re-anchor phase from the fold (today's snap).
- **Parameters:**
  - `T_switch` starts at 4.5 s, Davies' 3 frames at his 1.5 s hop (*derived*).
  - `T_support` is the averaging window for `lockSupport`; it starts at 8 s.
  - Both are measured in phase 2.
- **Re-open (the corrective loop L1, §4.4):** while `repPred` (S3) has collapsed **and** kick events are present, `T_switch` halves. Silence or a breakdown never re-opens the lock.
- **Reported:** `lockSupport` (share of the last `T_support` seconds of decisions in `L`'s family); `challengerS` (seconds held); `switches` (count).
- **Cost:** about 24 B, O(1) per decision.

### S2. Agreement between hypotheses (Zapata 2012/2014; Holzapfel 2012)

- **Purpose:** a failure flag. Low agreement reliably predicts failure; high agreement is weaker evidence of success.
- **Votes:**
  - each ACF source's own best beat lag (pass 1 already finds them; export the per-source top peak);
  - the **kick-event period**: the mode of a histogram of intervals between kick events over the last 8 s, 32 bins of 16 ms (about 64 B).
- **Output:** `agree` = votes in `L`'s family ÷ votes with evidence (a source counts as having evidence when its ACF peak exceeds pass 1's 0.05).
- **Asymmetry:** in any later trust signal, disagreement lowers trust immediately and agreement raises it slowly (§4.2).
- **Cost:** about 70 B; O(1) per kick event plus O(3) per decision.

### S3. Kick repetition tracker: the on-chip "has this repeated?" (owner's idea; IDyOM STM, cache models, Large & Jones cap)

**Purpose:** answer "how well did the last few seconds of kicks predict this cycle?" and "how reliably does each position fire?". This is the owner's rule as a measurable quantity.

**Bins:**
- The locked cycle (`L`, which may be a beat, half-bar or bar) is cut into bins of **2 spectral frames (32 ms)**, so a cycle has `ceil(L/2)` bins, at most 132.
- The bin width is in seconds and the bin index is a position in the locked cycle (R5).
- Each kick event (§3.0) is credited to its nearest bin. A bin is hit at most once per cycle.

**Counts:**
- Per bin, leaky Beta counts `α_b` (hits) and `β_b` (misses), each with prior 0.5 (Jeffreys).
- They update once per cycle, at the wrap:
  - **Hit:** `α ← λα + 1`, `β ← λβ`.
  - **No hit:** `α ← λα`, `β ← λβ + 1`.
- `λ = 0.5^(cycle_s / T_half)`, so the memory is the same number of **seconds** whatever multiple is locked.
- `T_half` starts at 32 s: on the labelled music, longer memory always predicted better (phase 0, §8).
- The total `n = α + β` is bounded by `1/(1 − λ)`, so the predicted probability `p_b = α/(α + β)` can never reach 0 or 1. The cap is structural (R4).

**Reported output, computed per cycle before the counts update:**
- **`repPred`:** the information content of this cycle's hit pattern under the counts, compared with a baseline that knows only the overall hit rate. It is `1 − IC/IC₀`:
  - 1: every hit and every gap was predicted;
  - 0: no better than chance;
  - below 0: the pattern changed.
  - Prediction uses a ±1-bin tolerance (±32 ms, in seconds): a hit in bin b is scored against max(p_{b−1}, p_b, p_{b+1}).
  - Unlike Large & Jones' κ, **missing an expected kick counts against it**.
- **`repN`:** the evidence at the predicted bins (mean n over bins with p > 0.5). "How many recent cycles stand behind the prediction."
- **`repMap`** (debug stream only): the bins with p > 0.5, as a bitmask.

**Breakdowns:**
- **No kick events for 2 s** (in seconds, not cycles) freezes the counts instead of counting every bin as a miss. A per-cycle rule would be wrong: locked to one beat with a kick every other beat, half the cycles are empty, and freezing on them would push those bins' p toward 1.
- The freeze is capped at 30 s; after that, decay resumes.
- A breakdown is a section change, not a failed prediction. When the kicks return, the counts still hold the old pattern ("likely to happen again"), and the slot cache covers longer gaps.

**Lock changes (from S1):**
- A switch within the same family remaps the counts instead of discarding them: beat → bar tiles the beat bins 4×; bar → beat averages the quarters.
- A switch to a different family resets the counts to the prior.
- A slot recall seeds the counts from the recalled pattern as a weak prior worth 2 cycles (`n₀ = 2`), so current evidence overrides it within a few cycles (§4.3).

**Cost:**
- RAM: 132 bins × 2 × uint16 Q8 = 528 B, plus a 17 B hit bitset.
- CPU: O(bins) once per cycle (a cycle is ≥ 0.3 s), with log2 from a 256-entry table: well under 0.5 ms per cycle, placed in the decision slice.

**Kicks vs snares:**
- The chip tracks kicks only (owner: only kicks come close to detectable and reliable).
- Whether snares repeat as reliably in this music is answered in phase 0 from the labels.
- Whether they can be detected without bias is the verifier's question.
- A second instance on a high band is a later option, not part of this plan.

### S4. Novelty: section-change flag (Foote 2000, bar lags only)

- **Purpose:** detect that the pattern just changed, so S3 resets partially and S1 may re-open.
- **Rule:** `novelty` fires when `repPred` falls below its own slow average (8 s EMA) by a margin for 2 consecutive cycles **while kick events are present**.
- **On fire:** multiply `α`, `β` by 0.25 (a partial reset: the old pattern stays as a weak prior).
- **Parameters:** the margin and the two-cycle rule are measured in phase 2 against human-label pattern changes (phase 0 finds them).
- **Cost:** 8 B.

### Existing signals measured in phase 1 (no new code)

- `periodicityStrength_`
- `plpConfidence_`
- `plpMeanReliability_`: per-bin consistency of the fold across epochs, **already a repetition measure** over 12.7 s. S3 must beat it to earn its RAM.
- `beatStability_`
- `plpNNAgreement_`
- the fold's peak-to-mean contrast: the analogue of Grosche's PLP amplitude, derivable from the fold before normalisation
- `rhythmPresence`

## 4. How the systems interact

### 4.1 Target graph

```
   mic ──► spectral ──► SuperFlux ODF ──► picker ──► onsets ──► LEDs (pulse, hits)
                │                           ▲
                │                           │ (4d) bias = f(Q, p_b)          ✗ onsets never feed back (R3)
                │                           │
                ├─► bass flux ──► kick events (un-biased, §3.0)
                │        │              │
                │        │              ├──► S2 agreement (kick-period vote)
                │        │              └──► S3 repetition counts ──► repPred, repN, p_b
                │        │                          ▲   │
                │        │                 seed n₀=2│   └──► S4 novelty ──► partial reset (S3)
                │        │                          │                  └──► re-open (S1)
                │        ▼                          │
                ├─► 3 ACF sources ──► general estimate g ──► S1 supervisor ──► lock L
                │                         │                                     │
                │                         └──► S2 agreement (source votes)       ▼
                │                                                    phase, fold, pattern
                │                                                               │
                │                                                   slot cache (section memory)
                │                                                   templates (long-term prior)
                ▼
   Q = trust(lockSupport, agree, repPred, …)  ──► (4a) LED beat-effect gate
                                              └─► (4d) bias scale
```

### 4.2 The interaction matrix

What flows from each row to each column. "today" = exists now; "rep" = reported side by side, no influence (phase 3); "4x" = influence in that owner-approved step; "✗" = forbidden.

| from ↓ / to → | Picker / bias | Supervisor (period) | Phase | Pattern fold | Repetition (S3) | Slot cache | Trust Q | LED gates |
|---|---|---|---|---|---|---|---|---|
| **Picked onsets** | — | ✗ (R3) | ✗ | ✗ | ✗ | ✗ | ✗ | today (pulse, hits) |
| **Kick events (§3.0)** | ✗ (no new path) | rep: kick-period vote (S2) | — | — | rep: counts | — | rep | — |
| **ACF general estimate** | — | rep (S1 input); today it *is* the period | today | today | — | — | rep (S2 votes) | — |
| **Supervisor lock** | — | — | 4c (replaces the raw decision) | 4c | rep: bins follow `L`; remap/reset on switch | 4b: reset on switch (fixes the decrease bug) | rep (`lockSupport`) | — |
| **Pattern fold** | today (bias reads it) | — | today (accent) | — | — | today | rep (contrast, reliability) | today (`plpPulse`) |
| **Repetition (S3)** | 4d: shape by `p_b` | rep: re-open on collapse (L1) | — | — | — | — | rep (`repPred`, `repN`) | — |
| **Novelty (S4)** | — | rep: re-open | — | — | rep: partial reset | 4b: consult | rep | — |
| **Slot cache** | — | — | — | today: recall blends pattern | 4b: seed `n₀ = 2` | — | **✗ (no confidence from stored evidence)** | — |
| **Templates** | — | — | — | today (seed) | 4b: weakest prior | today | ✗ | — |
| **Trust Q** | 4d: bias scale | — | — | — | — | 4b: save gate | — | 4a: replaces `rhythmStrength` |
| **Verifier score** | ✗ until the owner approves | — | — | — | — | — | rep | — |
| **`repS` (offline)** | ✗ never a tuning target for on-chip signals (R7) | — | — | — | ✗ | — | ✗ | — |

**Trust Q (phase 4a, form decided by the phase 1–2 measurements):**
- Its shape follows the asymmetry the literature supports: failure flags pull it down at once, repetition and support raise it slowly.
- A candidate:
  ```
  Q_target = gate(agree) × g(lockSupport) × h(repPred, repN)
  Q ← Q_target                      if Q_target < Q   (immediate fall)
  Q ← Q + k·(Q_target − Q)          otherwise         (slow rise; time constant starts at 2 s)
  ```
- `gate`, `g` and `h` are monotone maps fitted on the reviews **only from signals that earned a vote in phase 1–2**. Signals that don't predict correctness are left out, not down-weighted.

### 4.3 The pattern model as three memories (IDyOM's structure)

The owner's rule, "repeated recently, so more likely", matches IDyOM's short-term model, which takes over as a piece repeats. It is published for melody, not drums (literature §4).

| Memory | Horizon | Ours | Role |
|---|---|---|---|
| Short-term | Seconds (`T_half`) | S3 counts | What the last few cycles did |
| Section | Minutes, until reset | Slot cache | Patterns heard earlier in this set: recall after a breakdown |
| Long-term | Fixed | 8 templates | Genre prior, weakest |

- **Combination (phase 4d only):** weight each memory's per-bin prediction by its certainty, `w = H^(−b)` (IDyOM's rule; b was 2–16 there, so b is measured here).
- Early in a section the short-term counts are uncertain and the section and long-term memories dominate. As the pattern repeats, the counts take over.
- Stored memories (slot cache, templates) contribute **predictions, never confidence** (forbidden edge in §4.2).

### 4.4 Loops: each one and why it is safe

| Loop | Path | Type | Why it can't run away |
|---|---|---|---|
| **L1** wrong-lock recovery | lock → bins → `repPred` → supervisor re-open | Corrective (negative) | Kick events don't depend on the lock, so a wrong lock lowers `repPred`, which loosens the lock. It is gated on kick events being present, so silence never unlocks. |
| **L2** bias | pattern → bias → picks | Open | Picks never feed back (R3). Phase 3 proves it: existing harness columns are byte-identical. |
| **L3** slot recall (today) | recall → `plpConfidence_` ↑ → bias and save gates → reinforce | **Self-reinforcing today** | Phase 4b removes the confidence boost. Recall only seeds the counts at `n₀ = 2`, which evidence overrides. |
| **L4** repetition-shaped bias (4d) | counts → bias → picks | Open | Counts come from kick events, not picks. |
| **L5** trust → LEDs (4a) | Q → generators | Output only | Nothing reads the LEDs back. |
| **L6** novelty → reset | `repPred` drop → partial reset → `repPred` | Corrective | Fires only on a sustained drop with kick events present; a partial reset keeps a weak prior. |

Forbidden edges, collected: picked onsets into any estimator (R3); stored evidence into any confidence (L3); `repS` as a tuning target (R7); agreement used as truth (R7); hats as a target (R2); the verifier into picking until the owner approves (R1).

## 5. How correctness is measured (all on the 11 complete reviews)

Truth comes from the human kicks and snares only.
- **Grid:** `blinky_scoring.adtof_refine.track_grid` fit to the human hits. Tracks with a poor fit (`fit_within_12ms` low) are flagged, and are reported but excluded from pooled numbers.
- **Windows:** 4 s with a 1 s hop, after warm-up.

| Target | Definition | Scores |
|---|---|---|
| **T1 period** | The tracker's period is within ±4% of the human beat × {½, 1, 2, 4} (the tempo metric's rule, per window) | Tempo, supervisor |
| **T2 phase** | Phase-lock of human kicks at the tracker phase in the window, minus a random-time null (the `lock`/`excess` definitions, windowed) | Phase |
| **T3 next-cycle kick prediction** | At each cycle wrap, the tracker's predicted kick positions for the next cycle against the human kicks in it, ±50 ms, F | Tempo + phase + pattern **jointly**: if any one is wrong, T3 fails |
| **T4 detection** | Windowed kick recall and precision of the picked onsets (the `drum_errors` matching) | The bias (phase 4d) |

For T3, the predicted positions come from:
- the PLP fold: its maxima above half its range;
- S3: the bins with p > 0.5.

**How a signal earns a vote (proposed bar; the owner may change it):**
- **AUROC ≥ 0.7** for predicting failure on T1 (wrong period) or T3 (next-cycle kick F below 0.5), pooled.
- The **same sign on at least 9 of 11 tracks**.
- **Low-signal precision:** windows with the signal in its bottom quartile fail at least twice as often as the rest (Holzapfel's asymmetry: the failure flag is what matters).
- Spearman correlation against T2 and T3 is reported beside it.

No fitting beyond monotone maps and thresholds: with 11 tracks, anything richer would overfit. Thresholds are cross-checked leave-one-track-out.

## 6. Phases

### Phase 0: what the music itself does (labels only, no firmware)

- **Work:** on each reviewed track, at the human grid:
  - run S3's counting on the **human** kicks and snares separately;
  - record `repPred` per cycle, its distribution, and how often patterns change.
- **Answers:**
  - **Kicks vs snares:** is the owner's hypothesis that kicks repeat more reliably true in this music? This is the ceiling for any detector.
  - **Pattern change rate:** how often patterns change, which sets `T_half` from the music, not from our detector.
  - **Section changes:** where they occur, which is the truth for S4.
- **Where:** a script in `tests/tracker/`, reading the corpus. No harness needed.
- **Output:** a per-track table, appended to this doc's §8.

### Phase 1: measure the confidences we already have (harness columns only)

- **Work:**
  - Add the existing confidences listed in §3 to the harness CSV, plus the active slot id and the accent phase.
  - Add a per-cycle pattern dump for T3.
  - Write the T1–T4 scorer (`tests/tracker/confidence_study.py`), reusing the `drum_errors` matching and the grid fit.
  - Add it as a `tracker-study.yml` option, like `drum_errors`.
- **Output:** for each existing signal and target, AUROC, low-quartile failure ratio, per-track signs, and Spearman.
- **Decision (mine, reported to the owner):** which existing signals earn a vote; which are retired (dead code then goes in a cleanup PR).
- **No firmware change:** `tests/` only.

### Phase 2: reference implementations offline

- **Work:**
  - Write S1–S4 and the kick-event detector (§3.0) in Python in `tests/tracker/`, reading the harness's frame dump (bass flux per frame) and the ACF trace. The trace gains each source's own best lag, a harness-only change.
  - Start the parameters from the literature and phase 0: `T_switch` 4.5 s, `T_half` from phase 0, bins of 32 ms, cap by λ.
  - Fit the kick δ against human kicks (the one detector fit).
  - Score everything with the phase 1 scorer.
- **Output:** the same table for S1–S4.
- **Comparisons that decide what is built:**
  - S3 against `plpMeanReliability_`: does the new tracker beat the existing repetition measure?
  - S1's simulated lock against today's raw decisions on T1 and T3: does the supervisor help before it's ever on a chip?
  - T3 from S3's bins against T3 from the PLP fold: is the repetition model a better predictor of the next cycle's kicks?
- **Owner checkpoint:** which signals go on the chip.

### Phase 3: on the chip, reported only

- **Work:**
  - Port the chosen signals into `AudioTracker`, with no edge into existing state.
  - Add stream fields to the debug `m` object (`lsup`, `agr`, `rp`, `rn`, `nov`) and harness CSV columns.
- **Proof of no influence:** on a full corpus run, the existing harness columns are **byte-identical** before and after.
- **Parity:** the host harness values match the Python reference within float tolerance (a CI test).
- **Cost:** measured on both chips (RAM from `json info`; CPU from the per-stage costs). `frames_late` stays 0.
- **Release:** the usual hardware gate and a staging release. The owner promotes.

### Phase 4: influence, one owner-approved step at a time

Each step sits behind a setting. Each is judged on:
- its own target (below);
- no regression on: the tempo gate, phase excess, drum F on the reviews, `repS`, `frames_late`, or cost.

| Step | Change | Targets | Why this order |
|---|---|---|---|
| **4a** | Generators gate beat-synced effects on **Q** instead of `rhythmStrength` | Fewer beat effects when T1/T3 fail; camera check as a secondary review | Touches no detection; fixes the most visible over-trust |
| **4b** | Slot cache: recall stops raising confidence; recall seeds S3 at `n₀ = 2`; reset on a supervisor lock change; the save gate uses Q | T3 after breakdowns; no self-reinforcement | Removes the one self-reinforcing loop; fixes the decrease bug |
| **4c** | The supervisor controls the period (hysteresis, cycle-boundary switches) | T1 stability (switches per minute), T2, T3 | Changes the proven path, so it waits for phase 2 evidence |
| **4d** | Pattern bias: scale by Q instead of `plpConfidence_`; shape by the three-memory prediction `p_b`; keep it bounded (today's maximum ×1.3); a strong onset overrides it (threshold measured in phase 2) | T4 kick precision without recall loss | The owner's repetition rule, influencing detection; expect a few F points at most (Gillet, Ueda) |
| **4e** | The verifier as a vote in Q or the bias | Its own design doc's gates | Only if its shadow measurements earn it |

## 7. Costs (nRF52840, the tighter chip)

| Item | RAM | CPU |
|---|---|---|
| Kick-event picker (§3.0) | ~32 B | O(1) per frame |
| S1 supervisor | ~24 B | O(1) per decision |
| S2 agreement | ~70 B | O(1) per event, O(3) per decision |
| S3 repetition | ~550 B | O(≤ 132) per cycle, < 0.5 ms |
| S4 novelty | ~8 B | O(1) per cycle |
| **Total** | **≈ 0.7 KB** (about 10 LEDs of the ~420 ceiling) | well under 0.1 ms per frame on average |

The ESP32-S3 has ample room on core 0 (27% used).

## 8. Results

Filled in as phases complete. Full tables: the `tracker-study.yml` runs `repetition_labels` and `confidence` (artifact `study`).

### Phase 0: the labelled music itself (2026-12-03, 11 complete reviews)

Repetition tracker on the human kicks and snares, separately, at the human bar (bins of 32 ms).

**Mean `repPred` over tracks, by half-life:**

| class | 1 s | 2 s | 4 s | 8 s | 16 s | 32 s | no forgetting |
|---|---|---|---|---|---|---|---|
| kick | −0.09 | 0.15 | 0.37 | 0.54 | 0.62 | 0.66 | 0.69 |
| snare | −0.32 | 0.00 | 0.30 | 0.50 | 0.61 | 0.67 | 0.71 |

**Per track at 8 s, kick and snare:**

| track | kick | snare |
|---|---|---|
| amapiano | 0.56 | 0.51 |
| dnb-energetic | 0.38 | 0.63 |
| dnb-liquid | 0.50 | 0.73 |
| dubstep | 0.33 | 0.46 |
| trap | 0.62 | 0.63 |
| reggaeton | 0.54 | 0.52 |
| techno-deep | 0.56 | 0.47 |
| techno-dub | 0.57 | 0.35 |
| techno-machine | 0.57 | 0.34 |
| goa | 0.65 | 0.56 |
| trance-party | 0.62 | 0.33 |

**What it says:**
- **The music rewards long memory.** Every track and both classes predict best with no forgetting. Even 8 s gives up about 0.15 against 32 s. The plan's 8 s starting `T_half` is too short: start at 32 s and let novelty handle section changes.
- **Kicks are not more repetitive than snares overall.** Kicks are more predictable on 7 of 11 tracks, but by a small margin (0.54 vs 0.50 at 8 s; 0.69 vs 0.71 with no forgetting). It depends on the genre: in techno and trance the kick is the steady part, in drum & bass the snare is. So the owner's finding that only kicks are reliable is about *detection*, not about the music repeating. A snare repetition tracker would have as much to learn from as a kick one, if snares could be detected without bias.
- **Even perfect labels top out near 0.7.** Bars vary (fills, two-bar patterns folded on one bar), so `repPred` is not a "has it locked" flag near 1. Thresholds must be set relative to this ceiling.
- **Novelty almost never fired** on the labels (two events in 11 tracks). The labelled patterns rarely change abruptly, so phase 0 gives no truth to tune S4 against. S4 stays in the plan as a guard, unjudged.

### Phase 1: do the existing confidences predict being right? (2026-12-03)

**How often the tracker is right:** 11 tracks, 1278 windows of 4 s, device level.

| track | T1 period ok | T2 kick phase excess | T3 next-cycle kick F | T4 precision | T4 kick recall |
|---|---|---|---|---|---|
| amapiano | 0.49 | 0.16 | 0.30 | 0.69 | 0.98 |
| dnb-energetic | 0.33 | −0.02 | 0.18 | 0.71 | 0.95 |
| dnb-liquid | 0.71 | 0.06 | 0.33 | 0.79 | 0.97 |
| dubstep | 0.22 | 0.01 | 0.20 | 0.91 | 0.57 |
| trap | 0.73 | 0.06 | 0.33 | 0.46 | 0.50 |
| reggaeton | 0.75 | 0.29 | 0.15 | 0.27 | 1.00 |
| techno-deep | 0.98 | 0.51 | 0.83 | 0.76 | 0.98 |
| techno-dub | 0.67 | 0.15 | 0.42 | 0.43 | 0.77 |
| techno-machine | 0.72 | −0.07 | 0.32 | 0.80 | 0.98 |
| goa | 0.99 | 0.54 | 0.78 | 0.32 | 1.00 |
| trance-party | 0.95 | 0.48 | 0.65 | 0.57 | 0.98 |

- **The owner's suspicion holds:** the tracker's own model of tempo, phase and pattern predicts the next cycle's kicks well (T3 > 0.6) on only 3 of 11 tracks: the steady techno and trance. On the other 8 it is 0.15–0.42.
- **The period is right only about two-thirds of the time:** under half on amapiano (0.49), dnb-energetic (0.33) and dubstep (0.22).
- **A constant offset:** the best T3 alignment needed a constant offset of 16–56 ms (median 40 ms) on every track. Part of it may be the harness's phase being extrapolated to draw time. To check in phase 2 before it is read as a phase bias.

**Each signal against correctness:**

| signal | T1 AUROC | T1 tracks +/− | T1 low-q ratio | T3 AUROC | T3 tracks +/− | T3 low-q ratio | ρ T2 | ρ T3 |
|---|---|---|---|---|---|---|---|---|
| `plpConfidence_` | 0.72 | 7/2 | 2.07 | 0.78 | 7/2 | 1.42 | 0.61 | 0.44 |
| `rhythmStrength` (LEDs) | 0.72 | 6/3 | 1.45 | 0.79 | 4/5 | 1.34 | 0.64 | 0.47 |
| `periodicityStrength_` | 0.72 | 7/2 | 1.32 | 0.76 | 4/5 | 1.24 | 0.64 | 0.35 |
| ACF peak | 0.72 | 7/2 | 1.28 | 0.76 | 4/5 | 1.23 | 0.64 | 0.35 |
| `plpMeanReliability_` | 0.47 | 3/6 | 0.46 | 0.74 | 7/2 | 1.30 | 0.23 | 0.53 |
| `beatStability_` | 0.46 | 5/4 | 0.51 | 0.42 | 4/5 | 0.77 | −0.08 | −0.13 |
| `plpNNAgreement_` | 0.54 | 6/3 | 1.46 | 0.49 | 7/2 | 1.15 | −0.14 | 0.00 |
| fold peakiness | 0.66 | 4/5 | 2.81 | 0.78 | 8/1 | 1.77 | 0.30 | 0.51 |
| slot active | 0.58 | 7/2 | 1.51 | 0.63 | 5/3 | 1.31 | 0.51 | 0.29 |

Tracks +/− count only tracks with both right and wrong windows. Presence (onset recency) is 1 almost always and carries no information.

**What it says:**
- **No existing signal earns a vote** under the §5 bar.
- **The LEDs' gate signals mostly tell tracks apart, not moments.** `rhythmStrength`, `periodicityStrength_` and the ACF peak reach a pooled AUROC of about 0.72–0.79. But within a track, on T3, they point the right way on only 4 tracks and the wrong way on 5. Easy tracks score high and hard tracks low; inside a track they don't say when the tracker is wrong. That is the LED gate today.
- **`plpConfidence_` (the bias's gate) is the best existing signal.** It points the right way within 7 tracks on both targets, and its bottom quartile fails twice as often on T1. It is still short of the per-track bar.
- **Fold peakiness, the closest analogue to Grosche's PLP amplitude, is the best predictor of T3** (8 of 9 tracks, AUROC 0.78), as the literature suggests. It is not exported today.
- **`plpMeanReliability_` predicts T3 within tracks (7/2) but not the period.** It is a weak repetition signal that S3 must beat.
- **`beatStability_` and `plpNNAgreement_` carry no information.** Candidates for retirement.

**Consequences for phase 2:**
1. Start `T_half` at 32 s.
2. Keep kicks as the on-chip evidence (detectable), and note that snares repeat as much.
3. Add fold peakiness to the candidate signals.
4. Judge every new signal mainly on per-track signs, since pooled AUROC here reflects differences between tracks.
5. Check the 40 ms offset.

## 9. Open questions

1. **Snares** (owner: maybe ignore them too). Phase 0 says whether they repeat as reliably as kicks in this music. If they do, the open question is detection, not repetition.
2. **The ×3 family.** Are 3-beat cycles ever right on the reviewed material, or is every ×3 lock an error? Phase 0 and phase 2 answer it.
3. **Q's final shape.** Decided by which signals earn a vote, not chosen in advance.
4. **`T_half` per genre.** One value or two (e.g. techno vs breakbeat)? Phase 0's per-track change rates say whether one value fits.
5. **`repS` after phase 3.** It stays an offline label-free consistency metric. `repPred` is the on-chip predictability of un-biased kick events. They share no inputs and are never tuned against each other.

## 10. Housekeeping found by the map (separate small PRs, no behaviour change)

- `AudioControl.h:75, 81-82` documents a confidence fallback and a `max()` that don't exist.
- `plpVarianceSens` is persisted and settable but never read.
- Stale comments:
  - `AT.cpp:1134-1136`: the PLP fold is bass flux, not broadband flux.
  - `AT.h:87`: "NN-gated flux".
  - The `beatStability_` stream comment.
- `AUDIO_ARCHITECTURE.md:189`: the slot check runs "every 4 beats"; it is every 4 cycles.
- `AT.h:278-279` and fw#26 attribute the same 0.60 → 0.67 to different changes.
- Source 2 writes the same mic level into every frame of a multi-frame update (`AT.cpp:134, 340`). This is a behaviour item: measure it, then fix it in its own PR.
- The BPM-jump slot reset can't fire on a tempo decrease. This is a behaviour item, fixed by 4b's lock-change reset.

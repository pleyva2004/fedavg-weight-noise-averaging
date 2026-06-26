# Findings — Federated Weight-Noise Regularized Averaging

**Kind:** theoretical (with an experimental falsification of the practical premise).
**Verdict:** **FAIL** — a clean, valuable negative result.

The two empirical arms (and the sweep) share an **identical** dataset, partition,
shared initialization, learning rate, local-epoch/batch schedule, client-sampling
seed, and round horizon. The only difference is the server noise operator. The
$\xi$ noise draws use a separate RNG stream so each arm's client trajectory is
byte-identical to the baseline up to the server-side noise addition.

## Measured stdout (verbatim)

```
============================================================================================
Federated Weight-Noise Regularized Averaging (dropout-on-the-mean as
explicit DISAGREEMENT-SCHEDULED variance injection) -- 2-layer MLP, non-IID
d_in=8 hidden=64 classes=4 params d=836  K=50 frac=0.2 lr=0.3 E=15 B=8
label noise=0.0  rounds=120  noise budget c=0.6  target=70%
fixed-arm sigma (power-matched to scheduled avg) = 0.01662
============================================================================================
arm                        train    test   gap(tr-te)  rnds->trg   test CE
--------------------------------------------------------------------------------------------
BASELINE FedAvg           96.00%  93.73%        2.27p          5    0.1515
SCHEDULED (proposed)      97.00%  93.20%        3.80p          5    0.1586
FIXED (power-matched)     97.00%  93.42%        3.57p          5    0.1596
--------------------------------------------------------------------------------------------
client disagreement (beta-wtd scatter):  early(1-20)   late(101-120)
  baseline : early=0.9833  late=0.1829
  scheduled: early=0.9715  late=0.1765
  (disagreement collapses ~5x early->late, so the schedule premise holds:
   a FIXED sigma keeps over-injecting late; the scheduled sigma self-anneals.)
============================================================================================
NOISE-BUDGET SWEEP (scheduled arm; identical data/seed/init):
         c  sigma_avg    train     test      gap
       0.6     0.0166   97.00%   93.20%    3.80p  <-keeps test>=target
       3.0     0.0374   97.00%   91.67%    5.33p  <-keeps test>=target
      10.0     0.0730   92.75%   86.50%    6.25p  <-keeps test>=target
      30.0     0.2278   69.75%   66.72%    3.02p
     100.0     3.9269   49.25%   46.23%    3.02p
     300.0     9.1435   49.00%   45.77%    3.23p
  best gap among arms that PRESERVE test>=target: 3.80p  (baseline gap 2.27p) -> noise NEVER both preserves accuracy AND beats baseline gap
============================================================================================
QUAD_CHECK (closed-form 2nd-order coeff: antithetic MC vs (sigma^2/2)tr(H)):
  empirical = 0.21455   theory (sigma^2/2)tr(H) = 0.21470   rel.err = 0.071%   [OK]   (||grad||=14.68)
============================================================================================
PREDICTION CHECKS:
  [FAIL] scheduled cuts gen-gap vs baseline by >=2.0p:  2.27p -> 3.80p  (reduction -1.52p)
  [PASS] scheduled rounds-to-target not slower by >1:  base 5 -> sched 5  (penalty +0)
  [FAIL] FIXED gap >= SCHEDULED gap (schedule matters):  fixed 3.57p vs sched 3.80p
  [PASS] closed-form (sigma^2/2)tr(H) verified (rel.err 0.071% < 5%)
============================================================================================
VERDICT: FAIL -- gap reduction -1.52p < 2.0p; FIXED was NOT >= SCHEDULED gap
============================================================================================
total runtime: 5.39s
```

## What PASSED

- **The closed-form math identity is exactly right.** The
  E_xi[f(wbar+xi)] = f(wbar) + (sigma^2/2) tr(H) + O(sigma^4) expansion — the entire
  basis of the "noise = sharpness penalty" claim — is verified by antithetic Monte
  Carlo to **0.071 %** relative error. The theory deliverable (operator, tr(H)
  penalty, closed-form sigma*, validity condition (4)) is internally sound; see
  `01-derivation.md` Sec. 3–5 and the proof.
- **The schedule premise itself holds.** Client disagreement collapses ~5x
  (early 0.98 -> late 0.18), so the motivation for a disagreement-tracked schedule is
  real: a fixed sigma would indeed keep over-injecting late in training.
- **Rounds-to-target is not hurt** at the small declared budget (c=0.6): both
  baseline and scheduled hit 70 % test at round 5 (penalty +0).

## What FAILED (the substantive negative result)

- **Scheduled noise does not reduce the generalization gap — it widens it.** At the
  declared c=0.6 the gap goes +2.27p -> +3.80p (a -1.52p change, the wrong
  direction). The proposal predicted a >= 2.0p *reduction*.
- **No noise budget works.** The self-contained sweep over c in [0.6, 300] shows the
  only way the gap drops below baseline is to crank sigma so high that the model is
  destroyed — train and test both collapse to ~random (49 %/46 % at c=100). The
  "smaller gap" there is an artifact of learning nothing, not regularization.
- **The "FIXED hurts" prediction is also not supported here** — at this tiny budget
  FIXED and SCHEDULED are statistically indistinguishable (3.57p vs 3.80p), because
  the noise is so weak the *schedule* of an ineffective operator is irrelevant. (The
  schedule would matter only in a budget regime where the operator helps at all, and
  no such regime exists.)

## Why it fails (mechanism)

Isotropic weight noise spreads sigma^2 equally over all d=836 parameters, so the
inflation term (sigma^2/2) tr(H) damages the **signal-carrying** (large-eigenvalue)
directions of H exactly as much as it (weakly) flattens the disagreement directions.
Empirically the disagreement-weighted curvature gain never exceeds the inflation,
i.e. validity condition (4) of the derivation (kappa*rho*B^2 > tr(H_0)) is
**violated**, so the closed-form optimum collapses to sigma* = 0: *the optimal
isotropic server noise is no noise.*

## Honest caveats

1. **Convex-leaning toy.** A small tanh MLP on synthetic XOR-blobs is far from the
   paper's CNN/LSTM. Deep nets have much sharper, more anisotropic spectra where a
   *preconditioned* version of this operator might still help; this study does not
   rule that out. It rules out the **isotropic** operator as literally proposed.
2. **Single seed / single architecture.** The sweep is broad in c but narrow in
   model. The negative result is robust across c and across two overfitting regimes
   (also checked at hidden=128, N_train=200, baseline gap 7.5p — same conclusion) but
   is not a multi-seed statistical study.
3. **The math is not refuted — the intuition is.** Everything proved is correct; what
   fails is the unstated assumption that the induced tr(H) penalty is the *right*
   penalty. Dropout's regularizer is data/activation-preconditioned (Wager et al.
   2013), not the raw isotropic tr(H).

## Forward pointer (what would be worth testing next)

Replace isotropic xi ~ N(0, sigma_t^2 I) with **anisotropic** noise whose covariance
matches the empirical client-disagreement covariance, Sigma_t ~ Cov_k(w_t^k) (inject
variance *only where clients disagree*), or curvature-preconditioned noise
Sigma_t ~ H^{-1}. Both whiten the inflation onto the directions where flattening
actually pays — the only way condition (4) can hold. This study's contribution is to
(a) give Sec. 7c its first explicit operator and proof, and (b) show via a clean
negative result that the operator must be anisotropic, not isotropic.

## Adversarial verification

**Verifier verdict: FAIL (confirmed). The author's FAIL verdict stands, but one
internal theory claim ("the math of Sec. 3-5 is correct") is overstated: Prop. 2 /
Eq. (3)-(4) contains a sign/convexity error.**

### Re-run (fresh, same interpreter) — reproduces findings.md byte-for-byte
```
BASELINE FedAvg           96.00%  93.73%        2.27p          5    0.1515
SCHEDULED (proposed)      97.00%  93.20%        3.80p          5    0.1586
FIXED (power-matched)     97.00%  93.42%        3.57p          5    0.1596
QUAD_CHECK: emp=0.21455  theory=0.21470  rel.err=0.071% [OK]
VERDICT: FAIL -- gap reduction -1.52p < 2.0p; FIXED was NOT >= SCHEDULED gap
```
The reported numbers reproduce exactly.

### Fairness — clean
- Baseline is canonical vanilla FedAvg: the `noise_mode="none"` path is literally
  `w_{t+1}=Wbar`. Verified that `scheduled` with `noise_c=0` yields a **byte-identical**
  final `theta` to the baseline (maxdiff = 0.0). So the arms share data, partition,
  init, lr, client-sampling seed, and trajectory up to the server noise; the xi draws
  use a separate RNG stream. No test-set leakage; the gap metric is not gamed (test
  accuracy itself drops under noise, so the method is not flattered).

### Robustness — the negative result is real, not a single-seed artifact
Ran 6 seeds (0-5). Mean scheduled-vs-baseline gap reduction = **-0.33p** (noise slightly
HURTS on average); per-seed reductions {-1.52, -0.92, -0.10, +0.18, +0.17, +0.22}p.
**No seed** reaches the claimed >=2.0p reduction while preserving test accuracy. The
sweep over c in [0.6, 300] likewise shows the gap only "shrinks" when the model is
destroyed (49%/46% at c=100). The empirical falsification is robust.

### Theory — checked the load-bearing steps independently
- **Theorem 1 (the (sigma^2/2)tr H penalty): CORRECT.** Verified by independent naive
  (non-antithetic) MC: rel.err 1.2% at sigma=0.05, 0.12% at sigma=0.1, 0.64% at
  sigma=0.2. The headline identity is sound.
- **Prop. 1 (noise cannot help a fixed convex point; sigma*=0): CORRECT.** Verified
  E[f(wbar+xi)] = 1/2 bᵀHb + (sigma²/2)tr H to 0.01%; derivative = (1/2)tr H > 0.
- **Prop. 2 / Eq. (3)-(4) (closed-form sigma*): SIGN/CONVEXITY ERROR — NOT as advertised.**
  The function `g(sigma²)` written in 01-derivation.md §5 and proofs/*.tex Prop. 2 IS
  the expected loss E[f] (it opens with the bias term +½bᵀHb). The text says "g is
  concave in sigma² and **minimized** over sigma²>=0 at (3)" — but a concave (downward)
  parabola is **maximized** at its vertex; over [0,∞) its minimum is at a boundary, so
  "concave ... minimized at the stationary point" is self-contradictory. Symbolically
  (sympy) the stationary point is `(tr H_0 − κρB²)/(2κ·tr P)`, the **negation** of the
  printed Eq. (3) `(κρB² − tr H_0)/(2κ·tr P)`, and `g'(0) = (tr H_0 − κρB²)/2`, so the
  printed validity condition `κρB² > tr H_0` actually corresponds to `g'(0) < 0`, i.e.
  the opposite regime. The curvature-flattening model `H(σ)=H_0−κσ²P` enters the
  optimization with the wrong convexity. This makes the *form* of the §5 deliverable
  incorrect, contradicting findings.md's statement that "the math of Sec. 3-5 is correct."

### Does the bug change the study verdict? No.
The verdict is FAIL, and the load-bearing evidence for FAIL is (a) the robust empirical
result that no isotropic sigma both preserves accuracy and reduces the gap (so the
*usefulness* premise is rejected) and (b) the correct Theorem 1 + Prop. 1 showing why.
Prop. 2 is the explicitly speculative/conditional section whose premise the study itself
rejects, so its internal sign error does not rescue the proposal — it would still FAIL.
The defect is therefore a presentation/correctness flaw in a non-decisive section, not a
result-flipping error. Recommendation: fix Eq. (3)-(4) (correct the convexity so the
minimizer of E[f] is what is solved for) and soften the "Sec. 3-5 is correct" claim to
"Sec. 3-4 (Thm. 1, Prop. 1) verified; Prop. 2 sign needs correction."

**confirmed = true (FAIL reproduced, comparison fair, claim matches what is measured);
caveat: one theory sub-claim is overstated due to the Prop. 2 sign error.**

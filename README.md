# Federated Weight-Noise Regularized Averaging

[![Render LaTeX](https://github.com/pleyva2004/fedavg-weight-noise-averaging/actions/workflows/render.yml/badge.svg)](https://github.com/pleyva2004/fedavg-weight-noise-averaging/actions/workflows/render.yml)

> A forward-looking mathematical extension to **FedAvg** ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)). Companion to the [parent study](https://github.com/pleyva2004/communication-efficient-learning-of-deep-networks).

**Dropout-on-the-mean as explicit, disagreement-scheduled variance injection.**
A forward-looking mathematical extension of **FedAvg** (McMahan et al. 2017,
[arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).
Lens: *loss landscape, symmetry & regularization*. Kind: **theoretical**.

---

## The FedAvg gap

Sec. 7c of the paper asserts that the averaging step confers "a **regularization
benefit similar to that of dropout**" — purely as intuition, with **no operator, no
schedule, no bound, no guarantee**. Meanwhile the client-drift
$\Delta_t = \eta^2\,\mathrm{Cov}_k(H_k,g_k)$ deposits the averaged model in a
**sharp, shard-overfit** point (high $\operatorname{tr}H$) on non-IID data, and
nothing in FedAvg counteracts it.

## The mechanism (one extra server line, zero extra gradients)

After forming $\bar w_t=\sum_k\beta_k w_t^k$, the server adds isotropic Gaussian
weight noise whose scale **tracks the empirical client disagreement**:

$$w_{t+1}=\bar w_t+\xi_t,\quad \xi_t\sim\mathcal N(0,\sigma_t^2 I),\qquad
\sigma_t^2=\frac{c}{d}\sum_k\beta_k\lVert w_t^k-\bar w_t\rVert^2 .$$

Strong early (clients scattered), self-annealing to $0$ as clients agree.

## The math result (proved, and numerically exact)

Averaging the loss over the noise ball is an **explicit trace-of-Hessian penalty**:
$$\mathbb E_\xi[f(\bar w+\xi)] = f(\bar w) + \tfrac{\sigma^2}{2}\operatorname{tr}H + O(\sigma^4),$$
with a **closed-form optimum** $(\sigma^\star)^2=\dfrac{\kappa\rho B^2-\operatorname{tr}H_0}{2\kappa\operatorname{tr}P}$,
valid iff **disagreement-weighted curvature exceeds noise inflation**,
$\kappa\rho B^2>\operatorname{tr}H_0$. The $(\sigma^2/2)\operatorname{tr}H$ identity
is verified to **0.07 %** relative error. Full proofs: `01-derivation.md`,
`proofs/fedavg-weight-noise-averaging.tex`.

## The MEASURED result — an honest **negative**

On a non-convex 2-layer MLP under the paper's pathological non-IID partition
(genuine baseline overfitting, train 96 % vs test 94 %):

| arm | train | test | **gap (tr−test)** | rounds→70 % |
|---|---|---|---|---|
| BASELINE FedAvg | 96.00 % | 93.73 % | **+2.27 p** | 5 |
| SCHEDULED (proposed) | 97.00 % | 93.20 % | **+3.80 p** | 5 |
| FIXED (power-matched) | 97.00 % | 93.42 % | +3.57 p | 5 |

Sweeping the noise budget $c$ over four orders of magnitude: **no $\sigma$ both
preserves accuracy and reduces the gap.** Small noise grows the gap; large noise
destroys the model (train ≈ test ≈ random). Isotropic weight noise inflates the
signal directions as much as the disagreement directions, so condition (4) fails and
$\sigma^\star=0$.

> **VERDICT: FAIL** (a clean, valuable negative result). The theory is correct and
> gives Sec. 7c its first explicit operator + $\operatorname{tr}H$ penalty + closed-form
> $\sigma^\star$; but the *intuition itself is false for isotropic server noise*.
> Dropout's benefit is a **preconditioned** curvature penalty; the raw
> $\operatorname{tr}H$ from isotropic noise damages signal and disagreement directions
> alike. The negative result **sharpens the open problem**: a working operator must be
> **anisotropic** — noise covariance $\propto \mathrm{Cov}_k(w^k)$ or $\propto H^{-1}$.

## How to run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python prototype.py          # deterministic, < 90 s on CPU
```

The script prints the comparison table, the disagreement trace (confirming the
schedule premise: disagreement collapses ~5× early→late), the noise-budget sweep,
the closed-form `QUAD_CHECK`, and a final `VERDICT:` line.

## Files
- `01-derivation.md` — rigorous derivation, bound, closed-form $\sigma^\star$, honest scope.
- `prototype.py` — self-contained, fixed-seed FedAvg toy + the three arms + sweep + math check.
- `proofs/fedavg-weight-noise-averaging.tex` — standalone latexmk/pdflatex-compilable proof.
- `findings.md` — measured numbers, verdict, caveats.
- `metadata.json`, `requirements.txt`.

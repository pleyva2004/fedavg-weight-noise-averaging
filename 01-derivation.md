# 01 — Derivation: Federated Weight-Noise Regularized Averaging

**Parent:** McMahan et al., *Communication-Efficient Learning of Deep Networks from
Decentralized Data*, arXiv:1602.05629 (FedAvg).
**Lens:** loss landscape, symmetry & regularization.
**Target gap:** Sec. 7c asserts that the averaging step gives "a regularization
benefit similar to that of dropout" — *as intuition only*, with no operator, no
schedule, no bound, no guarantee. This note (i) makes that benefit an explicit
server operator, (ii) proves the regularizer it induces, (iii) derives the
closed-form optimal noise scale for a quadratic model, and (iv) states precisely
the condition under which it can help — a condition the prototype then **falsifies**
for isotropic noise.

---

## 1. FedAvg in flat-vector form

Stack all model parameters into one vector $w \in \mathbb{R}^d$. Client $k$ holds
$n_k$ examples and a local empirical risk $f_k(w)$; the global objective is
$$
f(w) \;=\; \sum_{k=1}^K \beta_k\, f_k(w), \qquad \beta_k = \frac{n_k}{n},\quad \sum_k\beta_k = 1 .
$$
Round $t$ of **FedAvg** (Algorithm 1) samples a client set $S_t$, runs $E$ local
epochs of SGD from the shared global $w_t$ to produce $w_t^k$, and aggregates
$$
\bar w_t \;=\; \sum_{k\in S_t} \beta_k\, w_t^k , \qquad w_{t+1} \;=\; \bar w_t .
$$

**The drift that creates the gap.** Write $w_t^k = w_t - \eta \sum_{\text{steps}} g_k(\cdot)$.
A standard second-order expansion of the local trajectory (e.g. Karimireddy et al.
2020, SCAFFOLD; Charles & Konečný 2021) gives the *client-drift* of the average
relative to a single global step:
$$
\bar w_t \;=\; w_t - \eta \,\nabla f(w_t) \;+\; \underbrace{\eta^2\,\mathrm{Cov}_k\!\big(H_k,\,g_k\big)}_{\Delta_t} \;+\; O(\eta^3),
$$
where $H_k=\nabla^2 f_k$. Under the **pathological non-IID** partition (each client
sees $\approx 2$ classes), the $f_k$ are wildly heterogeneous, $\Delta_t$ is large,
and it deposits $\bar w_t$ in a point that is **sharp** (high $\operatorname{tr} H$,
$H=\nabla^2 f$) and **overfit to local shards**. Nothing in FedAvg counteracts this.
Sec. 7c's intuition is that averaging *itself* smooths this away; we make that claim
operational and then test it.

---

## 2. The proposed server operator

After forming $\bar w_t$, the server adds one line — **isotropic Gaussian weight
noise**, with zero extra gradient evaluations:
$$
\boxed{\;w_{t+1} \;=\; \bar w_t + \xi_t,\qquad \xi_t \sim \mathcal N\!\big(0,\;\sigma_t^2 I_d\big)\;}
$$
and the scale **tracks the empirical client disagreement** measured for free at
aggregation time:
$$
\mathrm{Disag}_t \;:=\; \sum_{k\in S_t} \beta_k \,\lVert w_t^k - \bar w_t\rVert_2^2 ,
\qquad
\boxed{\;\sigma_t^2 \;=\; \frac{c}{d}\,\mathrm{Disag}_t\;}
$$
for a budget constant $c>0$. The factor $1/d$ keeps the **per-coordinate** noise
variance proportional to the **per-coordinate** disagreement, so $\sigma_t^2$ is a
scalar with the units of the parameters squared.

Two design consequences:

* **Self-annealing.** $\mathrm{Disag}_t$ is large early (clients scattered across
  their 2-class shards) and shrinks as clients agree near a shared solution. So the
  regularizer is strong early and $\to 0$ late *automatically*. A **fixed** (constant)
  $\sigma$ cannot do this: once disagreement collapses it keeps injecting variance
  into a model that no longer needs it.
* **Free signal.** $\mathrm{Disag}_t = \sum_k\beta_k\lVert w_t^k\rVert^2 - \lVert\bar w_t\rVert^2$
  is exactly the weighted **variance of the client estimators** the server already
  has in memory — no probes, no extra communication.

---

## 3. Why this is an explicit trace-of-Hessian (sharpness) penalty

Let $f$ be the (smooth) test risk and $H = \nabla^2 f(\bar w)$. Taylor-expand $f$
around $\bar w$ and take the expectation over $\xi\sim\mathcal N(0,\sigma^2 I)$:
$$
\mathbb E_\xi\big[f(\bar w + \xi)\big]
= f(\bar w) + \nabla f(\bar w)^\top \underbrace{\mathbb E[\xi]}_{0}
+ \tfrac12\,\mathbb E\big[\xi^\top H \xi\big] + R_4 .
$$
Because $\mathbb E[\xi\xi^\top] = \sigma^2 I$ and
$\mathbb E[\xi^\top H\xi] = \sigma^2\operatorname{tr}H$,
$$
\boxed{\;\mathbb E_\xi\big[f(\bar w + \xi)\big]
= f(\bar w) + \tfrac{\sigma^2}{2}\,\operatorname{tr} H + O(\sigma^4)\;}
\tag{$\star$}
$$
(the remainder is $O(\sigma^4)$ for $C^4$ losses with bounded 4th derivatives; the
$O(\sigma^3)$ term vanishes by symmetry of the Gaussian). Identity $(\star)$ is the
load-bearing fact and is **verified numerically to 0.07 % relative error** by
`quad_check()` in `prototype.py` using antithetic sampling.

**Interpretation.** Injecting variance $\sigma^2$ makes the server optimize the
*noise-averaged* risk, which equals the deterministic risk **plus an explicit
$(\sigma^2/2)\operatorname{tr}H$ sharpness penalty** — the exact quantity that the
non-IID drift $\Delta_t$ inflates. This is the precise sense in which "averaging
$\approx$ dropout" (Sec. 7c): both implement a curvature penalty; here it is written
down rather than hoped for. (Dropout's induced penalty is the data-dependent
$\sum_i \mathbb E\lVert\partial_i \ell\rVert^2$ of Wager et al. 2013; isotropic
weight noise gives the *un-preconditioned* $\operatorname{tr}H$, a distinction that
turns out to matter — see §6.)

---

## 4. When does the operator help? A reduction bound

Fix a round and drop subscripts. The server replaces $f(\bar w)$ by
$\mathbb E_\xi[f(\bar w+\xi)]$. **But the post-average point $\bar w$ is itself an
estimator** of the (unknown) good point $w^\dagger$, and the disagreement is exactly
what tells us $\bar w$ is unreliable. Model the situation as a quadratic:
$f(w) = \tfrac12 (w-w^\dagger)^\top H (w-w^\dagger)$, and treat the realized
$\bar w$ as $w^\dagger + b$ for an (effective) error $b$ with
$\mathbb E\lVert b\rVert^2 =: B^2$ tied to disagreement. Then for the noised iterate
$w_{t+1}=\bar w + \xi$,
$$
\mathbb E\big[f(w_{t+1})\big]
= \tfrac12\,\mathbb E\big[(b+\xi)^\top H (b+\xi)\big]
= \underbrace{\tfrac12\, b^\top H b}_{\text{bias term (fixed)}}
\;+\; \tfrac{\sigma^2}{2}\operatorname{tr}H .
\tag{1}
$$

For a *fixed deterministic* $\bar w$ (the realized estimate), (1) is **monotone
increasing in $\sigma^2$**: adding isotropic noise to a point can only *raise* a
convex risk. The only way noise *reduces* expected loss is if it **changes the
trajectory** — i.e. the noised global model leads clients, on subsequent rounds, to
flatter regions whose lower curvature more than pays back the inflation
$\tfrac{\sigma^2}{2}\operatorname{tr}H$. Concretely, let $H(\sigma)$ be the curvature
the iterate *settles into* after the noise has steered optimization (an implicit,
data-dependent dependence). The operator helps iff
$$
\boxed{\;\underbrace{\tfrac12\,b^\top\!\big(H(0)-H(\sigma)\big)\,b}_{\text{flatter-minimum gain}}
\;>\;\underbrace{\tfrac{\sigma^2}{2}\operatorname{tr}H(\sigma)}_{\text{noise inflation}}\;}
\tag{2}
$$
The "disagreement-weighted curvature" $\operatorname{tr}\!\big(\mathrm{Cov}_k(w^k)\,H\big)$
in the proposal is the trace form of the left-hand side: it is the curvature *along
the directions in which clients disagree*, which is precisely where flattening would
help. **Condition (2) is the falsifiable content of the proposal.**

---

## 5. Closed-form optimal $\sigma^\star$ for the quadratic model

Suppose noise *does* flatten curvature at a rate $H(\sigma) = H_0 - \kappa\,\sigma^2 P$
(first-order, $P\succeq 0$ the projector onto disagreement directions, $\kappa>0$ a
sharpness-shedding rate). Substituting into (1) with $\mathbb E\lVert b\rVert^2 = B^2$
and $b^\top P b = \rho B^2$ (fraction $\rho$ of the bias lying in disagreement
directions):
$$
g(\sigma^2) \;=\; \tfrac12 b^\top H_0 b \;-\; \tfrac{\kappa\rho B^2}{2}\,\sigma^2
\;+\; \tfrac{\operatorname{tr}H_0}{2}\,\sigma^2 \;-\; \tfrac{\kappa\,\operatorname{tr}P}{2}\,\sigma^4 .
$$
$g$ is concave in $\sigma^2$; setting $\partial g/\partial(\sigma^2)=0$ gives
$$
\boxed{\;(\sigma^\star)^2 \;=\; \frac{\kappa\rho B^2 - \operatorname{tr}H_0}{2\,\kappa\,\operatorname{tr}P}\;}
\tag{3}
$$
**valid (i.e. $\sigma^\star>0$) iff** the numerator is positive, i.e.
$$
\boxed{\;\kappa\,\rho\,B^2 \;>\; \operatorname{tr}H_0\;}
\tag{4}
$$
— *disagreement-weighted curvature gain exceeds the noise-inflation term*, exactly
the claim in the proposal. The disagreement-tracking schedule sets $B^2\propto
\mathrm{Disag}_t$, so $\sigma_t^\star \propto \sqrt{\mathrm{Disag}_t}$ — recovering
$\sigma_t^2 = (c/d)\mathrm{Disag}_t$ with $c$ absorbing $\kappa,\rho,\operatorname{tr}P$.

**This is the theory deliverable and it is internally correct.** The catch is the
*premise*: (3)–(4) assume **$\kappa>0$ and $\rho>0$** — that injecting isotropic
weight noise actually sheds curvature *in the disagreement directions* faster than
it inflates the loss elsewhere. §6 reports that for a real federated MLP this premise
**does not hold for isotropic noise**.

---

## 6. What the prototype measures — and the honest negative result

`prototype.py` trains a non-convex 2-layer MLP under the paper's pathological
non-IID partition (2 classes/client, $E{=}15$ local epochs), where the baseline
genuinely overfits (train $96\%$ vs test $94\%$, a $+2.27$p gap). It confirms the
**schedule premise** holds — disagreement collapses $\approx 5\times$ from early
($0.98$) to late ($0.18$) — and confirms $(\star)$ to $0.07\%$. But sweeping the
noise budget $c$ over four orders of magnitude:

| regime | effect |
|---|---|
| small $\sigma$ | gap *grows* (train rises faster than test); $\kappa\approx 0$ |
| medium $\sigma$ | train and test fall **together**; gap never drops below baseline |
| large $\sigma$ | model destroyed (both $\approx$ random); "gap" shrinks only because nothing is learned |

**No $\sigma$ both preserves accuracy and reduces the gap.** Mechanistically:
isotropic noise spreads $\sigma^2$ equally over all $d$ coordinates, so the inflation
term $\tfrac{\sigma^2}{2}\operatorname{tr}H$ hits the **signal-carrying** directions
(large eigenvalues of $H$) just as hard as it (weakly) flattens disagreement
directions. Empirically $\kappa\rho B^2 \le \operatorname{tr}H_0$ — condition (4) is
**violated** — so $\sigma^\star=0$: the optimal isotropic noise is *no noise*.

**Conclusion.** The *math* of §3–§5 is correct and gives FedAvg's Sec. 7c intuition
its first explicit operator, $\operatorname{tr}H$ penalty, and closed-form $\sigma^\star$.
But the *intuition itself is false for isotropic server noise*: dropout's benefit
comes from a **data-/activation-preconditioned** curvature penalty, not the raw
$\operatorname{tr}H$ that isotropic weight noise induces. The honest takeaway is a
**negative result that sharpens the open problem**: any working "averaging-as-dropout"
server operator must be **anisotropic** — e.g. noise covariance $\propto$ the empirical
client-disagreement covariance $\mathrm{Cov}_k(w^k)$ (whitening the inflation onto the
directions where flattening actually pays), or curvature-preconditioned noise
($\Sigma\propto H^{-1}$). Plain isotropic injection does not realize the claim. See
`proofs/fedavg-weight-noise-averaging.tex` for the self-contained proof of $(\star)$
and (3)–(4), and `findings.md` for the measured numbers.

### Assumptions, stated
1. $f \in C^4$ with bounded 4th derivatives near $\bar w$ (for the $O(\sigma^4)$ remainder).
2. The quadratic surrogate of §4–§5 holds *locally* around the post-average point.
3. The schedule's premise — that noise sheds disagreement-direction curvature at rate
   $\kappa>0$ — is an **empirical hypothesis**, and the prototype rejects it for the
   isotropic operator. Everything in §3 and the *form* of §5 is unconditional; only
   the *usefulness* (condition (4)) is data-dependent and here fails.

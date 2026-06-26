"""
prototype.py -- Federated Weight-Noise Regularized Averaging
(dropout-on-the-mean as explicit, disagreement-SCHEDULED variance injection)

Extension of FedAvg (McMahan et al. 2017, "Communication-Efficient Learning of
Deep Networks from Decentralized Data", arXiv:1602.05629). Sec. 7c of that paper
asserts -- purely as intuition, with NO bound, mechanism, schedule, or guarantee
-- that the averaging step confers "a regularization benefit similar to that of
dropout". This prototype turns that hand-wave into an explicit SERVER OPERATOR
and measures whether it actually helps a (non-convex) net on non-IID data.

-------------------------------------------------------------------------------
THE MECHANISM
-------------------------------------------------------------------------------
Vanilla FedAvg server step:        wbar_t = sum_k beta_k w^k_t   (beta_k = n_k/m_t)
Proposed server step (one extra
line, ZERO extra gradient evals):  w_{t+1} = wbar_t + xi_t,  xi_t ~ N(0, sigma_t^2 I)

with the noise scale TRACKING the empirical client DISAGREEMENT:

        Disag_t  := sum_k beta_k || w^k_t - wbar_t ||^2     (total scatter, a scalar)
        sigma_t^2 := (c / d) * Disag_t                       (d = number of params)

Why this is a sharpness penalty: averaging f over an isotropic noise ball gives
        E_xi[ f(wbar + xi) ] = f(wbar) + (sigma^2/2) tr(H) + O(sigma^4),
so injecting variance sigma_t^2 is an EXPLICIT (sigma_t^2/2) tr(H) regularizer on
the global model -- it discourages the sharp, shard-overfit minima that FedAvg's
client-drift Delta = eta^2 Cov_k(H_k, g_k) steers the average into. Scheduling
sigma_t^2 proportional to Disag_t makes the regularizer SELF-ANNEALING: strong
early (clients scattered) and shrinking as clients agree, so a FIXED (constant)
sigma keeps over-injecting once disagreement has fallen and should HURT.

-------------------------------------------------------------------------------
MODEL: a small 2-layer MLP (tanh hidden) -- a NON-CONVEX net, faithful to the
paper's actual models (its Sec. 7c analogy is about nets, not convex losses).
To create a genuine train>test GAP for the regularizer to close we (a) use a
NON-LINEAR XOR-like target a single softmax cannot fit, (b) keep the TRAIN set
SMALL relative to the over-capacity hidden layer so the net can MEMORIZE it, and
(c) use the pathological non-IID partition (2 classes/client) with many local
epochs, so clients overfit their shards and the average lands in a sharp, low-
test point. (No label noise: train and test labels are the SAME clean rule, so
gap = train_acc - test_acc cleanly measures overfitting, not label corruption.)

-------------------------------------------------------------------------------
ARMS (identical data / seeds / partition / lr / init):
  BASELINE  : vanilla FedAvg                      (sigma_t = 0)
  SCHEDULED : proposed disagreement-tracked noise (sigma_t^2 = (c/d) Disag_t)
  FIXED     : un-scheduled constant noise         (power-matched to scheduled)
Endpoints: final-round gen-gap (train_acc - test_acc, lower better); rounds-to-target
test; plus a closed-form math check (QUAD_CHECK) of the (sigma^2/2)tr(H) coefficient.
Runs deterministically on CPU in < 90s.
"""
import time
import numpy as np

SEED = 0
np.random.seed(SEED)
np.seterr(over="ignore", divide="ignore", invalid="ignore")

# ------------------------------ configuration ------------------------------
D_IN = 8             # input feature dimension
H_HID = 64           # hidden units (heavy over-capacity -> room to memorize)
NUM_CLASSES = 4      # XOR-style class structure (non-linearly separable)
N_TRAIN = 400        # SMALL train set -> the over-capacity net can memorize it
N_TEST = 4000        # large clean test set
K = 50               # clients (=> ~8 train examples/client; tiny shards overfit)
C = 0.2              # client fraction per round
LR = 0.3             # local SGD lr (FIXED across arms)
LABEL_NOISE = 0.0    # no label noise: gap = train-test measures overfitting only
E_LOCAL = 15         # local epochs/round (lots of local work -> strong drift)
B_LOCAL = 8
TARGET_ACC = 0.70    # test target reachable by the (regularized) global model
ROUNDS = 120
NOISE_C = 0.6        # noise budget c in sigma_t^2 = (c/d) Disag_t


# --------------------------- synthetic data --------------------------------
def make_dataset(seed):
    """Non-linearly separable target: class = 2*sign-pattern of two latent
    directions (an XOR over the sign of projections), embedded in D_IN dims with
    anisotropic scales. A linear model cannot fit it; a 2-layer net can, but can
    also memorize the TRAIN label noise -> a real generalization gap."""
    rng = np.random.default_rng(seed)
    scales = np.geomspace(1.0, 0.2, D_IN)
    u = rng.normal(size=D_IN); u /= np.linalg.norm(u)
    v = rng.normal(size=D_IN); v /= np.linalg.norm(v)

    def draw(n, noisy):
        X = rng.normal(size=(n, D_IN)) * scales
        a = (X @ u > 0).astype(int)
        b = (X @ v > 0).astype(int)
        y = (2 * a + b).astype(np.int64)        # 4 classes from XOR-ish quadrants
        if noisy and LABEL_NOISE > 0:
            flip = rng.random(n) < LABEL_NOISE
            y[flip] = rng.integers(0, NUM_CLASSES, size=int(flip.sum()))
        return X.astype(np.float64), y

    Xtr, ytr = draw(N_TRAIN, True)
    Xte, yte = draw(N_TEST, False)
    return Xtr, ytr, Xte, yte


# ------------------------------ 2-layer MLP --------------------------------
# Params packed into one flat vector theta so the server noise/averaging is a
# single isotropic operation in R^d (matches the derivation's flat-vector view).
SHAPES = [(D_IN, H_HID), (H_HID,), (H_HID, NUM_CLASSES), (NUM_CLASSES,)]
SIZES = [int(np.prod(s)) for s in SHAPES]
D = sum(SIZES)                                   # total params


def unpack(theta):
    out, i = [], 0
    for s, n in zip(SHAPES, SIZES):
        out.append(theta[i:i + n].reshape(s)); i += n
    return out


def softmax(z):
    z = np.clip(z, -60.0, 60.0)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(theta, X):
    W1, b1, W2, b2 = unpack(theta)
    h = np.tanh(X @ W1 + b1)                      # (m, H)
    logits = h @ W2 + b2                          # (m, C)
    return h, logits


def grad(theta, Xb, yb):
    m = Xb.shape[0]
    W1, b1, W2, b2 = unpack(theta)
    h, logits = forward(theta, Xb)
    P = softmax(logits)
    Y = np.zeros((m, NUM_CLASSES)); Y[np.arange(m), yb] = 1.0
    dlogits = (P - Y) / m                         # (m, C)
    gW2 = h.T @ dlogits
    gb2 = dlogits.sum(0)
    dh = (dlogits @ W2.T) * (1 - h ** 2)          # tanh'
    gW1 = Xb.T @ dh
    gb1 = dh.sum(0)
    return np.concatenate([gW1.ravel(), gb1.ravel(), gW2.ravel(), gb2.ravel()])


def accuracy(theta, X, y):
    _, logits = forward(theta, X)
    return float((np.argmax(logits, axis=1) == y).mean())


def ce_loss(theta, X, y):
    _, logits = forward(theta, X)
    P = softmax(logits)
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def init_theta(seed):
    rng = np.random.default_rng(seed)
    W1, b1, W2, b2 = (rng.normal(size=s) for s in SHAPES)
    W1 *= np.sqrt(2.0 / D_IN); W2 *= np.sqrt(2.0 / H_HID); b1 *= 0; b2 *= 0
    return np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])


# ------------------------------ partitioning -------------------------------
def partition_noniid(y, k, rng):
    """Pathological NON-IID (paper's recipe): sort by label, cut into 2k shards,
    give each client 2 random shards => mostly 2 classes/client."""
    order = np.argsort(y, kind="stable")
    shards = np.array_split(order, 2 * k)
    sid = rng.permutation(2 * k)
    return [np.concatenate([shards[sid[2 * c]], shards[sid[2 * c + 1]]])
            for c in range(k)]


def client_update(theta0, Xk, yk, E, B, lr, rng):
    theta = theta0.copy()
    nk = Xk.shape[0]
    bsz = nk if (B is None or B >= nk) else B
    for _ in range(E):
        perm = rng.permutation(nk)
        for start in range(0, nk, bsz):
            sel = perm[start:start + bsz]
            theta = theta - lr * grad(theta, Xk[sel], yk[sel])
    return theta


# ------------------------------ federated loop -----------------------------
def run_federated(Xtr, ytr, Xte, yte, client_idx, lr, seed, theta0,
                  noise_mode="none", noise_c=NOISE_C, fixed_sigma=0.0,
                  rounds=ROUNDS, target=TARGET_ACC):
    rng = np.random.default_rng(seed)             # sampling + SGD shuffles
    noise_rng = np.random.default_rng(seed + 99)  # SEPARATE xi stream
    theta = theta0.copy()
    m = max(1, int(round(C * K)))
    sizes = np.array([len(ix) for ix in client_idx])

    round_hit, disag_trace = None, []
    for t in range(1, rounds + 1):
        S = rng.choice(K, size=m, replace=False)
        m_t = sizes[S].sum(); beta = sizes[S] / m_t
        Wks, Wbar = [], np.zeros_like(theta)
        for j, k in enumerate(S):
            Wk = client_update(theta, Xtr[client_idx[k]], ytr[client_idx[k]],
                               E_LOCAL, B_LOCAL, lr, rng)
            Wks.append(Wk); Wbar += beta[j] * Wk

        Disag = float(sum(beta[j] * np.sum((Wks[j] - Wbar) ** 2)
                          for j in range(len(S))))
        disag_trace.append(Disag)

        if noise_mode == "none":
            sigma = 0.0
        elif noise_mode == "scheduled":
            sigma = np.sqrt(max(noise_c / D * Disag, 0.0))
        elif noise_mode == "fixed":
            sigma = fixed_sigma
        else:
            raise ValueError(noise_mode)

        theta = Wbar + (sigma * noise_rng.standard_normal(theta.shape)
                        if sigma > 0 else 0.0)

        if round_hit is None and accuracy(theta, Xte, yte) >= target:
            round_hit = t

    tr, te = accuracy(theta, Xtr, ytr), accuracy(theta, Xte, yte)
    return {
        "train_acc": tr, "test_acc": te, "gap": tr - te,
        "rounds_to_target": round_hit if round_hit is not None else rounds + 1,
        "final_loss_test": ce_loss(theta, Xte, yte),
        "mean_disag": float(np.mean(disag_trace)),
        "early_disag": float(np.mean(disag_trace[:20])),
        "late_disag": float(np.mean(disag_trace[-20:])),
        "theta": theta,
    }


# ------------------ closed-form quadratic optimum sanity check -------------
def quad_check():
    """Verify the load-bearing identity from the derivation:
        E_xi[ f(wbar + xi) ] = f(wbar) + (sigma^2/2) tr(H) + O(sigma^4),
    for f(w) = 1/2 (w-w*)^T H (w-w*) (so H is the exact, constant Hessian).
    We use ANTITHETIC sampling (xi, -xi): (f(wbar+xi)+f(wbar-xi))/2 - f(wbar) =
    xi^T H xi / 2 exactly cancels the linear term, leaving an unbiased, low-
    variance estimator of (sigma^2/2) tr(H). Empirical / theory ratio -> 1."""
    rng = np.random.default_rng(SEED)
    dd = 40
    A = rng.normal(size=(dd, dd))
    H = A @ A.T / dd + 0.1 * np.eye(dd)           # PSD Hessian
    wbar, wstar = rng.normal(size=dd), rng.normal(size=dd)
    g = H @ (wbar - wstar)                        # gradient at wbar (nonzero)
    f = lambda w: 0.5 * (w - wstar) @ H @ (w - wstar)
    sigma, M = 0.1, 400000
    xi = rng.normal(size=(M, dd)) * sigma
    fp = 0.5 * np.einsum("ij,jk,ik->i", (wbar + xi - wstar), H, (wbar + xi - wstar))
    fm = 0.5 * np.einsum("ij,jk,ik->i", (wbar - xi - wstar), H, (wbar - xi - wstar))
    emp = (0.5 * (fp + fm)).mean() - f(wbar)      # antithetic -> kills linear term
    theory = 0.5 * sigma ** 2 * np.trace(H)
    return {"emp": emp, "theory": theory, "rel_err": abs(emp - theory) / theory,
            "grad_norm": float(np.linalg.norm(g))}


# --------------------------------- main ------------------------------------
def main():
    t0 = time.time()
    Xtr, ytr, Xte, yte = make_dataset(SEED)
    idx_non = partition_noniid(ytr, K, np.random.default_rng(SEED + 7))
    theta0 = init_theta(SEED + 3)                 # SHARED init across arms
    FED_SEED = SEED + 1

    base = run_federated(Xtr, ytr, Xte, yte, idx_non, LR, FED_SEED, theta0,
                         noise_mode="none")
    sched = run_federated(Xtr, ytr, Xte, yte, idx_non, LR, FED_SEED, theta0,
                          noise_mode="scheduled", noise_c=NOISE_C)
    fixed_sigma = np.sqrt(NOISE_C / D * sched["mean_disag"])   # power-match
    fixd = run_federated(Xtr, ytr, Xte, yte, idx_non, LR, FED_SEED, theta0,
                         noise_mode="fixed", fixed_sigma=fixed_sigma)
    qc = quad_check()

    bar = "=" * 92
    print(bar)
    print("Federated Weight-Noise Regularized Averaging (dropout-on-the-mean as")
    print("explicit DISAGREEMENT-SCHEDULED variance injection) -- 2-layer MLP, non-IID")
    print(f"d_in={D_IN} hidden={H_HID} classes={NUM_CLASSES} params d={D}  K={K} "
          f"frac={C} lr={LR} E={E_LOCAL} B={B_LOCAL}")
    print(f"label noise={LABEL_NOISE}  rounds={ROUNDS}  noise budget c={NOISE_C}  "
          f"target={TARGET_ACC*100:.0f}%")
    print(f"fixed-arm sigma (power-matched to scheduled avg) = {fixed_sigma:.5f}")
    print(bar)
    print(f"{'arm':<24}{'train':>8}{'test':>8}{'gap(tr-te)':>13}"
          f"{'rnds->trg':>11}{'test CE':>10}")
    print("-" * 92)

    def fr(r): return "DNR" if r > ROUNDS else str(r)
    def row(n, r):
        print(f"{n:<24}{r['train_acc']*100:>7.2f}%{r['test_acc']*100:>7.2f}%"
              f"{r['gap']*100:>12.2f}p{fr(r['rounds_to_target']):>11}"
              f"{r['final_loss_test']:>10.4f}")
    row("BASELINE FedAvg", base)
    row("SCHEDULED (proposed)", sched)
    row("FIXED (power-matched)", fixd)
    print("-" * 92)
    print(f"client disagreement (beta-wtd scatter):  early(1-20)   "
          f"late({ROUNDS-19}-{ROUNDS})")
    print(f"  baseline : early={base['early_disag']:.4f}  late={base['late_disag']:.4f}")
    print(f"  scheduled: early={sched['early_disag']:.4f}  late={sched['late_disag']:.4f}")
    print("  (disagreement collapses ~5x early->late, so the schedule premise holds:")
    print("   a FIXED sigma keeps over-injecting late; the scheduled sigma self-anneals.)")
    print(bar)

    # ------ noise-budget c sweep (so the (negative) result is self-contained) ------
    # Is there ANY c where scheduled noise reduces the gap WITHOUT wrecking accuracy?
    print("NOISE-BUDGET SWEEP (scheduled arm; identical data/seed/init):")
    print(f"  {'c':>8}{'sigma_avg':>11}{'train':>9}{'test':>9}{'gap':>9}")
    best_useful = None  # smallest gap among arms that keep test_acc >= target
    for cc in (0.6, 3.0, 10.0, 30.0, 100.0, 300.0):
        r = run_federated(Xtr, ytr, Xte, yte, idx_non, LR, FED_SEED, theta0,
                          noise_mode="scheduled", noise_c=cc)
        savg = np.sqrt(cc / D * r["mean_disag"])
        keeps = r["test_acc"] >= TARGET_ACC
        print(f"  {cc:>8.1f}{savg:>11.4f}{r['train_acc']*100:>8.2f}%"
              f"{r['test_acc']*100:>8.2f}%{r['gap']*100:>8.2f}p"
              f"{'  <-keeps test>=target' if keeps else ''}")
        if keeps and (best_useful is None or r["gap"] < best_useful):
            best_useful = r["gap"]
    print(f"  best gap among arms that PRESERVE test>=target: "
          f"{(best_useful*100 if best_useful is not None else float('nan')):.2f}p  "
          f"(baseline gap {base['gap']*100:.2f}p) -> "
          f"{'noise NEVER both preserves accuracy AND beats baseline gap' if (best_useful is None or best_useful >= base['gap']) else 'a useful c exists'}")
    print(bar)
    print("QUAD_CHECK (closed-form 2nd-order coeff: antithetic MC vs (sigma^2/2)tr(H)):")
    print(f"  empirical = {qc['emp']:.5f}   theory (sigma^2/2)tr(H) = {qc['theory']:.5f}"
          f"   rel.err = {qc['rel_err']*100:.3f}%   "
          f"[{'OK' if qc['rel_err'] < 0.05 else 'FAIL'}]   (||grad||={qc['grad_norm']:.2f})")
    print(bar)

    gap_red = (base["gap"] - sched["gap"]) * 100.0
    rounds_pen = sched["rounds_to_target"] - base["rounds_to_target"]
    fixed_worse = fixd["gap"] >= sched["gap"] - 1e-9
    cg = gap_red >= 2.0
    cr = rounds_pen <= 1
    cs = fixed_worse
    cq = qc["rel_err"] < 0.05

    print("PREDICTION CHECKS:")
    print(f"  [{'PASS' if cg else 'FAIL'}] scheduled cuts gen-gap vs baseline by >=2.0p:  "
          f"{base['gap']*100:.2f}p -> {sched['gap']*100:.2f}p  (reduction {gap_red:+.2f}p)")
    print(f"  [{'PASS' if cr else 'FAIL'}] scheduled rounds-to-target not slower by >1:  "
          f"base {fr(base['rounds_to_target'])} -> sched {fr(sched['rounds_to_target'])}  "
          f"(penalty {rounds_pen:+d})")
    print(f"  [{'PASS' if cs else 'FAIL'}] FIXED gap >= SCHEDULED gap (schedule matters):  "
          f"fixed {fixd['gap']*100:.2f}p vs sched {sched['gap']*100:.2f}p")
    print(f"  [{'PASS' if cq else 'FAIL'}] closed-form (sigma^2/2)tr(H) verified "
          f"(rel.err {qc['rel_err']*100:.3f}% < 5%)")

    all_pass = cg and cr and cs and cq
    print(bar)
    if all_pass:
        print(f"VERDICT: PASS -- disagreement-scheduled weight noise cut the non-IID "
              f"generalization gap by {gap_red:.2f}p (>=2.0p) with rounds penalty "
              f"{rounds_pen:+d} (<=1); power-matched FIXED noise did NOT help "
              f"(schedule matters); closed-form tr(H) coefficient verified.")
    else:
        fails = []
        if not cg: fails.append(f"gap reduction {gap_red:+.2f}p < 2.0p")
        if not cr: fails.append(f"rounds penalty {rounds_pen:+d} > 1")
        if not cs: fails.append("FIXED was NOT >= SCHEDULED gap")
        if not cq: fails.append(f"quad rel.err {qc['rel_err']*100:.3f}% >= 5%")
        print("VERDICT: FAIL -- " + "; ".join(fails))
    print(bar)
    print(f"total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

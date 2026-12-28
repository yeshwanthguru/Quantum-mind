# Robot decision layer

## Human-model ensemble

Fit $M$ human models (quantum-like, Bayes, anchoring) to the answers so far and weight them by BIC,
$w_m \propto \exp\bigl(-\tfrac12(\mathrm{BIC}_m - \min\mathrm{BIC})\bigr)$. The predicted answer distribution is
the mixture $\bar p = \sum_m w_m p_m$ and its uncertainty has two parts, in bits:

$$
H(\bar p) = -\sum_o \bar p_o \log_2 \bar p_o, \qquad
\mathrm{JS}_w = H(\bar p) - \sum_m w_m H(p_m) \ \ \text{(model disagreement)} .
$$

`total_bits` $= H(\bar p) + \mathrm{JS}_w$. (`HumanModelEnsemble`)

**Unprimed rates.** The "yes" rate of a question before the other question can influence it is
estimated from the people who answered it first (`estimate_unprimed_rates`).

## Ask or act

With success probability $p$ for acting now, error cost $C_e$ and asking cost $C_a$ (asking is assumed to
remove the doubt):

$$
\mathbb{E}[\text{cost of acting}] = C_e\,(1 - p), \qquad
\text{ask} \iff C_e(1 - p) > C_a \ \ \text{or}\ \ \mathrm{JS}_w > \delta_{\max},
$$

so the break-even confidence is $p^* = 1 - C_a/C_e$. (`ask_or_act`)

**Risk-aware version** (`risk_aware_ask_or_act`): $C_e$ comes from the hazard level
($2, 10, 100, 1000$ for low, medium, high, critical), the confidence used is
$p = \min(\hat p, p_{\mathrm{lower}})$ when a lower bound is available, and the robot also asks whenever
$1 - p > r_{\max}$.

## Calibration measures

Bin the confidences $c_i$ into $B$ equal-width bins $\mathcal{B}_b$; with accuracy $\mathrm{acc}_b$ and mean
confidence $\mathrm{conf}_b$ in each bin,

$$
\mathrm{ECE} = \sum_b \frac{\lvert\mathcal{B}_b\rvert}{n}\,\bigl\lvert \mathrm{acc}_b - \mathrm{conf}_b \bigr\rvert, \qquad
\mathrm{MCE} = \max_b \bigl\lvert \mathrm{acc}_b - \mathrm{conf}_b \bigr\rvert, \qquad
\mathrm{Brier} = \frac1n\sum_i (c_i - y_i)^2 .
$$

## Recalibration

- **Platt scaling**: $\hat c = \sigma\bigl(a\,\mathrm{logit}(c) + b\bigr)$, with $a, b$ fitted by logistic
  regression on held-out data.
- **Temperature scaling**: $\hat p = \mathrm{softmax}(\log p / T)$, with one $T > 0$ that minimises the
  held-out negative log-likelihood; $T > 1$ softens over-confident outputs.
- **Isotonic regression**: the non-decreasing step function $g$ minimising $\sum_i (g(c_i) - y_i)^2$,
  found by the pool-adjacent-violators algorithm.

## Split conformal prediction sets

On calibration data $(x_i, y_i)_{i=1}^n$ the non-conformity score is $s_i = 1 - \hat p_{y_i}(x_i)$. With

$$
\hat q = s_{(\lceil (n + 1)(1 - \alpha)\rceil)}
$$

(the $\lceil (n+1)(1-\alpha)\rceil$-th smallest score), the set $C(x) = \{y : 1 - \hat p_y(x) \le \hat q\}$
satisfies $\Pr\{y \in C(x)\} \ge 1 - \alpha$ for exchangeable data, whatever the classifier. A set with
more than one label is a reason to ask.

**Adaptive sets for one person's answers.** Within an interaction the answers are not exchangeable,
because the person changes. Adaptive conformal inference keeps a working level $\alpha_t$: the set at
time $t$ uses the $\lceil (n_t+1)(1-\alpha_t)\rceil$-th smallest of the $n_t$ scores seen so far (every
answer if $\alpha_t \le 0$ or no score yet, none if $\alpha_t \ge 1$), and after the answer

$$
\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t), \qquad \mathrm{err}_t = \mathbb 1\{y_t \notin C_t\}.
$$

For any sequence of answers, $\bigl|\tfrac1T\sum_{t=1}^T \mathrm{err}_t - \alpha\bigr| \le
\dfrac{\max(\alpha_1, 1-\alpha_1) + \gamma}{\gamma T}$ (Gibbs and Candès, 2021). (`AdaptiveConformalSets`)

## Exact bounds and online monitoring

For $k$ successes in $n$ trials, the Clopper-Pearson interval at level $1 - \alpha$ is

$$
\Bigl[\ \mathrm{Beta}^{-1}\bigl(\tfrac\alpha2;\ k,\ n - k + 1\bigr),\ \ \mathrm{Beta}^{-1}\bigl(1 - \tfrac\alpha2;\ k + 1,\ n - k\bigr)\Bigr].
$$

`CalibrationMonitor` keeps these counts per confidence bin and returns the bin's success rate and its
lower bound, which `risk_aware_ask_or_act` uses as $p_{\mathrm{lower}}$.

## Confidence gate

With calibrated confidences $\hat c_k$ and costs $\mathrm{cost}_k$,

$$
k^* = \arg\max_k\ \hat c_k - \lambda\,\mathrm{cost}_k .
$$

With a budget $\bar B$ over a window of $W$ calls, only modules whose cost fits the remaining headroom
$\bar B\,(w + 1) - \sum_{\text{last } w}\mathrm{cost}$ are eligible. (`ConfidenceGate`)

## Meta-calibrated gate

Each module reports $c_k = p_k + b_k + \varepsilon$ with a task-specific offset $b_k$. After a call with
outcome $y \in \{0, 1\}$, $c_k - y$ is an unbiased sample of $b_k$, and the gate keeps

$$
\hat b_k = \frac{n_0\,\mu_k + \sum (c_k - y)}{n_0 + n_k}, \qquad
k^* = \arg\max_k\ c_k - \hat b_k - \lambda\,\mathrm{cost}_k
$$

(with probability $\epsilon$ it explores at random). The prior is meta-learned from earlier tasks
(empirical Bayes, `meta_fit_offsets`): $\mu_k$ is the mean of the per-task offset estimates, and

$$
n_0 = \frac{\sigma^2_{\text{within}}}{\sigma^2_{\text{between}}}, \qquad
\sigma^2_{\text{between}} = \operatorname{Var}_{\text{tasks}}(\hat b_k) - \frac{\sigma^2_{\text{within}}}{\bar n_k},
$$

clipped to $[1, 200]$: many pseudo-observations when tasks agree, few when they differ.

## Question planning (value of information)

With a posterior $p(h)$ over hypotheses, an answer model $p(a \mid h, q, \text{history})$ and error cost
$C_e$,

$$
\mathrm{VOI}(q) = C_e\bigl(1 - \max_h p(h)\bigr) - \sum_{a\in\{0,1\}} p(a \mid q)\, C_e\bigl(1 - \max_h p(h \mid a)\bigr),
\qquad p(a \mid q) = \sum_h p(h)\,p(a \mid h, q).
$$

The planner asks $\arg\max_q \mathrm{VOI}(q)$ when it exceeds the asking cost and otherwise acts on the
MAP hypothesis; after each answer it updates $p(h) \propto p(h)\,p(a \mid h, q, \text{history})$. The
information gain $I(q) = H(h) - \mathbb{E}_a H(h \mid a)$ is also reported. (`QuestionPlanner`)

**Answer models.** *Projective*: hypothesis $h$ is a state $\psi_h$, questions are projectors, and the
likelihood of an answer sequence is $\lVert P^{(a_m)}_{q_m}\cdots P^{(a_1)}_{q_1}\psi_h\rVert^2$ (order
dependent). *Independent*: a fixed table $r_{hq} = P(\text{yes} \mid h, q)$ and
$\prod_k r_{hq_k}^{a_k}(1 - r_{hq_k})^{1 - a_k}$ (order free). `order_free()` builds the independent model
with each question's first-position rates.

## Personalisation (partial pooling)

Each person $i$ has free parameters $x_i$ (the unconstrained transforms of the model parameters). With a
population prior $\mathcal{N}(\mu, \Sigma)$,

$$
\hat x_i = \arg\min_x\ -\log L_i(x) + \tfrac12 (x - \mu)^T\Sigma^{-1}(x - \mu).
$$

With few answers $\hat x_i \approx \mu$; with many, it approaches the person's maximum-likelihood estimate.
The prior is estimated from per-person fits, $\hat\mu = \bar x$, $\hat\Sigma = \operatorname{Cov}(x_i)$ plus a
small ridge. (`PopulationPrior`, `fit_map`)

With `method='online'` the person's parameters keep a full posterior: particles
$x^{(j)} \sim \mathcal N(\hat\mu, \hat\Sigma)$ reweighted by every answer, as in
{class}`~quantum_mind.core.online.OnlinePersonModel` (equations on the {doc}`core page <core>`), which also
gives credible intervals for the person's parameters.

## Hierarchical Bayesian inference

Person $i$ has free parameters $x_i\in\mathbb R^k$ and answer counts $y_i$. The model is

$$
y_i \mid x_i \sim \prod_c \mathrm{Mult}\bigl(n_{ic}, p_c(x_i)\bigr),\qquad x_i \mid \mu,\Sigma \sim \mathcal N(\mu,\Sigma),\qquad
\Sigma \sim \mathcal W^{-1}(\Psi_0,\nu_0),\quad \mu\mid\Sigma \sim \mathcal N(0, \Sigma/\kappa_0),
$$

with $\nu_0 = k+3$ and $\Psi_0 = s^2 I$ (so $\mathbb E\,\Sigma = s^2 I$). Given the $x_i$, $(\mu,\Sigma)$ is
normal-inverse-Wishart with $\kappa_n = \kappa_0 + P$, $\nu_n = \nu_0 + P$, $\mu_n = P\bar x/\kappa_n$ and
$\Psi_n = \Psi_0 + \sum_i (x_i-\bar x)(x_i-\bar x)^T + \tfrac{\kappa_0 P}{\kappa_n}\bar x\bar x^T$, and is drawn exactly. Each $x_i$
then takes a random-walk Metropolis step with acceptance ratio
$\exp\bigl(\log L_i(x') - \log L_i(x_i) - \tfrac12[(x'-\mu)^T\Sigma^{-1}(x'-\mu) - (x_i-\mu)^T\Sigma^{-1}(x_i-\mu)]\bigr)$; its proposal
covariance adapts during warm-up only. Angle parameters (period $2\pi$) are kept on the copy nearest $\mu$.
Convergence: split-$\hat R$ and the effective sample size (Geyer's initial positive sequence) for every parameter
and for every predicted probability. Posterior predictive check: with
$T(y,x) = \sum_{i,c,o}(y_{ico} - n_{ic}p_{co}(x_i))^2/(n_{ic}p_{co}(x_i))$, the p-value is $\Pr\bigl(T(y^{\mathrm{rep}},x)\ge T(y,x)\bigr)$
over posterior draws. (`fit_hierarchical`, `posterior_predictive_check`)

References: Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian
Data Analysis* (3rd ed.). Gelman, A., Meng, X.-L., & Stern, H. (1996). Posterior predictive assessment of model
fitness via realized discrepancies. *Statistica Sinica*, 6, 733–807. Roberts, G. O., & Rosenthal, J. S. (2009).
Examples of adaptive MCMC. *Journal of Computational and Graphical Statistics*, 18(2), 349–367.

## Trust-aware hand-over

With trust belief $p_t = P(\text{trust})$ (from the open-system or Markov belief), failure cost $C_f$,
slow cost $C_s$, slow factor $s$, asking cost $C_a$ and waiting cost $C_w$:

$$
\begin{aligned}
\mathbb{E}C(\text{hand over}) &= C_f\,(1 - p_t), \qquad
\mathbb{E}C(\text{slow}) = C_s + s\,C_f\,(1 - p_t), \\
\mathbb{E}C(\text{ask}) &= C_a + p_t \cdot 0 + (1 - p_t)\,\min\{C_f,\ C_s + s\,C_f\}, \\
\mathbb{E}C(\text{wait}) &= C_w + \min\{\mathbb{E}C(\text{hand over}),\ \mathbb{E}C(\text{slow})\}.
\end{aligned}
$$

Asking is a one-step look-ahead: the answer collapses the belief to trust ($p_t = 1$) or distrust
($p_t = 0$), after which the better hand-over is chosen. The
policy takes the cheapest action; outcomes and answers update the belief (an answer collapses the
open-system belief). (`TrustAwareHandover`)

References: Howard (1966); Guo et al. (2017); Platt (1999); Zadrozny & Elkan (2002); Angelopoulos & Bates
(2023); Clopper & Pearson (1934); Efron & Morris (1975); Gelman & Hill (2007).

## Trust-aware task allocation

People $a$ and tasks $t$ with effort $C_{a,t}$, trust $\tau_a$ in the robot (from a trust model, or the lower
end of a credible interval for a cautious plan), reliance $r_t\in[0,1]$ of each task on the robot and cost
$F$ of a failed robot-assisted step. The expected cost is $\tilde C_{a,t} = C_{a,t} + F\,r_t\,(1-\tau_a)$, and
the allocation minimises

$$
E(x) = \sum_{a,t}\tilde C_{a,t}\,x_{a,t} + \lambda\sum_a\Bigl(\sum_t x_{a,t}\Bigr)^2
     + A\sum_t\Bigl(\sum_a x_{a,t} - 1\Bigr)^2, \qquad x_{a,t}\in\{0,1\},
$$

a QUBO (using $x^2 = x$, the workload square adds $\lambda$ to each diagonal entry and $2\lambda$ to each pair
of one person's tasks). For every valid assignment the penalty vanishes and $E$ is the expected cost plus
$\lambda$ times the sum of squared loads. (`trust_aware_allocation`, `expected_costs`)

References: Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift.
*Advances in Neural Information Processing Systems*, 34. Lucas, A. (2014). Ising formulations of many NP
problems. *Frontiers in Physics*, 2, 5.

## Asking when the question changes the person

The person's state is "yes" with belief $p$. An answer $a$ has likelihoods $\ell_a^1, \ell_a^0$; then "no" turns into "yes" with
probability $u$ and "yes" into "no" with probability $d$. After the answer the belief is
$b_a = \bigl(p\,\ell_a^1(1-d) + (1-p)\,\ell_a^0 u\bigr)/P(a)$. With $L(b)$ the cost of the best action at belief $b$, and $b_a^0$ the
belief for $u = d = 0$,

$$
V_{\text{ask}} = \underbrace{L(p) - \sum_a P(a) L(b_a^0)}_{\text{information}} +
\underbrace{\sum_a P(a)\bigl(L(b_a^0) - L(b_a)\bigr)}_{\text{change of state}} - c .
$$

$p$, $u$ and $d$ are identified by a trial that randomly asks some people and not others: people not asked give $p$, and in the
asked group the share ending in "yes" after each answer gives two equations for $u$ and $d$. (`ReactiveQuestion`,
`estimate_shift`)

## CCQDF hand-over decisions (prototype)

A complex field $\psi\in\mathbb C^{K}$ over $K$ actions starts uniform. Each ordered context channel $c_j$ is resized
to $z_j\in\mathbb R^K$ (unit length) and gives a Hermitian generator
$G_j = \mathrm{diag}(z_j) + \tfrac12\bigl(O_j + O_j^\dagger\bigr)$ with $O_j = z_j\,(\mathrm{roll}_j z_j)^\top \mathrm{diag}(e^{i\phi_k + ij\pi/5})$;
the field is $\psi \leftarrow e^{-iG_J}\cdots e^{-iG_1}\psi$, so channel order matters when the generators do not
commute. For each action $k$ a counterfactual field $\psi^{(k)} = e^{-0.45\,H_k}\psi$ with
$H_k = e_k\Re\psi^\top + \Re\psi\,e_k^\top + \mathrm{diag}(e_k(1+|\psi|))$ gives $p_k \propto |\psi^{(k)}_k|^2$, a risk
$r_k = 0.55(1-p_k) + 0.30\,H(|\psi^{(k)}|^2)/\log K + 0.15\,|\arg\psi^{(k)}_k|/\pi$ and an ask gain $g_k$. The score

$$
s_k = u_k p_k + \lambda\,\Re\bigl(\bar\psi_k\,\psi^{(k)}_k\bigr) - w\,r_k + 0.25\,g_k - \eta\,[k\neq k_{\text{prev}}]
$$

is set to $-\infty$ when $r_k$ exceeds the action's limit, and the action is the arg max of $\mathrm{softmax}(s/T)$ (ask
if every action is unsafe). The field carries over between decisions as $\psi \leftarrow \delta\psi_{\text{old}} + (1-\delta)\psi$.
All weights are hand-set; $\lambda = 0$ is the no-interference ablation. (`CCQDFModel`)

## PID profile supervisor (prototype)

Given profiles $(K_p, K_i, K_d)_m$ with operating envelopes $E_m$, a motor state $x$ first faces hard limits (speed,
current, temperature): if any is exceeded the safe profile is returned with a stop request. Otherwise the eligible set is
$\{m : x\in E_m\}$; with two or more, the context channels $(\tanh(e/s_e), \tanh(\dot e/s_{\dot e}))$,
$(\tanh(v/s_v), \tanh(L/s_L))$, $(\tanh(I/s_I), \tanh(\Theta/s_\Theta))$ and the profile preferences go to CCQDF, and a switch is
held back until the minimum dwell time has passed. (`QuantumCognitivePIDSupervisor`)

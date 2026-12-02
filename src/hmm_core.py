"""Scaled categorical HMM for independent, fixed-length DNA windows."""
from dataclasses import dataclass
import numpy as np


@dataclass
class HMM:
    pi: np.ndarray
    A: np.ndarray
    B: np.ndarray

    def validate(self):
        k = len(self.pi)
        if self.pi.shape != (k,) or self.A.shape != (k, k) or self.B.shape != (k, 4):
            raise ValueError('Invalid HMM dimensions')
        for x in (self.pi, self.A, self.B):
            if not np.isfinite(x).all() or np.any(x <= 0):
                raise ValueError('Probabilities must be positive and finite')
            if not np.allclose(x.sum(axis=-1), 1.0, atol=1e-10, rtol=0):
                raise ValueError('Probability rows must sum to one')
        return self


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def initialize(k, seed):
    rng = np.random.default_rng(seed)
    return HMM(rng.dirichlet(np.ones(k)),
               rng.dirichlet(np.ones(k), size=k),
               rng.dirichlet(np.ones(4), size=k)).validate()


def observations(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError('Expected nonempty (N, T) observations')
    if x.dtype.kind not in 'iu' or np.any(x < 0) or np.any(x > 3):
        raise ValueError('Observations must be integer codes 0–3')
    return x


def forward(h, x, retain=False):
    """Return log P(x) per row; optionally retain scaled forward messages."""
    x = observations(x)
    n, t = x.shape
    a = h.pi * h.B[:, x[:, 0]].T
    c = a.sum(axis=1)
    a /= c[:, None]
    ll = np.log(c)
    if retain:
        alpha = np.empty((t, n, len(h.pi)), dtype=np.float64)
        scales = np.empty((t, n), dtype=np.float64)
        alpha[0], scales[0] = a, c
    for i in range(1, t):
        a = (a @ h.A) * h.B[:, x[:, i]].T
        c = a.sum(axis=1)
        a /= c[:, None]
        ll += np.log(c)
        if retain:
            alpha[i], scales[i] = a, c
    if retain:
        return ll, alpha, scales
    return ll


def paired_loglik(h, ref, alt, centre=100):
    """Exact likelihoods sharing the unchanged left/right SNV context."""
    ref, alt = observations(ref), observations(alt)
    if ref.shape != alt.shape or not 0 <= centre < ref.shape[1]:
        raise ValueError('Invalid paired sequence shape or centre')
    if (np.any(ref[:, centre] == alt[:, centre]) or
            not np.array_equal(ref[:, :centre], alt[:, :centre]) or
            not np.array_equal(ref[:, centre+1:], alt[:, centre+1:])):
        raise ValueError('Expected exactly one substitution at the centre')
    n, t = ref.shape
    left = np.broadcast_to(h.pi, (n, len(h.pi))).copy()
    right = np.ones_like(left)
    left_log = np.zeros(n)
    right_log = np.zeros(n)
    # Predict state at the centre using all preceding observations.
    for i in range(centre):
        left *= h.B[:, ref[:, i]].T
        c = left.sum(axis=1)
        left /= c[:, None]
        left_log += np.log(c)
        left = left @ h.A
    # Suffix likelihood conditional on the state at the centre.
    for i in range(t-1, centre, -1):
        right = (right * h.B[:, ref[:, i]].T) @ h.A.T
        c = right.max(axis=1)
        right /= c[:, None]
        right_log += np.log(c)
    base = left * right
    log_ref_c = np.log((base * h.B[:, ref[:, centre]].T).sum(axis=1))
    log_alt_c = np.log((base * h.B[:, alt[:, centre]].T).sum(axis=1))
    common = left_log + right_log
    return common + log_ref_c, common + log_alt_c, log_alt_c - log_ref_c


def expectation(h, x, batch_size):
    """Sufficient statistics via scaled forward/backward; reset each window."""
    k = len(h.pi)
    initial = np.zeros(k)
    transitions = np.zeros((k, k))
    emissions = np.zeros((k, 4))
    total_ll = 0.0
    for start in range(0, len(x), batch_size):
        obs = x[start:start+batch_size]
        ll, alpha, scales = forward(h, obs, retain=True)
        total_ll += ll.sum()
        beta = np.ones((len(obs), k))
        for i in range(obs.shape[1]-1, -1, -1):
            gamma = alpha[i] * beta
            for j in range(k):
                emissions[j] += np.bincount(obs[:, i], weights=gamma[:, j], minlength=4)
            if i == 0:
                initial += gamma.sum(axis=0)
            else:
                weighted = beta * h.B[:, obs[:, i]].T / scales[i, :, None]
                transitions += alpha[i-1].T @ weighted * h.A
                beta = weighted @ h.A.T
    return total_ll, initial, transitions, emissions


def objective(h, ll, smoothing):
    # Dirichlet(alpha = 1 + smoothing) log-prior, ignoring constants.
    return float(ll + smoothing * sum(np.log(v).sum() for v in (h.pi, h.A, h.B)))


def fit(h, x, iterations=12, batch_size=1024, smoothing=1.0, tol=1e-6, verbose=True):
    """Baum–Welch with positive pseudocounts; monitor penalized objective."""
    x = observations(x)
    h.validate()
    if iterations < 1 or batch_size < 1 or smoothing <= 0 or tol < 0:
        raise ValueError('Invalid training configuration')
    history = []
    previous = None
    for step in range(iterations+1):
        if step < iterations:
            ll, initial, transitions, emissions = expectation(h, x, batch_size)
        else:
            ll = sum(forward(h, x[i:i+batch_size]).sum()
                     for i in range(0, len(x), batch_size))
        score = objective(h, ll, smoothing)
        if not np.isfinite(score):
            raise RuntimeError('Nonfinite objective')
        if previous is not None and score < previous - 1e-8 * max(1, abs(previous)):
            raise RuntimeError('EM objective decreased unexpectedly')
        history.append({'iteration': step, 'log_likelihood': float(ll),
                        'objective': score, 'log_likelihood_per_base': float(ll/x.size)})
        if verbose:
            print(f'  EM {step:02d}: log P/base={ll/x.size:.7f}, objective={score:.3f}', flush=True)
        if previous is not None and abs(score-previous) <= tol * max(1, abs(previous)):
            break
        if step == iterations:
            break
        previous = score
        h = HMM(normalize(initial+smoothing), normalize(transitions+smoothing),
                normalize(emissions+smoothing)).validate()
    return h, history


def save_hmm(path, h):
    h.validate()
    np.savez(path, pi=h.pi, A=h.A, B=h.B)


def load_hmm(path):
    with np.load(path, allow_pickle=False) as data:
        return HMM(data['pi'], data['A'], data['B']).validate()

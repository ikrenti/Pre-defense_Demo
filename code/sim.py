"""
Minimal red/blue co-evolution testbed (tabular Q-learning, numba-accelerated).

A 6-host enterprise network. The red agent holds a foothold on a random entry host (0, 1 or 2) and
tries to reach the crown-jewel host 5. The blue agent sees a sticky alert queue
and may investigate one host per step. All dynamics are stochastic.
Time unit: one simulation step (abstract; not wall-clock time).

All environment parameters below were fixed BEFORE the main experiment was run.
"""
import numpy as np
from numba import njit

N = 6                 # hosts
T = 20                # episode horizon (steps)
TARGET = 4            # crown-jewel host
EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 5)]
ADJ = np.zeros((N, N), np.int64)
for a, b in EDGES:
    ADJ[a, b] = ADJ[b, a] = 1

# mode 0 = loud, mode 1 = quiet
P_SUCC = np.array([0.80, 0.45])     # exploit success probability
P_ALERT = np.array([0.75, 0.15])    # alert probability on the touched host
P_FALSE = 0.05                      # per-step false-alert probability on a clean host
P_DETECT = 0.90                     # investigation of an ALERTED compromised host finds it
P_DETECT_BLIND = 0.25               # investigation with no alert (blind hunting) finds it
P_INIT_ALERT = 0.25                 # alert on the initial foothold at t = 0
ENTRY_HOSTS = 3                     # foothold is on a uniformly random host in {0,1,2}

N_RED_A = 2 * N + 1                 # (target, mode) pairs + wait
N_BLUE_A = N + 1                    # investigate host i, or wait
N_STATES = 1 << N                   # bitmask states (compromised set / alert set)


@njit(cache=True)
def red_valid(comp, j):
    if (comp >> j) & 1:
        return False
    for i in range(N):
        if ((comp >> i) & 1) == 1 and ADJ[i, j] == 1:
            return True
    return False


@njit(cache=True)
def sample_pi(row):
    u = np.random.random()
    c = 0.0
    for a in range(row.shape[0]):
        c += row[a]
        if u < c:
            return a
    return row.shape[0] - 1


@njit(cache=True)
def eps_greedy(q_row, eps):
    n = q_row.shape[0]
    if np.random.random() < eps:
        return np.random.randint(n)
    m = q_row.max()
    cnt = 0
    for a in range(n):
        if q_row[a] >= m - 1e-12:
            cnt += 1
    k = np.random.randint(cnt)
    for a in range(n):
        if q_row[a] >= m - 1e-12:
            if k == 0:
                return a
            k -= 1
    return 0


@njit(cache=True)
def play(Qr, Qb, pir, pib, learn_side, eps, alpha, gamma):
    """One episode. learn_side: 0 none, 1 red learns, 2 blue learns.
    Returns (detected, t_end, red_win)."""
    f0 = np.random.randint(ENTRY_HOSTS)
    comp = 1 << f0
    alerts = 0
    if np.random.random() < P_INIT_ALERT:
        alerts = 1 << f0
    detected = 0
    red_win = 0
    t_end = T
    for t in range(T):
        s_r = comp
        s_b = alerts
        if learn_side == 1:
            a_r = eps_greedy(Qr[s_r], eps)
        else:
            a_r = sample_pi(pir[s_r])
        if learn_side == 2:
            a_b = eps_greedy(Qb[s_b], eps)
        else:
            a_b = sample_pi(pib[s_b])

        r_red = 0.0
        r_blue = 0.0
        done = False

        if a_r < 2 * N:
            j = a_r // 2
            mode = a_r % 2
            if red_valid(comp, j):
                if np.random.random() < P_SUCC[mode]:
                    comp |= (1 << j)
                    r_red += 1.0
                    r_blue -= 0.5
                if np.random.random() < P_ALERT[mode]:
                    alerts |= (1 << j)

        if ((comp >> TARGET) & 1) == 1:
            red_win = 1
            done = True
            t_end = t + 1
            r_red += 10.0
            r_blue -= 10.0
        else:
            if a_b < N:
                r_blue -= 0.05
                if ((comp >> a_b) & 1) == 1:
                    p_det = P_DETECT if ((s_b >> a_b) & 1) == 1 else P_DETECT_BLIND
                    if np.random.random() < p_det:
                        detected = 1
                        done = True
                        t_end = t + 1
                        r_blue += 10.0
                        r_red -= 10.0
                alerts &= ~(1 << a_b)
            if not done:
                for k in range(N):
                    if ((comp >> k) & 1) == 0 and ((alerts >> k) & 1) == 0:
                        if np.random.random() < P_FALSE:
                            alerts |= (1 << k)

        if (not done) and t == T - 1:
            done = True
            t_end = T
            r_blue -= 3.0          # persistent undetected intruder

        if learn_side == 1:
            target = r_red
            if not done:
                target += gamma * Qr[comp].max()
            Qr[s_r, a_r] += alpha * (target - Qr[s_r, a_r])
        elif learn_side == 2:
            target = r_blue
            if not done:
                target += gamma * Qb[alerts].max()
            Qb[s_b, a_b] += alpha * (target - Qb[s_b, a_b])
        if done:
            break
    return detected, t_end, red_win


@njit(cache=True)
def train(Qr, Qb, pir, pib, learn_side, episodes, eps0, eps_min, alpha, gamma, seed):
    np.random.seed(seed)
    for ep in range(episodes):
        eps = eps0 * (1.0 - ep / (0.8 * episodes))
        if eps < eps_min:
            eps = eps_min
        play(Qr, Qb, pir, pib, learn_side, eps, alpha, gamma)


@njit(cache=True)
def evaluate(pir, pib, episodes, seed):
    np.random.seed(seed)
    Qd_r = np.zeros((N_STATES, N_RED_A))
    Qd_b = np.zeros((N_STATES, N_BLUE_A))
    det = np.zeros(episodes, np.int64)
    tend = np.zeros(episodes, np.int64)
    rw = np.zeros(episodes, np.int64)
    for e in range(episodes):
        d, t, w = play(Qd_r, Qd_b, pir, pib, 0, 0.0, 0.0, 0.0)
        det[e] = d
        tend[e] = t
        rw[e] = w
    return det, tend, rw


# ---------------------------------------------------------------- policies
def pi_from_Q(Q):
    """Greedy policy with uniform tie-breaking."""
    pi = np.zeros_like(Q)
    for s in range(Q.shape[0]):
        m = Q[s].max()
        best = np.where(Q[s] >= m - 1e-12)[0]
        pi[s, best] = 1.0 / len(best)
    return pi


def _dist_to_target():
    dist = np.full(N, 99)
    dist[TARGET] = 0
    frontier = [TARGET]
    while frontier:
        nxt = []
        for u in frontier:
            for v in range(N):
                if ADJ[u, v] and dist[v] == 99:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist


def scripted_red(mode_probs):
    """Shortest-path attacker. mode_probs = (P(loud), P(quiet))."""
    dist = _dist_to_target()
    pi = np.zeros((N_STATES, N_RED_A))
    for comp in range(N_STATES):
        cands = [j for j in range(N) if red_valid(comp, j)]
        if not cands:
            pi[comp, 2 * N] = 1.0
            continue
        j = min(cands, key=lambda x: (dist[x], x))
        pi[comp, 2 * j] = mode_probs[0]
        pi[comp, 2 * j + 1] = mode_probs[1]
    return pi


def rule_blue():
    """Static SIEM-style triage: investigate the alerted host nearest the
    crown jewel (highest index); otherwise wait."""
    pi = np.zeros((N_STATES, N_BLUE_A))
    for al in range(N_STATES):
        hosts = [i for i in range(N) if (al >> i) & 1]
        if hosts:
            pi[al, max(hosts)] = 1.0
        else:
            pi[al, N] = 1.0
    return pi


LOUD = lambda: scripted_red((1.0, 0.0))
QUIET = lambda: scripted_red((0.0, 1.0))
MIXED = lambda: scripted_red((0.5, 0.5))

ALPHA, GAMMA, EPS0, EPS_MIN = 0.1, 0.95, 0.3, 0.02

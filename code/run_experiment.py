"""
Experiment runner. For each independent seed:
  B0  rule-based SIEM triage (no learning)
  B1  Q-learning defender trained against a FIXED loud attacker
      (budget matched to B2's total blue training episodes)
  B2  Q-learning defender trained by alternating red/blue co-evolution
Each defender is then evaluated against four attackers:
  Loud (seen by B1 in training), Quiet (unseen), Mixed (unseen),
  Adaptive (a fresh red agent trained from scratch against that defender).
"""
import sys
import numpy as np
import pandas as pd
import time
import sim
from sim import (N_STATES, N_RED_A, N_BLUE_A, ALPHA, GAMMA, EPS0, EPS_MIN,
                 train, evaluate, pi_from_Q, LOUD, QUIET, MIXED, rule_blue)

R = 8            # co-evolution rounds
E = 4000         # episodes per phase (one blue phase or one red phase)
E_ADAPT = 12000  # training budget of the fresh adaptive attacker
E_EVAL = 400     # evaluation episodes per cell


def zq_r():
    return np.zeros((N_STATES, N_RED_A))


def zq_b():
    return np.zeros((N_STATES, N_BLUE_A))


def cell(pir, pib, seed):
    det, tend, rw = evaluate(pir, pib, E_EVAL, seed)
    out = dict(mttd=float(tend.mean()),               # censored at episode end
               det_rate=float(det.mean()),
               red_win=float(rw.mean()),
               timeout=float(1.0 - det.mean() - rw.mean()))
    out['mttd_detected'] = float(tend[det == 1].mean()) if det.sum() > 0 else np.nan
    return out


def run_seed(s):
    base = 1_000_000 * (s + 1)
    pir_loud, pir_quiet, pir_mixed = LOUD(), QUIET(), MIXED()
    pib_rule = rule_blue()
    dummy_pir = np.zeros((N_STATES, N_RED_A))
    dummy_pib = np.zeros((N_STATES, N_BLUE_A))

    # ---- B1: single-agent RL vs fixed loud attacker (budget matched) ----
    Qb1 = zq_b()
    train(zq_r(), Qb1, pir_loud, dummy_pib, 2, R * E, EPS0, EPS_MIN, ALPHA, GAMMA, base + 1)
    pib_b1 = pi_from_Q(Qb1)

    # ---- B2: alternating red/blue co-evolution ----
    Qb2, Qr2 = zq_b(), zq_r()
    pir_cur = pir_loud
    trace = []
    for r in range(R):
        train(zq_r(), Qb2, pir_cur, dummy_pib, 2, E, EPS0, EPS_MIN, ALPHA, GAMMA, base + 100 + r)
        pib_cur = pi_from_Q(Qb2)
        c_prev = cell(pir_cur, pib_cur, base + 500 + r)          # blue_r vs red_{r-1}
        train(Qr2, zq_b(), dummy_pir, pib_cur, 1, E, EPS0, EPS_MIN, ALPHA, GAMMA, base + 200 + r)
        pir_cur = pi_from_Q(Qr2)
        c_new = cell(pir_cur, pib_cur, base + 600 + r)           # blue_r vs red_r
        trace.append(dict(seed=s, round=r + 1,
                          det_vs_prev_red=c_prev['det_rate'], mttd_vs_prev_red=c_prev['mttd'],
                          det_vs_new_red=c_new['det_rate'], mttd_vs_new_red=c_new['mttd'],
                          red_win_vs_new_red=c_new['red_win']))
    pib_b2 = pi_from_Q(Qb2)

    defenders = {'B0_rule': pib_rule, 'B1_single_RL': pib_b1, 'B2_coevolved': pib_b2}
    rows = []
    for dname, pib in defenders.items():
        # adaptive attacker: fresh red trained from scratch against this frozen defender
        Qra = zq_r()
        train(Qra, zq_b(), dummy_pir, pib, 1, E_ADAPT, EPS0, EPS_MIN, ALPHA, GAMMA,
              base + 300 + len(rows))
        pir_adapt = pi_from_Q(Qra)
        attackers = {'Loud': pir_loud, 'Quiet': pir_quiet, 'Mixed': pir_mixed, 'Adaptive': pir_adapt}
        for aname, pir in attackers.items():
            res = cell(pir, pib, base + 900)
            res.update(seed=s, defender=dname, attacker=aname)
            rows.append(res)
    return rows, trace


if __name__ == '__main__':
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    tag = sys.argv[3]
    all_rows, all_trace = [], []
    t0 = time.time()
    for s in range(lo, hi):
        rows, trace = run_seed(s)
        all_rows += rows
        all_trace += trace
        print(f'seed {s} done, elapsed {time.time() - t0:.1f}s', flush=True)
    pd.DataFrame(all_rows).to_csv(f'results_{tag}.csv', index=False)
    pd.DataFrame(all_trace).to_csv(f'trace_{tag}.csv', index=False)

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(__file__)
OUT = os.path.join(BASE, "..", "out")

results = json.load(open(os.path.join(OUT, "results.json")))
results = sorted(results, key=lambda r: r["n"])
crit = json.load(open(os.path.join(OUT, "critical_dwell.json")))

ns = [r["n"] for r in results]
theory_tau = [r["theoretical_timescale"] for r in results]
lqr_norm = [r["lqr_gain_norm"] for r in results]
machine_freq = [r["machine_switch_freq"] for r in results]
machine_succ = [r["machine_success_rate"] for r in results]

HUMAN_DWELL = 0.2

# ---- derive an empirical critical dwell per n from the fine sweep (dwell at which
#      success rate crosses 0.5, linearly interpolated in log-dwell space) ----
from collections import defaultdict
byn = defaultdict(list)
for r in crit:
    byn[r["n"]].append(r)

emp_crit = {}
emp_freq_at_crit = {}
for n, rows in byn.items():
    rows = sorted(rows, key=lambda r: r["dwell"])
    dwells = np.array([r["dwell"] for r in rows])
    succs = np.array([r["success_rate"] for r in rows])
    freqs = np.array([r["switch_freq"] for r in rows])
    above = np.where(succs >= 0.5)[0]
    if len(above) == 0:
        # never reliably feasible in the scanned range -> report the best partial point
        best = np.argmax(succs)
        emp_crit[n] = dwells[best]
        emp_freq_at_crit[n] = freqs[best]
        continue
    i_last = above[-1]
    if i_last + 1 < len(dwells) and succs[i_last + 1] < 0.5:
        # linear interpolation in dwell for the 0.5 crossing
        d0, d1 = dwells[i_last], dwells[i_last + 1]
        s0, s1 = succs[i_last], succs[i_last + 1]
        frac = (0.5 - s0) / (s1 - s0) if s1 != s0 else 0.0
        emp_crit[n] = d0 + frac * (d1 - d0)
    else:
        emp_crit[n] = dwells[i_last]
    emp_freq_at_crit[n] = freqs[i_last]

ns_sorted = sorted(emp_crit.keys())
crit_vals = [emp_crit[n] for n in ns_sorted]
freq_vals = [emp_freq_at_crit[n] for n in ns_sorted]

# =====================================================================
# Figure 1: critical reaction time vs n  (the headline result)
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(ns, theory_tau, "o--", color="#888888", label=r"theory proxy: $1/\omega_{max}$ (linearized, undelayed)")
ax.plot(ns_sorted, crit_vals, "o-", color="#d1495b", linewidth=2.5, markersize=8,
        label="empirical critical reaction time\n(bang-bang, 50% basin success)")
ax.axhline(HUMAN_DWELL, color="#2e86ab", linestyle=":", linewidth=2, label="human reaction time (~0.2 s)")
ax.set_yscale("log")
ax.set_xlabel("number of pendulum links, n")
ax.set_ylabel("reaction time budget (s, log scale)")
ax.set_title("How fast do you need to react to balance an n-link pole?\n(fixed total pole length & mass, split into n rigid segments)")
ax.set_xticks(ns)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_critical_reaction_time_vs_n.png"), dpi=150)
plt.close(fig)

# =====================================================================
# Figure 2: switching frequency vs n -- machine speed vs human-plausible,
# both measured at each policy's own best achievable operating point
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(ns, machine_freq, "o-", color="#3a7d44", linewidth=2.5, markersize=8,
        label="machine-speed controller (10ms decision rate)\nswitching frequency")
ax.plot(ns_sorted, freq_vals, "o-", color="#d1495b", linewidth=2.5, markersize=8,
        label="human-limit controller, switching frequency\nat its OWN critical (fastest survivable) reaction time")
ax.set_yscale("log")
ax.set_xlabel("number of pendulum links, n")
ax.set_ylabel("direction-switch frequency (Hz, log scale)")
ax.set_title("Required direction-switching rate grows sharply with n")
ax.set_xticks(ns)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_switch_frequency_vs_n.png"), dpi=150)
plt.close(fig)

# =====================================================================
# Figure 3: feasibility at the FIXED human reaction time (0.2s) -- the
# most direct answer to "can a human actually do this"
# =====================================================================
human_succ = [r["human_success_rate"] for r in results]
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar([n - 0.15 for n in ns], machine_succ, width=0.3, color="#3a7d44", label="machine-speed (10ms)")
ax.bar([n + 0.15 for n in ns], human_succ, width=0.3, color="#d1495b", label="human-limited (200ms hold)")
ax.set_xlabel("number of pendulum links, n")
ax.set_ylabel("fraction of test phase-space grid stabilized")
ax.set_title("Basin-of-attraction size at fixed 0.2s human reaction time\ncollapses almost immediately as n grows")
ax.set_xticks(ns)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_feasibility_at_human_dwell.png"), dpi=150)
plt.close(fig)

# =====================================================================
# Figure 4: control effort (LQR gain norm) growth -- context for WHY
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(ns, lqr_norm, "o-", color="#4a4e69", linewidth=2.5, markersize=8)
ax.set_yscale("log")
ax.set_xlabel("number of pendulum links, n")
ax.set_ylabel(r"$||K_{LQR}||$ (log scale)")
ax.set_title("Required feedback gain explodes with n\n(a proxy for how 'twitchy'/sensitive the optimal controller must be)")
ax.set_xticks(ns)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_lqr_gain_growth.png"), dpi=150)
plt.close(fig)

print("empirical critical dwell per n:", emp_crit)
print("theory tau per n:", dict(zip(ns, theory_tau)))
print("saved figures to", OUT)

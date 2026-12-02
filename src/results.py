"""
Results: matrix -> Pauli strings -> Trotter circuits -> errors, tables, graphs.

    python results.py        (saves figures + a CSV table to ./results)

Needs trotter.py and your decomposition file in the same folder.
"""

import csv
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pennylane as qml
from scipy.linalg import expm

from pauli_decompose import decompose
from trotter import *

os.makedirs("results", exist_ok=True)
PURPLE, ORANGE = "#7030A0", "#E07B00"

# 2-qubit hydrogen (H2) Hamiltonian, given as a plain 4x4 matrix
H = np.array(
    [
        [-1.0635, 0.0, 0.0, 0.1809],
        [0.0, -0.2453, 0.1809, 0.0],
        [0.0, 0.1809, -1.8369, 0.0],
        [0.1809, 0.0, 0.0, -1.0635],
    ],
    dtype=complex,
)
n = 2
T = 2.0  # total evolution time for the tables
STEPS = [1, 2, 5, 10]  # step counts

# step 1: matrix -> Pauli strings
coeffs = decompose(H)
terms = [(c, l) for l, c in coeffs.items() if abs(c) > 1e-10]  # [(coeff, label), ...]
gates_terms = drop_identity(terms)  # identity term = global phase, no gates needed

print("Pauli terms from the matrix:")
for c, l in terms:
    print(f"  {c:+.4f} * {l}")
print(
    f"\nrebuilt matrix matches H: {np.allclose(hamiltonian_matrix(terms, n), H, atol=1e-3)}"
)

# 1. Compiler check
print("\n--- Pauli-string compiler vs exact exponential ---")
for label in ["XX", "ZZ", "XY", "YZ"]:
    U = qml.matrix(lambda: pauli_exp(label, 0.37), wire_order=range(n))()
    exact = expm(-1j * 0.37 * hamiltonian_matrix([(1.0, label)], n))
    print(f"  exp(-i*0.37*{label}): max difference = {np.abs(U - exact).max():.1e}")

# 2. Circuits
fig, _ = qml.draw_mpl(
    lambda: pauli_exp("XX", 0.18), wire_order=range(n), style="black_white", decimals=2
)()
fig.suptitle("Compiled circuit for exp(-i·θ·XX)")
fig.savefig("results/circuit_XX.png", dpi=200, bbox_inches="tight")

dt = T / 5
for order in (1, 2):
    fig, _ = qml.draw_mpl(
        lambda: trotter_step(gates_terms, dt, order),
        wire_order=range(n),
        style="black_white",
        decimals=2,
    )()
    fig.suptitle(f"One order-{order} Trotter step  (Δt = {dt})")
    fig.savefig(
        f"results/circuit_trotter_step_order{order}.png", dpi=200, bbox_inches="tight"
    )
print(
    "\ncircuits saved: circuit_XX.png, circuit_trotter_step_order1.png, circuit_trotter_step_order2.png"
)

# 3. Error table
print(f"\n--- Operator-norm error vs exact (t = {T}) ---")
print(
    f"{'steps':>5} | {'1st order':>10} {'2nd order':>10} | {'gates (1st)':>11} {'gates (2nd)':>11}"
)
table = []
for r in STEPS:
    e1, e2 = op_error(terms, T, r, 1, n), op_error(terms, T, r, 2, n)
    g1, g2 = gate_count(gates_terms, r, 1, n), gate_count(gates_terms, r, 2, n)
    table.append((r, e1, e2, g1, g2))
    print(f"{r:>5} | {e1:10.3e} {e2:10.3e} | {g1:>11} {g2:>11}")
with open("results/error_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "steps",
            "error_1st_order",
            "error_2nd_order",
            "gates_1st_order",
            "gates_2nd_order",
        ]
    )
    w.writerows(table)

# 4. Cross-check
# PennyLane's TrotterProduct approximates exp(+iHt) (so we pass -t) and apply
# 1st-order terms in reverse order (so we reverse ours for order 1).
print("\n--- Our circuits vs PennyLane TrotterProduct ---")
for order in (1, 2):
    for r in (1, 5):
        ours_terms = gates_terms[::-1] if order == 1 else gates_terms
        ours = circuit_unitary(ours_terms, T, r, order, n)
        theirs = builtin_unitary(gates_terms, -T, r, order, n)
        print(
            f"  order {order}, r={r:>2}: max difference = {np.abs(ours - theirs).max():.1e}"
        )

# 5. Graphs
rs = np.arange(1, 41)
err = {o: np.array([op_error(terms, T, r, o, n) for r in rs]) for o in (1, 2)}

# --- a. error vs steps graph (log-log)
fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(rs, err[1], "o-", color=PURPLE, ms=4, label="1st order")
ax.loglog(rs, err[2], "s-", color=ORANGE, ms=4, label="2nd order")
ax.loglog(rs[3:], err[1][-1] * (rs[-1] / rs[3:]), "k--", lw=1, label=r"slope $-1$")
ax.loglog(
    rs[3:], err[2][-1] * (rs[-1] / rs[3:]) ** 2, "k:", lw=1.2, label=r"slope $-2$"
)
ax.set_xlabel("Trotter steps r")
ax.set_ylabel(r"$\|U_{circuit} - e^{-iHt}\|_2$")
ax.set_title(f"Trotter error vs steps (t = {T})")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.savefig("results/error_vs_steps.png", dpi=200, bbox_inches="tight")

# --- b. error vs total gate count graph
g = {o: np.array([gate_count(gates_terms, r, o, n) for r in rs]) for o in (1, 2)}
fig, ax = plt.subplots(figsize=(7, 5))
ax.loglog(g[1], err[1], "o-", color=PURPLE, ms=4, label="1st order")
ax.loglog(g[2], err[2], "s-", color=ORANGE, ms=4, label="2nd order")
ax.set_xlabel("total gates")
ax.set_ylabel("operator-norm error")
ax.set_title("Error vs circuit cost")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.savefig("results/error_vs_gates.png", dpi=200, bbox_inches="tight")
better2 = [
    (int(a),)
    for a, e1_, e2_ in zip(g[2], np.interp(g[2], g[1], err[1]), err[2])
    if e2_ < e1_
]
if better2:
    print(
        f"\n2nd order beats 1st order at equal gate count from about {better2[0][0]} gates"
    )

# --- c. dynamics: <Z0>(t) exact vs Trotter, starting from |+0>
psi0 = np.kron([1, 1], [1, 0]).astype(complex) / np.sqrt(2)
Z0 = qml.matrix(qml.PauliZ(0), wire_order=range(n))
Hm = hamiltonian_matrix(terms, n)
ts = np.linspace(0, 4, 41)
exact = []
for t in ts:
    s = expm(-1j * Hm * t) @ psi0
    exact.append(np.real(np.vdot(s, Z0 @ s)))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, order in zip(axs, (1, 2)):
    ax.plot(ts, exact, "k-", lw=2.5, label="exact")
    for r in STEPS:
        vals = []
        for t in ts:
            s = psi0 if t == 0 else state_after(terms, t, r, order, n, psi0)
            vals.append(np.real(np.vdot(s, Z0 @ s)))
        ax.plot(ts, vals, "--", label=f"r = {r}")
    ax.set_title(f"Order {order}")
    ax.set_xlabel("time t")
    ax.grid(alpha=0.3)
axs[0].set_ylabel(r"$\langle Z_0 \rangle$")
axs[0].legend()
fig.suptitle("Dynamics from |+0>: exact vs Trotter (r steps for each t)")
fig.savefig("results/dynamics.png", dpi=200, bbox_inches="tight")

print("\ngraphs saved: error_vs_steps.png, error_vs_gates.png, dynamics.png")
print("table saved:  error_table.csv")

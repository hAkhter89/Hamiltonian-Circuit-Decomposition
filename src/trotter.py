"""
Pauli-string compiler + Trotter-Suzuki circuits (PennyLane).

    exp(-i H t)  ~=  ( prod_j exp(-i c_j P_j t/r) )^r        (1st order)

Convention: in a Pauli label such as "XYI", character i acts on wire i
(left-to-right, matching the proposal).
"""

import numpy as np
import pennylane as qml
from scipy.linalg import expm

PAULI = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}


# ---------------------------------------------------------------- Hamiltonian
def pauli_op(label):
    """PennyLane operator for a Pauli string, e.g. "XZ" = X(0) @ Z(1)."""
    ops = [PAULI[c](i) for i, c in enumerate(label) if c != "I"]
    if not ops:  # all-identity string
        return qml.Identity(0)
    return qml.prod(*ops) if len(ops) > 1 else ops[0]


def hamiltonian_matrix(terms, n):
    """terms: list of (coeff, label). Returns the dense 2^n x 2^n matrix."""
    H = qml.dot([c for c, _ in terms], [pauli_op(l) for _, l in terms])
    return qml.matrix(H, wire_order=range(n))


def drop_identity(terms):
    """The all-identity term is only a global phase, so it is not drawn as gates."""
    return [(c, l) for c, l in terms if set(l) != {"I"}]


# -------------------------------------------------- Pauli-string compiler
def pauli_exp(label, theta):
    """Queue gates for exp(-i * theta * P):
    basis change -> CNOT ladder (parity) -> RZ(2*theta) -> undo."""
    active = [i for i, c in enumerate(label) if c != "I"]
    if not active:  # exp(-i*theta*I) = global phase
        qml.GlobalPhase(theta)
        return

    for i in active:  # 1. rotate X/Y -> Z
        if label[i] == "X":
            qml.Hadamard(i)
        elif label[i] == "Y":
            qml.adjoint(qml.S(i))
            qml.Hadamard(i)  # H * S^dagger maps Y -> Z

    for a, b in zip(active[:-1], active[1:]):  # 2. parity onto the last active qubit
        qml.CNOT([a, b])

    qml.RZ(2 * theta, active[-1])  # 3. RZ(phi) = exp(-i phi Z / 2)

    for a, b in reversed(list(zip(active[:-1], active[1:]))):  # 4. uncompute
        qml.CNOT([a, b])
    for i in active:
        if label[i] == "X":
            qml.Hadamard(i)
        elif label[i] == "Y":
            qml.Hadamard(i)
            qml.S(i)


# ------------------------------------------------------------------ Trotter
def trotter_step(terms, dt, order=1):
    """One Trotter step of length dt."""
    if order == 1:  # each term once
        for c, l in terms:
            pauli_exp(l, c * dt)
    elif order == 2:  # forward at dt/2, then backward at dt/2
        for c, l in terms:
            pauli_exp(l, c * dt / 2)
        for c, l in reversed(terms):
            pauli_exp(l, c * dt / 2)
    else:
        raise ValueError("order must be 1 or 2")


def trotter_circuit(terms, t, steps, order=1):
    """Queue the full circuit: `steps` Trotter steps of length t/steps."""
    for _ in range(steps):
        trotter_step(terms, t / steps, order)


# ------------------------------------------------------------ Verification
def circuit_unitary(terms, t, steps, order, n):
    return qml.matrix(
        lambda: trotter_circuit(terms, t, steps, order), wire_order=range(n)
    )()


def op_error(terms, t, steps, order, n):
    """Operator-norm distance between the circuit and the exact exp(-iHt)."""
    exact = expm(-1j * hamiltonian_matrix(terms, n) * t)
    return np.linalg.norm(circuit_unitary(terms, t, steps, order, n) - exact, 2)


def gate_count(terms, steps, order, n):
    dev = qml.device("default.qubit", wires=n)
    qnode = qml.QNode(lambda: trotter_circuit(terms, 1.0, steps, order), dev)
    return qml.specs(qnode, level="device")()["resources"].num_gates


def builtin_unitary(terms, t, steps, order, n):
    """PennyLane's own TrotterProduct, used as an independent cross-check."""
    H = qml.dot([c for c, _ in terms], [pauli_op(l) for _, l in terms])
    return qml.matrix(
        qml.TrotterProduct(H, t, n=steps, order=order), wire_order=range(n)
    )


def state_after(terms, t, steps, order, n, psi0):
    """State after the Trotter circuit, starting from psi0."""
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ():
        qml.StatePrep(psi0, wires=range(n))
        trotter_circuit(terms, t, steps, order)
        return qml.state()

    return circ()

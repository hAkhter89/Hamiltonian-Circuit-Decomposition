"""
Hamiltonian matrix -> weighted sum of Pauli strings.

    H = sum_P c_P * P,      c_P = Tr(P H) / 2^n

Usage:
    python pauli_decompose.py matrices/sample.txt   # reads the hermitian matrix from a text file, and decomposes them into weighted sum of pauli strings.
"""

import sys
from itertools import product

import numpy as np
import pennylane as qml

PAULI = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}


# ------------------------------------------------------------ Pauli strings
def pauli_op(label):
    """operator for a Pauli string, e.g. "XZ" = X(0) @ Z(1)."""
    ops = [PAULI[c](i) for i, c in enumerate(label) if c != "I"]
    if not ops:  # all identity
        return qml.Identity(0)
    return qml.prod(*ops) if len(ops) > 1 else ops[0]


def pauli_matrix(label):
    """Matrix of a Pauli string on len(label) qubits."""
    return qml.matrix(pauli_op(label), wire_order=range(len(label)))


# ----------------------------------------------------------- Decomposition
def decompose(H):
    """Return {label: coefficient} for every Pauli string, zeros included."""
    d = H.shape[0]
    n = int(np.log2(d))
    assert H.shape == (d, d) and 2**n == d, "matrix must be 2^n x 2^n"
    assert np.allclose(H, H.conj().T), "matrix must be Hermitian"

    coeffs = {}
    for label in map("".join, product("IXYZ", repeat=n)):
        c = np.trace(pauli_matrix(label) @ H) / d  # c_P = Tr(P H) / 2^n
        coeffs[label] = c.real  # real because H is Hermitian
    return coeffs


def rebuild(coeffs):
    """Add the weighted Pauli matrices back up into a matrix."""
    return sum(c * pauli_matrix(label) for label, c in coeffs.items())


def builtin_decompose(H):
    """PennyLane's qml.pauli_decompose, converted to {label: coeff}."""
    n = int(np.log2(H.shape[0]))
    sentence = qml.pauli_decompose(H, wire_order=range(n)).pauli_rep
    out = {}
    for word, c in sentence.items():  # looks like {0: 'X', 2: 'Z'}
        label = "".join(word.get(i, "I") for i in range(n))
        out[label] = c.real
    return out


# Printing Outputs
def show_matrix(H):
    def fmt(x):
        if abs(x.imag) < 1e-12:
            return f"{x.real:8.4f}"
        return f"{x.real:6.3f}{x.imag:+.3f}j"

    for row in H:
        print("  [ " + "  ".join(fmt(x) for x in row) + " ]")


def show_terms(coeffs):
    n = len(next(iter(coeffs)))
    shown = coeffs if n <= 2 else {l: c for l, c in coeffs.items() if abs(c) > 1e-10}
    print(f"  {'string':<{max(n, 6) + 2}}{'coeff':>9}")
    for label, c in shown.items():
        mark = "   <-- non-zero" if abs(c) > 1e-10 and n <= 2 else ""
        print(f"  {label:<{max(n, 6) + 2}}{c:9.4f}{mark}")


def as_equation(coeffs):
    parts = [
        f"{'+' if c >= 0 else '-'} {abs(c):.4f}*{l}"
        for l, c in coeffs.items()
        if abs(c) > 1e-10
    ]
    return ("H = " + " ".join(parts)).replace("H = + ", "H = ")


if __name__ == "__main__":
    if len(sys.argv) > 1:  # matrix from a file
        path = sys.argv[1]
        H = np.load(path) if path.endswith(".npy") else np.loadtxt(path)
        H = H.astype(complex)
    else:  # static 2-qubit example from the this matrix
        H = np.array(
            [
                [-1.0635, 0.0, 0.0, 0.1809],
                [0.0, -0.2453, 0.1809, 0.0],
                [0.0, 0.1809, -1.8369, 0.0],
                [0.1809, 0.0, 0.0, -1.0635],
            ],
            dtype=complex,
        )

    n = int(np.log2(H.shape[0]))
    print("Hamiltonian matrix:")
    show_matrix(H)

    coeffs = decompose(H)
    nonzero = sum(abs(c) > 1e-10 for c in coeffs.values())
    print(f"\n{n} qubits: {nonzero} of {4 ** n} Pauli strings are non-zero:")
    show_terms(coeffs)

    print("\n" + as_equation(coeffs))

    # the Pauli terms must give back the original matrix
    assert np.allclose(rebuild(coeffs), H)
    print("\nRebuilt matrix matches the original.")

    # The algorithm agrees with PennyLane's built-in qml.pauli_decompose
    theirs = builtin_decompose(H)
    assert all(abs(coeffs[l] - theirs.get(l, 0)) < 1e-9 for l in coeffs)
    print("Agrees with qml.pauli_decompose.")

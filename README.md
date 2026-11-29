# (PROGRESS SO FAR) Hamiltonian matrix -> Pauli strings

Takes a Hermitian 2^n x 2^n matrix and writes it as a weighted sum of Pauli strings,

    H = sum_P c_P * P,      c_P = Tr(P H) / 2^n

| Matrix | Qubits | Non-zero strings |
|---|---|---|
| h2_2qubit.txt | 2 | 5 of 16 |
| ising_3qubit.txt | 3 | 5 of 64 |
| single_qubit_complex.npy | 1 | 3 of 4 |
| random_2qubit_complex.npy | 2 | 16 of 16 (no structure) |

For more than 2 qubits only the non-zero strings are printed. Runtime grows
exponentially (about 1 s at 6 qubits).

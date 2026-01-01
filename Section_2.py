#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 31 11:33:26 2025

@author: yavuzselimmeletlioglu
"""

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.minimum_eigensolvers import SamplingVQE
from qiskit_optimization.optimizers import SPSA
from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import n_local

qp = QuadraticProgram("Makale")

qp.binary_var("x_1")
qp.binary_var("x_2")
qp.binary_var("x_3")
qp.binary_var("x_4")

qp.minimize(constant=0,
              linear={"x_1":-5, "x_2":-3, 'x_3':-8, 'x_4':-6},
              quadratic={("x_1", "x_2") : 4,
                         ("x_1", "x_3") : 8,
                         ('x_2', 'x_3') : 2,
                         ('x_3', 'x_4') : 10
                         }
              )

qp2qubo = QuadraticProgramToQubo()
qubo = qp2qubo.convert(qp)
qubitOp, offset = qubo.to_ising()

optimizer = SPSA(maxiter=1000)
ry = n_local(qubitOp.num_qubits, "ry", "cz", reps=2, entanglement="linear")
vqe = SamplingVQE(sampler=StatevectorSampler(), ansatz=ry, optimizer=optimizer)

vqe_optimizer = MinimumEigenOptimizer(vqe)

# solve quadratic program
result = vqe_optimizer.solve(qp)
print(result.prettyprint())

print("energy:", result)
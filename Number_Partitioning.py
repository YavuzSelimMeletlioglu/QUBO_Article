#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  1 09:59:55 2026

@author: yavuzselimmeletlioglu

Problem Tanımı: Bir sayı kümesini toplamları birbirine yakın olacak
şekilde 2 alt kümeye bölmek
"""
import numpy as np
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.minimum_eigensolvers import SamplingVQE, NumPyMinimumEigensolver
from qiskit_optimization.optimizers import SPSA, COBYLA
from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import n_local

num_set = (25, 7, 13, 31, 42, 17, 21, 10)

summation = sum(num_set)
    
sum_sq = summation**2

print(f"Sum of all numbers: {summation}. Sum square: {sum_sq}")

qp = QuadraticProgram("Number_ Partitioning")

qp.binary_var_list(8)

linear = {}
quadratic = {}
for i in range(len(num_set)):
    for j in range(len(num_set)):
        if i==j:
            linear[f"x{i}"] = num_set[i] * (num_set[i] - summation)
        else:
            quadratic[(f"x{i}", f"x{j}")] = num_set[i] * num_set[j]

qp.minimize(constant=0, linear=linear, quadratic=quadratic)

qp2qubo = QuadraticProgramToQubo()
qubo = qp2qubo.convert(qp)
qubitOp, offset = qubo.to_ising()


exact = MinimumEigenOptimizer(NumPyMinimumEigensolver())
exact_result = exact.solve(qubo)
print("Exact: ",exact_result.prettyprint())


optimizer = COBYLA(maxiter=50)
ry = n_local(qubitOp.num_qubits, "ry", "cz", reps=5, entanglement="linear")
vqe = SamplingVQE(sampler=StatevectorSampler(), ansatz=ry, optimizer=optimizer)

vqe_optimizer = MinimumEigenOptimizer(vqe)

# solve quadratic program
result = vqe_optimizer.solve(qp)
print()
print("VQE: ",result.prettyprint())

exact_summ = 0
summ = 0

for i in range(len(exact_result.x)):
    exact_summ += num_set[int(i)] * exact_result[int(i)]
    summ += num_set[int(i)] * result[int(i)]

exact_summ_opp = summation - exact_summ
summ_opp = summation - summ
       
print(f"Exact Solution: {exact_result.x}. Exact_sum: {exact_summ}. Exact_sum_opp: {exact_summ_opp}")
print(f"Solution: {result.x}. Sum: {summ}. Sum_opp: {summ_opp}")
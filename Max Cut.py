#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  1 17:21:55 2026

@author: yavuzselimmeletlioglu
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.minimum_eigensolvers import SamplingVQE, NumPyMinimumEigensolver
from qiskit_optimization.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import n_local


n = 5  # Number of nodes in graph
G = nx.Graph()
G.add_nodes_from(np.arange(0, n, 1))
G.add_weighted_edges_from(ebunch_to_add=[(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 3, 1), (2, 4, 1), (3, 4, 1)])

colors = ["r" for node in G.nodes()]
pos = nx.spring_layout(G)


def draw_graph(G, colors, pos):
    default_axes = plt.axes(frameon=True)
    nx.draw_networkx(G, node_color=colors, node_size=600, alpha=0.8, ax=default_axes, pos=pos)
    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos=pos, edge_labels=edge_labels)


draw_graph(G, colors, pos)

linear = {}
quadratic = {}
w = np.zeros([n, n])
for i in range(n):
    for j in range(n):
        temp = G.get_edge_data(i, j, default=0)
        if temp != 0:
            w[i, j] = temp["weight"]
            linear[f"x{i}"] = linear.get(f"x{i}", 0) + 1 / 2
            linear[f"x{j}"] = linear.get(f"x{j}", 0) + 1 / 2
            quadratic[(f"x{i}", f"x{j}")] = quadratic.get((f"x{i}", f"x{j}"), 0) - 1
            
qp = QuadraticProgram("Max Cut")

qp.binary_var_list(5)

qp.maximize(constant=0,
            linear=linear,
            quadratic=quadratic)

print(qp.prettyprint())

qp2qubo = QuadraticProgramToQubo()
qubo = qp2qubo.convert(qp)
qubitOp, offset = qubo.to_ising()


exact = MinimumEigenOptimizer(NumPyMinimumEigensolver())
exact_result = exact.solve(qubo)
print("Exact: ",exact_result.prettyprint())


optimizer = COBYLA(maxiter=100)
ry = n_local(qubitOp.num_qubits, "ry", "cz", reps=5, entanglement="linear")

vqe = SamplingVQE(sampler=StatevectorSampler(), ansatz=ry, optimizer=optimizer)

vqe_optimizer = MinimumEigenOptimizer(vqe)

# solve quadratic program
result = vqe_optimizer.solve(qp)
print()
print("VQE: ",result.prettyprint())

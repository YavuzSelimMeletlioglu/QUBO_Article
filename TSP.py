#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 10:20:06 2026

@author: yavuzselimmeletlioglu
"""

import matplotlib.pyplot as plt
import networkx as nx
from qiskit_optimization.applications import Tsp
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.minimum_eigensolvers import SamplingVQE, NumPyMinimumEigensolver
from qiskit_optimization.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import n_local

exact = MinimumEigenOptimizer(NumPyMinimumEigensolver())

def draw_graph(G, colors, pos):
    default_axes = plt.axes(frameon=True)
    nx.draw_networkx(G, node_color=colors, node_size=600, alpha=0.8, ax=default_axes, pos=pos)
    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos=pos, edge_labels=edge_labels)

def draw_tsp_solution(G, order, colors, pos):
    G2 = nx.DiGraph()
    G2.add_nodes_from(G)
    n = len(order)
    for i in range(n):
        j = (i + 1) % n
        G2.add_edge(order[i], order[j], weight=G[order[i]][order[j]]["weight"])
    default_axes = plt.axes(frameon=True)
    nx.draw_networkx(
        G2, node_color=colors, edge_color="b", node_size=600, alpha=0.8, ax=default_axes, pos=pos
    )
    edge_labels = nx.get_edge_attributes(G2, "weight")
    nx.draw_networkx_edge_labels(G2, pos, font_color="b", edge_labels=edge_labels)
    

# Generating a graph of 4 nodes
n = 4
num_qubits = n**2
tsp = Tsp.create_random_instance(n)
adj_matrix = nx.to_numpy_array(tsp.graph)
#print("distance\n", adj_matrix)
G = tsp.graph
colors = ["r" for node in tsp.graph.nodes]
pos = [tsp.graph.nodes[node]["pos"] for node in tsp.graph.nodes]
draw_graph(tsp.graph, colors, pos)

qp = QuadraticProgram("TSP")

max_w = 0
linear = {}
quadratic = {}

for i in range(n):
    for j in range(n):
        qp.binary_var(f"x_{i}_{j}")
        temp = G.get_edge_data(i, j, default=0)
        if temp != 0:
            w = temp['weight']
            if w > max_w:
                max_w = w
            if i != j:
                for p in range(n):
                    # Use (p + 1) % n to ensure that when p = 3, p_next becomes 0
                    p_next = (p + 1) % n 
                    
                    # Define the key for the quadratic dictionary
                    key = (f"x_{i}_{p}", f"x_{j}_{p_next}")
                    
                    # Apply the weight
                    quadratic[key] = w + quadratic.get(key, 0)
       
occurence_const = {}
repetation_const = {}
for i in range(n):
    for p in range(n):
        occurence_const[f"x_{i}_{p}"] = occurence_const.get(f"x_{i}_{p}", 0) + 1 
        repetation_const[f"x_{i}_{p}"] = repetation_const.get(f"x_{i}_{p}", 0) + 1
    qp.linear_constraint(linear=occurence_const,sense="=", rhs=1)
    qp.linear_constraint(linear=repetation_const,sense="=", rhs=1)
    occurence_const.clear()
    repetation_const.clear()

qp.minimize(constant=0,
            linear=None,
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
print(result.x)
print("VQE: ",result.prettyprint())



















import numpy as np
import pandas as pd
from pathlib import Path
import sys

# 1. Read and clean the CSV file
# Optional command-line argument: local CSV path or GitHub Raw URL.
# Default: read the CSV stored beside this Python file.
source = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name('cinderellastories.csv')
df = pd.read_csv(source, index_col=0)
df = df.drop(index=['Story #', 'Total # of ones'])
stories = df.columns.tolist()
features = df.index.tolist()
if not df.isin([0, 1]).all().all():
    raise ValueError('The feature data must contain only 0 and 1.')
M = df.to_numpy(dtype=int).T
np.set_printoptions(precision=6, suppress=True, threshold=np.inf, linewidth=160)
print('Data matrix M:', M.shape)

# (a) Gramian matrix
S = M @ M.T
print('\n(a) Gramian matrix S = M @ M.T:')
print(S)
print('Shape:', S.shape)

# (b) Interpret two entries
print('\n(b) S11 =', S[0, 0], '- features in', stories[0])
print('S12 =', S[0, 1], '- shared features of', stories[0], 'and', stories[1])
print('Features of first story:', [f for f, value in zip(features, M[0]) if value == 1])
print('Shared features:', [f for f, a, b in zip(features, M[0], M[1]) if a == b == 1])

# (c) Weighted similarity graph and spectral clustering
A = S - np.diag(np.diag(S))
degrees = A.sum(axis=1)
D = np.diag(degrees)
L = D - A
print('\n(c) Adjacency matrix A:\n', A)
print('\nWeighted degrees:\n', degrees)
print('\nDegree matrix D:\n', D)
print('\nLaplacian L:\n', L)

eigenvalues, eigenvectors = np.linalg.eigh(L)
fiedler_value = eigenvalues[1]
fiedler_vector = eigenvectors[:, 1].copy()
# Eigenvector signs are arbitrary; match the convention in the report.
if fiedler_vector[0] > 0:
    fiedler_vector = -fiedler_vector
print('\nEigenvalues:\n', eigenvalues)
print('Fiedler eigenvalue:', fiedler_value)
print('Fiedler vector:\n', fiedler_vector)

cluster1, cluster2, zeros = [], [], []
for story, value in zip(stories, fiedler_vector):
    if value < -1e-10:
        cluster1.append(story)
    elif value > 1e-10:
        cluster2.append(story)
    else:
        zeros.append(story)
for label, group in [('Cluster 1', cluster1), ('Cluster 2', cluster2), ('Zero entries (unassigned)', zeros)]:
    print(f'\n{label}: {len(group)} stories')
    for story in group:
        print('-', story)

# (d) Feature-feature Gramian
T = M.T @ M
print('\n(d) Tale-tale matrix M @ M.T:', S.shape)
print('Feature-feature matrix M.T @ M:', T.shape)
print(T)

# Numerical checks
assert np.allclose(L.sum(axis=1), 0)
assert np.allclose(L @ fiedler_vector, fiedler_value * fiedler_vector)
assert np.isclose(np.linalg.norm(fiedler_vector), 1)
print('\nAll numerical checks passed.')

import numpy as np

# Input matrix: 31 stories (rows), 33 features (columns).
# 1 = present; 0 = absent. No CSV or pandas needed.
M = np.array([
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 1
    [0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],  # Story 2
    [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0],  # Story 3
    [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # Story 4
    [1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1],  # Story 5
    [1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0],  # Story 6
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 7
    [0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0],  # Story 8
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1],  # Story 9
    [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 10
    [0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 11
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 12
    [0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],  # Story 13
    [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1],  # Story 14
    [1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],  # Story 15
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 16
    [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1],  # Story 17
    [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0],  # Story 18
    [1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Story 19
    [0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],  # Story 20
    [1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 21
    [1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # Story 22
    [1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 23
    [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Story 24
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],  # Story 25
    [0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0],  # Story 26
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],  # Story 27
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0],  # Story 28
    [0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 29
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1],  # Story 30
    [0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Story 31
], dtype=int)

# Story names in the same order as the rows of M
stories = [
    'Rhodopis - Egypt',
    'Saddleslut -Greece',
    'Zezzola (Cenerentola) -- Italy',
    'The Cinder-Wench (La Conz-Senare) Italy',
    'Aschenputtel - Germany',
    'The Little Glass Slipper - France',
    'Jacquette de Boise(Blue Bull) - France',
    'Hearth cat -Portugal',
    'Trembling - Ireland',
    'Ashpitel -Scotland',
    'Rashin-Coatie - Scotland',
    'Rushen Coatie - England',
    'Mjadveig - Iceland',
    'Whip in the Ashes -Denmark',
    'Cindergirl -Sweden',
    'Kari Traestak - Norway',
    'The Syojatar - Finland',
    'Poropuka - Finland',
    'Chernushka - Russia',
    'The 3 Sisters - Czech',
    'Popelusa - Hungary',
    'The Golden Apple - Croatia',
    'Papalluga - Serbia',
    'Fatima - Iran',
    'Hausa- Nigeria',
    'Fenda Maria (Kamaria)- Angola',
    'Bapkhadi- India',
    'Ye Xian - China',
    'Benizara & Kakezara- Japan',
    'Maria&Lukban-Phillipines',
    'Maria-Chile',
]

# Feature names in the same order as the columns of M
features = [
    'Name means ash',
    'Herroine is persecuted',
    'Slavery',
    'Picking of lentils or beans',
    'Weaving/spinning',
    'Cannabolism',
    'Cruel Stepmother or Stepsisters',
    'Herroine kills stepmother, sister',
    'Herroine arranges marriage to stepmother',
    'Weak father or absent',
    'Magical animal',
    'Magical fairy (female or male)',
    "Father's gift of a branch",
    'Herroine curses ship',
    'Drops of Blood',
    'Bury Bones',
    'Entrails',
    'Prince/King Marries Heroine',
    'Prince causes Shoe to be left',
    'Shoe',
    'Birds/animal speak to prince/king',
    'Sisters Cut feet to fit slippers',
    'The number 3 is significant',
    'Action in Castle',
    'Action in Church',
    'Action in Carriage',
    'Cruel people change',
    'Cruel people are physically punished',
    'Princes fight for the heroine',
    'Promise fairy son(s)',
    'Birch or other tree',
    'Ran out of time',
    'Extended story about children',
]

assert M.shape == (31, 33)
assert np.isin(M, [0, 1]).all()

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

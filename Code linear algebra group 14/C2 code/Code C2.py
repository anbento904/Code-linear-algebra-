import numpy as np
A = np.array([
    [0,1,0,1,0,0,0,1,1,0],
    [1,0,0,1,0,0,0,0,0,0],
    [0,0,0,1,0,0,1,1,0,0],
    [1,1,1,0,0,0,1,0,0,1],
    [0,0,0,0,0,1,0,1,1,1],
    [0,0,0,0,1,0,0,1,0,1],
    [0,0,1,1,0,0,0,1,0,1],
    [1,0,1,0,1,1,1,0,1,0],
    [1,0,0,0,1,0,0,1,0,0],
    [0,0,0,1,1,1,1,0,0,0]
])
I = np.eye(10)
# Matrix calculations
A2 = A @ A
B = I + A + A2
# Centrality scores
degree = A.sum(axis=1)
row_sum = B.sum(axis=1)
# Degree Centrality
degree = A.sum(axis=1)
# Calculate eigenvalues
eigenvalues = np.linalg.eigvals(A)
# Find spectral radius
rho = np.max(np.abs(eigenvalues))
# Calculate eigenvectors and find x
eigenvectors = np.linalg.eig(A)[1]
x = eigenvectors[:, np.argmax(np.abs(eigenvalues))]
# Normalize the eigenvector
if x.sum() < 0:
    x = -x
print("A squared:\n", A2)
print("I + A + A squared:\n", B)
print("*Row sums:", row_sum)
print("*Degree Centrality:", degree)
print("Eigenvalues:", np.round(eigenvalues.real, 8).tolist())
print("Spectral radius:", rho)
print("*Eigenvector x:", np.round(x.real, 3))

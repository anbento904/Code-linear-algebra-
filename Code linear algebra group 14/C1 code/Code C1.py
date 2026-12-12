# Code for Figure 3 part C1
import numpy as np
names = ["M1", "M2", "M3", "M4", "M5",
         "M6", "M7", "M8", "X", "Y"]
A = np.array([
    [0,1,0,1,0,0,0,1,1,0],  # M1
    [1,0,0,1,0,0,0,0,0,0],  # M2
    [0,0,0,1,0,0,1,1,0,0],  # M3
    [1,1,1,0,0,0,1,0,0,1],  # M4
    [0,0,0,0,0,1,0,1,1,1],  # M5
    [0,0,0,0,1,0,0,1,0,1],  # M6
    [0,0,1,1,0,0,0,1,0,1],  # M7
    [1,0,1,0,1,1,1,0,1,0],  # M8
    [1,0,0,0,1,0,0,1,0,0],  # X
    [0,0,0,1,1,1,1,0,0,0],  # Y
])
print("Symmetric:", (A == A.T).all())
print("Trace (loops):", np.trace(A))
print("Degrees:", A.sum(axis=1))
print("Edges:", A.sum() // 2)

# Code for Figure 4 part C1
import numpy as np
A = np.array([
    [0,1,0,1,0,0,0,1,1,0],  # M1
    [1,0,0,1,0,0,0,0,0,0],  # M2
    [0,0,0,1,0,0,1,1,0,0],  # M3
    [1,1,1,0,0,0,1,0,0,1],  # M4
    [0,0,0,0,0,1,0,1,1,1],  # M5
    [0,0,0,0,1,0,0,1,0,1],  # M6
    [0,0,1,1,0,0,0,1,0,1],  # M7
    [1,0,1,0,1,1,1,0,1,0],  # M8
    [1,0,0,0,1,0,0,1,0,0],  # X
    [0,0,0,1,1,1,1,0,0,0],  # Y
])
I  = np.eye(10, dtype=int)
A2 = A @ A
T  = I + A + A2
print("A^2 =\n", A2)
print("I + A + A^2 =\n", T)
print("Row sums of A^2      :", A2.sum(axis=1))
print("Row sums of I+A+A^2  :", T.sum(axis=1))
print("Most connected:", names[T.sum(axis=1).argmax()])


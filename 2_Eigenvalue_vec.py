import numpy as np

# Step 1: Define 2x2 matrix
A = np.array([[4, 1],
              [2, 3]])

print("Matrix A:")
print(A)

# Step 2: Compute eigenvalues manually
# For 2x2 matrix [[a, b], [c, d]]:
# Characteristic equation: |A - λI| = 0
# → λ² - (a + d)λ + (ad - bc) = 0

# Extract matrix elements
a, b = A[0, 0], A[0, 1]
c, d = A[1, 0], A[1, 1]

# Compute trace = (a + d)
trace = a + d

# Compute determinant = (ad - bc)
det = a * d - b * c

# Solve quadratic equation to get eigenvalues
lambda1 = (trace + np.sqrt(trace**2 - 4 * det)) / 2
lambda2 = (trace - np.sqrt(trace**2 - 4 * det)) / 2

print("\nEigenvalues:")
print(lambda1, lambda2)

# Step 3: Compute eigenvectors manually
# We solve (A - λI)v = 0
# For 2x2: (a − λ)v1 + b*v2 = 0  →  v2 = -((a − λ)/b) * v1

def eigenvector(A, lam):
    # Extract elements again
    a, b = A[0, 0], A[0, 1]
    c, d = A[1, 0], A[1, 1]

    # Case 1: If 'b' is not zero, use v1 = 1 and compute v2
    if b != 0:
        v1 = 1
        v2 = -((a - lam) / b) * v1

    # Case 2: If 'b' = 0 but 'c' is not zero, solve using second row
    elif c != 0:
        v2 = 1
        v1 = -((d - lam) / c) * v2

    # Case 3: Diagonal matrix special case
    else:
        v1, v2 = 1, 0

    vec = np.array([v1, v2])

    # Normalize the vector for clean output
    return vec / np.linalg.norm(vec)

# Compute eigenvectors
v1 = eigenvector(A, lambda1)
v2 = eigenvector(A, lambda2)

print("\nEigenvectors:")
print("v1 =", v1)
print("v2 =", v2)

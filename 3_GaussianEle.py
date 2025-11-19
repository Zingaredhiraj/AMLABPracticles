# Step 1: Define the system of equations
# A is the coefficient matrix, B is the constants vector

A = [
    [1, 1, 1],
    [2, 3, 1],
    [1, 2, 3]
]

B = [6, 14, 14]
n = len(B)   # Number of equations/variables

# Step 2: Forward Elimination
# Convert A into an upper triangular matrix

for i in range(n):                 # Pivot row
    for k in range(i + 1, n):      # Rows below pivot
        factor = A[k][i] / A[i][i]  # Multiply factor
        for j in range(i, n):       # Columns (start from pivot column)
            A[k][j] -= factor * A[i][j]
        B[k] -= factor * B[i]        # Update B vector

print("Matrix A after forward elimination (upper triangular):")
for row in A:
    print(row)

print("\nModified B after forward elimination:")
print(B)

# Step 3: Back Substitution
x = [0] * n   # Solution vector

for i in range(n - 1, -1, -1):      # Start from last row
    ax = 0
    for j in range(i + 1, n):       # Known variables
        ax += A[i][j] * x[j]
    x[i] = (B[i] - ax) / A[i][i]    # Solve for variable

print("\nSolution vector [x, y, z]:")
print(x)

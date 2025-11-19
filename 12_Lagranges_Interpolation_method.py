# Lagrange Interpolation in Python
import numpy as np
import matplotlib.pyplot as plt

# Sample data points (x, y)
x = np.array([1, 2, 3, 4, 5])   # x-coordinates
y = np.array([2, 4, 1, 3, 7])   # y-coordinates

# Function to perform Lagrange interpolation
def lagrange_interpolation(x_points, y_points, x_val):
    """
    x_points: array of x data points
    y_points: array of y data points
    x_val: the x-value at which interpolation is to be calculated
    Returns: interpolated y-value at x_val
    """
    n = len(x_points)
    result = 0.0

    # Iterate through each data point
    for i in range(n):
        # Compute the Lagrange basis polynomial L_i(x)
        term = y_points[i]
        for j in range(n):
            if i != j:
                term *= (x_val - x_points[j]) / (x_points[i] - x_points[j])
        result += term  # Add current term

    return result

# Interpolate at a new value
x_new = 2.5
y_new = lagrange_interpolation(x, y, x_new)
print(f"Interpolated value at x = {x_new} is y = {y_new}")

# Plotting the data points and interpolation curve
x_range = np.linspace(min(x), max(x), 100)  # smooth curve
y_range = [lagrange_interpolation(x, y, xi) for xi in x_range]

plt.scatter(x, y, color='red', label='Data Points')  # original points
plt.plot(x_range, y_range, color='blue', label='Lagrange Interpolation')  # curve

plt.xlabel('x')
plt.ylabel('y')
plt.title("Lagrange Interpolation")
plt.legend()
plt.grid(True)
plt.show()

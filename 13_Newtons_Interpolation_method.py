# Newton's Interpolation Method in Python

# Function to calculate the divided difference table
def divided_diff(x, y):
    """
    Calculates the divided difference table for Newton's Interpolation.
    x: list of x values
    y: list of y values (f(x))
    returns: a 2D list representing the divided difference table
    """
    n = len(y)

    # Create a 2D list initialized with zeros
    table = [[0 for _ in range(n)] for __ in range(n)]

    # First column is y values
    for i in range(n):
        table[i][0] = y[i]

    # Calculate divided differences
    for j in range(1, n):
        for i in range(n - j):
            table[i][j] = (table[i + 1][j - 1] - table[i][j - 1]) / (x[i + j] - x[i])

    return table


# Function to apply Newton's Interpolation formula
def newton_interpolation(x, y, value):
    """
    Computes the interpolated value at 'value' using Newton's Interpolation.
    x: list of x values
    y: list of y values
    value: the point at which interpolation is required
    returns: interpolated value at x = value
    """
    n = len(x)

    # Get divided difference table
    table = divided_diff(x, y)

    # Start with first y value
    result = table[0][0]

    # Apply Newton's Interpolation formula
    product_term = 1.0
    for i in range(1, n):
        product_term *= (value - x[i - 1])
        result += table[0][i] * product_term

    return result


# Example usage:
x_points = [1, 2, 3, 4]      # x values
y_points = [1, 4, 9, 16]     # f(x) = x^2

# Interpolate at x = 2.5
value_to_interpolate = 2.5
interpolated_value = newton_interpolation(x_points, y_points, value_to_interpolate)

print(f"Interpolated value at x = {value_to_interpolate} is {interpolated_value}")

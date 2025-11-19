import numpy as np
from scipy.stats import norm

# ----------------------------------------
# Function: One-sample Z-test for population mean
# ----------------------------------------
def z_test_single_mean(sample, mu0, sigma=None, alpha=0.05, alternative="two-sided"):
    sample = np.array(sample)
    n = len(sample)                 # Sample size
    x_bar = np.mean(sample)         # Sample mean

    # If population standard deviation (sigma) not given, use sample standard deviation
    if sigma is None:
        sigma = np.std(sample, ddof=1)

    # Compute Z-statistic
    z_stat = (x_bar - mu0) / (sigma / np.sqrt(n))

    # Compute p-value based on test type
    if alternative == "two-sided":
        p_value = 2 * (1 - norm.cdf(abs(z_stat)))
    elif alternative == "greater":
        p_value = 1 - norm.cdf(z_stat)
    elif alternative == "less":
        p_value = norm.cdf(z_stat)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    # Decision: reject or fail to reject the null hypothesis
    reject = p_value <= alpha

    # Return test summary
    return {
        "Sample Mean": x_bar,
        "Hypothesized Mean": mu0,
        "Z-statistic": z_stat,
        "P-value": p_value,
        "Conclusion": "Reject H0" if reject else "Fail to Reject H0"
    }


# ----------------------------------------
# Example: Testing whether mean = 50
# ----------------------------------------
data = [52, 50, 53, 49, 48, 51, 54, 50, 52, 49]
mu0 = 50
alpha = 0.05

# Perform Z-test
result = z_test_single_mean(data, mu0, alpha=alpha, sigma=None, alternative='two-sided')

# Display result
print(result)

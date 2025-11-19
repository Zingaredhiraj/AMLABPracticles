import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
    # 1. BINOMIAL DISTRIBUTION
    # Number of trials
n = 10
    # Probability of success (here 0.25*2 = 0.5)
p = 0.25 * 2
x_bino = np.arange(0, n + 1)
    # Possible values for number of successes (0, 1, ..., n)
    # Probability Mass Function (PMF) for binomial distribution
    # pmf_bino[i] = P(X = x_bino[i])
pmf_bino = stats.binom.pmf(x_bino, n, p)
    # 2. NORMAL DISTRIBUTION
    # Mean (￿) and Standard Deviation (￿)
mu = 0
sigma = 1
# Generate x values in range [-4, 4]
x_norm = np.linspace(-4, 4, 100)
    # Probability Density Function (PDF) for normal distribution
    # pdf_norm[i] = f(x_norm[i])
pmf_norm = stats.norm.pdf(x_norm, mu, sigma)
    # 3. PLOTTING
plt.figure(figsize=(12, 5)) # Create a figure with width=12, height=5
    # Binomial Distribution
plt.subplot(1, 2, 1) # 1 row, 2 columns, 1st plot
plt.stem(x_bino, pmf_bino, basefmt=" ") # Discrete stem plot
plt.title("Binomial Distribution (n=10, p=0.5)")
plt.xlabel("Number of Successes")
plt.ylabel("Probability")
plt.grid(True)
    # Normal Distribution
plt.subplot(1, 2, 2) # 1 row, 2 columns, 2nd plot
plt.plot(x_norm, pmf_norm, color="red") # Continuous curve
plt.title("Normal Distribution (￿=0, ￿=1)")
plt.xlabel("Value")
plt.ylabel("Probability Density")
plt.grid(True)
    # Adjust layout so plots don't overlap
plt.tight_layout()
plt.show()
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# Central Limit Theorem Demonstration
sample_size = 100000   # size of each sample (large → better approximation)
num_samples = 1000     # number of repeated samples

sample_means = []      # to store means of samples
sample_std_devs = []   # to store std. dev. of samples

# 1. Generate samples from Uniform(0,1) and compute their mean & std. dev.
for _ in range(num_samples):
    sample = np.random.uniform(0, 1, sample_size)  # uniform distribution
    sample_means.append(np.mean(sample))
    sample_std_devs.append(np.std(sample))

# 2. Plot distribution of sample means (CLT → should look Normal)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
kde_means = stats.gaussian_kde(sample_means)  # Kernel Density Estimate

x_means = np.linspace(min(sample_means), max(sample_means), 100)
plt.plot(x_means, kde_means(x_means), color='g')

plt.title('Distribution of Sample Means (KDE)')
plt.xlabel('Sample Mean')
plt.ylabel('Density')
plt.grid(True)

# 3. Plot distribution of sample standard deviations
plt.subplot(1, 2, 2)
kde_std = stats.gaussian_kde(sample_std_devs)
x_std = np.linspace(min(sample_std_devs), max(sample_std_devs), 100)
plt.plot(x_std, kde_std(x_std), color='b')

plt.title('Distribution of Sample Standard Deviations (KDE)')
plt.xlabel('Sample Std. Deviation')
plt.ylabel('Density')
plt.grid(True)

plt.tight_layout()
plt.show()

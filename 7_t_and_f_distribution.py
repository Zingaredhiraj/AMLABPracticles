import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t, f  # Import t and F distributions

# --------- t-distribution ---------
df_t = 10                               # degrees of freedom
x_t = np.linspace(-5, 5, 500)           # range of x values
pdf_t = t.pdf(x_t, df_t)                # t-distribution PDF

# --------- F-distribution ---------
dfn, dfd = 5, 20                         # numerator & denominator DOF
x_f = np.linspace(0, 5, 500)            # F distribution defined on [0, ∞)
pdf_f = f.pdf(x_f, dfn, dfd)            # F-distribution PDF

# --------- Plot Both Distributions ---------
plt.figure(figsize=(12, 5))

# Plot t-distribution
plt.subplot(1, 2, 1)
plt.plot(x_t, pdf_t, 'g', label=f't-distribution (df={df_t})')
plt.title('t Distribution')
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.legend()
plt.grid(True)

# Plot F-distribution
plt.subplot(1, 2, 2)
plt.plot(x_f, pdf_f, 'c', label=f'F-distribution (dfn={dfn}, dfd={dfd})')
plt.title('F Distribution')
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

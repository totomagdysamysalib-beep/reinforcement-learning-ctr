# Reinforcement Learning - Cumulative CTR Tracker 🤖📈

This repository contains a Python implementation for tracking and visualizing the **Cumulative Click-Through Rate (CTR)** over time. This is a common and essential evaluation metric used in Reinforcement Learning, specifically in **Multi-Armed Bandit (MAB)** algorithms and Recommendation Systems, to monitor how well an agent learns from user interactions.

---

## 🚀 Overview

The core logic of this project revolves around calculating how the recommendation model improves its selection strategy over time by maximizing rewards (clicks) and minimizing sub-optimal choices.

### Key Concepts Implemented:
1. **Cumulative Rewards (`np.cumsum`):** Tracking the total number of rewards (e.g., clicks) accumulated up to each time step.
2. **Cumulative CTR:** Calculating the running performance metric by dividing total rewards by the current time step ($N$).
3. **Performance Visualization:** Plotting the learning curve using `matplotlib` to easily identify whether the algorithm is converging or improving.

---

## 🛠️ Code Snippet

Here is the main visualization block used in this repository:

```python
import numpy as np
import matplotlib.pyplot as plt

# Calculate cumulative rewards and CTR
cumulative_rewards = np.cumsum(reward_history)
cumulative_ctr = cumulative_rewards / (np.arange(N) + 1)

# Plotting the results
plt.figure(figsize=(15, 5))
plt.plot(cumulative_ctr, color='green', linewidth=2)
plt.grid(True)
plt.title("Cumulative Click-Through Rate (CTR) Over Time")
plt.xlabel("Steps / Interactions")
plt.ylabel("CTR")
plt.show()

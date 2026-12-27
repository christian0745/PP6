import numpy as np
import matplotlib.pyplot as plt
from pandas import DataFrame
plt.style.use("seaborn-v0_8-ticks")

P_0 = 99.5 + 7.88 # pressione ambiente + offset

data = DataFrame({
    "T": [49, 51, 52.2, 52.2,
          54, 56.2, 56.4, 55.6,
          59.4, 60.6, 60.2, 59.8,
          64.6, 64.6, 65.2, 65.4, 65.6,
          70.2, 70.2, 69.8, 70.2, 69.6,
          76.6, 74.6, 76.2, 76.8, 76.0,
          80.2, 80.4, 80.2, 80.6, 79.8,
          84.8, 84.8, 84.6, 84.6, 84.6,
          89.4, 89.4, 89.4, 89.2, 89.6, 89.4],
    "P": [-96.08, -95.11, -94.62, -94.13,
          -93.19, -91.35, -91.56, -92.03,
          -88.77, -87.96, -88.36, -88.83,
          -85.16, -85.13, -84.96, -83.29, -83.63,
          -78.68, -77.39, -78.40, -78.28, -78.90,
          -69.74, -69.94, -70.05, -67.91, -70.12,
          -62.91, -61.90, -60.90, -62.30, -63.74,
          -53.63, -53.86, -55.40, -55.42, -54.67,
          -43.06, -43.75, -45.00, -42.27, -43.00, -44.56],
})

data["P"] = data["P"] + P_0

fig, ax = plt.subplots()
ax.grid(True)
ax.plot(data["T"], data["P"], 'o', c="darkblue", markersize=4)
ax.set_xlabel("$T$ [°C]", fontsize=12)
ax.set_ylabel("$P$ [kPa]", fontsize=12)
fig.savefig("./immagini/plot_dati.png")
plt.show()
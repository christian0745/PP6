import numpy as np
import matplotlib.pyplot as plt
from pandas import DataFrame
plt.style.use("seaborn-v0_8-ticks")

P_0 = 99.5 + 7.88 # pressione ambiente + offset
s_offset = 0.01 # kPa
s_ambiente = 0.5 # kPa

data = DataFrame({
    "T": [49, 51, 52.2, 52.2,
          54, 56.2, 56.4, 55.6,
          59.4, 60.6, 60.2, 59.8,
          64.6, 64.6, 65.2, 65.4, 65.6,
          70.2, 70.2, 69.8, 70.2, 69.6,
          76.6, 74.6, 76.2, 76.8, 76.0,
          80.2, 80.4, 80.2, 80.6, 79.8,
          84.8, 84.8, 84.6, 84.6, 84.6,
          89.4, 89.4, 89.4, 89.2, 89.6, 89.4], # °C
    "P": [-96.08, -95.11, -94.62, -94.13,
          -93.19, -91.35, -91.56, -92.03,
          -88.77, -87.96, -88.36, -88.83,
          -85.16, -85.13, -84.96, -83.29, -83.63,
          -78.68, -77.39, -78.40, -78.28, -78.90,
          -69.74, -69.94, -70.05, -67.91, -70.12,
          -62.91, -61.90, -60.90, -62.30, -63.74,
          -53.63, -53.86, -55.40, -55.42, -54.67,
          -43.06, -43.75, -45.00, -42.27, -43.00, -44.56], # kPa
})

data["P"] = data["P"] + P_0

data = data[~data["T"].isin([49, 54])] # scarto i dati che distano un po' dai "mucchietti"
# in maniera completamente arbitraria, poi andrà visto un criterio un po' più rigoroso

fig, ax = plt.subplots()
ax.grid(True)
ax.plot(data["T"], data["P"], 'o', c="darkblue", markersize=4)
ax.set_xlabel("$T$ [°C]", fontsize=12)
ax.set_ylabel("$P$ [kPa]", fontsize=12)
fig.savefig("./immagini/plot_dati.png")
plt.show()

mean_values = DataFrame({
    "T": [],
    "s_T": [],
    "P": [],
    "s_P": [],
})

# costruisce i range di valori che mi interessano dati gli step
steps = [0, 3, 3, 4, 5, 5, 5, 5, 5, 6]
ranges = []
for k in range(1, 10+1):
    ranges.append(int(np.sum(steps[:k])))
# fa la media e la dispersione dei valori nei vari range per ottenere "singoli punti"...
# ...sarà giusto?
for i in range(len(ranges)-1):
    val = data[ranges[i]: ranges[i+1]]
    mean_values.loc[i] = [val.mean()["T"], val.std(ddof=1)["T"], val.mean()["P"], val.std(ddof=1)["P"]]

print(mean_values)

fig, ax = plt.subplots()
ax.grid(True)
ax.errorbar(mean_values['T'], mean_values['P'], fmt='o', c="black", markersize=4,
            yerr=mean_values['s_P'], xerr=mean_values['s_T'], capsize=2, elinewidth=1, ecolor="red")
ax.set_xlabel("$T$ [°C]", fontsize=12)
ax.set_ylabel("$P$ [kPa]", fontsize=12)
fig.savefig("./immagini/plot_mucchi.png")
plt.show()

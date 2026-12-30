import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from scipy import stats
from scipy.optimize import curve_fit

plt.style.use("seaborn-v0_8-ticks")

# Costanti
M = 18 # g/mol
R = 8.314462618 # J/(K mol)

# Dati
# Misure ripetute: una lista per ogni punto, con più valori della stessa grandezza
T_mis= [[52.2, 52.2],
          [56.2, 56.4],
          [59.4, 59.8, 60.6, 60.2], 
          [64.6, 64.6], 
          [65.2, 65.4, 65.6],
          [70.2, 70.2, 69.8, 70.2, 69.6],
          [76.6, 76.4, 76.2, 76.8, 76.0],
          [80.2, 80.4, 80.2, 80.6, 79.8],
          [84.8, 84.8, 84.6, 84.6, 84.6],
          [89.4, 89.4, 89.4, 89.2, 89.6, 89.4]] # °C
p_mis = [[-94.62, -94.13],
          [-91.35, -91.56], 
          [-88.77, -88.83, -87.96, -88.36],
          [-85.16, -85.13], 
          [-84.96, -83.29, -83.63],
          [-78.68, -77.39, -78.40, -78.28, -78.90],
          [-69.74, -69.94, -70.05, -67.91, -70.12],
          [-62.91, -61.90, -60.90, -62.30, -63.74],
          [-53.63, -53.86, -55.40, -55.42, -54.67],
          [-43.06, -43.75, -45.00, -42.27, -43.00, -44.56]] # kPa

sT_str = 0.02              # incertezza strumentale su T [K]
sp_str = 0.01              # incertezza strumentale su p [kPa]
off_T, u_off_T = 273.15, 0.2   # convenzione: valore = misura - off  ->  T[K] = T[°C] + 273.15
off_p, u_off_p = 99.5+7.88, 0.5         # p assoluta = misura + 107 kPa

def media_e_inc(mis, s_str, off):
    media   = np.array([np.mean(r) for r in mis]) + off                       # correzione dell'offset
    s_media = np.array([np.std(r, ddof=1) for r in mis])    # incertezza sulla media
    return media, np.sqrt(s_media**2 + s_str**2)

T, uT = media_e_inc(T_mis, sT_str, off_T)
p, up = media_e_inc(p_mis, sp_str, off_p)

fig, ax = plt.subplots()
ax.grid(True)
ax.errorbar(T, p, fmt='o', c="black", markersize=4,
            yerr=up, xerr=uT, capsize=2, elinewidth=1, ecolor="red")
ax.set_xlabel("$T$ [°C]", fontsize=12)
ax.set_ylabel("$P$ [kPa]", fontsize=12)
fig.savefig("./immagini/plot_mucchi.png")
plt.show()

assert len(T) == len(p), "T_mis e p_mis devono avere lo stesso numero di punti"

# Linearizzazione: ln p = ln C - (lambda*M/R) * (1/T)
x0 = 0.0029                 # centraggio a mano (vicino alla media di 1/T)

T_0 = T[0]
s_T_0 = uT[0]
# Devo considerare T_0 come offset
x  = 1/T - 1/T_0
ux = uT*(1/T**2)              # propagazione: |d(1/T)/dT| * uT

P_0 =p[0]
s_P_0 = up[0]
y  = np.log(p) - np.log(P_0)
uy = up / p                  # propagazione: |d(ln p)/dp| * up

assert len(x) == len(ux) == len(y) == len(uy), "Gli array devono avere la stessa lunghezza"


# Fit lineare con scipy (curve_fit)

def modello(x, m, c):
    return m * x + c

def fit_lineare(x, y, sy):
    popt, pcov = curve_fit(modello, x, y, sigma=sy, absolute_sigma=True)
    m, c = popt
    sm, sc = np.sqrt(np.diag(pcov))
    cov = pcov[0][1]
    rho = cov / (sm * sc)
    return m, sm, c, sc, cov, rho

# prima iterazione (ux ignorato)
m0, sm0, c0, sc0, cov0, rho0 = fit_lineare(x, y, uy)

# propago l'incertezza di x su y con la pendenza stimata
uy_new = np.sqrt(uy**2 + (m0 * ux)**2)

# fit finale
m, sm, c, sc, cov, rho = fit_lineare(x, y, uy_new)

print(f"m         = {m:.4f}")
print(f"sigma(m)  = {sm:.4f}")
print(f"c         = {c:.4f}")
print(f"sigma(c)  = {sc:.4f}")
print(f"cov(m, c) = {cov:.4f}")
print(f"rho(m, c) = {rho:.4f}")

# chi quadro
chi2 = np.sum(((y - modello(x, m, c)) / uy_new)**2)
ndof = len(x) - 2
print(f"chi2/ndof = {chi2:.2f}/{ndof}")

lambda_ev = - (R/M) * m
s_lambda_ev = (R/M) * sm
print(f"lambda_ev = {lambda_ev} +- {s_lambda_ev}")

plt.grid()
xx = np.linspace(x.min(), x.max(), 10)
plt.errorbar(x, y, yerr=uy_new, xerr=ux, fmt='o', c='black',capsize=2, elinewidth=2, markersize=5,
             ecolor='red', label='dati')
plt.plot(xx, modello(xx, m, c), label='fit', linewidth=2)
plt.xlabel('$1/(T - x_0)$ [1/K]'); plt.ylabel('$\\log(p)$')
plt.legend()
plt.savefig("./immagini/fit_lin.png")
plt.show()


# # Fit attraverso integrazione della posterior
# # Prior costante, quindi posterior ∝ likelihood. Per evitare problemi numerici si lavora con la log-likelihood e si divide per il valore al massimo (la normalizzazione successiva compensa).

# def log_like(M, C, Y, X, SigmaY):
#     return np.sum(stats.norm.logpdf(Y, M * X + C, SigmaY))

# LOGMAX = log_like(m, c, y, x, uy_new)

# def posterior(M, C, Y, X, SigmaY):
#     return np.exp(log_like(M, C, Y, X, SigmaY) - LOGMAX)

# # Range di integrazione: +/- 5 sigma attorno al fit
# range_m = (m - 5*sm, m + 5*sm)
# range_c = (c - 5*sc, c + 5*sc)


# # Grafico della posterior

# m_values = np.linspace(*range_m, 100)
# c_values = np.linspace(*range_c, 100)
# m_mesh, c_mesh = np.meshgrid(m_values, c_values)

# # log-likelihood sulla griglia, sfruttando il broadcasting
# Yexp = m_mesh[..., None] * x + c_mesh[..., None]
# logL = np.sum(stats.norm.logpdf(y, Yexp, uy_new), axis=-1)
# posterior_mesh = np.exp(logL - LOGMAX)

# cs = plt.contourf(m_mesh, c_mesh, posterior_mesh, cmap='jet', levels=100)
# cbar = plt.colorbar(cs)
# cbar.set_label('f(m,c) (non normalizzata)', rotation=270, labelpad=20)
# plt.xlabel('m'); plt.ylabel('c'); plt.grid()
# plt.title('Posterior probability density function')
# plt.show()


# # Normalizzazione e momenti

# normalization, err_norm = integrate.nquad(posterior, [range_m, range_c], args=(y, x, uy_new))
# print(normalization, err_norm)

# def posterior_norm(M, C, Y, X, SigmaY):
#     return posterior(M, C, Y, X, SigmaY) / normalization

# def arg_E_m_k(M, C, k, Y, X, SigmaY):
#     return M**k * posterior_norm(M, C, Y, X, SigmaY)

# def arg_E_c_k(M, C, k, Y, X, SigmaY):
#     return C**k * posterior_norm(M, C, Y, X, SigmaY)

# def arg_E_mc(M, C, Y, X, SigmaY):
#     return M * C * posterior_norm(M, C, Y, X, SigmaY)

# ranges = [range_m, range_c]
# E_m,  _ = integrate.nquad(arg_E_m_k, ranges, args=(1, y, x, uy_new))
# E_m2, _ = integrate.nquad(arg_E_m_k, ranges, args=(2, y, x, uy_new))
# E_c,  _ = integrate.nquad(arg_E_c_k, ranges, args=(1, y, x, uy_new))
# E_c2, _ = integrate.nquad(arg_E_c_k, ranges, args=(2, y, x, uy_new))
# E_mc, _ = integrate.nquad(arg_E_mc,  ranges, args=(y, x, uy_new))

# Sigma_m = np.sqrt(E_m2 - E_m**2)
# Sigma_c = np.sqrt(E_c2 - E_c**2)
# Cov_mc  = E_mc - E_m * E_c
# Rho_mc  = Cov_mc / (Sigma_m * Sigma_c)

# print("Posterior (integrazione numerica):")
# print(f"m = {E_m:.6f} +/- {Sigma_m:.6f}")
# print(f"c = {E_c:.6f} +/- {Sigma_c:.6f}")
# print(f"Cov[m,c] = {Cov_mc:.6f}")
# print(f"Rho[m,c] = {Rho_mc:.6f}")
# print("\nFit con curve_fit:")
# print(f"m = {m:.6f} +/- {sm:.6f}")
# print(f"c = {c:.6f} +/- {sc:.6f}")
# print(f"Cov[m,c] = {cov:.6f}")
# print(f"Rho[m,c] = {rho:.6f}")


# # Distribuzioni marginali
# # Per integrare via una variabile, `nquad` integra sui primi argomenti della funzione: per questo l'ordine degli argomenti cambia.

# def post_int_m(M, C, Y, X, SigmaY):      # integra su M, C fissato
#     return posterior_norm(M, C, Y, X, SigmaY)

# def post_int_c(C, M, Y, X, SigmaY):      # integra su C, M fissato
#     return posterior_norm(M, C, Y, X, SigmaY)

# marg_c = np.array([integrate.nquad(post_int_m, [range_m], args=(cv, y, x, uy_new))[0] for cv in c_values])
# marg_m = np.array([integrate.nquad(post_int_c, [range_c], args=(mv, y, x, uy_new))[0] for mv in m_values])

# fig, axs = plt.subplots(1, 2, figsize=(12, 4))
# for ax, vals, marg, E, S, nome in [(axs[0], c_values, marg_c, E_c, Sigma_c, 'c'),
#                                    (axs[1], m_values, marg_m, E_m, Sigma_m, 'm')]:
#     ax.plot(vals, marg, linewidth=4, label='Posterior')
#     ax.axvline(E, color='r', label=f'E[{nome}]')
#     ax.axvline(E + S, color='orange', linestyle='--', label=f'E[{nome}] $\\pm 1\\sigma$')
#     ax.axvline(E - S, color='orange', linestyle='--')
#     ax.plot(vals, stats.norm.pdf(vals, E, S), 'k--', linewidth=1, label='Gaussiana')
#     ax.set_xlabel(nome); ax.set_ylabel(f'f({nome})'); ax.legend(); ax.grid()
# plt.tight_layout(); plt.show()


# # Calore latente di evaporazione
# R    = 8.314        # J/(mol K)
# Mmol = 0.018        # kg/mol

# lam  = -m * R / Mmol
# ulam = sm * R / Mmol   # λ è lineare in m, quindi l'errore si propaga direttamente

# print(f"lambda_ev = {lam:.4g} +/- {ulam:.2g} J/kg")
# print(f"lambda_ev = {lam*Mmol:.4g} +/- {ulam*Mmol:.2g} J/mol")

# # ln C (c è ln p in corrispondenza di 1/T = x0)
# lnC = c - m * x0
# print(f"ln C = {lnC:.4g}  (p in kPa)")
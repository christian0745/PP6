import numpy as np
from scipy import stats
from matplotlib import cm, pyplot as plt
from scipy import integrate
from scipy.optimize import curve_fit

from vapore import T, uT, p, up

plt.style.use("seaborn-v0_8-ticks")

def f(A,B,X):
    return A*np.exp(B*X)


x = 1/T
y = p

w = (y/up)**2 # pesi
# media pesata per determinare l'offset x0
# si fa questo per avere a e b "completamente" scorrelati
x0 = np.sum(w*x)/np.sum(w) 

x = x - x0
ux = uT*(1/T**2)

plt.errorbar(x, y, up, ux)
plt.show()

print(x)
print(y)
print(up)

# prima iterazione (ux ignorato)
p, cov = curve_fit(lambda X, A, B: f(A, B, X), x, y, sigma=up)
a0 = p[0]; b0 = p[1]

# propago l'incertezza di x su y
uy = np.sqrt(up**2 + (f(a0*b0, b0, x)*ux)**2)

p0, cov = curve_fit(lambda X, A, B: f(A, B, X), x, y,
                    p0=(29, -5100), sigma=uy, absolute_sigma=True)
s0 = np.sqrt(np.diag(cov))
chi2_min = np.sum(((y - f(p0[0], p0[1], x)) / uy)**2)

alim = (p0[0] - 4*s0[0], p0[0] + 4*s0[0])
blim = (p0[1] - 4*s0[1], p0[1] + 4*s0[1])

def posterior(A,B,Y,X,SigmaY):    
    chi2 = np.sum(((Y - f(A, B, X)) / SigmaY)**2)
    return np.exp(-0.5 * (chi2 - chi2_min))

N = 500
a_values = np.linspace(alim[0], alim[1], N)
b_values = np.linspace(blim[0], blim[1], N)
a_mesh, b_mesh = np.meshgrid(a_values, b_values)

posterior_values = np.zeros(len(a_values)*len(b_values))
idx = 0
for aval, bval in np.nditer([a_mesh, b_mesh]):
    posterior_values[idx]=posterior(aval,bval,y,x,uy) 
    idx = idx + 1
posterior_mesh = posterior_values.reshape((len(a_values), len(b_values)))

fig = plt.figure()
ax1 = plt.contourf(a_mesh, b_mesh, posterior_mesh, cmap=cm.jet, levels=100)
cbar = plt.colorbar(ax1)
cbar.set_label('f(a,b)', rotation=270, labelpad=20)
plt.xlabel("a")
plt.ylabel("b")
plt.title("Posterior probability density function")
plt.savefig("./immagini/posterior2d.png")
plt.show()

fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
surf = ax.plot_surface(a_mesh, b_mesh, posterior_mesh, cmap=cm.jet,
                       linewidth=0, antialiased=False)

ax.set_xlabel('a')
ax.set_ylabel('b')
ax.set_zlabel('f(a,b)')
plt.title("Posterior probability density function")
plt.savefig("./immagini/posterior3d.png")
plt.show()

# Range delle variabili su cui fare inferenza
range_a = alim
range_b = blim

# Integrale di normalizzazione della posterior
normalization, integral_error_norm = integrate.nquad(posterior, 
                                                    [range_a, #m
                                                     range_b  #c
                                                    ],
                                                    args=(y,x,uy)
                                                    )
#print (normalization, integral_error_norm)

# Posterior normalizzata (PDF)
def posterior_norm(A,B,Y,X,SigmaY):    
    return posterior(A,B,Y,X,SigmaY) / normalization

# L'argomento dell'integrale del valore atteso di c^k 
def arg_E_a_k(A,B,k,Y,X,SigmaY):
    return np.power(A,k) * posterior_norm(A,B,Y,X,SigmaY)

# L'argomento dell'integrale del valore atteso di m^k 
def arg_E_b_k(A,B,k,Y,X,SigmaY):
    return np.power(B,k) * posterior_norm(A,B,Y,X,SigmaY)

# L'argomento dell'integrale del valore atteso di m*c
def arg_E_ab(A,B,Y,X,SigmaY):
    return A * B * posterior_norm(A,B,Y,X,SigmaY)

E_a, error_int_E_a = integrate.nquad(arg_E_a_k, 
                                    [range_a, #m
                                    range_b  #c
                                    ],
                                    args=(1,y,x,uy)#k=1
                                    )
E_a2, error_int_E_a2 = integrate.nquad(arg_E_a_k, 
                                        [range_a, #m
                                        range_b  #c
                                        ],
                                        args=(2,y,x,uy)#k=2
                                        )
Var_a = E_a2 - E_a**2
Sigma_a = np.sqrt(Var_a)

E_b, error_int_E_b = integrate.nquad(arg_E_b_k, 
                                    [range_a, #m
                                    range_b  #c
                                    ],
                                    args=(1,y,x,uy)#k=1
                                    )
E_b2, error_int_E_b2 = integrate.nquad(arg_E_b_k, 
                                        [range_a, #m
                                        range_b  #c
                                        ],
                                        args=(2,y,x,uy)#k=2
                                        )
Var_b = E_b2 - E_b**2
Sigma_b = np.sqrt(Var_b)

E_ab, error_int_E_ab = integrate.nquad(arg_E_ab, 
                                       [range_a, #m
                                        range_b  #c
                                        ],
                                        args=(y,x,uy)
                                        )
Cov_ab = E_ab - E_a*E_b
Rho_ab = Cov_ab / (Sigma_a*Sigma_b)

print (f"a_fit: ({E_a} +/- {Sigma_a}) [kPa]")
print (f"b_fit: ({E_b} +/- {Sigma_b}) [1/K]")
print("Cov[a,b] fit: ", Cov_ab)
print("Rho[a,b] fit: ", Rho_ab)


posterior_norm_b = lambda B: np.fabs(integrate.nquad(posterior_norm, [range_a], args=(B,y,x,uy))[0]) # Marginale
posterior_norm_b_vfunc = np.vectorize(posterior_norm_b)

posterior_norm_b_values = posterior_norm_b_vfunc(b_values)

plt.plot(b_values,posterior_norm_b_values,label='Posterior',linewidth=4)
plt.xlabel("b")
plt.ylabel("f(b)")
plt.axvline(x = E_b, color = 'r', linestyle='-',label='E[b]')
plt.axvline(x = E_b+Sigma_b, color = 'orange', linestyle='--', label=r'$E[b] \pm 1\sigma$')
plt.axvline(x = E_b-Sigma_b, color = 'orange', linestyle='--')
plt.plot(b_values, stats.norm.pdf(b_values,E_b,Sigma_b), linewidth=1, color='black',linestyle='--',label='Gaussian')
plt.legend()
plt.savefig("./immagini/dist_b.png")
plt.show()


def posterior_a(B,A,Y,X,SigmaY):    
    chi2 = np.sum(((Y - f(A, B, X)) / SigmaY)**2)
    return np.exp(-0.5 * (chi2 - chi2_min))

def posterior_a_norm(B,A,Y,X,SigmaY):    
    return posterior_a(B,A,Y,X,SigmaY) / normalization

posterior_norm_a = lambda A: integrate.nquad(posterior_a_norm, [range_b], args=(A,y,x,uy))[0] # Marginale
posterior_norm_a_vfunc = np.vectorize(posterior_norm_a)

posterior_norm_a_values = posterior_norm_a_vfunc(a_values)

plt.plot(a_values,posterior_norm_a_values,label='Posterior',linewidth=4)
plt.xlabel("a")
plt.ylabel("f(a)")
plt.axvline(x = E_a, color = 'r', linestyle='-',label='E[a]')
plt.axvline(x = E_a+Sigma_a, color = 'orange', linestyle='--', label=r'$E[a] \pm 1\sigma$')
plt.axvline(x = E_a-Sigma_a, color = 'orange', linestyle='--')
plt.plot(a_values, stats.norm.pdf(a_values,E_a,Sigma_a), linewidth=1, color='black',linestyle='--',label='Gaussian')
plt.legend()
plt.savefig("./immagini/dist_a.png")
plt.show()

residui = y - f(E_a, E_b, x)
chi2 = np.sum((residui / uy)**2)
glib = len(x) - 2

print(chi2, glib)

# Sovrappongo ai dati l'esponenziale restituito dal fit per integrazione della posterior
range = np.linspace(np.array(x).min(), np.array(x).max(), 100)
fig, ax = plt.subplots()
ax.grid()
ax.plot(range, f(E_a, E_b, range), '--', linewidth=2, label='fit')
ax.errorbar(x, y, yerr=up, xerr=ux, ecolor='red', elinewidth=1, markersize=3, capsize=2,
              color='black', fmt='o', label="dati")
ax.set_xlabel("$T$ [K]")
ax.set_ylabel("$P$ [kPa]")
ax.legend()
plt.savefig("./immagini/fit_exp.png")
plt.show()
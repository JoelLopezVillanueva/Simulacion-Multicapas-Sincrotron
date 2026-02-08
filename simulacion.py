import numpy as np
import matplotlib.pyplot as plt

# =================================================================
# 1. PARÁMETROS FÍSICOS Y DATOS DE MATERIALES
# =================================================================
lam = 1.54051  # Longitud de onda (Angstroms) para Cu K-alpha
k = 2 * np.pi / lam
r0 = 2.82e-5  # Radio clásico del electrón (Angstroms)

# Datos de densidad electrónica (rho) y absorción (mu) - Tabla 3.1
mats = {
    'W': {'rho': 4.678, 'mu': 33.235e-6},  # Wolframio
    'Si': {'rho': 0.699, 'mu': 1.399e-6},  # Silicio
    'Au': {'rho': 4.666, 'mu': 40.108e-6},  # Oro
    'C': {'rho': 0.680, 'mu': 0.104e-6},  # Carbono
    'Vac': {'rho': 0.000, 'mu': 0.000}  # Vacío (Teórico)
}


# =================================================================
# 2. MODELO A: APROXIMACIÓN CINEMÁTICA (Suma simple de ondas)
# =================================================================
def simular_cinematica(Q, N, Lambda, Gamma, matA, matB):
    zeta = (Q * Lambda) / (2 * np.pi)
    rho_AB = mats[matA]['rho'] - mats[matB]['rho']

    # Reflectividad de una sola bicapa (función sinc)
    sinc_val = np.sin(np.pi * Gamma * zeta) / (np.pi * Gamma * zeta)
    r1 = -2j * r0 * rho_AB * (Lambda ** 2 * Gamma / zeta) * sinc_val

    # Parámetro de absorción media
    sin_theta = (Q * lam) / (4 * np.pi)
    beta = (Lambda / sin_theta) * (mats[matA]['mu'] * Gamma + mats[matB]['mu'] * (1 - Gamma))

    # Suma de N bicapas con desfase
    num = 1 - np.exp(1j * 2 * np.pi * zeta * N) * np.exp(-beta * N)
    den = 1 - np.exp(1j * 2 * np.pi * zeta) * np.exp(-beta)

    return np.abs(r1 * (num / den)) ** 2


# =================================================================
# 3. MODELO B: MÉTODO DE PARRATT (Cálculo recursivo exacto)
# =================================================================
def simular_parratt(Q, N, Lambda, Gamma, matA, matB):
    d_A, d_B = Lambda * Gamma, Lambda * (1 - Gamma)
    layers_rho = [mats[matA]['rho'], mats[matB]['rho']] * N
    layers_mu = [mats[matA]['mu'], mats[matB]['mu']] * N
    layers_d = [d_A, d_B] * N
    rho_sub, mu_sub = mats[matB]['rho'], mats[matB]['mu']

    def get_Qj(Q_in, rho, mu):
        return np.sqrt(Q_in ** 2 - 16 * np.pi * rho * r0 + 1j * 4 * k * mu)

    # Cálculo recursivo desde el sustrato hacia la superficie
    Q_sub = get_Qj(Q, rho_sub, mu_sub)
    Q_last = get_Qj(Q, layers_rho[-1], layers_mu[-1])
    r_next = (Q_last - Q_sub) / (Q_last + Q_sub)

    for j in range(len(layers_rho) - 1, -1, -1):
        Q_j = get_Qj(Q, layers_rho[j], layers_mu[j])
        Q_prev = Q if j == 0 else get_Qj(Q, layers_rho[j - 1], layers_mu[j - 1])
        r_fresnel = (Q_prev - Q_j) / (Q_prev + Q_j)
        phase = np.exp(1j * layers_d[j] * Q_j)
        r_next = (r_fresnel + r_next * phase) / (1 + r_fresnel * r_next * phase)

    return np.abs(r_next) ** 2


# =================================================================
# 4. GENERACIÓN DE RESULTADOS
# =================================================================
Q_range = np.linspace(0.01, 0.4, 1000)
color_uni = '#1A1F71'

# --- FIGURA 1: RÉPLICA FIG. 3.10 (Modelo Cinemático W/Si) ---
plt.figure(figsize=(10, 6))
R_baseline = simular_cinematica(Q_range[Q_range <= 0.3], 10, 50, 0.2, 'W', 'Si')
plt.semilogy(Q_range[Q_range <= 0.3], R_baseline, color=color_uni, linewidth=1.5)
plt.title(r'Simulación Cinemática 10x [W(10$\AA$) / Si(40$\AA$)]', fontsize=14)
plt.xlabel(r'Vector de transferencia $Q$ ($\AA^{-1}$)')
plt.ylabel(r'Reflectividad $R$')
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.xlim(0, 0.3)
plt.ylim(1e-4, 1.5)
plt.tight_layout()
plt.savefig('grafica_simple_cinematica.png', dpi=300)
plt.show()

# --- FIGURA 2: ESTUDIO PARAMÉTRICO (4 PANELES - CINEMÁTICA) ---
fig1, ax1 = plt.subplots(2, 2, figsize=(15, 11))
plt.subplots_adjust(hspace=0.35, wspace=0.25)
fig1.suptitle('Estudio Paramétrico: Modelo Cinemático', fontsize=16, fontweight='bold')

# Paneles Cinemática
for n in [10, 50, 150]: ax1[0, 0].semilogy(Q_range, simular_cinematica(Q_range, n, 50, 0.2, 'W', 'Si'), label=f'N={n}')
ax1[0, 1].semilogy(Q_range, simular_cinematica(Q_range, 20, 50, 0.2, 'W', 'Si'), label='W/Si')
ax1[0, 1].semilogy(Q_range, simular_cinematica(Q_range, 20, 50, 0.2, 'W', 'Vac'), '--', label='W/Vacío')
for l in [40, 60, 80]: ax1[1, 0].semilogy(Q_range, simular_cinematica(Q_range, 20, l, 0.2, 'W', 'Si'),
                                          label=fr'$\Lambda$={l} $\AA$')
for g in [0.2, 0.5, 0.8]: ax1[1, 1].semilogy(Q_range, simular_cinematica(Q_range, 20, 50, g, 'W', 'Si'),
                                             label=fr'$\Gamma$={g}')

for ax in ax1.flat:
    ax.set_ylim(1e-5, 5);
    ax.legend(fontsize=9);
    ax.grid(True, alpha=0.15)
    ax.set_xlabel(r'Vector $Q$ ($\AA^{-1}$)');
    ax.set_ylabel('Reflectividad R')

plt.savefig('paneles_cinematica.png', dpi=300, bbox_inches='tight')
plt.show()

# --- FIGURA 3: ESTUDIO PARAMÉTRICO (4 PANELES - PARRATT) ---
fig2, ax2 = plt.subplots(2, 2, figsize=(15, 11))
plt.subplots_adjust(hspace=0.35, wspace=0.25)
fig2.suptitle('Estudio Paramétrico: Modelo de Parratt', fontsize=16, fontweight='bold')

# Paneles Parratt
for n in [10, 50, 150]: ax2[0, 0].semilogy(Q_range, simular_parratt(Q_range, n, 50, 0.2, 'W', 'Si'), label=f'N={n}')
ax2[0, 1].semilogy(Q_range, simular_parratt(Q_range, 20, 50, 0.2, 'W', 'Si'), label='W/Si')
ax2[0, 1].semilogy(Q_range, simular_parratt(Q_range, 20, 50, 0.2, 'W', 'Vac'), '--', label='W/Vacío')
for l in [40, 60, 80]: ax2[1, 0].semilogy(Q_range, simular_parratt(Q_range, 20, l, 0.2, 'W', 'Si'),
                                          label=fr'$\Lambda$={l} $\AA$')
for g in [0.2, 0.5, 0.8]: ax2[1, 1].semilogy(Q_range, simular_parratt(Q_range, 20, 50, g, 'W', 'Si'),
                                             label=fr'$\Gamma$={g}')

for ax in ax2.flat:
    ax.set_ylim(1e-6, 1.5);
    ax.legend(fontsize=9);
    ax.grid(True, alpha=0.15)
    ax.set_xlabel(r'Vector $Q$ ($\AA^{-1}$)');
    ax.set_ylabel('Reflectividad R')

plt.savefig('paneles_parratt.png', dpi=300, bbox_inches='tight')
plt.show()

print("Simulación finalizada. Se han generado 3 archivos de imagen.")

import numpy as np
import matplotlib.pyplot as plt

# =================================================================
# 1. PARÁMETROS FÍSICOS Y DATOS DE MATERIALES
# =================================================================
lam = 1.54051  # Longitud de onda (Angstroms) para Cu K-alpha
k = 2 * np.pi / lam
r0 = 2.82e-5   # Radio clásico del electrón (Angstroms)

mats = {
    'W': {'rho': 4.678, 'mu': 33.235e-6},
    'Si': {'rho': 0.699, 'mu': 1.399e-6},
    'Au': {'rho': 4.666, 'mu': 40.108e-6},
    'C': {'rho': 0.680, 'mu': 0.104e-6},
    'Vac': {'rho': 0.000, 'mu': 0.000},
    'Ge': {'rho': 1.412, 'mu': 3.752e-6},
    'Ag': {'rho': 2.755, 'mu': 22.128e-6}
}

# =================================================================
# 2. MODELO DE PARRATT CON RUGOSIDAD (Factor Nevot-Croce)
# =================================================================
def simular_parratt_rugosidad(Q_array, N, Lambda, Gamma, matA, matB, sigma):
    """
    sigma: Rugosidad cuadrática media (RMS) de las interfases en Angstroms.
    """
    d_A, d_B = Lambda * Gamma, Lambda * (1 - Gamma)
    # Construcción de la multicapa
    layers_rho = [mats[matA]['rho'], mats[matB]['rho']] * N
    layers_mu = [mats[matA]['mu'], mats[matB]['mu']] * N
    layers_d = [d_A, d_B] * N
    rho_sub, mu_sub = mats[matB]['rho'], mats[matB]['mu']

    def get_Qj(Q_in, rho, mu):
        # Calcula el momento de transferencia dentro de la capa j
        return np.sqrt(Q_in ** 2 - 16 * np.pi * rho * r0 + 1j * 4 * k * mu)

    R_out = np.zeros_like(Q_array, dtype=float)

    for idx, Q in enumerate(Q_array):
        # Sustrato
        Q_sub = get_Qj(Q, rho_sub, mu_sub)
        Q_last = get_Qj(Q, layers_rho[-1], layers_mu[-1])
        
        # Reflexión en la interfase fondo-sustrato con atenuación
        r_fresnel_ideal_sub = (Q_last - Q_sub) / (Q_last + Q_sub)
        r_next = r_fresnel_ideal_sub * np.exp(-0.5 * Q_last * Q_sub * sigma**2)

        # Cálculo recursivo desde abajo hacia la superficie
        for j in range(len(layers_rho) - 1, -1, -1):
            Q_j = get_Qj(Q, layers_rho[j], layers_mu[j])
            Q_prev = Q if j == 0 else get_Qj(Q, layers_rho[j - 1], layers_mu[j - 1])
            
            # Coeficiente de Fresnel ideal
            r_fresnel_ideal = (Q_prev - Q_j) / (Q_prev + Q_j)
            
            # Aplicamos factor de rugosidad de Nevot-Croce
            r_fresnel = r_fresnel_ideal * np.exp(-0.5 * Q_prev * Q_j * sigma**2)
            
            # Fase y acoplamiento de reflexión
            phase = np.exp(1j * layers_d[j] * Q_j)
            r_next = (r_fresnel + r_next * phase) / (1 + r_fresnel * r_next * phase)

        R_out[idx] = np.abs(r_next) ** 2

    return R_out



# =================================================================
# 3. GENERACIÓN DE GRÁFICAS 
# =================================================================
Q_range = np.linspace(0.01, 0.4, 1000)
sigma_val = 3 

# Paleta unificada del póster
COLOR_INDIGO = '#1A1F71'
COLOR_MEDIO   = '#FF9F43'
COLOR_LIME    = '#D4FF00'

# CONFIGURACIÓN DE TAMAÑOS PARA PÓSTER A0 (3 COLUMNAS)
# Subimos los tamaños para garantizar legibilidad a 1 metro 
plt.style.use('default')
plt.rcParams.update({
    'font.size': 22,           # Tamaño base (Guía: mín 22pt)
    'axes.titlesize': 32,      # Títulos grandes para destacar secciones
    'axes.titlecolor': COLOR_INDIGO, 
    'axes.labelsize': 28,      # Etiquetas de ejes muy claras
    'axes.labelcolor': COLOR_INDIGO, 
    'xtick.labelsize': 24,     # Números de los ejes legibles
    'ytick.labelsize': 24,     
    'xtick.color': COLOR_INDIGO, 
    'ytick.color': COLOR_INDIGO,
    'legend.fontsize': 22,     # Leyenda acorde al texto del póster
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'lines.linewidth': 4.5     # Líneas más gruesas para ver tendencias fácilmente
})

# --- FIGURA 1: PERIODO GRANDE (Lambda = 100) ---
plt.figure(figsize=(14, 10)) # Aumentamos un poco el lienzo
Q_subset = Q_range[Q_range >= 0.1]

R_Au_C  = simular_parratt_rugosidad(Q_subset, 60, 100, 0.2, 'Au', 'C', sigma_val)
R_W_Si  = simular_parratt_rugosidad(Q_subset, 60, 100, 0.2, 'W', 'Si', sigma_val) 
R_Ag_Ge = simular_parratt_rugosidad(Q_subset, 60, 100, 0.2, 'Ag', 'Ge', sigma_val) 

plt.semilogy(Q_subset, R_Au_C,  label='Au / C (Alto)', color=COLOR_INDIGO)
plt.semilogy(Q_subset, R_W_Si, label='W / Si (Medio)', color=COLOR_MEDIO, linestyle='--')
plt.semilogy(Q_subset, R_Ag_Ge, label='Ag / Ge (Bajo)', color=COLOR_LIME)

plt.title(r'$\mathbf{Efecto\ del\ Contraste\ (\Lambda=100\ \AA)}$', pad=25)
plt.xlabel(r'$\mathbf{Vector\ Q\ (\AA^{-1})}$', labelpad=15)
plt.ylabel(r'$\mathbf{Reflectividad\ R\ (Log)}$', labelpad=15)

plt.grid(True, which="both", ls="-", color='gray', alpha=0.3)
plt.xlim(0.1, 0.3)
plt.ylim(1e-7, 2.0)

plt.legend(loc='lower left', framealpha=0.95, edgecolor=COLOR_INDIGO)
plt.tight_layout()
plt.savefig('contraste_fig1_poster.pdf', dpi=400) # Formato vectorial para nitidez 
plt.show()



print("¡Gráfica generada y guardada en alta resolución para el póster!")
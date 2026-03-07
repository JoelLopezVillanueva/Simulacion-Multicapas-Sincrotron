import numpy as np
import matplotlib.pyplot as plt

# =================================================================
# 1. PARÁMETROS FÍSICOS Y CONSTANTES
# =================================================================
lam = 1.54051  # Longitud de onda (A) para Cu K-alpha
k = 2 * np.pi / lam
r0 = 2.82e-5   # Radio clásico del electrón (A)

mats = {
    'W':  {'rho': 4.678, 'mu': 33.235e-6}, # Wolframio
    'Si': {'rho': 0.699, 'mu': 1.399e-6}   # Silicio
}

# =================================================================
# 2. MODELO A: CINEMÁTICO (Frente a Q)
# =================================================================
def simular_cinematica_Q(Q, N, Lambda, Gamma, matA, matB):
    zeta = (Q * Lambda) / (2 * np.pi) 
    rho_AB = mats[matA]['rho'] - mats[matB]['rho']
    
    # Sinc para el factor de forma de la bicapa
    sinc_val = np.sin(np.pi * Gamma * zeta) / (np.pi * Gamma * zeta)
    r1 = -2j * r0 * rho_AB * (Lambda**2 * Gamma / zeta) * sinc_val
    
    # beta incluye la absorción. Usamos sin(theta) = Q*lambda / 4pi
    sin_theta = (Q * lam) / (4 * np.pi)
    beta = (Lambda / sin_theta) * (mats[matA]['mu'] * Gamma + mats[matB]['mu'] * (1 - Gamma))
    
    num = 1 - np.exp(1j * 2 * np.pi * zeta * N) * np.exp(-beta * N)
    den = 1 - np.exp(1j * 2 * np.pi * zeta) * np.exp(-beta)
    
    return np.abs(r1 * (num / den))**2

# =================================================================
# 3. MODELO B: PARRATT CON RUGOSIDAD (Frente a Q)
# =================================================================
def simular_parratt_sputtering_Q(Q_array, N, Lambda, Gamma, matA, matB, sigma):
    d_A, d_B = Lambda * Gamma, Lambda * (1 - Gamma)
    layers_rho = [mats[matA]['rho'], mats[matB]['rho']] * N
    layers_mu = [mats[matA]['mu'], mats[matB]['mu']] * N
    layers_d = [d_A, d_B] * N
    rho_sub, mu_sub = mats[matB]['rho'], mats[matB]['mu']

    def get_Qj(Q_in, rho, mu):
        return np.sqrt(Q_in**2 - 16*np.pi*rho*r0 + 1j*4*k*mu)

    R_out = np.zeros_like(Q_array, dtype=float)

    for idx, Q in enumerate(Q_array):
        Q_sub = get_Qj(Q, rho_sub, mu_sub)
        Q_last = get_Qj(Q, layers_rho[-1], layers_mu[-1])
        r_next = (Q_last - Q_sub) / (Q_last + Q_sub)
        
        # Rugosidad en la interfase sustrato
        if sigma > 0:
            r_next *= np.exp(-0.5 * Q_last * Q_sub * sigma**2)

        for j in range(len(layers_rho) - 1, -1, -1):
            Q_j = get_Qj(Q, layers_rho[j], layers_mu[j])
            Q_prev = Q if j == 0 else get_Qj(Q, layers_rho[j-1], layers_mu[j-1])
            r_fresnel = (Q_prev - Q_j) / (Q_prev + Q_j)
            
            if sigma > 0:
                r_fresnel *= np.exp(-0.5 * Q_prev * Q_j * sigma**2)
                
            phase = np.exp(1j * layers_d[j] * Q_j)
            r_next = (r_fresnel + r_next * phase) / (1 + r_fresnel * r_next * phase)
        
        R_out[idx] = np.abs(r_next)**2
    
    return R_out

# =================================================================
# 4. CONFIGURACIÓN Y GRÁFICA FORMATO PÓSTER XL
# =================================================================
# Rango de Q (típicamente de 0.05 a 0.5 para ver varios órdenes)
Q_range = np.linspace(0.04, 0.5, 2000)

N_capas = 50       
Lambda_val = 50.0  
Gamma_val = 0.2    
rugosidad = 3.5    

R_cin = simular_cinematica_Q(Q_range, N_capas, Lambda_val, Gamma_val, 'W', 'Si')
R_par = simular_parratt_sputtering_Q(Q_range, N_capas, Lambda_val, Gamma_val, 'W', 'Si', sigma=rugosidad)

# --- ESTILO UNIFICADO PÓSTER ---
COLOR_INDIGO = '#1A1F71'
COLOR_LIME = '#D4FF00'

plt.style.use('default')
plt.rcParams.update({
    'font.size': 22,           # Guía: mín 22pt
    'axes.titlesize': 32,      
    'axes.titlecolor': COLOR_INDIGO, 
    'axes.labelsize': 28,      
    'axes.labelcolor': COLOR_INDIGO, 
    'xtick.labelsize': 24,     
    'ytick.labelsize': 24,     
    'xtick.color': COLOR_INDIGO, 
    'ytick.color': COLOR_INDIGO,
    'legend.fontsize': 22,     
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'lines.linewidth': 4.5     # Líneas gruesas para ver tendencias a 1 metro
})

plt.figure(figsize=(14, 10))

plt.semilogy(Q_range, R_cin, label='Modelo Cinemático (Ideal)', color=COLOR_INDIGO, linestyle='-')
plt.semilogy(Q_range, R_par, label=rf'Parratt + Sputtering ($\sigma={rugosidad}\AA$)', color=COLOR_LIME)

plt.title(r'$\mathbf{Comparativa\ de\ Modelos\ en\ Espacio\ Q}$', pad=25)
plt.xlabel(r'$\mathbf{Vector\ de\ transferencia\ Q\ (\AA^{-1})}$', labelpad=15)
plt.ylabel(r'$\mathbf{Reflectividad\ R\ (Escala\ Log)}$', labelpad=15)

plt.grid(True, which="both", ls="-", color='gray', alpha=0.3)
plt.xlim(0.04, 0.5)
plt.ylim(1e-7, 5) 

plt.legend(loc='lower left', framealpha=0.95, edgecolor=COLOR_INDIGO)
plt.tight_layout()

plt.savefig('cinematica_vs_sputtering_Q_poster.pdf', dpi=400)
plt.show()

print("¡Gráfica frente a Q generada con éxito!")
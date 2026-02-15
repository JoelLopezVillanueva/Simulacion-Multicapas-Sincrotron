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
    'Vac': {'rho': 0.000, 'mu': 0.000},  # Vacío (Teórico)
    'Ge': {'rho': 1.412, 'mu': 3.752e-6},
    'Ag': {'rho': 2.755, 'mu': 22.128e-6}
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


def mapa_costo_efectividad(mat_caro, mat_barato, Lambda_fija=60):
    """
    Genera un mapa de calor para encontrar el mínimo material con máxima reflectividad.
    """
    print(f"Calculando mapa de optimización para {mat_caro}/{mat_barato}...")
    
    # Rangos de búsqueda
    N_lista = np.arange(10, 100, 10)        # De 10 a 150 capas
    Gamma_lista = np.linspace(0.1, 1, 10) # Gamma de 0.1 a 0.6
    
    # Matrices para guardar resultados
    R_max_matrix = np.zeros((len(Gamma_lista), len(N_lista)))
    Costo_matrix = np.zeros((len(Gamma_lista), len(N_lista)))
    
    # --- CORRECCIÓN FÍSICA AQUÍ ---
    # El vector Q es 2*pi / distancia.
    Q_center = 2 * np.pi / Lambda_fija
    
    # Buscamos un poco antes (0.85) y después (1.15) porque la refracción 
    # suele mover el pico ligeramente hacia la izquierda.
    Q_scan = np.linspace(Q_center * 0.80, Q_center * 1.20, 200)

    for i, g in enumerate(Gamma_lista):
        for j, n in enumerate(N_lista):
            # 1. Calculamos reflectividad
            reflectividad = simular_parratt(Q_scan, n, Lambda_fija, g, mat_caro, mat_barato)
            max_R = np.max(reflectividad)
            
            if g==0.2 and n == 40:
                print(max_R)
            # 2. Calculamos el Costo (Espesor total material caro)
            espesor_caro = Lambda_fija * g
            costo_total = n * espesor_caro
            
            # 3. Guardamos datos
            R_max_matrix[i, j] = max_R
            Costo_matrix[i, j] = costo_total

    # --- GRAFICAR ---
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    
    # Extensión de los ejes [xmin, xmax, ymin, ymax]
    extent = [N_lista[0], N_lista[-1], Gamma_lista[0], Gamma_lista[-1]]
    
    # Gráfico 1: Reflectividad
    im1 = ax[0].imshow(R_max_matrix, origin='lower', aspect='auto', extent=extent, cmap='magma', vmin=0, vmax=1)
    ax[0].set_title(f'Reflectividad Máxima ({mat_caro}/{mat_barato}) \n $\Lambda={Lambda_fija}\AA$', fontsize=14)
    ax[0].set_xlabel('Número de Bicapas (N)')
    ax[0].set_ylabel(r'Ratio $\Gamma$')
    plt.colorbar(im1, ax=ax[0], label='Reflectividad (0-1)')
    
    # Contornos de calidad (R=0.6, 0.7, 0.8)
    ax[0].contour(N_lista, Gamma_lista, R_max_matrix, levels=[0.6, 0.7, 0.8, 0.9], colors='white', linestyles='--')

    # Gráfico 2: Costo
    im2 = ax[1].imshow(Costo_matrix, origin='lower', aspect='auto', extent=extent, cmap='viridis_r')
    ax[1].set_title(f'Costo: Espesor Total de {mat_caro} ($\AA$)', fontsize=14)
    ax[1].set_xlabel('Número de Bicapas (N)')
    ax[1].set_ylabel(r'Ratio $\Gamma$')
    plt.colorbar(im2, ax=ax[1], label=f'Espesor total {mat_caro} ($\AA$)')
    
    # Superponer contornos de calidad sobre el costo para ver el punto óptimo
    CS = ax[1].contour(N_lista, Gamma_lista, R_max_matrix, levels=[0.6, 0.7, 0.8, 0.9], colors='red', linewidths=2)
    ax[1].clabel(CS, inline=1, fontsize=10, fmt='R=%.1f')
    
    plt.tight_layout()
    plt.savefig('mapa_optimizacion_costo.png', dpi=300)
    plt.show()

# EJECUTAR CON LA CORRECCIÓN
mapa_costo_efectividad('Au', 'Si', Lambda_fija=100)

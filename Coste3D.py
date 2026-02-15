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
#3D CON FLECHAS 
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# Suponemos que ya tienes cargadas las funciones previas y datos (mats, r0, simular_parratt, etc.)

def optimizacion_3d_vectores(mat_caro, mat_barato):
    print(f"Generando campo vectorial 3D para {mat_caro}/{mat_barato}...")

    # 1. Definimos el espacio de búsqueda
    lambdas = np.linspace(20, 100, 5)   # Un poco más de resolución en Lambda
    gammas = np.linspace(0, 0.6, 10) 
    ns = np.linspace(20, 100, 8) 
    
    # Listas para guardar coordenadas y vectores
    x_L, y_G, z_N = [], [], []  # Punto de origen de la flecha
    u, v, w = [], [], []        # Componentes del vector (Dirección y magnitud)
    c_costo = []                # Color (Costo)

    # Factor de escala visual:
    # Como la reflectividad es max 1.0 y el eje Z llega a 100, multiplicamos por 15
    # para que la flecha se vea bien en la gráfica.
    SCALE_FACTOR = 15.0 

    # 2. Bucle triple
    for l in lambdas:
        q_center = 2 * np.pi / l
        q_scan = np.linspace(q_center * 0.8, q_center * 1.2, 50)
        
        for g in gammas:
            for n in ns:
                # Calculamos reflectividad
                reflectividades = simular_parratt(q_scan, int(n), l, g, mat_caro, mat_barato)
                max_R = np.max(reflectividades)
                
                # FILTRO: Solo dibujamos si refleja algo decente (> 40%)
                if max_R > 0.4:
                    # Coordenada de origen
                    x_L.append(l)
                    y_G.append(g)
                    z_N.append(n)
                    
                    # Definición del vector (apunta solo hacia arriba en Z)
                    # u (x) = 0
                    # v (y) = 0
                    # w (z) = Reflectividad * Escala (Exageramos diferencia con cubo)
                    magnitude = (max_R**3) * SCALE_FACTOR
                    
                    u.append(0)
                    v.append(0)
                    w.append(magnitude)
                    
                    # Costo para el color
                    c_costo.append(n * l * g)

    # 3. Generar el Gráfico 3D con Quiver (Flechas)
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Preparar colores: Normalizamos el costo para asignarle colores
    norm = mcolors.Normalize(vmin=min(c_costo), vmax=max(c_costo))
    cmap = plt.cm.jet
    colors = cmap(norm(c_costo))
    
    # DIBUJAR LAS FLECHAS
    # pivot='tail': La flecha nace en el punto (Lambda, Gamma, N)
    q = ax.quiver(x_L, y_G, z_N, u, v, w, color=colors, 
                  arrow_length_ratio=0.3, pivot='tail', linewidth=1.5)
    
    # Etiquetas
    ax.set_xlabel(r'Lambda $\Lambda$ ($\AA$)', fontsize=12)
    ax.set_ylabel(r'Gamma $\Gamma$', fontsize=12)
    ax.set_zlabel('N [Número de capas]', fontsize=12)
    ax.set_title(f'Campo de Vectores de Rendimiento: {mat_caro}/{mat_barato}\n(Longitud Flecha = Eficiencia | Color = Coste)', fontsize=14)
    
    # Barra de color manual (Quiver es complejo con colorbars, esto lo soluciona)
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(c_costo)
    cbar = plt.colorbar(mappable, ax=ax, shrink=0.6)
    cbar.set_label(f'Costo Total: Espesor acumulado de {mat_caro} ($\AA$)', fontsize=11)
    
    # Ajustar vista
    ax.view_init(elev=20, azim=130)
    
    plt.tight_layout()
    plt.savefig('grafica_vectores_campo.png', dpi=300)
    plt.show()
    print("Gráfica de vectores generada.")

# Ejecutar
optimizacion_3d_vectores('Au', 'Si')

# # =================================================================
# # 6. OPTIMIZACIÓN AVANZADA 3D (N, Gamma, Lambda)
# # =================================================================
# from mpl_toolkits.mplot3d import Axes3D

# def optimizacion_3d_costo(mat_caro, mat_barato):
#     print(f"Generando simulación 3D para {mat_caro}/{mat_barato} (puede tardar unos segundos)...")

#     # 1. Definimos el espacio de búsqueda (Resolución baja para que sea rápido)
#     # Lambda: de 30 a 90 Angstroms
#     # Gamma: de 0.2 a 0.6
#     # N: de 20 a 100 capas
#     lambdas = np.linspace(20, 100, 5) 
#     gammas = np.linspace(0.2, 0.9, 8) 
#     ns = np.linspace(20, 100, 8) 
    
#     # Listas para guardar los datos de los puntos "Buenos"
#     x_L, y_G, z_N = [], [], [] # Coordenadas
#     c_costo = []               # Color (Costo)
#     s_refl = []                # Tamaño (Reflectividad)

#     # 2. Bucle triple (Barriendo el espacio 3D)
#     for l in lambdas:
#         # Ajustamos el escaneo de Q para buscar el pico donde corresponde según Lambda
#         # Q_Bragg aprox = 2*pi / Lambda. Escaneamos +/- 20% alrededor de ese valor.
#         q_center = 2 * np.pi / l
#         q_scan = np.linspace(q_center * 0.8, q_center * 1.2, 50)
        
#         for g in gammas:
#             for n in ns:
#                 # Calculamos reflectividad máxima en esa zona
#                 reflectividades = simular_parratt(q_scan, int(n), l, g, mat_caro, mat_barato)
#                 max_R = np.max(reflectividades)
                
#                 # FILTRO DE CALIDAD: Solo guardamos si la reflectividad es útil (>40%)
#                 # Esto limpia el gráfico de "basura" que no sirve
#                 if max_R > 0.4:
#                     # Calculamos el COSTO: Espesor total de material caro acumulado
#                     costo_total = n * l * g
                    
#                     x_L.append(l)
#                     y_G.append(g)
#                     z_N.append(n)
#                     c_costo.append(costo_total)
#                     s_refl.append(max_R**3 * 100) # Elevamos al cubo para exagerar la diferencia visual de tamaño

#     # 3. Generar el Gráfico 3D
#     fig = plt.figure(figsize=(12, 9))
#     ax = fig.add_subplot(111, projection='3d')
    
#     # Scatter plot: 
#     # x,y,z = posiciones
#     # c = color basado en costo (queremos ver los azules)
#     # s = tamaño basado en reflectividad (queremos ver los gordos)
#     img = ax.scatter(x_L, y_G, z_N, c=c_costo, cmap='jet', s=s_refl, alpha=0.8, edgecolors='grey')
    
#     # Etiquetas
#     ax.set_xlabel(r'Lambda $\Lambda$ ($\AA$) [Periodo]', fontsize=12)
#     ax.set_ylabel(r'Gamma $\Gamma$ [Ratio]', fontsize=12)
#     ax.set_zlabel('N [Número de capas]', fontsize=12)
#     ax.set_title(f'Espacio de Diseño 3D: {mat_caro}/{mat_barato}\n(Tamaño=Reflectividad, Color=Costo en Oro)', fontsize=14)
    
#     # Barra de color
#     cbar = plt.colorbar(img, ax=ax, shrink=0.6)
#     cbar.set_label(f'Costo Total: Espesor acumulado de {mat_caro} ($\AA$)', fontsize=11)
    
#     # Ajustar vista inicial para ver bien
#     ax.view_init(elev=25, azim=135)
    
#     plt.tight_layout()
#     plt.savefig('grafica_3d_optimizacion.png', dpi=300)
#     plt.show()
#     print("Gráfica 3D generada.")

# # Ejecutar
# optimizacion_3d_costo('Au', 'Si')
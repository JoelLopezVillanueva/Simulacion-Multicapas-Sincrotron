import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mtick
from tqdm import tqdm # <--- ¡Nueva librería para la barra de progreso!

# Reiniciar al estilo por defecto y forzar blanco
plt.style.use('default')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white'
})

# Forzar explícitamente el color blanco en el fondo
plt.rcParams.update({
    'figure.facecolor': 'white',  # Fondo de la imagen completa
    'axes.facecolor': 'white',    # Fondo del área de la gráfica
    'savefig.facecolor': 'white'  # Fondo al guardar el PDF/PNG
})
# =================================================================
# 1. MOTOR FÍSICO: PARRATT + REFRACCIÓN + SPUTTERING (RUGOSIDAD)
# =================================================================
lam_cu = 1.54051
k = 2 * np.pi / lam_cu
r0 = 2.82e-5
mats = {'Au': {'rho': 4.666, 'mu': 40.108e-6}, 'Si': {'rho': 0.699, 'mu': 1.399e-6}}

def simular_parratt_sputtering(N, Lambda, Gamma, sigma=3.5):
    rho_avg = mats['Au']['rho'] * Gamma + mats['Si']['rho'] * (1 - Gamma)
    q_bragg = 2 * np.pi / Lambda
    q_corrected = np.sqrt(q_bragg**2 + 16 * np.pi * rho_avg * r0)
    Q = np.linspace(q_corrected * 0.95, q_corrected * 1.05, 40)
    
    d_A, d_B = Lambda * Gamma, Lambda * (1 - Gamma)
    layers_rho = [mats['Au']['rho'], mats['Si']['rho']] * N
    layers_mu = [mats['Au']['mu'], mats['Si']['mu']] * N
    layers_d = [d_A, d_B] * N
    
    def get_Qj(Q_in, rho, mu): 
        return np.sqrt(Q_in ** 2 - 16 * np.pi * rho * r0 + 1j * 4 * k * mu)
    
    Q_sub = get_Qj(Q, mats['Si']['rho'], mats['Si']['mu'])
    Q_last = get_Qj(Q, layers_rho[-1], layers_mu[-1])
    
    r_ideal_sub = (Q_sub - Q_last) / (Q_sub + Q_last)
    r_next = r_ideal_sub * np.exp(-0.5 * Q_sub * Q_last * sigma**2)
    
    for j in range(len(layers_rho) - 1, -1, -1):
        Q_j = get_Qj(Q, layers_rho[j], layers_mu[j])
        Q_prev = Q if j == 0 else get_Qj(Q, layers_rho[j - 1], layers_mu[j - 1])
        r_fresnel = ((Q_prev - Q_j) / (Q_prev + Q_j)) * np.exp(-0.5 * Q_prev * Q_j * sigma**2)
        phase = np.exp(1j * layers_d[j] * Q_j)
        r_next = (r_fresnel + r_next * phase) / (1 + r_fresnel * r_next * phase)
        
    return np.max(np.abs(r_next) ** 2)

# =================================================================
# 2. ESCANEO Y EXTRACCIÓN DEL FRENTE DE PARETO
# =================================================================
ls = np.linspace(30, 100, 25)  
gs = np.linspace(0.01, 0.99, 25) 
ns = np.linspace(20, 100, 25)

total_iteraciones = len(ls) * len(gs) * len(ns)
print(f"Iniciando simulación multiobjetivo...")
print(f"Total de configuraciones a evaluar: {total_iteraciones:,}")

data = []

# Envolvemos el bucle en tqdm para ver el progreso real
with tqdm(total=total_iteraciones, desc="Calculando Pareto", unit="sim") as pbar:
    for l in ls:
        for g in gs:
            for n in ns:
                r = simular_parratt_sputtering(int(n), l, g)
                c = n * l * g
                if r > 0.05: 
                    data.append({'L': l, 'G': g, 'N': n, 'R': r, 'C': c})
                
                pbar.update(1) # Actualizamos la barra tras cada cálculo

print("Clasificando datos y extrayendo frente óptimo...")
data.sort(key=lambda x: (x['C'], -x['R']))

pareto_front = []
max_r_seen = -1

for p in data:
    if p['R'] > max_r_seen:
        pareto_front.append(p)
        max_r_seen = p['R']




# =================================================================
# 3. VISUALIZACIÓN PÓSTER XL (MAXIMIZADA PARA A0)
# =================================================================
COLOR_INDIGO = '#1A1F71'   # Azul profundo
COLOR_LIME = '#D4FF00'     # Lima eléctrico
COLOR_GREY = '#F1F2F6'     # Fondo suave para etiqueta
COLOR_CODO = '#FF3333'     # Rojo para el diseño óptimo

# CONFIGURACIÓN DE TAMAÑOS PARA PÓSTER A0 (3 COLUMNAS)
plt.style.use('default')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'font.size': 24,           # Subimos un poco el base
    'axes.titlesize': 34,      
    'axes.titlecolor': COLOR_INDIGO, 
    'axes.labelsize': 30,      
    'axes.labelcolor': COLOR_INDIGO, 
    'xtick.labelsize': 26,     
    'ytick.labelsize': 26,     
    'xtick.color': COLOR_INDIGO, 
    'ytick.color': COLOR_INDIGO,
    'legend.fontsize': 22
})

fig, ax = plt.subplots(figsize=(14, 10))

# 1. Puntos subóptimos (más transparentes para que no ensucien)
all_C = [p['C'] for p in data]
all_R = [p['R'] for p in data]
ax.scatter(all_C, all_R, facecolor='white', edgecolor='#D3D3D3', s=40, alpha=0.3, zorder=1, label='Diseños Subóptimos')

# 2. Datos del Frente de Pareto
p_C = [p['C'] for p in pareto_front]
p_R = [p['R'] for p in pareto_front]
p_G_pct = [p['G'] * 100 for p in pareto_front] 
p_N = [p['N'] for p in pareto_front]

ax.plot(p_C, p_R, color='dimgray', linestyle='--', linewidth=3, zorder=2)

custom_cmap = mcolors.LinearSegmentedColormap.from_list("custom", [COLOR_INDIGO, "#00BFFF", COLOR_LIME])
norm = mcolors.Normalize(vmin=0, vmax=40)
sizes = [n * 10 for n in p_N] # Puntos aún más grandes para el póster

sc = ax.scatter(p_C, p_R, c=p_G_pct, s=sizes, cmap=custom_cmap, norm=norm, 
                edgecolors='black', linewidth=2, zorder=3, alpha=1.0, label='Frente de Pareto')

# --- CÁLCULO DEL DISEÑO ÓPTIMO (CODO) ---
c_norm = np.array(p_C) / max(p_C)
r_norm = np.array(p_R)
distancias = np.sqrt((1 - r_norm)**2 + c_norm**2)
idx_codo = np.argmin(distancias)
codo = pareto_front[idx_codo]

# Círculo rojo de énfasis
ax.scatter([codo['C']], [codo['R']], facecolors='none', edgecolors=COLOR_CODO, s=1200, linewidth=6, zorder=5)

# --- CARTEL DE DISEÑO ÓPTIMO ---
# Usamos texto plano y solo modo matemático para los símbolos griegos
etiqueta = (f"DISEÑO ÓPTIMO\n"
            f"Λ = {codo['L']:.1f} Å\n"
            f"Γ = {codo['G']*100:.0f}%\n"
            f"N = {codo['N']:.0f} capas\n"
            f"R = {codo['R']*100:.1f}%")

ax.annotate(etiqueta, xy=(codo['C'], codo['R']), 
            xytext=(codo['C']+500, codo['R']-0.45), # Posición del cartel
            arrowprops=dict(facecolor=COLOR_CODO, shrink=0.05, width=5, headwidth=18, edgecolor='none'),
            fontsize=30, # ¡Tamaño XL!
            color=COLOR_INDIGO, 
            fontweight='bold',
            ha='left',
            bbox=dict(boxstyle="round,pad=1.0", fc=COLOR_GREY, ec=COLOR_CODO, lw=5, alpha=0.98))

# 4. Estética Final y Ejes
ax.set_title(r'$\mathbf{Optimización\ Multiobjetivo\ (Pareto)}$', pad=25)
ax.set_xlabel(r'$\mathbf{Costo\ (Espesor\ Total\ de\ Au\ en\ \AA)}$', labelpad=20)
ax.set_ylabel(r'$\mathbf{Reflectividad\ Máxima\ (R)}$', labelpad=20)
ax.set_ylim(-0.05, 1.1)
ax.set_xlim(-200, 4500)
ax.grid(True, which="both", ls="-", color='gray', alpha=0.2) 

# Barra de Color
cbar = plt.colorbar(sc, ax=ax, pad=0.03)
cbar.set_label(r'$\mathbf{Porcentaje\ de\ Oro\ (\Gamma)}$', fontsize=26, color=COLOR_INDIGO, labelpad=20)
cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100, decimals=0))

# Leyenda
handles, labels = ax.get_legend_handles_labels()
handles.append(plt.scatter([], [], s=400, facecolor=COLOR_INDIGO, edgecolors='black'))
labels.append('Tamaño ∝ Nº Capas')
ax.legend(handles, labels, loc='lower right', framealpha=0.95, edgecolor=COLOR_INDIGO)

plt.tight_layout()
plt.savefig('pareto_front_poster_final.pdf', dpi=400) 
plt.show()
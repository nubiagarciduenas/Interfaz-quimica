# streamlit_app.py
# ChemoPCA & Clustering — Aplicación Streamlit pulida para quimiometría
# Público: estudiantes de química sin experiencia en programación
# Uso: streamlit run streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
# Importaciones necesarias para Clustering Avanzado y PLS-DA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, accuracy_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import RepeatedKFold
# Importación para Savitzky-Golay
from scipy.signal import savgol_filter
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import os

# Configuraciones iniciales
st.set_page_config(page_title="ChemoPCA & Clustering", layout="wide")

#Helpers

@st.cache_data
def load_data_from_file(uploaded_file):
    try:
        name = uploaded_file.name.lower()
        if name.endswith('.csv'):
            # Usar 'None' para detección automática de separador
            raw = pd.read_csv(uploaded_file, dtype=str, encoding='utf-8', sep=None, engine='python')
        else:
            raw = pd.read_excel(uploaded_file, dtype=str)
    except Exception as e:
        st.error(f"Error leyendo el archivo: {e}")
        return None

    raw.columns = [c.strip() for c in raw.columns]

    # Mapeo de valores
    feedstock_map = {'1': "diesel", '2': "animal tallow (texas)", '3': "animal tallow (IRE", '4': "canola", '5': "waste grease", '6': "soybean", '7': "desconocido"}
    concentration_map = {'1': "diesel", '2': "B2", '3': "B5", '4': "B10", '5': "B20", '6': "B100", '7': "desconocida"}

    if 'feedstock' in raw.columns:
        raw['feedstock'] = raw['feedstock'].map(feedstock_map).fillna(raw['feedstock'])
    if 'concentration' in raw.columns:
        raw['concentration'] = raw['concentration'].map(concentration_map).fillna(raw['concentration'])

    if raw.columns[0].lower().startswith('unnam') or raw.columns[0].strip() == '':
        raw = raw.rename(columns={raw.columns[0]: 'sample_id'})

    df = raw.copy()
    for col in df.columns:
        s = df[col].astype(str).str.strip()
        n_with_comma = s.str.contains(',').sum()
        n_numeric_like = s.str.match(r'^[0-9\-\., ]+$').sum()
        if n_with_comma > 0 and n_numeric_like > 0:
            cleaned = s.str.replace(' ', '').str.replace('\,', '.')
            try:
                df[col] = pd.to_numeric(cleaned, errors='raise')
                continue
            except Exception:
                df[col] = s
        try:
            df[col] = pd.to_numeric(s.replace('', np.nan), errors='ignore')
        except Exception:
            df[col] = s

    for col in df.select_dtypes(include=['float']).columns:
        if (df[col].dropna() % 1 == 0).all():
            df[col] = df[col].astype('Int64')

    return df

@st.cache_data
def impute_df(X, strategy="mean"):
    imputer = SimpleImputer(strategy=strategy)
    arr = imputer.fit_transform(X)
    return pd.DataFrame(arr, columns=X.columns, index=X.index)

@st.cache_data
def snv_transform(X):
    """Aplica Standard Normal Variate (SNV) a cada espectro (fila)."""
    # Centrado a la media de la fila, luego escalado por la std de la fila
    X_snv = (X.T - X.T.mean()).T / X.T.std(ddof=1).T
    return X_snv

@st.cache_data
def savgol_filter_df(X, window_length, polyorder, deriv=0):
    """Aplica el filtro Savitzky-Golay a cada espectro (fila) a lo largo de las variables (columnas)."""
    # El filtro se aplica en axis=1 (a lo largo de las variables/longitudes de onda)
    arr = savgol_filter(X.values, window_length=window_length, polyorder=polyorder, deriv=deriv, axis=1)
    return pd.DataFrame(arr, columns=X.columns, index=X.index)

@st.cache_data
def chain_preprocessing(X, preproc_list, sg_params):
    """Aplica una cadena de métodos de preprocesamiento seleccionados."""
    X_proc = X.copy()
    
    for method in preproc_list:
        if method == "Centrado a media":
            X_proc = X_proc - X_proc.mean()
        elif method == "Autoescalado (z-score)":
            X_proc = (X_proc - X_proc.mean()) / X_proc.std(ddof=1)
        elif method == "Min-Max":
            min_val = X_proc.min()
            max_val = X_proc.max()
            X_proc = (X_proc - min_val) / (max_val - min_val)
        elif method == "SNV":
            X_proc = snv_transform(X_proc)
        elif method == "Savitzky-Golay":
            if X_proc.shape[1] < sg_params['window']:
                st.error("Savitzky-Golay requiere más variables que el tamaño de ventana.")
                raise ValueError("SG requires more variables")
            X_proc = savgol_filter_df(
                X_proc,
                window_length=sg_params['window'],
                polyorder=sg_params['poly'],
                deriv=sg_params['deriv']
            )
            
    return X_proc

@st.cache_data
def compute_pca(X, n_components=None):
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X)
    
    final_n_comp = pca.n_components_
    scores_df = pd.DataFrame(scores, columns=[f"PC{i+1}" for i in range(final_n_comp)], index=X.index)
    loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=[f"PC{i+1}" for i in range(final_n_comp)])
    explained = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(final_n_comp)],
        "Varianza explicada": pca.explained_variance_ratio_,
        "Varianza acumulada": np.cumsum(pca.explained_variance_ratio_)
    })
    return pca, scores_df, loadings, explained

def plot_scree(explained, n_vars):
    explained['PC_str'] = [f"PC{i+1}" for i in range(len(explained))]
    
    fig = px.bar(explained, x="PC_str", y="Varianza explicada", title="Scree plot: Varianza por componente", 
                 labels={"Varianza explicada":"Varianza explicada", "PC_str": "Componente Principal"})
    
    fig.add_scatter(x=explained["PC_str"], y=explained["Varianza acumulada"], mode="lines+markers", name="Acumulada", yaxis="y1")
    
    if n_vars > 0:
        kaiser_value = 1 / n_vars
        kaiser_value = min(1.0, kaiser_value) 
        fig.add_hline(y=kaiser_value, line_color="red", line_dash="dash", annotation_text=f"Regla de Kaiser (Varianza = {kaiser_value:.3f})")

    return fig

def get_recommended_pcs(explained, n_vars):
    if n_vars == 0:
        return 0, 0
        
    kaiser_threshold = 1 / n_vars
    kaiser_pcs = (explained['Varianza explicada'] > kaiser_threshold).sum()
    
    variances = explained['Varianza explicada'].values
    elbow_pcs = 2
    if len(variances) >= 3:
        diff = np.diff(variances)
        first_drop = np.abs(diff[0])
        threshold = 0.3 * first_drop
        
        elbow_index = np.where(np.abs(diff) < threshold)[0]
        if len(elbow_index) > 0:
            elbow_pcs = elbow_index[0] + 1
        else:
            elbow_pcs = len(variances)
            
    return int(kaiser_pcs), int(elbow_pcs)

def biplot(scores_df, loadings, pcx="PC1", pcy="PC2", color=None, labels=None, size=8, opacity=0.9, palette=None):
    plot_df = scores_df.copy()
    fig = px.scatter(plot_df, x=pcx, y=pcy, color=color, hover_name=labels, title=f"Biplot: {pcx} vs {pcy}", color_discrete_sequence=palette)

    try:
        max_x = plot_df[pcx].abs().max()
        max_y = plot_df[pcy].abs().max()
        scale = max(max_x, max_y) * 0.8
        for var in loadings.index:
            x = loadings.loc[var, pcx] * scale
            y = loadings.loc[var, pcy] * scale
            fig.add_annotation(x=0, y=0, ax=x, ay=y, xref="x", yref="y",
                                 axref="x", ayref="y", showarrow=True, arrowhead=2, text=var, font=dict(size=11))
    except Exception:
        pass
    fig.update_traces(marker=dict(size=size, opacity=opacity))
    
    fig.update_layout(dragmode='select')
    
    return fig

@st.cache_data
def compute_kmeans(X, k=3, n_init=10, random_state=0):
    km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
    labels = km.fit_predict(X)
    sil = float(silhouette_score(X, labels)) if (k > 1 and len(X) >= k+1) else np.nan
    return km, labels, sil

@st.cache_data
def compute_hierarchical(X, method="ward"):
    Z = linkage(X, method=method)
    return Z

def plot_kmeans_elbow(X, max_k=10):
    """Calcula la inercia (suma de cuadrados dentro del clúster) para diferentes k."""
    inertias = []
    max_k = min(max_k, len(X) - 1)
    if max_k < 2:
        return None
        
    K_range = range(2, max_k + 1)
    for k in K_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=0)
        km.fit(X)
        inertias.append(km.inertia_)
    
    elbow_df = pd.DataFrame({'k': K_range, 'Inercia': inertias})
    fig = px.line(elbow_df, x='k', y='Inercia', markers=True, title='Método del Codo (Inercia vs k)')
    fig.update_layout(xaxis=dict(tickmode='linear', dtick=1))
    return fig

@st.cache_data
def compute_dbscan(X, eps, min_samples):
    """Calcula el clustering DBSCAN."""
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    unique_labels = np.unique(labels[labels != -1])
    n_clusters = len(unique_labels)
    sil = np.nan
    if n_clusters > 1:
        mask = labels != -1
        if mask.sum() >= 2:
            sil = float(silhouette_score(X[mask], labels[mask]))
    return labels, n_clusters, sil

@st.cache_data
def compute_plsda(X, y, n_components):
    """Realiza PLS-DA."""
    y_encoded = pd.get_dummies(y, drop_first=False)
    
    pls = PLSRegression(n_components=n_components)
    pls.fit(X, y_encoded)
    
    scores_X, scores_Y = pls.transform(X, y_encoded)
    scores_df = pd.DataFrame(scores_X, columns=[f"Latent{i+1}" for i in range(n_components)], index=X.index)
    weights = pd.DataFrame(pls.x_weights_, index=X.columns, columns=[f"Latent{i+1}" for i in range(n_components)])
    
    y_pred_probs = pls.predict(X)
    y_pred_cls_index = np.argmax(y_pred_probs, axis=1)
    y_pred_cls = y_encoded.columns[y_pred_cls_index]
    
    accuracy = accuracy_score(y, y_pred_cls)

    return pls, scores_df, weights, accuracy

# UI 

st.title("ChemoPCA & Clustering — Herramienta para quimiometría")
st.markdown("Interfaz guiada para estudiantes de química: PCA, K-means, DBSCAN, Jerárquico y PLS-DA con visualizaciones interactivas.")

# Guía rápida 
with st.expander("Guía rápida — ¿Cómo usar la app? (Haz clic para ocultar)", expanded=True):
    st.markdown("""
    1. **Carga tus datos** (.csv o .xlsx) en el panel izquierdo. 
    2. En el panel izquierdo, selecciona las **Variables Predictoras (X)**.
    3. Aplica los métodos de **Preprocesamiento** (e.g., Autoescalado, SNV o Savitzky-Golay).
    4. Explora los resultados en las pestañas: **PCA** (para análisis exploratorio), **Clustering** (para agrupar muestras) o **PLS-DA** (para clasificación supervisada).
    """)

# Sidebar 
st.sidebar.header("1) Cargar datos")
uploaded = st.sidebar.file_uploader("Sube un archivo .csv o .xls/.xlsx", type=["csv", "xls", "xlsx"]) 

if uploaded is None:
    st.info("Sube tu propio archivo para comenzar con el análisis.")
    st.stop()

df = load_data_from_file(uploaded)
if df is None:
    st.stop()
st.sidebar.success("Archivo cargado con éxito.")


# Selección de Columnas y Preprocesamiento
st.sidebar.header("2) Selección de columnas")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) == 0:
    st.error("No se detectaron columnas numéricas automáticamente. Revisa tu archivo.")
    st.stop()

# Usar la primera columna como ID si no hay un ID explícito
default_num = [c for c in numeric_cols if c.lower() not in ['feedstock', 'concentration', 'sample_id']]
cols = st.sidebar.multiselect("Selecciona Variables Predictoras (X)", options=numeric_cols, default=default_num)

cat_options = [c for c in df.columns.tolist() if c not in cols]
cat_cols = st.sidebar.multiselect("Selecciona Variables Categóricas (para colorear)", options=cat_options, default=[c for c in ['feedstock','concentration'] if c in df.columns])
label_col = st.sidebar.selectbox("Columna para etiquetas de Hover/Dendrograma", options=[None] + df.columns.tolist())

# Manejo de NA
st.sidebar.markdown("---")
st.sidebar.markdown("#### Manejo de Valores Faltantes (NA)")
na_option = st.sidebar.radio("Método", options=["Imputar (media)", "Imputar (mediana)", "Eliminar filas con NA"], key="na_handling") 
strategy = "mean" if na_option == "Imputar (media)" else ("median" if na_option == "Imputar (mediana)" else None)

#Preprocesamiento Quimiométrico
st.sidebar.header("3) Preprocesamiento (Quimiometría)")

preproc_options = st.sidebar.multiselect(
    "Selecciona métodos de Preprocesamiento (en orden)",
    options=["Centrado a media", "Autoescalado (z-score)", "Min-Max", "SNV", "Savitzky-Golay"],
    default=["Autoescalado (z-score)"]
)

# S-G Specific Controls
sg_params = {'window': 11, 'poly': 2, 'deriv': 0}
if "Savitzky-Golay" in preproc_options:
    st.sidebar.markdown("##### Configuración Savitzky-Golay")
    # Window size must be odd and <= len(cols) - 1
    max_win = len(cols) - 1
    if max_win < 3:
        st.sidebar.warning("Se requieren al menos 4 variables para S-G con ventana 3.")
        st.stop()
    
    sg_window = st.sidebar.slider("Tamaño de Ventana (impar)", min_value=3, max_value=min(max_win, 31), value=11, step=2, key="sg_window")
    sg_poly = st.sidebar.slider("Orden Polinomial", min_value=1, max_value=5, value=2, key="sg_poly")
    sg_deriv = st.sidebar.radio("Orden de Derivada", options=[0, 1, 2], index=0, format_func=lambda x: f"{x} ({'Suavizado' if x==0 else f'{x}ra Derivada'})", key="sg_deriv")
    
    if sg_poly >= sg_window:
        st.sidebar.error("El Orden Polinomial debe ser menor que el Tamaño de Ventana.")
        st.stop()
    sg_params = {'window': sg_window, 'poly': sg_poly, 'deriv': sg_deriv}


# Personalización Visual
st.sidebar.header("4) Personalización Visual")
palette_name = st.sidebar.selectbox("Paleta de colores (discreta)", options=['Plotly','Set2','Dark2','Viridis'], index=0)
palette_map = {
    'Plotly': px.colors.qualitative.Plotly,
    'Set2': px.colors.qualitative.Set2,
    'Dark2': px.colors.qualitative.Dark24,
    'Viridis': px.colors.sequential.Viridis
}
palette = palette_map.get(palette_name)
point_size_global = st.sidebar.slider("Tamaño global de puntos", 4, 20, 8)
font_size_global = st.sidebar.slider("Tamaño global de texto", 10, 28, 14)

if len(cols) == 0:
    st.warning("Selecciona al menos una columna numérica para continuar")
    st.stop()

# Aplicar preprocesamiento
X_raw = df[cols].copy() # Datos sin procesar (sólo limpieza de NA)
if strategy is not None:
    X = impute_df(X_raw, strategy=strategy)
else:
    X = X_raw.dropna(subset=cols)
X_raw = X.copy() # X_raw ahora contiene datos sin preprocesar, pero con NA manejados.

# APLICAR CADENA DE PREPROCESAMIENTO
try:
    X_processed = chain_preprocessing(X_raw, preproc_options, sg_params)
except ValueError:
    st.stop()

n_original_vars = len(cols)
X_index_aligned = X_processed.index # Índice de las muestras que sobrevivieron

#  Definición de variables de figuras para exportación 
fig_scree = None
fig_bi = None
fig_loadings = None # Nueva variable para la figura de Loadings
fig_kmeans = None
fig_hier = None
fig_dbscan = None
fig_pls = None

#  PESTAÑAS PRINCIPALES 
tab1, tab_spec, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Datos", "Espectros", "Exploración", "PCA", "Clustering", "PLS-DA", "Exportar"])

# PESTAÑA DATOS
with tab1:
    st.markdown("### **DATOS Y PREPROCESAMIENTO**")
    st.subheader("Vista previa de los datos")
    st.dataframe(df.loc[X_index_aligned].head(8))
    
    st.markdown("---")
    st.subheader("Datos Procesados (utilizados en los modelos)")
    st.info(f"Métodos aplicados: **{', '.join(preproc_options) if preproc_options else 'Ninguno'}**")
    st.markdown(f"**Dimensiones de Datos:** {X_processed.shape[0]} muestras x {X_processed.shape[1]} variables.")
    st.dataframe(X_processed.describe().T)

# PESTAÑA ESPECTROS 
with tab_spec:
    st.markdown("### **VISUALIZACIÓN DE ESPECTROS (RAW vs. PROCESADOS)**")
    
    st.markdown("""
    Esta pestaña permite visualizar el efecto de los métodos de **Preprocesamiento** seleccionados. 
    En quimiometría, el preprocesamiento es crucial para eliminar ruido instrumental (línea base, scattering, etc.) y aislar la señal química de interés.
    """)
    
    # Preparar datos para el gráfico
    plot_df_raw = X_raw.reset_index().melt(id_vars=X_raw.index.name if X_raw.index.name else 'index', var_name='Variable', value_name='Valor Bruto')
    plot_df_proc = X_processed.reset_index().melt(id_vars=X_processed.index.name if X_processed.index.name else 'index', var_name='Variable', value_name='Valor Procesado')
    
    # Unir para facilitar la selección de muestras
    plot_df = pd.merge(plot_df_raw, plot_df_proc, on=['index', 'Variable'])
    
    # Selector de muestras
    sample_index_name = X_raw.index.name if X_raw.index.name else 'index'
    sample_id = st.selectbox(f"Selecciona una muestra ({sample_index_name}) para visualizar:", options=X_index_aligned.tolist(), key="spec_sample_id")
    
    if sample_id:
        single_sample_df = plot_df[plot_df[sample_index_name] == sample_id]
        
        # Gráfico de espectro Bruto
        fig_raw = px.line(single_sample_df, x='Variable', y='Valor Bruto', title=f"Espectro Bruto de la muestra {sample_id}")
        fig_raw.update_layout(xaxis={'categoryorder':'category ascending'}, font=dict(size=font_size_global))
        st.plotly_chart(fig_raw, use_container_width=True)

        # Gráfico de espectro Procesado
        fig_proc = px.line(single_sample_df, x='Variable', y='Valor Procesado', title=f"Espectro Procesado de la muestra {sample_id}")
        fig_proc.update_layout(xaxis={'categoryorder':'category ascending'}, font=dict(size=font_size_global))
        st.plotly_chart(fig_proc, use_container_width=True)


# PESTAÑA EXPLORACIÓN DE DISTRIBUCIONES
with tab2:
    st.markdown("### **EXPLORACIÓN DE DISTRIBUCIONES**")
    st.markdown("**Distribuciones (histograma / boxplot)**")
    var_to_plot = st.selectbox("Selecciona una variable para ver histograma y boxplot", options=cols, key="eda_var")
    fig1 = px.histogram(X_raw, x=var_to_plot, nbins=30, title=f"Histograma de {var_to_plot}")
    st.plotly_chart(fig1, use_container_width=True)
    fig2 = px.box(X_raw, y=var_to_plot, title=f"Boxplot de {var_to_plot}")
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("**Heatmap de correlación**")
    corr = X_processed.corr()
    fig_corr = px.imshow(corr, text_auto=".2f", title="Matriz de correlación (variables procesadas)", color_continuous_scale='RdBu_r', range_color=[-1, 1])
    st.plotly_chart(fig_corr, use_container_width=True)

# PESTAÑA PCA
with tab3:
    st.markdown("### **ANÁLISIS DE COMPONENTES PRINCIPALES (PCA)**")
    
    # Definición de PCA 
    st.subheader("¿Qué es el Análisis de Componentes Principales (PCA)?")
    st.markdown("""
    El **PCA** es una técnica de **reducción de dimensionalidad** no supervisada. Su objetivo es transformar un conjunto grande de variables interrelacionadas en un conjunto más pequeño de variables nuevas, no correlacionadas, llamadas **Componentes Principales (PCs)**.
    * **¿Cómo funciona?** El PCA busca la dirección (el eje) en el espacio multidimensional de tus datos que captura la **mayor cantidad de varianza** posible: esta es la PC1. Luego, encuentra un segundo eje ortogonal (perpendicular) al primero que captura la siguiente mayor varianza: la PC2, y así sucesivamente.
    * **Propósito:** Simplificar la complejidad de los datos, eliminar la redundancia de la información y permitir la visualización de datos multidimensionales en un plano 2D (Biplot).
    """)
    st.markdown("---")

    pca_full, scores_full, loadings_full, explained_full = compute_pca(X_processed, n_components=None)
    n_total_comp = len(explained_full)
    kaiser_pcs, elbow_pcs = get_recommended_pcs(explained_full, n_original_vars)
    
    st.subheader("Scree plot y recomendación de PCs")
    st.markdown(f"* **Regla de Kaiser:** Recomienda **{kaiser_pcs}** PC(s).")
    st.markdown(f"* **Método del Codo:** Recomienda **{elbow_pcs}** PC(s).")
    fig_scree = plot_scree(explained_full, n_original_vars) # DEFINICIÓN DE FIGURA
    st.plotly_chart(fig_scree, use_container_width=True)

    max_ncomp_slider = n_total_comp
    default_ncomp = min(max(kaiser_pcs, elbow_pcs, 2), max_ncomp_slider)
    n_comp = st.slider("Número de PCs a utilizar para Scores, Loadings y Biplot", min_value=2, max_value=max_ncomp_slider, value=default_ncomp, key="n_comp_pca")
    
    scores_df = scores_full.iloc[:, :n_comp]
    loadings = loadings_full.iloc[:, :n_comp]
    explained = explained_full.iloc[:n_comp]
    
    st.markdown("---")
    st.subheader("Varianza explicada (Resumen)")
    st.dataframe(explained)
    st.markdown(f"**Varianza acumulada total utilizada:** {explained['Varianza acumulada'].iloc[-1]:.2%}")
    st.markdown("---")

    #  Explicación Varianza Explicada 
    st.subheader("¿Qué es la Varianza Explicada?")
    st.markdown("""
    La **Varianza Explicada** es la proporción de la varianza total de los datos originales que es capturada y representada por cada Componente Principal (PC).
    * **Varianza Explicada por PC Individual:** Indica cuánta información útil contiene esa PC. Un valor alto significa que la PC es muy importante para describir la estructura de tus datos.
    * **Varianza Acumulada:** Es la suma de la varianza explicada por las PCs desde la primera hasta la seleccionada. Generalmente, buscamos un número de PCs que explique un **alto porcentaje** de la varianza total (ej., >80% o >90%) para asegurar que la visualización y el análisis posterior sean representativos.
    """)
    st.markdown("---")
    
    #  GRÁFICO DE LOADINGS 
    st.subheader("Gráfico de Loadings (Pesos) por PC")
    st.markdown("""
    Los **Loadings (Pesos)** son los coeficientes que definen cada PC. Para datos espectrales o series, este gráfico se interpreta como un **"espectro de pesos"**.
    * **Crestas y Valles (Picos):** Las variables con un **alto valor absoluto** (positivo o negativo) en un loading de una PC son las que más **contribuyen a la varianza** que esa PC está explicando. Estos picos suelen corresponder a las longitudes de onda o características espectrales clave que diferencian a las muestras.
    * **Signo:** El signo del loading (positivo o negativo) indica la dirección de la correlación de la variable con el score de la PC.
    """)
    
    pc_to_plot = st.selectbox("Selecciona el Loading a graficar", options=[f"PC{i+1}" for i in range(n_comp)], index=0, key="pc_loading_plot")
    
    # Crear la figura de Loadings
    loadings_df_plot = loadings[[pc_to_plot]].reset_index().rename(columns={'index': 'Variable', pc_to_plot: 'Loading'})
    
    fig_loadings = px.line(loadings_df_plot, x='Variable', y='Loading', title=f"Loadings para {pc_to_plot}", 
                          labels={'Loading': f'Loading {pc_to_plot}'}) # DEFINICIÓN DE FIGURA
    
    fig_loadings.update_traces(line=dict(color='black', width=1.5))
    fig_loadings.update_layout(font=dict(size=font_size_global), showlegend=False)
    
    # Añadir línea base y resaltado 
    fig_loadings.add_hline(y=0, line_dash="dash", line_color="gray")
    
    st.plotly_chart(fig_loadings, use_container_width=True)
    st.markdown("---")

    #  Biplot y Scatter de scores 
    st.subheader("Biplot interactivo")
    st.markdown("""
    El **Biplot** es la clave para interpretar el PCA. Combina los **Scores** (puntos, que representan las muestras) y los **Loadings** (flechas, que representan las variables) en un solo gráfico.
    * **Scores (Muestras):** La posición de los puntos muestra las similitudes u oposiciones entre las muestras. Las muestras cercanas son similares.
    * **Loadings (Variables):** Las flechas indican cómo contribuye cada variable a las PCs. Una flecha larga en la dirección de una PC indica que la variable es muy importante para esa componente. Las variables con flechas en direcciones similares están correlacionadas positivamente.
    """)
    
    # Etiqueta para ilustrar el concepto del Biplot
    
    color_option = st.selectbox("Colorear por (opcional)", options=[None] + cat_cols, index=0, key="pca_color_option")
    point_size = st.slider("Tamaño de puntos", min_value=4, max_value=20, value=point_size_global, key="pca_size")
    alpha = st.slider("Transparencia", min_value=0.1, max_value=1.0, value=0.9, key="pca_alpha")

    scores_with_meta = scores_df.join(df.loc[X_index_aligned])

    pcx = st.selectbox("Eje X (PC)", options=[f"PC{i+1}" for i in range(n_comp)], index=0, key="pcx_2d")
    pcy = st.selectbox("Eje Y (PC)", options=[f"PC{i+1}" for i in range(n_comp)], index=min(1, n_comp-1), key="pcy_2d")
    
    color_val = color_option if color_option else None
    
    # Generar la figura Biplot
    fig_bi = biplot(scores_with_meta, loadings, pcx=pcx, pcy=pcy, color=color_val, labels=label_col, size=point_size, opacity=alpha, palette=palette) # DEFINICIÓN DE FIGURA
    fig_bi.update_layout(font=dict(size=font_size_global))
    
    st.plotly_chart(fig_bi, use_container_width=True)

    if n_comp >= 3:
        if st.checkbox("Mostrar scatter 3D (PC1 vs PC2 vs PC3)"):
            pcz = st.selectbox("Eje Z (PC)", options=[f"PC{i+1}" for i in range(n_comp)], index=min(2, n_comp-1), key="pcz_3d")
            fig3d = px.scatter_3d(scores_with_meta, x=pcx, y=pcy, z=pcz, color=color_val, hover_name=label_col, title=f"Scatter 3D: {pcx}/{pcy}/{pcz}", color_discrete_sequence=palette)
            fig3d.update_traces(marker=dict(size=point_size_global))
            fig3d.update_layout(font=dict(size=font_size_global))
            st.plotly_chart(fig3d, use_container_width=True)


# PESTAÑA CLUSTERING
with tab4:
    st.markdown("### **ANÁLISIS DE CLUSTERING**")
    st.markdown("El **Clustering** es una técnica para agrupar datos. Elige el método y la data a usar (Scores PCA o Variables procesadas).")
    st.markdown("---")

    method = st.radio("Elige método", options=["K-means", "Jerárquico", "DBSCAN"], index=0, key="cluster_method")

    use_scores = st.checkbox(f"Realizar clustering sobre las PCs utilizadas (PC1-{scores_df.columns[-1]}) (recomendado)", value=True, key="use_scores_check")
    cluster_data_df = scores_df if use_scores else X_processed
    cluster_data = cluster_data_df.values # Usar .values para numpy arrays

    if method == "K-means":
        st.subheader("K-means")
        
        #  Gráfica del Codo 
        st.markdown("**Gráfica del Codo (Elbow Plot)**")
        max_k_elbow = st.number_input("Máximo k para Elbow Plot", min_value=3, max_value=min(15, len(cluster_data)-1), value=10)
        fig_elbow = plot_kmeans_elbow(cluster_data, max_k=max_k_elbow)
        if fig_elbow:
            st.plotly_chart(fig_elbow, use_container_width=True)
        else:
            st.info("Se necesitan más de 2 puntos para calcular el método del codo.")

        k = st.slider("Número de clusters (k)", min_value=2, max_value=min(10, len(cluster_data)-1), value=3, key="k_kmeans")
        n_init = st.number_input("n_init (repeticiones para estabilidad)", min_value=1, max_value=50, value=10, key="n_init_kmeans")
        random_state = int(st.number_input("Random state (semilla)", min_value=0, value=0, key="rs_kmeans"))

        if st.button("Ejecutar K-means"):
            km, labels, sil = compute_kmeans(cluster_data, k=k, n_init=n_init, random_state=random_state)
            st.session_state['kmeans_labels'] = labels.astype(str)
            st.session_state['kmeans_centroids'] = pd.DataFrame(km.cluster_centers_, columns=cluster_data_df.columns)
            st.session_state['kmeans_sil'] = sil
            st.rerun()

        if 'kmeans_labels' in st.session_state:
            labels = st.session_state['kmeans_labels']
            # Cargar los datos de scores de nuevo para el gráfico
            scores_with_meta = scores_df.join(df.loc[X_index_aligned])
            
            centroids = st.session_state['kmeans_centroids']
            sil = st.session_state['kmeans_sil']
            
            st.write(f"Silhouette score: **{sil:.3f}**" if not np.isnan(sil) else "Silhouette score: N/A")
            scores_with_meta['kmeans_label'] = labels

            fig_kmeans = px.scatter(scores_with_meta, x=pcx, y=pcy, color='kmeans_label', hover_name=label_col, title="K-means sobre PCs", color_discrete_sequence=palette) # DEFINICIÓN DE FIGURA
            fig_kmeans.update_traces(marker=dict(size=point_size_global))
            fig_kmeans.update_layout(font=dict(size=font_size_global))
            st.plotly_chart(fig_kmeans, use_container_width=True)

            st.subheader("Centroides")
            st.dataframe(centroids)
            
    elif method == "Jerárquico":
        st.subheader("Clúster jerárquico")
        linkage_method = st.selectbox("Método de enlace", options=["single", "complete", "average", "ward"], index=3, key="linkage_method")
        
        Z = compute_hierarchical(cluster_data, method=linkage_method)
        
        st.write("Dendrograma:")
        dendro_labels = df.loc[X_index_aligned][label_col].astype(str).tolist() if (label_col in df.columns and label_col is not None) else df.loc[X_index_aligned].index.astype(str).tolist()
        num_samples = len(dendro_labels)
        fig_height = max(6, min(25, int(num_samples * 0.15))) 
        
        fig, ax = plt.subplots(figsize=(10, fig_height))
        dendrogram(Z, labels=dendro_labels, orientation='right', leaf_rotation=0, ax=ax, leaf_font_size=8)
        ax.set_title('Dendrograma (jerárquico)')
        ax.set_xlabel("Distancia")
        st.pyplot(fig)
        plt.close(fig)

        cut = st.slider("Número de clusters a cortar (jerárquico)", min_value=2, max_value=min(10, num_samples), value=3, key="cut_hierarchical")
        
        labels = fcluster(Z, t=cut, criterion="maxclust")
        scores_with_meta['hier_label'] = labels.astype(str)
        
        st.subheader(f"Resumen de {cut} clusters (jerárquico): medias por cluster")
        scores_with_meta_original = scores_with_meta.join(df.loc[X_index_aligned][cols], rsuffix='_original')
        st.dataframe(scores_with_meta_original.groupby('hier_label')[cols].mean())

        fig_hier = px.scatter(scores_with_meta, x=pcx, y=pcy, color='hier_label', hover_name=label_col, title='Clúster Jerárquico sobre PCs', color_discrete_sequence=palette) # DEFINICIÓN DE FIGURA
        fig_hier.update_traces(marker=dict(size=point_size_global))
        fig_hier.update_layout(font=dict(size=font_size_global))
        st.plotly_chart(fig_hier, use_container_width=True)

    # DBSCAN
    elif method == "DBSCAN":
        st.subheader("DBSCAN (Clustering basado en densidad)")
        st.markdown('DBSCAN es útil para identificar clústeres de **formas irregulares** y etiqueta el ruido (-1).')

        eps = st.slider("Epsilon (eps): Radio de la vecindad", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
        min_samples = st.slider("Min_samples: Mínimo de puntos en la vecindad", min_value=2, max_value=15, value=5)

        if st.button("Ejecutar DBSCAN"):
            labels, n_clusters, sil = compute_dbscan(cluster_data, eps=eps, min_samples=min_samples)
            st.session_state['dbscan_labels'] = labels
            st.session_state['dbscan_n_clusters'] = n_clusters
            st.session_state['dbscan_sil'] = sil
            st.rerun()
        
        if 'dbscan_labels' in st.session_state:
            labels = st.session_state['dbscan_labels']
            n_clusters = st.session_state['dbscan_n_clusters']
            sil = st.session_state['dbscan_sil']

            n_noise = (labels == -1).sum()
            st.info(f"Clústeres encontrados: **{n_clusters}** (excluyendo ruido). Puntos de ruido: **{n_noise}**.")
            st.write(f"Silhouette score (excluyendo ruido): **{sil:.3f}**" if not np.isnan(sil) else "Silhouette score: N/A")

            scores_with_meta['dbscan_label'] = np.where(labels == -1, 'Ruido (-1)', labels.astype(str))

            fig_dbscan = px.scatter(scores_with_meta, x=pcx, y=pcy, color='dbscan_label', hover_name=label_col, title="DBSCAN sobre PCs", color_discrete_sequence=palette) # DEFINICIÓN DE FIGURA
            fig_dbscan.update_traces(marker=dict(size=point_size_global))
            fig_dbscan.update_layout(font=dict(size=font_size_global))
            st.plotly_chart(fig_dbscan, use_container_width=True)


# PESTAÑA PLS-DA
with tab5:
    st.markdown("### **PARTIAL LEAST SQUARES - DISCRIMINANT ANALYSIS (PLS-DA)**")
    st.markdown("PLS-DA es un método supervisado para **clasificar** muestras. Maximiza la separación de grupos basada en las variables de entrada (X) y la variable categórica objetivo (Y).")
    st.markdown("---")

    y_options = [c for c in cat_cols if df.loc[X_index_aligned][c].nunique() >= 2]
    y_target = st.selectbox("Selecciona la Variable Y Categórica (Clase)", options=[None] + y_options, key="plsda_y")
    
    if y_target:
        y_data = df.loc[X_index_aligned][y_target].astype(str)
        n_classes = y_data.nunique()

        st.info(f"Clases detectadas en '{y_target}': **{n_classes}**.")
        
        max_latent = min(10, n_original_vars)
        n_latent = st.slider("Número de Latentes (Componentes PLS)", min_value=1, max_value=max_latent, value=min(3, max_latent))
        
        if st.button("Ejecutar PLS-DA"):
            pls, scores_pls, weights_pls, accuracy = compute_plsda(X_processed, y_data, n_latent)
            st.session_state['pls_scores'] = scores_pls
            st.session_state['pls_weights'] = weights_pls
            st.session_state['pls_accuracy'] = accuracy
            st.session_state['pls_y_target'] = y_target
            st.rerun()
        
        if 'pls_scores' in st.session_state and st.session_state['pls_y_target'] == y_target:
            scores_pls = st.session_state['pls_scores']
            weights_pls = st.session_state['pls_weights']
            accuracy = st.session_state['pls_accuracy']

            st.subheader("Resultados de Clasificación")
            st.markdown(f"**Precisión (Accuracy) del modelo (sobre datos de entrenamiento):** **{accuracy:.2%}**")
            
            st.subheader("Gráfica de Scores PLS")
            scores_pls_with_meta = scores_pls.join(df.loc[X_index_aligned])
            
            latent_x = st.selectbox("Eje X (Latent)", options=[f"Latent{i+1}" for i in range(n_latent)], index=0, key="plsx")
            latent_y = st.selectbox("Eje Y (Latent)", options=[f"Latent{i+1}" for i in range(n_latent)], index=min(1, n_latent-1), key="plsy")

            fig_pls = px.scatter(scores_pls_with_meta, x=latent_x, y=latent_y, color=y_target, hover_name=label_col, title=f"PLS-DA Scores: {latent_x} vs {latent_y}", color_discrete_sequence=palette) # DEFINICIÓN DE FIGURA
            fig_pls.update_traces(marker=dict(size=point_size_global))
            fig_pls.update_layout(font=dict(size=font_size_global))
            st.plotly_chart(fig_pls, use_container_width=True)
            
            st.subheader("Pesos (Weights) de Variables")
            st.markdown("Los pesos indican qué variables son más importantes para cada Latente (Componente).")
            st.dataframe(weights_pls)
            
    else:
        st.warning("Selecciona una variable categórica (Y) con al menos 2 clases para ejecutar PLS-DA.")


#PESTAÑA EXPORTAR FIGURAS
with tab6:
    st.markdown("### **EXPORTAR FIGURAS (PNG / SVG)**")
    st.write("Para exportar Plotly a PNG/SVG se requiere la librería **`kaleido`** (`pip install kaleido`).")
    
    # Función de ayuda para la exportación
    def create_download_button(fig, filename_base, label):
        if fig is not None:
            if st.button(f"Guardar {label} como PNG"):
                try:
                    img_bytes = fig.to_image(format='png', width=900, height=600)
                    st.download_button(f'Descargar {label} PNG', data=img_bytes, file_name=f'{filename_base}.png', mime='image/png')
                except Exception:
                    st.error("No se pudo exportar la figura. Instala 'kaleido' (`pip install kaleido`) para habilitar esta funcionalidad.")

    # Exportar Scree Plot
    create_download_button(fig_scree, 'scree_plot', 'Scree Plot')

    # Exportar Loadings Plot 
    create_download_button(fig_loadings, 'pca_loadings_plot', 'Loadings Plot')
    
    # Exportar Biplot
    create_download_button(fig_bi, 'pca_biplot', 'Biplot')
    
    st.markdown("---")
    st.subheader("Gráficos de Clustering y PLS-DA")

    # Exportar K-means
    # Verificación de existencia de la figura en el estado de la sesión o local
    if 'fig_kmeans' in locals():
        create_download_button(fig_kmeans, 'kmeans_scores', 'K-means Scores')
    
    # Exportar Jerárquico
    if 'fig_hier' in locals():
        create_download_button(fig_hier, 'jerarquico_scores', 'Jerárquico Scores')
    
    # Exportar DBSCAN
    if 'fig_dbscan' in locals():
        create_download_button(fig_dbscan, 'dbscan_scores', 'DBSCAN Scores')

    # Exportar PLS-DA
    if 'fig_pls' in locals():
        create_download_button(fig_pls, 'plsda_scores', 'PLS-DA Scores')


# 7. Ayuda e interpretación (Fuera de las pestañas principales)
st.header("Ayuda e interpretación")
st.markdown("""
**Tips para estudiantes de quimiometría**:
* **SNV (Standard Normal Variate):** Corrige variaciones de dispersión y escala por muestra. Útil para datos de espectroscopía.
* **Savitzky-Golay:** Usar la **derivada de segundo orden** (2da Derivada) para eliminar la línea base curva y resolver picos superpuestos.
* Revisar la varianza explicada: componentes con varianza alta capturan patrones importantes.
* El biplot muestra cómo las variables se alinean con las PCs; flechas largas indican variables con alta contribución.
* Estandarizar es generalmente recomendado cuando las variables tienen unidades diferentes o magnitudes muy distintas.
""")
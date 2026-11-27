# Autor: David Barrera
# Matrícula / ID: 1388
# Actividad: UIII Act 7 - Predicción con Aprendizaje Supervisado (Caso #08)

# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR DATOS SINTÉTICOS (Medida de cintura en cm vs Porcentaje de grasa corporal %)
print("David Barrera NC = 1388")
np.random.seed(42)
cintura = np.linspace(65, 115, 30)  # Variable predictora (X) en cm
ruido = np.random.normal(0, 1.8, 30)
grasa_corporal = 0.55 * cintura - 24.0 + ruido  # Variable objetivo (y) en %

df = pd.DataFrame({
    'Cintura_cm': cintura,
    'Grasa_Corporal_pct': grasa_corporal
})

X = df[['Cintura_cm']]
y = df['Grasa_Corporal_pct']

# 3. SEPARAR DATOS (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. PREDECIR CON DATOS DE PRUEBA
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("=== RESULTADOS DEL MODELO (DAVID BARRERA - 1388) ===")
print(f"MSE (Error Cuadrático Medio): {mse:.2f}")
print(f"R² (Coeficiente de Determinación): {r2:.3f}")
print(f"Fórmula aprendida: Grasa (%) = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Cintura(cm)")

# 7. PREDECIR NUEVOS CASOS (Con nombre de columna válido para evitar UserWarning)
cinturas_nuevas_df = pd.DataFrame({'Cintura_cm': [72, 80, 88, 96, 105]})
grasas_predichas = modelo.predict(cinturas_nuevas_df)

print("\nPredicción de porcentaje de grasa corporal para nuevas medidas:")
for c, g in zip(cinturas_nuevas_df['Cintura_cm'], grasas_predichas):
    print(f"   Cintura {c:3d} cm -> {g:.2f} % de grasa corporal")

# 8. VISUALIZAR RESULTADOS
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos de entrenamiento y prueba
sns.scatterplot(
    x=X_train['Cintura_cm'], y=y_train,
    color='dodgerblue', s=80, label='Entrenamiento (80%)'
)
sns.scatterplot(
    x=X_test['Cintura_cm'], y=y_test,
    color='crimson', s=100, marker='X', label='Prueba (20%)'
)

# Línea de tendencia aprendida por el modelo (con nombre de columna válido)
x_linea_df = pd.DataFrame({'Cintura_cm': np.linspace(65, 115, 100)})
y_linea = modelo.predict(x_linea_df)
plt.plot(x_linea_df['Cintura_cm'], y_linea, color='green', linewidth=2, label='Línea de Regresión (Modelo)')

# Predicciones nuevas
plt.scatter(
    cinturas_nuevas_df['Cintura_cm'], grasas_predichas,
    color='purple', s=90, marker='D', zorder=5, label='Predicciones nuevas'
)

plt.title('Predicción de Grasa Corporal (%) a partir de Medida de Cintura (cm) - David Barrera (1388)', fontsize=12, fontweight='bold')
plt.xlabel('Medida de Cintura (cm)')
plt.ylabel('Porcentaje de Grasa Corporal (%)')
plt.legend()
plt.tight_layout()
plt.show()
print("David Barrera NC = 1388")
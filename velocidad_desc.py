# =====================================================
# EJEMPLO L 47: Predicción de VELOCIDAD DE DESCARGA a partir de USUARIOS EN LA RED
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
## Ramirez Azul NC 0441 NL 47

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
# 2️⃣ CREAR LOS DATOS (simulamos 20 mediciones de red)
# Número de usuarios conectados en la red (entre 5 y 50 usuarios)
np.random.seed(441)  # Semilla 0441 (en Python los enteros no llevan cero a la izquierda)
usuarios = np.random.randint(5, 51, 20)
# Velocidad de descarga en Mbps generada con una fórmula + ruido realista
# Fórmula base: velocidad ≈ 100 - 1.5*(usuarios - 5) (a más usuarios, baja la velocidad)
velocidad_descarga = 100 - 1.5 * (usuarios - 5) + np.random.normal(0, 4, 20)
# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Usuarios_Red': usuarios,
    'Velocidad_Mbps': velocidad_descarga
})

print("📊 Primeros 5 datos:")
print(datos.head())
# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (número de usuarios), y = salida (velocidad de descarga)
X = datos[['Usuarios_Red']]   # debe ser matriz (con doble corchete)
y = datos['Velocidad_Mbps']   # vector
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=441
)
# test_size=0.2 → 80% para entrenar, 20% para probar
# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!
# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)
# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)
print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Velocidad = {modelo.intercept_:.2f} + ({modelo.coef_[0]:.2f}) * Usuarios")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevos_usuarios = np.array([[25]])  # 25 usuarios conectados en la red
velocidad_predicha = modelo.predict(nuevos_usuarios)
print(f"\n🌐 Para 25 usuarios en la red, la velocidad predicha es: {velocidad_predicha[0]:.2f} Mbps")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Usuarios_Red'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Usuarios_Red'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(5, 50, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(25, velocidad_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción (25 usuarios)')

plt.title('📶 Predicción de Velocidad de Descarga según Usuarios en la Red Ramirez Azul 0441', fontsize=14, fontweight='bold')
plt.xlabel('Número de usuarios en la red')
plt.ylabel('Velocidad de descarga (Mbps)')
plt.legend()
plt.tight_layout()
plt.show()
print("Ramirez Azul NC 0441 NL 47")
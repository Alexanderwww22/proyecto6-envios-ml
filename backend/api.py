import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

app = Flask(__name__)
CORS(app)

np.random.seed(42)
m_por_clase = 150

# Clase 0: Normal (paquetes pesados, distancias cortas/medias)
peso_normal = np.clip(np.random.normal(loc=18.0, scale=5.5, size=m_por_clase), 1.0, 40.0)
dist_normal = np.clip(np.random.normal(loc=130.0, scale=55.0, size=m_por_clase), 10.0, 350.0)

# Clase 1: Express (paquetes ligeros/medianos, distancias largas)
peso_express = np.clip(np.random.normal(loc=6.5, scale=3.8, size=m_por_clase), 0.5, 25.0)
dist_express = np.clip(np.random.normal(loc=310.0, scale=80.0, size=m_por_clase), 50.0, 600.0)

dataset = pd.concat([
    pd.DataFrame({'peso_kg': peso_normal, 'distancia_km': dist_normal, 'prioridad': 0}),
    pd.DataFrame({'peso_kg': peso_express, 'distancia_km': dist_express, 'prioridad': 1})
], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

X = dataset[['peso_kg', 'distancia_km']].values
y = dataset['prioridad'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modelo A: Regresión Logística
grid_lr = GridSearchCV(
    LogisticRegression(max_iter=1000, random_state=42),
    {'C': [0.01, 0.1, 1, 10, 100]},
    cv=5,
    scoring='accuracy'
)
grid_lr.fit(X_train_scaled, y_train)
mejor_lr = grid_lr.best_estimator_

# Modelo B: Máquina de Soporte Vectorial (SVM)
grid_svm = GridSearchCV(
    SVC(probability=True, random_state=42),
    {'C': [0.1, 1, 10, 50], 'kernel': ['linear', 'poly', 'rbf'], 'gamma': ['scale', 'auto']},
    cv=5,
    scoring='accuracy'
)
grid_svm.fit(X_train_scaled, y_train)
mejor_svm = grid_svm.best_estimator_

# Predicciones sobre el conjunto de prueba (20% = 60 envíos)
y_pred_lr = mejor_lr.predict(X_test_scaled)
y_pred_svm = mejor_svm.predict(X_test_scaled)

metricas_globales = {
    "total_registros": int(len(dataset)),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "regresion_logistica": {
        "accuracy": round(float(accuracy_score(y_test, y_pred_lr) * 100), 2),
        "mejores_parametros": grid_lr.best_params_,
        "matriz_confusion": confusion_matrix(y_test, y_pred_lr).tolist(),
    },
    "svm": {
        "accuracy": round(float(accuracy_score(y_test, y_pred_svm) * 100), 2),
        "mejores_parametros": grid_svm.best_params_,
        "matriz_confusion": confusion_matrix(y_test, y_pred_svm).tolist(),
    }
}

# Malla 2D precalculada para fronteras de decisión
xx, yy = np.meshgrid(np.linspace(0, 48, 220), np.linspace(0, 680, 220))
malla_escalada = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
Z_lr = mejor_lr.predict(malla_escalada).reshape(xx.shape)
Z_svm = mejor_svm.predict(malla_escalada).reshape(xx.shape)


# ==============================================================================
# 3. GENERADOR DE GRÁFICA DE FRONTERA DE DECISIÓN
# ==============================================================================
def generar_grafica_base64(punto_nuevo=None, guardar_archivo=False):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=110)

    configuraciones = [
        (axes[0], Z_lr, "Regresión Logística (Frontera Lineal)"),
        (axes[1], Z_svm, f"SVM Optimizado (Kernel {grid_svm.best_params_['kernel'].upper()})")
    ]

    for ax, Z_malla, titulo in configuraciones:
        ax.contourf(xx, yy, Z_malla, alpha=0.28, cmap=plt.cm.coolwarm)
        ax.contour(xx, yy, Z_malla, colors='#333333', linewidths=0.8, linestyles='--')

        scatter = ax.scatter(
            X_test[:, 0], X_test[:, 1], c=y_test,
            cmap=plt.cm.coolwarm, edgecolors='k', s=42, alpha=0.88
        )

        if punto_nuevo is not None:
            ax.scatter(
                [punto_nuevo[0]], [punto_nuevo[1]],
                c='gold', marker='*', s=300, edgecolors='black', linewidths=1.3,
                zorder=10, label='Paquete Evaluado'
            )

        ax.set_title(titulo, fontsize=11, fontweight='bold')
        ax.set_xlabel("Peso del Paquete (kg)", fontsize=9.5)
        ax.set_ylabel("Distancia de Destino (km)", fontsize=9.5)
        ax.set_xlim(0, 48)
        ax.set_ylim(0, 680)
        ax.grid(True, linestyle=':', alpha=0.5)

    handles, _ = scatter.legend_elements()
    etiquetas = ['Normal (0)', 'Express (1)']
    if punto_nuevo is not None:
        estrella = plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                              markeredgecolor='k', markersize=13)
        handles.append(estrella)
        etiquetas.append('Consulta Actual')

    fig.legend(handles, etiquetas, loc='upper center', ncol=len(etiquetas), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.91])

    if guardar_archivo:
        fig.savefig("frontera_decision_envios.png", dpi=300, bbox_inches="tight")

    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


grafica_inicial_b64 = generar_grafica_base64(guardar_archivo=True)


# ==============================================================================
# 4. REPORTE COMPLETO EN CONSOLA PARA EL INFORME Y ENTREGABLES
# ==============================================================================
def imprimir_entregables_consola():
    print("\n" + "=" * 75)
    print("   REPORTE DE ENTREGABLES - PROYECTO 6: CLASIFICACIÓN DE ENVÍOS (ML)")
    print("=" * 75)

    print("\n[1] DATASET SIMULADO (NumPy + Pandas)")
    print(f"• Total de registros (m) : {len(dataset)} (Normal: {sum(y==0)}, Express: {sum(y==1)})")
    print(f"• División Train / Test  : {len(X_train)} entrenamiento (80%) | {len(X_test)} prueba (20%)")
    print("\n--- Muestra de los primeros 10 registros ---")
    print(dataset.head(10).round(2).to_string(index=True))
    print("\n--- Estadísticas descriptivas del Dataset ---")
    print(dataset[['peso_kg', 'distancia_km']].describe().round(2).to_string())

    print("\n" + "-" * 75)
    print("[2] PREPROCESAMIENTO (StandardScaler - Ajustado solo con Train)")
    print(f"• Media aprendida (mu)      : Peso = {scaler.mean_[0]:.2f} kg | Distancia = {scaler.mean_[1]:.2f} km")
    print(f"• Desviación estándar (std) : Peso = {scaler.scale_[0]:.2f} kg | Distancia = {scaler.scale_[1]:.2f} km")

    print("\n" + "-" * 75)
    print("[3] MODELO A: REGRESIÓN LOGÍSTICA (Validación Cruzada CV=5)")
    print(f"• Mejores hiperparámetros   : {grid_lr.best_params_}")
    print(f"• Accuracy promedio en CV   : {grid_lr.best_score_ * 100:.2f}%")
    print(f"• Pesos aprendidos (w)      : w_peso = {mejor_lr.coef_[0][0]:.4f}, w_distancia = {mejor_lr.coef_[0][1]:.4f}")
    print(f"• Sesgo / Intercepto (b)    : b = {mejor_lr.intercept_[0]:.4f}")
    print(f"• Accuracy en Test (20%)    : {accuracy_score(y_test, y_pred_lr) * 100:.2f}%")
    print("\nMatriz de Confusión (Filas: Real [N, E] | Columnas: Predicho [N, E]):")
    print(confusion_matrix(y_test, y_pred_lr))
    print("\nReporte de Clasificación (Precision, Recall, F1-Score):")
    print(classification_report(y_test, y_pred_lr, target_names=['Normal (0)', 'Express (1)']))

    print("-" * 75)
    print("[4] MODELO B: MÁQUINA DE SOPORTE VECTORIAL - SVM (Validación Cruzada CV=5)")
    print(f"• Mejores hiperparámetros   : {grid_svm.best_params_}")
    print(f"• Accuracy promedio en CV   : {grid_svm.best_score_ * 100:.2f}%")
    print(f"• Vectores de soporte       : {mejor_svm.n_support_[0]} (Normal) + {mejor_svm.n_support_[1]} (Express) = {sum(mejor_svm.n_support_)} totales")
    print(f"• Accuracy en Test (20%)    : {accuracy_score(y_test, y_pred_svm) * 100:.2f}%")
    print("\nMatriz de Confusión (Filas: Real [N, E] | Columnas: Predicho [N, E]):")
    print(confusion_matrix(y_test, y_pred_svm))
    print("\nReporte de Clasificación (Precision, Recall, F1-Score):")
    print(classification_report(y_test, y_pred_svm, target_names=['Normal (0)', 'Express (1)']))

    print("-" * 75)
    print("[5] ARCHIVO DE GRÁFICA PARA EL INFORME")
    print("• Imagen guardada automáticamente en: backend/frontera_decision_envios.png")
    print("=" * 75 + "\n")


# ==============================================================================
# 5. RUTAS DE LA API REST
# ==============================================================================
@app.route('/api/estado', methods=['GET'])
def obtener_estado():
    return jsonify({
        "metricas": metricas_globales,
        "grafica_b64": grafica_inicial_b64
    })


@app.route('/api/predecir', methods=['POST'])
def predecir_envio():
    datos = request.get_json()
    try:
        peso = float(datos.get('peso', 0))
        distancia = float(datos.get('distancia', 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Peso y distancia deben ser numéricos."}), 400

    if peso <= 0 or distancia <= 0:
        return jsonify({"error": "El peso y la distancia deben ser mayores a cero."}), 400

    dato_escalado = scaler.transform([[peso, distancia]])

    pred_svm = int(mejor_svm.predict(dato_escalado)[0])
    prob_svm = mejor_svm.predict_proba(dato_escalado)[0]

    pred_lr = int(mejor_lr.predict(dato_escalado)[0])
    prob_lr = mejor_lr.predict_proba(dato_escalado)[0]

    tarifa_base = 3.50
    costo_peso = peso * 0.65
    costo_dist = distancia * 0.02

    if pred_svm == 1:
        total = tarifa_base + costo_peso + costo_dist + 6.00
        prioridad_texto = "EXPRESS"
        confianza = round(float(prob_svm[1] * 100), 1)
        accion = "Asignar a flota rápida / salida aérea inmediata."
    else:
        total = tarifa_base + costo_peso + costo_dist
        prioridad_texto = "NORMAL"
        confianza = round(float(prob_svm[0] * 100), 1)
        accion = "Consolidar en transporte terrestre estándar."

    alerta = None
    tipo_alerta = "success"
    if peso > 25.0 and pred_svm == 1:
        alerta = "ANOMALÍA DE CARGA: Paquete con sobrepeso (>25 kg) clasificado como Express."
        tipo_alerta = "danger"
    elif distancia > 500.0 and pred_svm == 0:
        alerta = "OPORTUNIDAD COMERCIAL: Trayecto >500 km clasificado como Normal. Ofrecer upgrade a Express con 15% dto."
        tipo_alerta = "warning"
    elif pred_svm != pred_lr:
        alerta = "CASO FRONTERA: SVM y Regresión Logística difieren en este punto límite."
        tipo_alerta = "info"

    # Imprimir también en consola cada consulta en tiempo real
    print(f"[CONSULTA EN VIVO] Peso={peso} kg | Dist={distancia} km -> SVM: {prioridad_texto} ({confianza}%) | RegLog: {'EXPRESS' if pred_lr==1 else 'NORMAL'} | Tarifa: ${total:.2f}")

    grafica_actualizada = generar_grafica_base64(punto_nuevo=(peso, distancia))

    return jsonify({
        "peso": peso,
        "distancia": distancia,
        "svm": {
            "clase": pred_svm,
            "etiqueta": prioridad_texto,
            "confianza": confianza,
            "prob_normal": round(float(prob_svm[0] * 100), 1),
            "prob_express": round(float(prob_svm[1] * 100), 1)
        },
        "regresion_logistica": {
            "clase": pred_lr,
            "etiqueta": "EXPRESS" if pred_lr == 1 else "NORMAL",
            "prob_normal": round(float(prob_lr[0] * 100), 1),
            "prob_express": round(float(prob_lr[1] * 100), 1)
        },
        "tarifa_usd": round(total, 2),
        "accion_operativa": accion,
        "alerta": alerta,
        "tipo_alerta": tipo_alerta,
        "grafica_b64": grafica_actualizada
    })


if __name__ == '__main__':
    imprimir_entregables_consola()
    print("Servidor API activo en http://127.0.0.1:5000 (Listo para recibir peticiones de React)\n")
    app.run(debug=True, use_reloader=False, port=5000)
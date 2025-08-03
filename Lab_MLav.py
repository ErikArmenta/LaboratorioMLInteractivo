# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 21:55:09 2025

@author: acer
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, r2_score, confusion_matrix
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import joblib
import io

st.set_page_config(layout="wide")
st.title("🧠 Laboratorio Interactivo de Machine Learning para Mantenimiento")

# ----- Carga de archivo -----
st.subheader("📂 1. Carga tu archivo de datos (.csv o .xlsx)")
archivo = st.file_uploader("Arrastra o selecciona un archivo Excel o CSV", type=["csv", "xlsx"])

if archivo is not None:
    try:
        if archivo.name.endswith(".csv"):
            df = pd.read_csv(archivo)
        else:
            df = pd.read_excel(archivo)

        st.success("✅ Archivo cargado correctamente")
        st.subheader("📊 Vista previa de los datos")
        st.dataframe(df)

        # ----- Selección de variables -----
        st.subheader("🧩 2. Selección de variables")
        col_x = st.multiselect("Variables independientes (X)", options=df.columns[:-1])
        col_y = st.selectbox("Variable dependiente (Y)", options=df.columns)

        if col_x and col_y:
            X = df[col_x]
            y = df[col_y]

            # ----- Normalización / estandarización -----
            st.subheader("⚙️ Preprocesamiento opcional")
            normalizar = st.checkbox("Aplicar normalización / estandarización a X")

            if normalizar:
                scaler = StandardScaler()
                X = pd.DataFrame(scaler.fit_transform(X), columns=col_x)
                st.write("Datos normalizados")

            # ----- Modelo -----
            st.subheader("🧠 3. Selección del modelo de Machine Learning")
            modelo_nombre = st.selectbox("Modelo", [
                "Regresión Lineal", "Regresión Logística", "Árbol de Decisión",
                "Random Forest", "KNN", "SVM", "K-Means", "Naive Bayes"
            ])

            # ----- Hiperparámetros básicos -----
            if modelo_nombre == "KNN":
                k = st.slider("Número de vecinos (K)", 1, 15, 5)
            elif modelo_nombre == "Random Forest":
                trees = st.slider("N° de árboles (n_estimators)", 10, 200, 100)
            elif modelo_nombre == "K-Means":
                clusters = st.slider("N° de clusters", 2, 10, 2)

            # ----- Botón entrenar -----
            if st.button("🚀 Entrenar modelo"):
                resultado = ""
                grafica = None
                modelo = None
                X_train, X_test, y_train, y_test = None, None, None, None
                y_pred = None

                modelos_clasificacion = [
                    "Regresión Logística", "Árbol de Decisión",
                    "Random Forest", "KNN", "SVM", "Naive Bayes"
                ]

                # División datos para modelos supervisados excepto K-Means
                if modelo_nombre != "K-Means":
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

                # Entrenar modelos
                if modelo_nombre == "Regresión Lineal":
                    modelo = LinearRegression()
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    resultado = f"R²: {r2_score(y_test, y_pred):.2f}"
                    grafica = px.scatter(x=y_test, y=y_pred, labels={'x': 'Real', 'y': 'Predicho'}, title="Regresión Lineal")

                elif modelo_nombre == "Regresión Logística":
                    modelo = LogisticRegression(max_iter=1000)
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    resultado = f"Precisión: {acc:.2f}"

                    # Matriz de confusión con Plotly
                    cm = confusion_matrix(y_test, y_pred)
                    labels = np.unique(np.concatenate((y_test, y_pred)))
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels,
                        y=labels,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicho", y="Real", color="Cantidad"),
                        title="Matriz de Confusión"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                elif modelo_nombre == "Árbol de Decisión":
                    modelo = DecisionTreeClassifier(random_state=42)
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    resultado = f"Precisión: {acc:.2f}"

                    cm = confusion_matrix(y_test, y_pred)
                    labels = np.unique(np.concatenate((y_test, y_pred)))
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels,
                        y=labels,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicho", y="Real", color="Cantidad"),
                        title="Matriz de Confusión"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                elif modelo_nombre == "Random Forest":
                    modelo = RandomForestClassifier(n_estimators=trees, random_state=42)
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    resultado = f"Precisión: {acc:.2f}"

                    cm = confusion_matrix(y_test, y_pred)
                    labels = np.unique(np.concatenate((y_test, y_pred)))
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels,
                        y=labels,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicho", y="Real", color="Cantidad"),
                        title="Matriz de Confusión"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                elif modelo_nombre == "KNN":
                    modelo = KNeighborsClassifier(n_neighbors=k)
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    resultado = f"Precisión: {acc:.2f}"

                    cm = confusion_matrix(y_test, y_pred)
                    labels = np.unique(np.concatenate((y_test, y_pred)))
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels,
                        y=labels,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicho", y="Real", color="Cantidad"),
                        title="Matriz de Confusión"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                elif modelo_nombre == "SVM":
                    modelo = SVC(probability=True)
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    resultado = f"Precisión: {acc:.2f}"

                    cm = confusion_matrix(y_test, y_pred)
                    labels = np.unique(np.concatenate((y_test, y_pred)))
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels,
                        y=labels,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicho", y="Real", color="Cantidad"),
                        title="Matriz de Confusión"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                elif modelo_nombre == "K-Means":
                    modelo = KMeans(n_clusters=clusters, random_state=42)
                    modelo.fit(X)
                    df['Cluster'] = modelo.labels_
                    grafica = px.scatter(df, x=col_x[0], y=col_x[1], color='Cluster', title="Clusters (K-Means)")
                    resultado = "K-Means aplicado (no supervisado)"

                elif modelo_nombre == "Naive Bayes":
                    modelo = GaussianNB()
                    modelo.fit(X_train, y_train)
                    y_pred = modelo.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    resultado = f"Precisión: {acc:.2f}"

                    cm = confusion_matrix(y_test, y_pred)
                    labels = np.unique(np.concatenate((y_test, y_pred)))
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels,
                        y=labels,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicho", y="Real", color="Cantidad"),
                        title="Matriz de Confusión"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                # Mostrar resultados
                st.success("✅ Modelo entrenado")
                st.write(resultado)

                if grafica:
                    st.plotly_chart(grafica, use_container_width=True)

                # ----- Exportar modelo -----
                st.subheader("💾 Exportar modelo entrenado")
                buffer = io.BytesIO()
                joblib.dump(modelo, buffer)
                buffer.seek(0)
                st.download_button(label="Descargar modelo (.joblib)", data=buffer, file_name="modelo_entrenado.joblib")

                # ----- Evaluación cruzada -----
                if modelo_nombre != "K-Means" and modelo_nombre != "Regresión Lineal":
                    st.subheader("🔄 Evaluación cruzada (Cross Validation)")
                    scores = cross_val_score(modelo, X, y, cv=5, scoring='accuracy')
                    st.write(f"Puntajes CV: {scores}")
                    st.write(f"Precisión promedio CV: {scores.mean():.2f}")

    except Exception as e:
        st.error(f"❌ Error al procesar archivo: {e}")

else:
    st.info("Carga un archivo para comenzar.")



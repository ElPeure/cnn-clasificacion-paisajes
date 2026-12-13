# Clasificación de paisajes con una CNN

Red neuronal convolucional hecha en Keras/TensorFlow para clasificar imágenes en seis categorías: edificaciones, bosques, glaciares, montañas, mar y calles.

Es un trabajo del curso de Inteligencia Artificial (UDP, 2024-1). Nos entregaron dos datasets de entrenamiento (D1 y D2) y un conjunto de prueba (T). La idea era entrenar un modelo con cada dataset por separado y comparar cómo les iba con las mismas imágenes de prueba.

## Qué hace el código

- Arma una CNN con tres bloques Conv2D + MaxPooling (32, 64 y 128 filtros), una capa densa de 128 neuronas con Dropout de 0.5 y salida softmax de 6 clases.
- Las imágenes se redimensionan a 128x128 y se normalizan con `ImageDataGenerator`.
- Entrena un modelo con D1 y otro con D2 (10 épocas cada uno, optimizador Adam, entropía cruzada categórica).
- Evalúa ambos modelos sobre T con `classification_report` de scikit-learn (precision, recall y F1 por clase).

## Tecnologías

Python, TensorFlow/Keras, scikit-learn, NumPy. Se corrió en Google Colab.

## Cómo usarlo

El archivo `IA-CNN-ANN` contiene el código dividido por partes. Las rutas apuntan a una carpeta de Google Drive, así que hay que cambiarlas por la ubicación de tus datos (una carpeta por clase dentro de D1, D2 y T).

Los datasets no están en el repositorio porque eran material del curso.

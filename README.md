# 🤖 Chatbot LSTM Bidireccional con Visualización Neuronal Cyberpunk

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Colab](https://img.shields.io/badge/Google-Colab-orange.svg)](https://colab.research.google.com/)

Un chatbot de inteligencia artificial basado en redes neuronales LSTM bidireccionales con mecanismo de atención, que incluye una espectacular visualización en tiempo real del flujo de datos a través de la red neuronal con estética cyberpunk de alto contraste.

![Demo](https://img.shields.io/badge/Demo-Neural_Network_Visualization-brightgreen)

---

## 🌟 Características Principales

### 🧠 Arquitectura de IA Avanzada
- **LSTM Bidireccional**: Procesa información en ambas direcciones para mejor comprensión contextual
- **Mecanismo de Atención**: Identifica automáticamente las palabras más importantes de cada entrada
- **Clasificación Multi-Clase**: Categoriza intenciones del usuario con alta precisión
- **Entrenamiento Optimizado**: 250 épocas con optimizador Adam

### 🎨 Visualización Espectacular
- **Animación en Tiempo Real**: Muestra la propagación de datos capa por capa
- **Alto Contraste Cyberpunk**: 
  - Fondo negro absoluto (`#000000`)
  - Neuronas activas en verde neón brillante (`#00FF41`)
  - Conexiones en amarillo láser (`#FFFF00`)
  - Efecto glow con halos blancos difusos
- **Optimizado para Google Colab**: Utiliza IPython.display para renderizado fluido

### 💬 Sistema de Conversación
- **5 Categorías de Intención**: Saludo, Estado, Función, Despedida, Agradecimiento
- **Sistema de Confianza**: Muestra el porcentaje de certeza en cada predicción
- **Respuestas Personalizadas**: Mensajes temáticos cyberpunk con emojis

---

## 📋 Requisitos

### Dependencias Principales
```
torch>=2.0.0
matplotlib>=3.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
```

### Instalación Rápida

**Para Google Colab** (ya viene con la mayoría preinstalado):
```bash
!pip install torch matplotlib numpy scikit-learn
```

**Para entorno local**:
```bash
pip install torch matplotlib numpy scikit-learn
```

---

## 🚀 Inicio Rápido

### Opción 1: Google Colab (Recomendado)

1. Abre [Google Colab](https://colab.research.google.com/)
2. Crea un nuevo notebook
3. Copia y pega el código completo
4. Ejecuta la celda
5. Escribe tu primer mensaje cuando aparezca `Usuario >`

### Opción 2: Terminal Local

1. Guarda el código como `chatbot_lstm.py`
2. Ejecuta:
```bash
python chatbot_lstm.py
```
3. Interactúa con el chatbot desde la terminal

---

## 💻 Uso

### Comandos Disponibles

Una vez iniciado el programa:

```
Usuario > hola
🤖 IA > ¡Hola! Sistema neuronal listo y a la espera. 👋
       [Nivel de Confianza: 98.45%]

Usuario > como estas
🤖 IA > Todos mis procesos operan al 100% de capacidad. ⚡
       [Nivel de Confianza: 95.23%]

Usuario > quien eres
🤖 IA > Soy una IA basada en LSTM Bidireccional con Atención. 🧠
       [Nivel de Confianza: 97.81%]

Usuario > salir
🔌 Desconectando sistema... Shutdown.
```

### Ejemplos de Entrada por Categoría

| Categoría | Ejemplos de Entrada |
|-----------|---------------------|
| **Saludo** | `hola`, `buenas`, `hey` |
| **Estado** | `como estas`, `todo bien`, `que tal` |
| **Función** | `que eres`, `quien eres`, `como funcionas` |
| **Despedida** | `adios`, `chau`, `hasta luego` |
| **Agradecimiento** | `gracias`, `muchas gracias` |

### Comandos de Salida
- `salir`
- `exit`
- `bye`
- `Ctrl+C` (interrupción manual)

---

## 🏗️ Arquitectura del Modelo

### Estructura de la Red Neuronal

```
┌─────────────────────────────────────────┐
│  CAPA DE EMBEDDING (Vocabulario → 64D) │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│  LSTM BIDIRECCIONAL (64 → 128*2)        │
│  ↔ Procesa secuencias en ambas          │
│    direcciones simultáneamente          │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│  MECANISMO DE ATENCIÓN                  │
│  • Calcula pesos de importancia         │
│  • Genera vector de contexto ponderado  │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│  CAPA FULLY CONNECTED (256 → 5 clases)  │
│  → Clasificación final de intención     │
└─────────────────────────────────────────┘
```

### Parámetros del Modelo

- **Tamaño de Vocabulario**: Dinámico (basado en dataset)
- **Dimensión de Embedding**: 64
- **Unidades LSTM Ocultas**: 128 (256 total con bidireccionalidad)
- **Clases de Salida**: 5 categorías de intención
- **Learning Rate**: 0.01
- **Épocas de Entrenamiento**: 250
- **Función de Pérdida**: CrossEntropyLoss
- **Optimizador**: Adam

---

## 🎨 Personalización

### Añadir Nuevas Intenciones

```python
conversations = [
    # Agregar nuevos pares (entrada, etiqueta)
    ("cuanto cuestas", "precio"),
    ("que precio tienes", "precio"),
    # ...
]

responses = {
    # Agregar nueva respuesta
    "precio": "Soy de código abierto y gratuito. 💰",
    # ...
}
```

### Modificar Colores de Visualización

```python
# En la función animate_high_contrast()
ACTIVE_NODE = '#FF00FF'    # Cambiar a magenta
ACTIVE_EDGE = '#00FFFF'    # Cambiar a cian
BG_COLOR = '#0A0A0A'       # Gris muy oscuro en lugar de negro
```

### Ajustar Velocidad de Animación

```python
time.sleep(0.7)  # Cambiar valor para animación más rápida/lenta
# Valores recomendados: 0.3 (rápido) - 1.5 (lento)
```

---

## 📊 Dataset

El modelo viene preentrenado con 15 ejemplos distribuidos en 5 categorías:

- **Saludo**: 3 variaciones
- **Estado**: 3 variaciones
- **Función**: 3 variaciones
- **Despedida**: 3 variaciones
- **Agradecimiento**: 2 variaciones

### Expandir el Dataset

Para mejorar el rendimiento, añade más ejemplos:

```python
conversations = [
    ("hola", "saludo"),
    ("buenos dias", "saludo"),      # Nuevo
    ("buenas tardes", "saludo"),    # Nuevo
    ("saludos", "saludo"),          # Nuevo
    # ... más ejemplos
]
```

**Recomendación**: Mínimo 20-30 ejemplos por categoría para producción.

---

## 🔧 Solución de Problemas

### La visualización no aparece en Colab
```python
# Asegúrate de tener instalado ipython
!pip install ipython

# Verifica que matplotlib esté actualizado
!pip install --upgrade matplotlib
```

### Error "CUDA not available"
```python
# El modelo funciona en CPU, este mensaje es normal
# Si quieres usar GPU en Colab:
# Runtime → Change runtime type → Hardware accelerator → GPU
```

### Baja confianza en predicciones
```python
# Aumenta épocas de entrenamiento
for epoch in range(500):  # Cambia de 250 a 500
    # ...
```

### La animación va muy rápida/lenta
```python
# Ajusta el parámetro de sleep
time.sleep(1.0)  # Incrementa el valor para más lento
```

---

## 📈 Mejoras Futuras

- [ ] Integración con bases de datos para respuestas dinámicas
- [ ] Soporte multiidioma
- [ ] Sistema de memoria conversacional
- [ ] API REST para integración web
- [ ] Modelo preentrenado más robusto (BERT, GPT)
- [ ] Dashboard web interactivo
- [ ] Exportar modelo entrenado (.pth)
- [ ] Métricas de evaluación (accuracy, F1-score)

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Para cambios importantes:

1. Fork el proyecto
2. Crea tu rama de feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver archivo `LICENSE` para más detalles.

---

## 👨‍💻 Autor

Desarrollado con 💚 y ⚡ para demostrar el poder de las redes neuronales con visualización educativa.

---

## 🙏 Agradecimientos

- **PyTorch Team** - Framework de deep learning
- **Matplotlib** - Biblioteca de visualización
- **scikit-learn** - Herramientas de preprocesamiento
- **Comunidad de Google Colab** - Plataforma educativa gratuita

---

## 📞 Contacto

¿Preguntas? ¿Sugerencias? ¿Encontraste un bug?

- Abre un Issue en GitHub
- Contribuye con un Pull Request
- Comparte tus mejoras con la comunidad

---

## ⭐ ¡Apoya el Proyecto!

Si este proyecto te resultó útil, considera:
- Darle una ⭐ en GitHub
- Compartirlo con otros desarrolladores
- Contribuir con mejoras
- Usarlo como base para tus propios experimentos

---

**¡Disfruta explorando el fascinante mundo de las redes neuronales! 🚀🧠**

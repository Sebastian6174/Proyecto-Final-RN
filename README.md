# Clasificación de texto en 20 Newsgroups con redes neuronales

Proyecto final del curso de Redes Neuronales. Se clasifican los mensajes del corpus
[20 Newsgroups](http://qwone.com/~jason/20Newsgroups/) en sus 20 grupos temáticos y se comparan
distintas arquitecturas: un MLP y una red profunda sobre TF-IDF (primera entrega), y redes recurrentes
(RNN, LSTM, GRU), un Transformer entrenado desde cero y un RoBERTa preentrenado (segunda entrega).

**Autor:** Juan Sebastian Sierra Cruz

## Estructura del repositorio

```
.
├── Primera entrega/
│   ├── mpl.ipynb                  # MLP sobre TF-IDF, sin encabezados
│   ├── mpl_con_headers.ipynb      # MLP sobre TF-IDF, con encabezados
│   └── dnn.ipynb                  # Red neuronal profunda (DNN)
├── Segunda entrega/
│   ├── Proyecto_Final_RNN.ipynb   # Notebook principal: RNN/LSTM/GRU, Transformer y RoBERTa
│   ├── requirements.txt
│   ├── reporte_clasificacion_ganador_sinheaders.txt
│   └── resultados/                # CSV de cada etapa, gráficas y tokenizador BPE entrenado
└── informe/
    ├── informe.tex                # Informe en LaTeX
    ├── informe_overleaf.zip       # Proyecto listo para subir a Overleaf
    └── figuras/
```

## Metodología (segunda entrega)

- **Datos:** `fetch_20newsgroups(subset='all')` de scikit-learn, en dos versiones:
  - *Con encabezados* (experimento 1): mensaje completo.
  - *Sin encabezados* (experimento 2): `remove=('headers', 'footers', 'quotes')`. Se descartan los
    538 mensajes que quedan vacíos (18 308 documentos).
- **Limpieza:** minúsculas, eliminación de correos y de todo carácter que no sea `a-z` o espacio.
- **Partición:** 15 % prueba, el resto (`dev`) en entrenamiento/validación; estratificada, semilla `67`.
  El conjunto de prueba solo se evalúa una vez, al final.
- **Tokenización:** BPE propio con SentencePiece (10 000 subpalabras), entrenado solo sobre `dev`.
  Longitud máxima de 256 tokens (512 en la etapa de mejoras).
- **Modelos:** RNN, LSTM y GRU con último estado o *pooling* (media+máximo o atención), y un
  codificador Transformer *Pre-LN*.
- **Búsqueda de hiperparámetros secuencial:**
  1. Optimizador y tasa de aprendizaje (Adam, AdamW, SGD).
  2. Arquitectura (tamaño oculto, capas, *dropout*, *pooling*).
  3. Mejoras: longitud de texto y bidireccionalidad.
  4. Validación cruzada estratificada de 5 *folds* y ensamble de los 5 modelos sobre prueba.
- **Control:** el modelo ganador se reentrena con encabezados sobre los mismos documentos para aislar
  el efecto de los metadatos.
- **Prueba final:** *fine-tuning* de `roberta-base` con el mismo protocolo.

## Resultados principales

| Modelo                              | Validación cruzada | Prueba (ensamble) |
|-------------------------------------|-------------------:|------------------:|
| LSTM + media/máximo (con encabezados) | 85,5 ± 0,7 %     | 89,5 %            |
| RNN + atención (sin encabezados)    | 65,3 ± 1,4 %       | 68,2 %            |
| RNN + atención, control con encabezados | —              | 90,7 %            |
| MLP sobre TF-IDF (sin encabezados)  | 69,2 ± 0,8 %       | —                 |
| RoBERTa (sin encabezados)           | 76,6 ± 0,9 %       | 76,8 %            |

Conclusiones:

- Los encabezados inflan la exactitud en unos 22 puntos: delatan el grupo sin que el modelo entienda
  el contenido.
- Sin encabezados, el MLP sobre TF-IDF supera a todas las redes recurrentes entrenadas desde cero.
- El preentrenamiento (RoBERTa) supera en 8,6 puntos al mejor modelo desde cero: la principal
  limitación era la escasez de datos, no la arquitectura.
- La forma de resumir la secuencia pesa más que el tipo de celda: la atención rescata a la RNN simple,
  que con el último estado no pasa del 27 %.

El análisis completo está en [informe/informe.tex](informe/informe.tex).

## Cómo ejecutar

El notebook principal se desarrolló en Google Colab con GPU, pero también corre localmente.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r "Segunda entrega/requirements.txt"
jupyter notebook "Segunda entrega/Proyecto_Final_RNN.ipynb"
```

- La variable `RUN_TAG` (`'sinheaders'` por defecto) elige el experimento y se usa como sufijo de
  todos los archivos generados.
- El notebook es reanudable: si encuentra los CSV de resultados (`resultados_busqueda_*.csv`,
  `resultados_cv_*.csv`, …) o los pesos en `checkpoints_<RUN_TAG>/`, no vuelve a calcular esas
  corridas.
- Se recomienda una GPU: cada entrenamiento recurrente tarda entre 1 y 4 minutos en GPU, y la búsqueda
  completa supone más de un centenar de corridas.

Para compilar el informe, sube `informe/informe_overleaf.zip` a Overleaf o compila `informe.tex` con
`pdflatex` desde la carpeta `informe/`.

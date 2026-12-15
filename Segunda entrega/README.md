# Segunda entrega: RNN, LSTM, GRU, Transformer y RoBERTa

Clasificación de los mensajes de *20 Newsgroups* en sus 20 grupos con redes recurrentes (RNN simple,
LSTM y GRU), un Transformer entrenado desde cero y un RoBERTa preentrenado. Todo el código está en
[Proyecto_Final_RNN.ipynb](Proyecto_Final_RNN.ipynb).

## Dónde se ejecutó

**Todos los resultados de esta carpeta se obtuvieron en Google Colab, con GPU, guardando todo en
Google Drive.** Después se descargó la carpeta `salidas/` de Drive a este repositorio.

El cuaderno también se puede correr en local cambiando **una sola variable** en la celda de
configuración, al inicio:

```python
LOCAL = False   # False: Google Colab + Drive  |  True: máquina local
```

| `LOCAL` | Dónde corre | Dónde se guardan los resultados |
|---|---|---|
| `False` (por defecto) | Google Colab | En Drive, en `salidas/` junto al cuaderno |
| `True` | Máquina local | Junto al cuaderno, en `salidas/` |

### En Google Colab (`LOCAL = False`)

1. Sube esta carpeta a Drive, en cualquier lugar (al menos el cuaderno, `requirements.txt` y la
   carpeta `demo/`). El cuaderno busca solo la carpeta de Drive que contiene un `.ipynb` y
   `demo/arquitecturas.py`, y crea `salidas/` ahí mismo. Si hay varias copias del proyecto en
   Drive, pide que indiques la correcta en `DRIVE_DIR`.
2. Abre el cuaderno en Colab y elige un entorno con GPU (*Entorno de ejecución → Cambiar tipo de
   entorno de ejecución*).
3. Ejecuta todo. La primera celda de configuración pide permiso para montar Drive.

Colab ya trae todas las librerías necesarias; la demo instala Streamlit si hace falta.

### En local (`LOCAL = True`)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Proyecto_Final_RNN.ipynb
```

Se recomienda GPU (CUDA): sin ella, el cuaderno funciona, pero la búsqueda completa tarda muchas
horas.

## Experimentos

La misma celda de configuración elige el experimento con la variable `EXPERIMENTO`:

| `EXPERIMENTO` | Texto | Épocas | Tokens | Además |
|---|---|---:|---:|---|
| `'sin_encabezados'` (principal) | Solo el cuerpo del mensaje | 30 | 256 | Etapa de mejoras (512 tokens, bidireccional), control con encabezados y RoBERTa |
| `'con_encabezados'` | Mensaje completo | 10 | 128 | — |

Para reproducir los dos experimentos del informe, ejecuta el cuaderno una vez con cada valor.

## Estructura de las salidas

Cada experimento escribe en su propia carpeta, organizada por tipo de archivo:

```
salidas/
├── sin_encabezados/
│   ├── tokenizador/   # tokenizer.model / .vocab (BPE de 10 000 subpalabras) y el del control
│   ├── tablas/        # resultados_busqueda.csv, resultados_cv.csv, resultados_test.csv,
│   │                  # resultados_control_headers.csv, resultados_roberta.csv,
│   │                  # resultados_baselines.csv, resultados_incertidumbre_test.csv, ...
│   ├── reportes/      # reporte_clasificacion_ganador.txt, reporte_clasificacion_roberta.txt
│   ├── figuras/       # gráficas de cada etapa, comparación final, curvas, matriz de confusión,
│   │                  # intervalos de confianza y pesos de atención
│   ├── modelos/       # pesos de los 5 folds de cada variante (.pt), curvas y predicciones en test
│   │                  # (test_preds/, incluidas roberta y las líneas base); control_encabezados/
│   │                  # con el control; demo_modelos.json, que usa la demo
│   └── roberta/       # probabilidades en test y curvas de RoBERTa por fold
└── con_encabezados/
    └── ...            # misma estructura (sin control ni RoBERTa)
```

## Caché y reanudación

Todo resultado costoso se guarda apenas se calcula, y el cuaderno **no lo recalcula** si ya existe:

- Cada corrida de la búsqueda de hiperparámetros, en `tablas/resultados_busqueda.csv`.
- Cada variante de la validación cruzada, con sus filas en `tablas/resultados_cv.csv` y sus 5 pesos en
  `modelos/`.
- El tokenizador, que solo se entrena si no existe.
- Cada fold de RoBERTa.

Si Colab se desconecta, basta con volver a ejecutar todo: continúa donde quedó. Para empezar desde
cero, borra (o renombra) la carpeta `salidas/<experimento>/`.

## Demo (Streamlit)

[demo/app.py](demo/app.py) es una interfaz web que clasifica cualquier texto en inglés con los modelos
ya entrenados. Usa por defecto las **3 mejores variantes** según la validación cruzada (cada una como el
ensamble de sus 5 folds), muestra los grupos más probables de cada una y, en las variantes con atención,
resalta las palabras en las que se fija el modelo. No necesita GPU, internet ni claves: lee los pesos de
`salidas/<experimento>/modelos/`.

**Para abrirla basta con ejecutar la celda «Lanzar la demo»** del cuaderno (sección Demo), aunque el
resto no se haya ejecutado en esa sesión:

- En local se abre en el navegador (`http://localhost:8501`).
- En Colab se publica con un túnel temporal de Cloudflare, sin cuenta, y la celda muestra el enlace.

También se puede lanzar desde una terminal, en esta carpeta:

```bash
streamlit run demo/app.py
```

[demo/arquitecturas.py](demo/arquitecturas.py) es una copia de las arquitecturas del cuaderno; una celda
de la sección Demo comprueba que da exactamente las mismas salidas.

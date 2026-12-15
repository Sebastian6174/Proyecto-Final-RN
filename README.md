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
│   ├── demo/                      # Demo en Streamlit: app.py y arquitecturas.py
│   ├── requirements.txt
│   └── salidas/                   # Tablas, figuras, reportes, tokenizador y pesos, por experimento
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

- **Análisis adicionales:** líneas base sobre TF-IDF con el mismo protocolo, intervalos de confianza por
  *bootstrap* y prueba de McNemar en el conjunto de prueba, y pesos de atención con y sin encabezados.

## Resultados principales

Sin encabezados (experimento 2, el principal), todos con los mismos *folds* y el mismo conjunto de prueba:

| Modelo                     | Validación cruzada | Prueba (ensamble) | IC 95 % en prueba |
|----------------------------|-------------------:|------------------:|------------------:|
| **RoBERTa (preentrenado)** |   **76,1 ± 0,8 %** |        **76,6 %** |     75,0 – 78,2 % |
| TF-IDF + MLP               |       71,3 ± 0,5 % |            71,2 % |     69,5 – 72,9 % |
| TF-IDF + Naive Bayes       |       70,0 ± 0,9 % |            69,1 % |     67,3 – 70,8 % |
| TF-IDF + regresión logística |     69,2 ± 0,4 % |            68,6 % |     66,9 – 70,3 % |
| RNN + atención (mejor red desde cero) | 65,3 ± 1,4 % |     68,2 % |     66,5 – 69,9 % |
| GRU                        |       62,6 ± 1,3 % |            66,5 % |     64,8 – 68,3 % |
| Transformer desde cero     |       55,9 ± 1,1 % |            57,1 % |     55,2 – 58,9 % |

Con encabezados:

| Modelo                                     | Validación cruzada | Prueba (ensamble) |
|--------------------------------------------|-------------------:|------------------:|
| LSTM + media/máximo (experimento 1)        |       85,5 ± 0,7 % |            89,5 % |
| RNN + atención (control del experimento 2) |       87,7 ± 0,5 % |            90,7 % |

Conclusiones:

- Los encabezados inflan la exactitud en unos 22 puntos. El modelo se apoya en ellos: ocupan el 17 % de los
  tokens y reciben el 40 % de la atención.
- Sin encabezados, un MLP sobre TF-IDF supera a todas las redes entrenadas desde cero, con una diferencia
  significativa.
- El preentrenamiento (RoBERTa) supera en 8,4 puntos a la mejor red desde cero: la principal limitación era
  la escasez de datos, no la arquitectura.
- La forma de resumir la secuencia pesa más que el tipo de celda: la atención rescata a la RNN simple,
  que con el último estado no pasa del 27 %.

El análisis completo está en [informe/informe.tex](informe/informe.tex). Para compilarlo, sube
`informe/informe_overleaf.zip` a Overleaf o usa `pdflatex` desde la carpeta `informe/`.

## Cómo ejecutar el cuaderno

Todo el código de la segunda entrega está en
[Proyecto_Final_RNN.ipynb](Segunda%20entrega/Proyecto_Final_RNN.ipynb). **Los resultados se obtuvieron en
Google Colab con GPU, guardando todo en Google Drive**; después se descargó la carpeta `salidas/` a este
repositorio. También se puede correr en local cambiando una variable de la celda de configuración:

| `LOCAL` | Dónde corre | Dónde se guardan los resultados |
|---|---|---|
| `False` (por defecto) | Google Colab | En Drive, en `DRIVE_DIR/salidas/` |
| `True` | Máquina local | Junto al cuaderno, en `salidas/` |

### En Google Colab (`LOCAL = False`)

1. Sube la carpeta `Segunda entrega` a Drive (al menos el cuaderno y la carpeta `demo/`; con `salidas/`, además,
   no hay que volver a entrenar nada).
2. Ajusta `DRIVE_DIR` a la ruta de esa carpeta. Por defecto es
   `/content/drive/MyDrive/RN Proyecto Final/Segunda entrega`. **Si la ruta no existe, el cuaderno la crea** y
   guarda ahí las salidas, pero la demo no encontrará la carpeta `demo/`.
3. Abre el cuaderno en Colab, elige un entorno con GPU y ejecuta todo. La celda de configuración pide permiso
   para montar Drive.

Colab ya trae las librerías necesarias; la demo instala Streamlit si hace falta.

### En local (`LOCAL = True`)

```bash
cd "Segunda entrega"
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install notebook
jupyter notebook Proyecto_Final_RNN.ipynb
```

Se recomienda GPU (CUDA): sin ella funciona, pero la búsqueda completa tarda muchas horas.

### Experimentos

La variable `EXPERIMENTO`, en la misma celda, elige el experimento:

| `EXPERIMENTO` | Texto | Épocas | Tokens | Además |
|---|---|---:|---:|---|
| `'sin_encabezados'` (principal) | Solo el cuerpo del mensaje | 30 | 256 | Etapa de mejoras, control con encabezados y RoBERTa |
| `'con_encabezados'` | Mensaje completo | 10 | 128 | — |

Los resultados de `con_encabezados` son los de su ejecución original: en `salidas/` están sus tablas y su
tokenizador, pero no los pesos de los modelos.

### Salidas

```
Segunda entrega/salidas/
├── sin_encabezados/
│   ├── tokenizador/   # BPE de 10 000 subpalabras, y el del control con encabezados
│   ├── tablas/        # búsqueda, validación cruzada, prueba, control, RoBERTa, líneas base,
│   │                  # incertidumbre y atención
│   ├── reportes/      # reporte por clase de la mejor red desde cero y de RoBERTa
│   ├── figuras/
│   ├── modelos/       # pesos de los 5 folds de cada variante (.pt), curvas, predicciones en prueba
│   │                  # (test_preds/), control_encabezados/ y demo_modelos.json (lo usa la demo)
│   └── roberta/       # probabilidades en prueba y curvas por fold (sin los pesos)
└── con_encabezados/   # tablas/ y tokenizador/
```

Todo resultado costoso se guarda apenas se calcula y **no se recalcula** si ya existe. Si Colab se desconecta,
basta con ejecutar todo de nuevo. Para empezar desde cero, borra o renombra `salidas/<experimento>/`.

## Demo (Streamlit)

[demo/app.py](Segunda%20entrega/demo/app.py) es una interfaz web con los modelos ya entrenados. No necesita GPU
ni claves. Por defecto compara los **3 mejores modelos** disponibles según la validación cruzada, y en los que
usan atención resalta las palabras en las que se fijan. Tiene dos modos:

| Modo | Qué hace | Modelos |
|---|---|---|
| Mensaje del conjunto de prueba | Muestra un mensaje real, su clase verdadera y si cada modelo acierta | RoBERTa y todos los entrenados desde cero |
| Texto libre | Clasifica cualquier texto en inglés | Los entrenados desde cero |

Los pesos ajustados de RoBERTa no se guardaron (unos 500 MB por *fold*). Por eso en el primer modo se muestran
las predicciones que hizo en el cuaderno, leídas de `salidas/`, y en texto libre no aparece. El primer modo
descarga 20 Newsgroups (14 MB) la primera vez.

**Para abrirla basta con ejecutar la celda «Lanzar la demo»** del cuaderno. En local se abre en el navegador; en
Colab, la celda muestra un enlace temporal de Cloudflare, sin cuenta. También se puede lanzar desde una terminal:

```bash
cd "Segunda entrega"
pip install -r requirements.txt
streamlit run demo/app.py
```

### Opcional: RoBERTa con texto libre

La app usa RoBERTa en texto libre si encuentra pesos en `salidas/sin_encabezados/roberta/pesos/<nombre>/`. Para
crearlos hay que volver a ajustar al menos un *fold* (unos 7 minutos en una GPU L4 de Colab). Con el cuaderno ya
ejecutado hasta la sección de RoBERTa, en una celda nueva:

```python
idx_train, idx_val = folds[0]
fold_train = DataLoader(Subset(dev_ds_rb, idx_train), batch_size=ROBERTA_BATCH, shuffle=True, collate_fn=roberta_collate)
fold_val = DataLoader(IdsDataset([dev_ids_rb[i] for i in idx_val], [dev_labels_rb[i] for i in idx_val]),
                      batch_size=2 * ROBERTA_BATCH, shuffle=False, collate_fn=roberta_collate)
torch.manual_seed(SEED)
model, _ = finetune_roberta(fold_train, fold_val)
destino = os.path.join(ROBERTA_DIR, 'pesos', 'fold1')
model.half().save_pretrained(destino)      # unos 250 MB
rb_tokenizer.save_pretrained(destino)
```

Esos archivos superan el límite de 100 MB de GitHub, así que están excluidos del repositorio.

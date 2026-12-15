"""Demo interactiva: clasifica un texto en inglés en uno de los 20 grupos de 20 Newsgroups.

Usa los modelos ya entrenados en el cuaderno (5 folds por variante, guardados en
`salidas/<experimento>/modelos/`) y la descripción de las variantes en `modelos/demo_modelos.json`.
No entrena nada ni necesita GPU ni claves.

Dos formas de uso:
- Mensajes del conjunto de prueba: muestra la clase real y las predicciones de todos los modelos, incluido
  RoBERTa. Los modelos desde cero predicen en el momento; de RoBERTa se leen las probabilidades que sus
  5 folds dieron a esos mismos mensajes en el cuaderno (`roberta/fold*_test_probs.npy`), porque sus pesos
  no se guardaron. La primera vez se descarga 20 Newsgroups (14 MB) si no está en el equipo.
- Texto libre: RoBERTa solo aparece si hay pesos suyos en `roberta/pesos/<nombre>/`, en el formato de
  `save_pretrained` (uno o varios modelos; se promedian).

Se lanza desde la sección Demo del cuaderno o, a mano, desde la carpeta «Segunda entrega»:
    streamlit run demo/app.py
    streamlit run demo/app.py -- --salidas "<ruta a la carpeta salidas>"
"""
import argparse
import glob
import html
import json
import os
import sys

import numpy as np
import pandas as pd
import sentencepiece as spm
import streamlit as st
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arquitecturas import build_model, limpiar_texto, pesos_atencion  # noqa: E402

torch.set_grad_enabled(False)


def carpeta_salidas() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument('--salidas', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'salidas'))
    args, _ = parser.parse_known_args()
    return os.path.abspath(args.salidas)


SALIDAS = carpeta_salidas()
NOMBRES_EXPERIMENTO = {
    'sin_encabezados': 'Experimento 2 · sin encabezados (principal)',
    'con_encabezados': 'Experimento 1 · con encabezados',
}
EJEMPLOS = {
    'Lanzamiento del transbordador': (
        "The shuttle launch was delayed again because of a problem with one of the main engines. "
        "NASA hopes to try again next week if the weather allows it."),
    'Partido de hockey': (
        "What a game last night! Our goalie stopped 40 shots and we finally beat Detroit in overtime. "
        "I think we have a real chance in the playoffs this year."),
    'Programa de imágenes': (
        "I am looking for a free program to convert GIF images to JPEG. It should also be able to "
        "resize the images and change the number of colors."),
    'Computador en venta': (
        "For sale: 486 computer with a 14 inch color monitor, keyboard and mouse. Asking $300 or best "
        "offer, buyer pays shipping."),
    'Consulta médica': (
        "My doctor says I should take less salt because of my blood pressure. Is there any study about it?"),
    'Escribir mi propio texto': '',
}


ROBERTA = 'roberta'
ROBERTA_MAX_LEN = 256
MODO_PRUEBA, MODO_LIBRE = 'Mensaje del conjunto de prueba', 'Texto libre'


def experimentos_disponibles() -> list:
    if not os.path.isdir(SALIDAS):
        return []
    return [e for e in sorted(os.listdir(SALIDAS))
            if os.path.exists(os.path.join(SALIDAS, e, 'modelos', 'demo_modelos.json'))]


@st.cache_data
def cargar_info(experimento: str) -> dict:
    with open(os.path.join(SALIDAS, experimento, 'modelos', 'demo_modelos.json'), encoding='utf-8') as f:
        return json.load(f)


@st.cache_resource
def cargar_tokenizador(experimento: str) -> spm.SentencePieceProcessor:
    info = cargar_info(experimento)
    return spm.SentencePieceProcessor(model_file=os.path.join(SALIDAS, experimento, info['tokenizador']))


@st.cache_resource
def cargar_variante(experimento: str, variante: str) -> list:
    # Los 5 modelos (uno por fold) de una variante, en CPU y en modo evaluación
    info = cargar_info(experimento)
    v = next(m for m in info['modelos'] if m['variant'] == variante)
    modelos = []
    for archivo in v['pesos']:
        m = build_model(v['config'], v['max_len'], info['vocab_size'], info['embedding_dim'], info['n_classes'])
        m.load_state_dict(torch.load(os.path.join(SALIDAS, experimento, 'modelos', archivo), map_location='cpu'))
        modelos.append(m.eval())
    return modelos


def predecir(modelos: list, ids: list) -> np.ndarray:
    # Ensamble: promedio de las probabilidades de los 5 folds, como en la evaluación del cuaderno
    x = torch.tensor([ids], dtype=torch.long)
    return torch.stack([F.softmax(m(x), dim=1) for m in modelos]).mean(dim=0)[0].numpy()


@st.cache_data
def resumen_roberta(experimento: str) -> dict | None:
    # Métricas de RoBERTa con las mismas claves que las variantes de demo_modelos.json
    ruta = os.path.join(SALIDAS, experimento, 'tablas', 'resultados_test_con_roberta.csv')
    if not os.path.exists(ruta):
        return None
    tabla = pd.read_csv(ruta, index_col=0)
    if ROBERTA not in tabla.index:
        return None
    return {'variant': ROBERTA, 'config': {}, **tabla.loc[ROBERTA].to_dict()}


@st.cache_data(show_spinner='Cargando los mensajes de prueba...')
def cargar_prueba(encabezados: bool) -> tuple:
    # Misma partición que el cuaderno: se descartan los mensajes que quedan vacíos sin encabezados
    # y se separa el 15 % estratificado con la semilla 67
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.model_selection import train_test_split
    sin = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    textos = fetch_20newsgroups(subset='all').data if encabezados else sin.data
    validos = [i for i, t in enumerate(textos) if limpiar_texto(t)]
    _, prueba = train_test_split(validos, test_size=0.15, shuffle=True, random_state=67,
                                 stratify=sin.target[validos])
    return [textos[i] for i in prueba], sin.target[prueba]


@st.cache_data
def probs_roberta_prueba(experimento: str, etiquetas: np.ndarray, exactitud: float) -> np.ndarray | None:
    # Probabilidades del ensamble de RoBERTa en el conjunto de prueba, calculadas en el cuaderno
    archivos = sorted(glob.glob(os.path.join(SALIDAS, experimento, 'roberta', 'fold*_test_probs.npy')))
    if not archivos:
        return None
    probs = np.mean([np.load(a) for a in archivos], axis=0)
    # Si la partición no fuera la misma del cuaderno, la exactitud no coincidiría con la reportada
    if len(probs) != len(etiquetas) or abs((probs.argmax(axis=1) == etiquetas).mean() - exactitud) > 1e-6:
        return None
    return probs


def pesos_roberta(experimento: str) -> list:
    return sorted(os.path.dirname(c) for c in
                  glob.glob(os.path.join(SALIDAS, experimento, 'roberta', 'pesos', '*', 'config.json')))


@st.cache_resource(show_spinner='Cargando RoBERTa...')
def cargar_roberta(carpetas: tuple) -> tuple:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    modelos = [AutoModelForSequenceClassification.from_pretrained(c).float().eval() for c in carpetas]
    return AutoTokenizer.from_pretrained(carpetas[0]), modelos


def predecir_roberta(carpetas: list, texto: str) -> np.ndarray:
    # RoBERTa recibe el texto original; solo se colapsan los espacios, como en el cuaderno
    tokenizador, modelos = cargar_roberta(tuple(carpetas))
    x = tokenizador(' '.join(texto.split()), truncation=True, max_length=ROBERTA_MAX_LEN, return_tensors='pt')
    return torch.stack([F.softmax(m(**x).logits, dim=1) for m in modelos]).mean(dim=0)[0].numpy()


def mensaje_al_azar(n: int):
    st.session_state['numero'] = int(np.random.randint(1, n + 1))


def resaltar(piezas: list, pesos: np.ndarray) -> str:
    # Tokens coloreados según su peso de atención (más oscuro = más atención)
    pesos = pesos / pesos.max()
    spans = []
    for p, w in zip(piezas, pesos):
        texto = html.escape(p.replace('▁', ' '))
        color = f'rgba(37, 106, 191, {0.08 + 0.85 * w:.2f})'
        tinta = 'white' if w > 0.55 else 'inherit'
        spans.append(f'<span style="background:{color};color:{tinta};border-radius:3px;padding:1px 0">{texto}</span>')
    return '<div style="line-height:2;font-family:monospace">' + ''.join(spans) + '</div>'


st.set_page_config(page_title='Clasificador de 20 Newsgroups', page_icon='📰', layout='wide')
st.title('Clasificador de 20 Newsgroups')
st.caption('Redes recurrentes y Transformer entrenados desde cero, y RoBERTa preentrenado · '
           'Proyecto de Redes Neuronales')

experimentos = experimentos_disponibles()
if not experimentos:
    st.error(f'No se encontraron modelos en `{SALIDAS}`. Ejecuta antes el cuaderno (al menos hasta la sección '
             '«Validación»), que guarda los pesos y `modelos/demo_modelos.json`.')
    st.stop()

with st.sidebar:
    st.header('Modelos')
    experimento = st.selectbox('Experimento', experimentos,
                               format_func=lambda e: NOMBRES_EXPERIMENTO.get(e, e))
    info = cargar_info(experimento)
    clases = info['clases']
    modo = st.radio('Qué clasificar', [MODO_PRUEBA, MODO_LIBRE])

# --- Qué modelos se pueden usar en cada modo ---
ranking = {m['variant']: m for m in info['modelos']}
rb_info = resumen_roberta(experimento)
rb_probs, rb_carpetas = None, []
textos_prueba, etiquetas = None, None
if modo == MODO_PRUEBA:
    try:
        textos_prueba, etiquetas = cargar_prueba(info['encabezados'])
    except Exception as e:   # sin conexión y sin el corpus descargado
        st.error(f'No se pudo cargar 20 Newsgroups ({e}). Usa el modo «{MODO_LIBRE}».')
        st.stop()
    if rb_info:
        rb_probs = probs_roberta_prueba(experimento, etiquetas, rb_info['ens_test_acc'])
elif rb_info:
    rb_carpetas = pesos_roberta(experimento)
if rb_probs is not None or rb_carpetas:
    ranking[ROBERTA] = rb_info
orden_cv = sorted(ranking, key=lambda v: ranking[v]['cv_mean'], reverse=True)

with st.sidebar:
    variantes = st.multiselect(
        'Variantes (ordenadas por validación cruzada)', orden_cv, default=orden_cv[:3],
        format_func=lambda v: f"{v} · CV {ranking[v]['cv_mean']:.1%}", key=f'variantes_{experimento}_{modo}')
    top_k = st.slider('Grupos a mostrar por modelo', 3, 10, 5)
    st.divider()
    st.markdown('Cada variante es el **ensamble de sus 5 modelos** de la validación cruzada. '
                'La exactitud indicada es la del ensamble en el conjunto de prueba.')
    if info.get('encabezados'):
        st.warning('Estos modelos se entrenaron con los encabezados del mensaje (From, Subject, ...). '
                   'Con un texto sin encabezados rinden peor.')
    if rb_probs is not None:
        st.caption('Las predicciones de **RoBERTa** son las que sus 5 modelos dieron a estos mensajes en el '
                   'cuaderno: se leen del disco, no se calculan aquí. Las demás se calculan en el momento.')
    elif rb_carpetas:
        st.caption(f'**RoBERTa** usa los {len(rb_carpetas)} modelo(s) de `roberta/pesos/`. Las exactitudes que '
                   'se muestran son las del ensamble de 5 folds del cuaderno.')
    elif rb_info:
        st.caption(f'**RoBERTa** (el mejor modelo, {rb_info["ens_test_acc"]:.1%} en prueba) no puede clasificar '
                   f'texto libre porque sus pesos no se guardaron. Está disponible en «{MODO_PRUEBA}».')

# --- Texto a clasificar ---
real, indice = None, None
if modo == MODO_PRUEBA:
    c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment='bottom')
    grupo = c1.selectbox('Clase real', ['Todas'] + clases)
    posibles = np.arange(len(etiquetas)) if grupo == 'Todas' else np.where(etiquetas == clases.index(grupo))[0]
    if st.session_state.setdefault('numero', 1) > len(posibles):
        st.session_state['numero'] = 1
    numero = c2.number_input(f'Mensaje (1 a {len(posibles)})', 1, len(posibles), key='numero')
    c3.button('Al azar', on_click=mensaje_al_azar, args=(len(posibles),), width='stretch')
    indice = int(posibles[numero - 1])
    texto, real = textos_prueba[indice], clases[etiquetas[indice]]
    with st.container(height=220):
        st.text(texto.strip())
    st.markdown(f'**Clase real:** {real}')
else:
    ejemplo = st.selectbox('Ejemplo', list(EJEMPLOS))
    texto = st.text_area('Texto en inglés', value=EJEMPLOS[ejemplo], height=150,
                         placeholder='Escribe o pega aquí un mensaje en inglés...')

if not variantes:
    st.info('Elige al menos una variante en el panel lateral.')
    st.stop()
if not texto.strip():
    st.info('Escribe un texto para clasificarlo.')
    st.stop()

sp = cargar_tokenizador(experimento)
limpio = limpiar_texto(texto)
if not limpio:
    st.warning('Después de la limpieza (solo letras a-z) el texto quedó vacío.')
    st.stop()

resultados = {}
columnas = st.columns(len(variantes))
for col, variante in zip(columnas, variantes):
    v = ranking[variante]
    if variante == ROBERTA:
        ids = None
        probs = rb_probs[indice] if modo == MODO_PRUEBA else predecir_roberta(rb_carpetas, texto)
    else:
        ids = sp.encode(limpio)[:v['max_len']] or [1]
        probs = predecir(cargar_variante(experimento, variante), ids)
    resultados[variante] = (probs, ids)
    orden = probs.argsort()[::-1][:top_k]
    with col:
        st.subheader(variante)
        st.caption(f"CV {v['cv_mean']:.1%} ± {v['cv_std']:.1%} · prueba {v['ens_test_acc']:.1%}")
        marca = '' if real is None else (' ✅' if clases[orden[0]] == real else ' ❌')
        st.markdown(f'**Predicción:** {clases[orden[0]]} ({probs[orden[0]]:.1%}){marca}')
        tabla = pd.DataFrame({'Grupo': [clases[i] for i in orden], 'Probabilidad': probs[orden]})
        st.dataframe(tabla, hide_index=True, width='stretch',
                     column_config={'Probabilidad': st.column_config.ProgressColumn(
                         'Probabilidad', format='%.3f', min_value=0.0, max_value=1.0)})

ganadores = {clases[int(p.argmax())] for p, _ in resultados.values()}
if len(resultados) > 1:
    if len(ganadores) == 1:
        st.success(f'Las {len(resultados)} variantes coinciden: **{ganadores.pop()}**')
    else:
        st.warning('Las variantes no coinciden: ' + ', '.join(sorted(ganadores)))

con_atencion = [v for v in variantes if ranking[v]['config'].get('pooling') == 'attention']
if con_atencion:
    with st.expander('¿En qué palabras se fija el modelo? (pesos de atención)'):
        variante = st.selectbox('Variante con atención', con_atencion)
        _, ids = resultados[variante]
        modelos = cargar_variante(experimento, variante)
        pesos = np.mean([pesos_atencion(m, ids) for m in modelos], axis=0)[:len(ids)]
        st.markdown(resaltar([sp.id_to_piece(int(t)) for t in ids], pesos), unsafe_allow_html=True)
        st.caption('Promedio de los 5 folds. Cada tramo es una subpalabra del tokenizador; '
                   'el modelo ve el texto ya limpio (minúsculas, sin números ni puntuación).')

with st.expander('Texto que reciben los modelos desde cero'):
    st.code(limpio, language=None)
    if ROBERTA in variantes:
        st.caption('RoBERTa recibe el texto original, con mayúsculas, números y puntuación.')

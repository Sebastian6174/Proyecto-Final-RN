"""Demo interactiva: clasifica un texto en inglés en uno de los 20 grupos de 20 Newsgroups.

Usa los modelos ya entrenados en el cuaderno (5 folds por variante, guardados en
`salidas/<experimento>/modelos/`) y la descripción de las variantes en `modelos/demo_modelos.json`.
No entrena nada ni necesita GPU, conexión ni claves.

Se lanza desde la sección Demo del cuaderno o, a mano, desde la carpeta «Segunda entrega»:
    streamlit run demo/app.py
    streamlit run demo/app.py -- --salidas "<ruta a la carpeta salidas>"
"""
import argparse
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
st.caption('Redes recurrentes y Transformer entrenados desde cero · Proyecto de Redes Neuronales')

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
    ranking = {m['variant']: m for m in info['modelos']}
    variantes = st.multiselect(
        'Variantes (ordenadas por validación cruzada)', list(ranking), default=list(ranking)[:3],
        format_func=lambda v: f"{v} · CV {ranking[v]['cv_mean']:.1%}")
    top_k = st.slider('Grupos a mostrar por modelo', 3, 10, 5)
    st.divider()
    st.markdown('Cada variante es el **ensamble de sus 5 modelos** de la validación cruzada. '
                'La exactitud indicada es la del ensamble en el conjunto de prueba.')
    if info.get('encabezados'):
        st.warning('Estos modelos se entrenaron con los encabezados del mensaje (From, Subject, ...). '
                   'Con un texto sin encabezados rinden peor.')
    st.caption('RoBERTa no está en la demo: sus pesos (unos 500 MB por fold) no se guardan.')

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

clases = info['clases']
resultados = {}
columnas = st.columns(len(variantes))
for col, variante in zip(columnas, variantes):
    v = ranking[variante]
    ids = sp.encode(limpio)[:v['max_len']] or [1]
    probs = predecir(cargar_variante(experimento, variante), ids)
    resultados[variante] = (probs, ids)
    orden = probs.argsort()[::-1][:top_k]
    with col:
        st.subheader(variante)
        st.caption(f"CV {v['cv_mean']:.1%} ± {v['cv_std']:.1%} · prueba {v['ens_test_acc']:.1%}")
        st.markdown(f'**Predicción:** {clases[orden[0]]} ({probs[orden[0]]:.1%})')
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

with st.expander('Texto que recibe el modelo'):
    st.code(limpio, language=None)

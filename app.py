# -*- coding: utf-8 -*-
"""
INTELIGÊNCIA COMPUTACIONAL (2026/2027) - PROJETO FASE III
Aplicação Web de Classificação de Comida em Tempo Real (12 Classes)

Como correr localmente:
  streamlit run app.py
"""

import os
import json
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Classificador de Comida | IC Meta 3",
    page_icon="🍽️",
    layout="centered",
)

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
CAMINHO_MODELO = os.path.join(PASTA_BASE, "modelo_comida_meta3.keras")
CAMINHO_CLASSES = os.path.join(PASTA_BASE, "classes.json")


@st.cache_resource
def carregar_artefactos():
    modelo = tf.keras.models.load_model(CAMINHO_MODELO, compile=False)
    with open(CAMINHO_CLASSES, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return modelo, meta


def classificar_imagem(img_pil, modelo, meta):
    img_size = int(meta.get("img_size", 224))
    img_rgb = img_pil.convert("RGB")
    img_redim = img_rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
    entrada = np.expand_dims(np.array(img_redim, dtype=np.float32), axis=0)

    t0 = time.perf_counter()
    probs = modelo.predict(entrada, verbose=0)[0]
    tempo_ms = (time.perf_counter() - t0) * 1000.0

    classes = meta["classes"]
    nomes_pt = meta.get("nomes_legiveis", {})
    rotulos = [f"{nomes_pt.get(c, c)} ({c})" for c in classes]

    df_probs = pd.DataFrame({
        "Prato": rotulos,
        "Confiança (%)": np.round(probs * 100.0, 2),
    }).sort_values("Confiança (%)", ascending=False).reset_index(drop=True)

    return df_probs, tempo_ms


# Cabeçalho da aplicação
st.title("🍽️ Classificador de Imagens de Comida")
st.caption("Inteligência Computacional 26/27 — Fase III | Transfer Learning com EfficientNetB0")

if not (os.path.exists(CAMINHO_MODELO) and os.path.exists(CAMINHO_CLASSES)):
    st.warning(
        "Coloca os ficheiros **`modelo_comida_meta3.keras`** e **`classes.json`** "
        "(gerados no Google Colab) na mesma pasta deste `app.py` para ativar o classificador."
    )
    st.stop()

modelo, meta = carregar_artefactos()

with st.expander("📋 Ver as 12 classes suportadas e ficha técnica do modelo"):
    nomes_pt = meta.get("nomes_legiveis", {})
    lista_classes = ", ".join(f"**{nomes_pt.get(c, c)}** (`{c}`)" for c in meta["classes"])
    st.markdown(f"**Pratos reconhecidos (Food-101 — 12 classes):** {lista_classes}")
    st.caption(
        "Arquitetura: EfficientNetB0 (ImageNet, 224×224) + Topo Denso Otimizado por PSO "
        "(419 unidades, GELU, Dropout 0.19) + Fine-Tuning Controlado | "
        "Teste Independente (2.400 imgs): Accuracy **89,71%** · F1-Score **89,70%** · AUC **99,38%**"
    )

if "historico" not in st.session_state:
    st.session_state["historico"] = []

# Entrada de imagem: Ficheiro ou Câmara/Webcam (deteta automaticamente a entrada mais recente)
aba_upload, aba_camara = st.tabs(["📁 Carregar Ficheiro", "📷 Capturar via Câmara"])

with aba_upload:
    up = st.file_uploader(
        "Escolhe uma imagem para classificar (podes trocar de imagem quantas vezes quiseres):",
        type=["jpg", "jpeg", "png", "webp"],
    )

with aba_camara:
    cam = st.camera_input("Aponta a câmara para o prato e tira fotografia:")

up_id = f"{up.name}_{up.size}" if up is not None else None
cam_id = len(cam.getvalue()) if cam is not None else None

if up_id != st.session_state.get("ultimo_up_id"):
    st.session_state["ultimo_up_id"] = up_id
    if up_id is not None:
        st.session_state["fonte_ativa"] = "upload"

if cam_id != st.session_state.get("ultimo_cam_id"):
    st.session_state["ultimo_cam_id"] = cam_id
    if cam_id is not None:
        st.session_state["fonte_ativa"] = "camara"

ficheiro_submetido = None
origem = ""
fonte = st.session_state.get("fonte_ativa")

if fonte == "camara" and cam is not None:
    ficheiro_submetido = cam
    origem = "Câmara / Webcam"
elif up is not None:
    ficheiro_submetido = up
    origem = f"Ficheiro ({up.name})"
elif cam is not None:
    ficheiro_submetido = cam
    origem = "Câmara / Webcam"

if ficheiro_submetido is not None:
    imagem = Image.open(ficheiro_submetido)

    col_img, col_res = st.columns([1, 1.2])
    with col_img:
        st.subheader("Imagem Submetida")
        st.image(imagem, use_container_width=True)

    df_probs, tempo_ms = classificar_imagem(imagem, modelo, meta)
    prato_previsto = df_probs.loc[0, "Prato"]
    confianca_topo = df_probs.loc[0, "Confiança (%)"]

    with col_res:
        st.subheader("Previsão do Modelo")
        st.success(f"**{prato_previsto}**")
        st.metric("Nível de Confiança", f"{confianca_topo:.2f}%", delta=f"{tempo_ms:.0f} ms")

    st.subheader("Probabilidades Associadas às 12 Classes")
    st.bar_chart(df_probs.set_index("Prato")["Confiança (%)"])
    st.dataframe(df_probs, use_container_width=True, hide_index=True)

    # Registar testes sucessivos na sessão
    registo_atual = {"Origem": origem, "Classe Prevista": prato_previsto, "Confiança (%)": f"{confianca_topo:.2f}%"}
    if not st.session_state["historico"] or st.session_state["historico"][0] != registo_atual:
        st.session_state["historico"].insert(0, registo_atual)

if st.session_state["historico"]:
    st.divider()
    col_h1, col_h2 = st.columns([4, 1])
    col_h1.subheader("Histórico de Imagens Testadas na Sessão")
    if col_h2.button("Limpar"):
        st.session_state["historico"] = []
        st.rerun()
    st.table(pd.DataFrame(st.session_state["historico"][:10]))

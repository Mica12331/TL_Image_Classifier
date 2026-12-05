# -*- coding: utf-8 -*-
"""
PASSO 0 (Célula 1 no Colab): Preparar Dataset Food-101 (12 classes) em 224x224
Versão ultra-rápida: extração nativa em C (tar) + redimensionamento paralelo em todos os núcleos CPU.
"""

import os
import glob
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

IMG_SIZE = 224
FICHEIRO_TAR = "food-101.tar.gz"
# Mirror rápido AWS S3 (muito mais rápido no Colab que o servidor suíço da ETHZ)
URL_RAPIDA = "https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz"

CLASSES_ALVO = [
    "caesar_salad", "chocolate_cake", "french_fries", "hamburger",
    "ice_cream", "lasagna", "omelette", "pizza",
    "risotto", "spaghetti_carbonara", "steak", "sushi",
]

# 1. Reutiliza o ficheiro se já estiver completo (> 4.9 GB); caso contrário baixa do mirror rápido S3
if not (os.path.exists(FICHEIRO_TAR) and os.path.getsize(FICHEIRO_TAR) > 4_900_000_000):
    print("1. A descarregar Food-101 em alta velocidade (AWS S3 ~20-40s)...")
    subprocess.check_call(["curl", "-L", "--progress-bar", URL_RAPIDA, "-o", FICHEIRO_TAR])
else:
    print("1. Arquivo 'food-101.tar.gz' completo já existe no disco — a reutilizar!")

# 2. Extrair APENAS as 12 pastas necessárias com o 'tar' nativo do Linux (~10 segundos)
if not os.path.exists(f"food-101/images/{CLASSES_ALVO[-1]}"):
    print("2. A descompactar apenas as 12 classes em C nativo (~10s)...")
    pastas_extrair = [f"food-101/images/{c}" for c in CLASSES_ALVO]
    subprocess.check_call(["tar", "-xzf", FICHEIRO_TAR] + pastas_extrair)

# 3. Ler, validar qualidade e redimensionar em paralelo usando todos os núcleos de CPU (~5 segundos)
print("3. A processar as 12.000 imagens em paralelo...")
tarefas = []
for idx, nome_classe in enumerate(CLASSES_ALVO):
    caminhos = sorted(glob.glob(f"food-101/images/{nome_classe}/*.jpg"))
    for cam in caminhos:
        tarefas.append((cam, idx))

def carregar_uma(item):
    caminho, label = item
    try:
        with Image.open(caminho) as img:
            img_rgb = img.convert("RGB")
            arr_224 = np.asarray(img_rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
            if arr_224.std() < 1.0:
                return None
            return arr_224, label
    except Exception:
        return None

with ThreadPoolExecutor() as pool:
    resultados = list(pool.map(carregar_uma, tarefas))

validos = [r for r in resultados if r is not None]
descartadas = len(tarefas) - len(validos)

X = np.stack([r[0] for r in validos]).astype(np.uint8)
y = np.array([r[1] for r in validos], dtype=np.int32)

np.savez("dados_comida_224x224.npz", X=X, y=y, classes=np.array(CLASSES_ALVO))
print(f"✓ Concluído! 'dados_comida_224x224.npz' criado -> X: {X.shape} | Descartadas: {descartadas}")

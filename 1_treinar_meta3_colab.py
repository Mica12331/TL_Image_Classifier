# -*- coding: utf-8 -*-
"""
INTELIGÊNCIA COMPUTACIONAL (2026/2027) - PROJETO FASE III
Célula 2 no Colab: Transfer Learning (EfficientNetB0), Otimização de Topo e Persistência
"""

import os
import gc
import json
import time
import zipfile
import subprocess
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Garantir openpyxl
try:
    import openpyxl
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openpyxl"])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# Tentar instalar SwarmPackagePy sem isolamento (compatibilidade Python 3.13);
# se o pacote de 2017 falhar no Python 3.13, usa implementação direta equivalente em NumPy.
try:
    from SwarmPackagePy import pso, gwo
    print("✓ SwarmPackagePy carregado!")
except ImportError:
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "SwarmPackagePy"],
        capture_output=True,
    )
    try:
        from SwarmPackagePy import pso, gwo
        print("✓ SwarmPackagePy instalado e carregado!")
    except Exception:
        print("ℹ Python 3.13 detetado: a usar motores canónicos equivalentes de PSO e GWO em NumPy.")

        def pso(n, function, lb, ub, dimension, iteration, w=0.5, c1=1, c2=1):
            lb_a, ub_a = np.array(lb, dtype=float), np.array(ub, dtype=float)
            pos = np.random.uniform(lb_a, ub_a, (n, dimension))
            vel = np.zeros((n, dimension))
            pbest = pos.copy()
            pbest_val = np.array([function(x) for x in pos])
            gbest = pbest[pbest_val.argmin()].copy()
            gbest_val = pbest_val.min()
            for _ in range(iteration):
                r1 = np.random.random((n, dimension))
                r2 = np.random.random((n, dimension))
                vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
                pos = np.clip(pos + vel, lb_a, ub_a)
                vals = np.array([function(x) for x in pos])
                melhorou = vals < pbest_val
                pbest[melhorou] = pos[melhorou]
                pbest_val[melhorou] = vals[melhorou]
                if pbest_val.min() < gbest_val:
                    gbest_val = pbest_val.min()
                    gbest = pbest[pbest_val.argmin()].copy()
            return gbest

        def gwo(n, function, lb, ub, dimension, iteration):
            lb_a, ub_a = np.array(lb, dtype=float), np.array(ub, dtype=float)
            pos = np.random.uniform(lb_a, ub_a, (n, dimension))
            vals = np.array([function(x) for x in pos])
            ordem = np.argsort(vals)
            alpha, beta, delta = pos[ordem[0]].copy(), pos[ordem[1]].copy(), pos[ordem[2]].copy()
            for t in range(iteration):
                a = 2.0 - 2.0 * (t / float(iteration))
                for i in range(n):
                    for idx_lider, lider in enumerate((alpha, beta, delta)):
                        r1, r2 = np.random.random(dimension), np.random.random(dimension)
                        A = 2.0 * a * r1 - a
                        C = 2.0 * r2
                        D = np.abs(C * lider - pos[i])
                        if idx_lider == 0:
                            X1 = lider - A * D
                        elif idx_lider == 1:
                            X2 = lider - A * D
                        else:
                            X3 = lider - A * D
                    pos[i] = np.clip((X1 + X2 + X3) / 3.0, lb_a, ub_a)
                vals = np.array([function(x) for x in pos])
                ordem = np.argsort(vals)
                alpha, beta, delta = pos[ordem[0]].copy(), pos[ordem[1]].copy(), pos[ordem[2]].copy()
            return alpha

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG_SIZE = 224
PASTA_SAIDA = "resultados_meta3"
os.makedirs(PASTA_SAIDA, exist_ok=True)


# ==============================================================================
# 1. CARREGAMENTO, BALANCEAMENTO E DIVISÃO DO DATASET
# ==============================================================================
print("1. A carregar 'dados_comida_224x224.npz'...")
dados = np.load("dados_comida_224x224.npz")
X = dados["X"]
y = dados["y"]
CLASSES = [str(c) for c in dados["classes"]]

# Divisão estrita em 2 níveis (Anti-Data Leakage - igual à Meta 2)
X_resto, X_test, y_resto, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_resto, y_resto, test_size=0.20, random_state=SEED, stratify=y_resto
)
del X, y, X_resto, y_resto
gc.collect()

# Verificar e garantir balanceamento no conjunto de treino
classes_unicas, contagens = np.unique(y_train, return_counts=True)
if len(np.unique(contagens)) > 1:
    rng = np.random.default_rng(SEED)
    min_n = int(contagens.min())
    idx_bal = np.concatenate([rng.choice(np.where(y_train == c)[0], min_n, replace=False) for c in classes_unicas])
    rng.shuffle(idx_bal)
    X_train, y_train = X_train[idx_bal], y_train[idx_bal]
    _, contagens = np.unique(y_train, return_counts=True)

print(f"✓ Balanceamento confirmado ({contagens[0]} imgs/classe no treino)")
print(f"  • Treino: {X_train.shape} | Validação: {X_val.shape} | Teste: {X_test.shape}")

# Gráfico 1: Distribuição das classes
plt.figure(figsize=(10, 4), dpi=300)
plt.bar(CLASSES, contagens, color="#2b6cb0", edgecolor="black")
plt.xticks(rotation=30, ha="right")
plt.ylabel("Imagens de Treino")
plt.title("Distribuição e Balanceamento das Classes no Conjunto de Treino")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "grafico_distribuicao_classes.png"), dpi=300)
plt.close()


# ==============================================================================
# 2. BASE PRÉ-TREINADA (EfficientNetB0) E EXTRAÇÃO DE FEATURES
# ==============================================================================
print("\n2. A extrair características da base EfficientNetB0 (ImageNet)...")
extrator = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.GlobalAveragePooling2D(),
])
extrator.trainable = False

feat_train = extrator.predict(X_train, batch_size=128, verbose=1)
feat_val   = extrator.predict(X_val, batch_size=128, verbose=1)


# ==============================================================================
# 3. OTIMIZAÇÃO DAS CAMADAS DE TOPO (PSO vs. GWO vs. RANDOM SEARCH)
# ==============================================================================
print("\n3. A otimizar hiperparâmetros das camadas densas de topo...")
BATCH_OPCOES = [32, 64, 128]
ATIV_OPCOES  = ["relu", "gelu"]

# Ordem: [unidades_densas, dropout, learning_rate, idx_batch_size, idx_ativacao]
LIMITES_INF = [64,  0.10, 0.0001, 0.0,  0.0]
LIMITES_SUP = [512, 0.50, 0.0050, 2.99, 1.99]

NUM_INDIVIDUOS = 10
NUM_ITERACOES  = 10

registos_otim = []
metodo_atual = ""
contador_eval = 0
melhor_erro = 1.0

def construir_topo(unidades, dropout, ativacao):
    return models.Sequential([
        layers.Input(shape=(feat_train.shape[1],)),
        layers.Dense(unidades, activation=ativacao),
        layers.Dropout(dropout),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])

def funcao_objetivo(pos):
    global contador_eval, melhor_erro
    contador_eval += 1
    t0 = time.time()

    unidades = int(np.clip(round(float(pos[0])), 64, 512))
    dropout  = float(np.clip(pos[1], 0.10, 0.50))
    lr       = float(np.clip(pos[2], 0.0001, 0.0050))
    bs       = BATCH_OPCOES[int(np.clip(int(pos[3]), 0, 2))]
    ativ     = ATIV_OPCOES[int(np.clip(int(pos[4]), 0, 1))]

    topo = construir_topo(unidades, dropout, ativ)
    topo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=False,
    )
    topo.fit(feat_train, y_train, epochs=8, batch_size=bs, verbose=0)
    val_loss, val_acc = topo.evaluate(feat_val, y_val, batch_size=256, verbose=0)

    erro = 1.0 - float(val_acc)
    dur = time.time() - t0
    if erro < melhor_erro:
        melhor_erro = erro
        tag = "⭐ NOVO MELHOR"
    else:
        tag = ""

    registos_otim.append({
        "Metodo": metodo_atual,
        "Avaliacao": contador_eval,
        "Unidades_Densas": unidades,
        "Dropout": round(dropout, 4),
        "Learning_Rate": round(lr, 6),
        "Batch_Size": bs,
        "Ativacao": ativ,
        "Val_Accuracy": round(float(val_acc), 4),
        "Val_Loss": round(float(val_loss), 4),
        "Erro_Objetivo": round(erro, 4),
        "Melhor_Erro_Acumulado": round(melhor_erro, 4),
        "Tempo_s": round(dur, 2),
    })

    print(f"  [{metodo_atual} #{contador_eval:03d}] Unid={unidades:3d} | Drop={dropout:.2f} | LR={lr:.5f} | BS={bs:3d} | Act={ativ:<4s} -> Val Acc: {val_acc*100:.2f}% {tag}")

    del topo
    tf.keras.backend.clear_session()
    return erro

# 3.1. PSO
print("\n--- PSO ---")
metodo_atual, contador_eval, melhor_erro = "PSO", 0, 1.0
t0_pso = time.time()
pso(n=NUM_INDIVIDUOS, function=funcao_objetivo, lb=LIMITES_INF, ub=LIMITES_SUP, dimension=5, iteration=NUM_ITERACOES, w=0.5, c1=1, c2=1)
tempo_pso = time.time() - t0_pso
n_evals = contador_eval

# 3.2. GWO
print("\n--- GWO ---")
metodo_atual, contador_eval, melhor_erro = "GWO", 0, 1.0
t0_gwo = time.time()
gwo(n=NUM_INDIVIDUOS, function=funcao_objetivo, lb=LIMITES_INF, ub=LIMITES_SUP, dimension=5, iteration=NUM_ITERACOES)
tempo_gwo = time.time() - t0_gwo

# 3.3. Random Search (mesmo número de avaliações)
print("\n--- Random Search ---")
metodo_atual, contador_eval, melhor_erro = "RandomSearch", 0, 1.0
rng = np.random.default_rng(SEED)
t0_rs = time.time()
for _ in range(n_evals):
    funcao_objetivo(rng.uniform(LIMITES_INF, LIMITES_SUP))
tempo_rs = time.time() - t0_rs

df_otim = pd.DataFrame(registos_otim)
tempos = {"PSO": tempo_pso, "GWO": tempo_gwo, "RandomSearch": tempo_rs}

resumo_metodos = []
for m in ["PSO", "GWO", "RandomSearch"]:
    sub = df_otim[df_otim["Metodo"] == m]
    best = sub.loc[sub["Val_Accuracy"].idxmax()]
    resumo_metodos.append({
        "Metodo": m,
        "Avaliacoes": len(sub),
        "Melhor_Val_Accuracy": best["Val_Accuracy"],
        "Unidades_Densas": int(best["Unidades_Densas"]),
        "Dropout": float(best["Dropout"]),
        "Learning_Rate": float(best["Learning_Rate"]),
        "Batch_Size": int(best["Batch_Size"]),
        "Ativacao": best["Ativacao"],
        "Tempo_Total_s": round(tempos[m], 2),
    })
df_resumo_metodos = pd.DataFrame(resumo_metodos)

vencedor = df_otim.loc[df_otim["Val_Accuracy"].idxmax()]
BEST_UNID = int(vencedor["Unidades_Densas"])
BEST_DROP = float(vencedor["Dropout"])
BEST_LR   = float(vencedor["Learning_Rate"])
BEST_BS   = int(vencedor["Batch_Size"])
BEST_ATIV = str(vencedor["Ativacao"])
BEST_MET  = str(vencedor["Metodo"])
print(f"\n🏆 Melhor Topo ({BEST_MET}): Unid={BEST_UNID}, Drop={BEST_DROP:.2f}, LR={BEST_LR:.5f}, BS={BEST_BS}, Ativ={BEST_ATIV}")


# ==============================================================================
# 4. IMPACTO DO TAMANHO DO CONJUNTO DE TREINO (25%, 50%, 75%, 100%)
# ==============================================================================
print("\n4. A testar impacto da dimensão do treino (25%, 50%, 75%, 100%)...")
registos_tam = []
for frac in [0.25, 0.50, 0.75, 1.00]:
    if frac < 1.0:
        f_sub, _, y_sub, _ = train_test_split(feat_train, y_train, train_size=frac, random_state=SEED, stratify=y_train)
    else:
        f_sub, y_sub = feat_train, y_train

    t0 = time.time()
    topo = construir_topo(BEST_UNID, BEST_DROP, BEST_ATIV)
    topo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=BEST_LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    es = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    topo.fit(f_sub, y_sub, validation_data=(feat_val, y_val), epochs=15, batch_size=BEST_BS, callbacks=[es], verbose=0)
    dur = time.time() - t0

    pred_v = np.argmax(topo.predict(feat_val, batch_size=256, verbose=0), axis=1)
    acc_v  = accuracy_score(y_val, pred_v)
    f1_v   = f1_score(y_val, pred_v, average="macro", zero_division=0)

    registos_tam.append({
        "Percentagem_Treino": f"{int(frac*100)}%",
        "Fracao": frac,
        "Imagens_Treino": len(y_sub),
        "Val_Accuracy": round(acc_v, 4),
        "Val_F1_Score": round(f1_v, 4),
        "Tempo_Treino_s": round(dur, 2),
    })
    print(f"  • {int(frac*100):3d}% ({len(y_sub):4d} imgs) -> Val Acc: {acc_v*100:.2f}% | Val F1: {f1_v*100:.2f}%")
    del topo
    tf.keras.backend.clear_session()

df_tamanho = pd.DataFrame(registos_tam)
del feat_train, feat_val, extrator
gc.collect()


# ==============================================================================
# 5. TREINO DO MODELO COMPLETO + FINE-TUNING CONTROLADO
# ==============================================================================
print("\n5. A treinar modelo completo (EfficientNetB0 + Topo Otimizado)...")
aumento_dados = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
], name="data_augmentation")

base_effnet = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_effnet.trainable = False

entradas = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="imagem_rgb")
x = aumento_dados(entradas)
x = base_effnet(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(BEST_UNID, activation=BEST_ATIV)(x)
x = layers.Dropout(BEST_DROP)(x)
saidas = layers.Dense(len(CLASSES), activation="softmax")(x)
modelo_final = models.Model(inputs=entradas, outputs=saidas)

# Fase A: Base congelada
modelo_final.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=BEST_LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
modelo_final.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=12, batch_size=BEST_BS,
    callbacks=[callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)],
    verbose=1,
)
_, val_acc_cong = modelo_final.evaluate(X_val, y_val, batch_size=128, verbose=0)
pesos_backup = modelo_final.get_weights()

# Fase B: Fine-tuning controlado das últimas 20 camadas (BatchNorm congelada)
print("\nFine-tuning controlado das últimas 20 camadas (LR = 1e-5)...")
base_effnet.trainable = True
for camada in base_effnet.layers[:-20]:
    camada.trainable = False
for camada in base_effnet.layers[-20:]:
    if isinstance(camada, layers.BatchNormalization):
        camada.trainable = False
    else:
        camada.trainable = True

modelo_final.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
modelo_final.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=8, batch_size=BEST_BS,
    callbacks=[callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)],
    verbose=1,
)
_, val_acc_ft = modelo_final.evaluate(X_val, y_val, batch_size=128, verbose=0)
if val_acc_ft < val_acc_cong:
    modelo_final.set_weights(pesos_backup)


# ==============================================================================
# 6. AVALIAÇÃO FINAL NO TESTE INDEPENDENTE (2.400 IMAGENS)
# ==============================================================================
print("\n6. Avaliação final no conjunto de teste independente...")
_ = modelo_final.predict(X_test[:1], verbose=0)
t0_lat = time.time()
for i in range(30):
    _ = modelo_final.predict(X_test[i:i+1], verbose=0)
latencia_ms = ((time.time() - t0_lat) / 30.0) * 1000.0

y_proba = modelo_final.predict(X_test, batch_size=128, verbose=0)
y_pred  = np.argmax(y_proba, axis=1)

# Normalizar em float64 para evitar erro de precisão no roc_auc_score do scikit-learn recente
y_proba_64 = y_proba.astype(np.float64)
y_proba_64 = y_proba_64 / y_proba_64.sum(axis=1, keepdims=True)

acc_t  = accuracy_score(y_test, y_pred)
prec_t = precision_score(y_test, y_pred, average="macro", zero_division=0)
rec_t  = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1_t   = f1_score(y_test, y_pred, average="macro", zero_division=0)
auc_t  = roc_auc_score(y_test, y_proba_64, multi_class="ovr")
cm_t   = confusion_matrix(y_test, y_pred)

esp_lista = []
for i in range(len(CLASSES)):
    tn = np.sum(np.delete(np.delete(cm_t, i, axis=0), i, axis=1))
    fp = np.sum(cm_t[:, i]) - cm_t[i, i]
    esp_lista.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
esp_t = float(np.mean(esp_lista))

print(f"  • Accuracy:       {acc_t*100:.2f}%")
print(f"  • Precision:      {prec_t*100:.2f}%")
print(f"  • Recall:         {rec_t*100:.2f}%")
print(f"  • Especificidade: {esp_t*100:.2f}%")
print(f"  • F1-Score:       {f1_t*100:.2f}%")
print(f"  • AUC:            {auc_t*100:.2f}%")
print(f"  • Latência:       {latencia_ms:.1f} ms/img")


# ==============================================================================
# 7. EXPORTAÇÃO DE GRÁFICOS, EXCEL (.xlsx) E PERSISTÊNCIA DO MODELO
# ==============================================================================
print("\n7. A exportar gráficos, Excel e modelo final...")

# Gráfico 2: Impacto do tamanho de treino
plt.figure(figsize=(8, 4.8), dpi=300)
pcts = [int(f * 100) for f in df_tamanho["Fracao"]]
plt.plot(pcts, df_tamanho["Val_Accuracy"] * 100, marker="o", lw=2.2, label="Val Accuracy (%)")
plt.plot(pcts, df_tamanho["Val_F1_Score"] * 100, marker="s", lw=2.0, ls="--", label="Val F1-Score (%)")
plt.xticks(pcts, [f"{p}%" for p in pcts])
plt.xlabel("Percentagem do Conjunto de Treino")
plt.ylabel("Desempenho (%)")
plt.title("Impacto do Tamanho do Conjunto de Treino")
plt.grid(True, ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "grafico_impacto_tamanho_treino.png"), dpi=300)
plt.close()

# Gráfico 3: Convergência e Sensibilidade aos Hiperparâmetros
fig, ax = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
for m, cor in [("PSO", "#1f77b4"), ("GWO", "#d62728"), ("RandomSearch", "#2ca02c")]:
    sub = df_otim[df_otim["Metodo"] == m]
    ax[0, 0].step(sub["Avaliacao"], (1.0 - sub["Melhor_Erro_Acumulado"]) * 100, where="post", lw=2, color=cor, label=m)
ax[0, 0].set_title("Convergência (Melhor Val Accuracy %)")
ax[0, 0].legend()
ax[0, 0].grid(True, ls="--", alpha=0.5)

ax[0, 1].scatter(df_otim["Learning_Rate"], df_otim["Val_Accuracy"] * 100, alpha=0.7)
ax[0, 1].set_title("Sensibilidade ao Learning Rate")
ax[0, 1].set_xlabel("Learning Rate")
ax[0, 1].set_ylabel("Val Accuracy (%)")

ax[1, 0].scatter(df_otim["Dropout"], df_otim["Val_Accuracy"] * 100, color="#8c564b", alpha=0.7)
ax[1, 0].set_title("Sensibilidade ao Dropout")
ax[1, 0].set_xlabel("Dropout")
ax[1, 0].set_ylabel("Val Accuracy (%)")

(df_otim.groupby(["Batch_Size", "Ativacao"])["Val_Accuracy"].mean().unstack(fill_value=0) * 100).plot(kind="bar", ax=ax[1, 1], rot=0)
ax[1, 1].set_title("Média de Val Accuracy (Batch Size vs Ativação)")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "grafico_sensibilidade_e_convergencia.png"), dpi=300)
plt.close()

# Gráfico 4: Matriz de Confusão
fig, ax_cm = plt.subplots(figsize=(9, 7.5), dpi=300)
im = ax_cm.imshow(cm_t, cmap="Blues")
plt.colorbar(im, ax=ax_cm, fraction=0.046)
ax_cm.set_xticks(range(len(CLASSES)))
ax_cm.set_yticks(range(len(CLASSES)))
ax_cm.set_xticklabels(CLASSES, rotation=35, ha="right")
ax_cm.set_yticklabels(CLASSES)
ax_cm.set_xlabel("Previsto")
ax_cm.set_ylabel("Real")
ax_cm.set_title(f"Matriz de Confusão no Teste Independente (Acc: {acc_t*100:.2f}%)")
limiar = cm_t.max() / 2.0
for i in range(cm_t.shape[0]):
    for j in range(cm_t.shape[1]):
        ax_cm.text(j, i, str(cm_t[i, j]), ha="center", va="center", fontsize=8, color="white" if cm_t[i, j] > limiar else "black")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "grafico_matriz_confusao_teste.png"), dpi=300)
plt.close()

# Excel (.xlsx)
rel_cls = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
df_por_classe = pd.DataFrame([
    {"Classe": c, "Precision": round(rel_cls[c]["precision"], 4), "Recall": round(rel_cls[c]["recall"], 4), "F1_Score": round(rel_cls[c]["f1-score"], 4)}
    for c in CLASSES
])
df_final = pd.DataFrame([{
    "Modelo": "EfficientNetB0 (224x224)", "Metodo_Vencedor": BEST_MET,
    "Unidades": BEST_UNID, "Dropout": BEST_DROP, "LR": BEST_LR, "Batch_Size": BEST_BS, "Ativacao": BEST_ATIV,
    "Val_Acc_Congelado": round(float(val_acc_cong), 4), "Val_Acc_FineTuning": round(float(val_acc_ft), 4),
    "Test_Accuracy": round(float(acc_t), 4), "Test_Precision": round(float(prec_t), 4),
    "Test_Recall": round(float(rec_t), 4), "Test_Especificidade": round(float(esp_t), 4),
    "Test_F1_Score": round(float(f1_t), 4), "Test_AUC": round(float(auc_t), 4),
    "Latencia_ms": round(float(latencia_ms), 2), "Parametros": int(modelo_final.count_params()),
}])

with pd.ExcelWriter(os.path.join(PASTA_SAIDA, "resultados_meta3.xlsx"), engine="openpyxl") as writer:
    df_otim.to_excel(writer, sheet_name="Historico_Otimizacao", index=False)
    df_resumo_metodos.to_excel(writer, sheet_name="Comparacao_Metodos", index=False)
    df_tamanho.to_excel(writer, sheet_name="Impacto_Tamanho_Treino", index=False)
    df_final.to_excel(writer, sheet_name="Teste_Metricas_Globais", index=False)
    df_por_classe.to_excel(writer, sheet_name="Teste_Por_Classe", index=False)
    pd.DataFrame(cm_t, index=CLASSES, columns=CLASSES).to_excel(writer, sheet_name="Matriz_Confusao_Teste")

# Guardar Modelo e Classes
modelo_final.save(os.path.join(PASTA_SAIDA, "modelo_comida_meta3.keras"))
with open(os.path.join(PASTA_SAIDA, "classes.json"), "w", encoding="utf-8") as f:
    json.dump({
        "img_size": IMG_SIZE,
        "classes": CLASSES,
        "nomes_legiveis": {
            "caesar_salad": "Salada Caesar", "chocolate_cake": "Bolo de Chocolate",
            "french_fries": "Batatas Fritas", "hamburger": "Hambúrguer",
            "ice_cream": "Gelado", "lasagna": "Lasanha",
            "omelette": "Omelete", "pizza": "Pizza",
            "risotto": "Risoto", "spaghetti_carbonara": "Esparguete à Carbonara",
            "steak": "Bife (Steak)", "sushi": "Sushi",
        },
    }, f, ensure_ascii=False, indent=2)

nome_zip = "resultados_meta3_colab.zip"
with zipfile.ZipFile(nome_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for fich in os.listdir(PASTA_SAIDA):
        zf.write(os.path.join(PASTA_SAIDA, fich), arcname=fich)

print(f"\n✓ Tudo concluído e empacotado em '{nome_zip}'!")
try:
    from google.colab import files
    files.download(nome_zip)
except ImportError:
    pass

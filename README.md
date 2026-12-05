# Classificador de Imagens de Comida — IC 2026/2027 (Fase III)

Aplicação web em tempo real para classificação de 12 categorias gastronómicas do dataset **Food-101**, desenvolvida no âmbito da Fase III (*Transferência de Aprendizagem e Deployment*) da Unidade Curricular de **Inteligência Computacional** (ISEC — IPC).

## Link Público da Aplicação Web
> 🔗 **Acesso Aberto:** *(Inserir aqui o link após publicar no Streamlit Community Cloud)*

## Desempenho no Conjunto de Teste Independente (2.400 imagens)
- **Arquitetura Base:** `EfficientNetB0` pré-treinada na ImageNet (`224×224×3`) + Fine-Tuning Controlado
- **Topo Otimizado (Vencedor PSO #075):** `419` unidades densas (`GELU`), `Dropout = 0.19`, `LR = 0.00060`, `Batch Size = 128`
- **Accuracy:** `89.71%` | **Macro F1-Score:** `89.70%` | **Especificidade:** `99.06%` | **ROC-AUC (OvR):** `99.38%`

## Classes Suportadas (12 Categorias)
`caesar_salad`, `chocolate_cake`, `french_fries`, `hamburger`, `ice_cream`, `lasagna`, `omelette`, `pizza`, `risotto`, `spaghetti_carbonara`, `steak`, `sushi`.

## Execução Local
```bash
pip install -r requirements.txt
streamlit run app.py
```

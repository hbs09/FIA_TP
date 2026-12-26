# Tarefas do David · TP1 FIA

> Plano geral do grupo: `PLANO_TAREFAS.md` na raiz. Lista do que se pode usar: secção 8 deste ficheiro (igual ao `CLAUDE.md` §3).
> **Começa pelas tarefas 1 a 4**: não dependem de ninguém. As tarefas 5 a 7 esperam pela `criar_preparacao()` do Henrique (6.1).
> **As tuas funções da 6.2 são usadas por todos**: põe-nas no GitHub assim que passarem o teste do Anexo A.

| # | Tarefa | Secção no notebook | Depende de | Tempo estimado |
|---|---|---|---|---|
| 1 | Figura 2: pedidos por equipamento | 5.2 | nada | 45 min |
| 2 | Figura 5: % de urgentes por categoria, com `n` | 5.5 | nada | 45 min |
| 3 | Funções de avaliação + teste do Anexo A | 6.2 | nada | 45 min |
| 4 | Regra curta do grupo + ordem de preferência | 6.3 | nada (o grupo aprova) | 30 min |
| 5 | As 3 referências na validação | 6.4 | 3, 4 e 6.1 | 30 min |
| 6 | Duas configurações Random Forest | 7.1 (RF) | 6.1 | 45 min |
| 7 | Tabela de experiências, 5 limiares, escolha com desempates | 7.2 | todas as configurações | 1 h 30 |

---

## 0. Antes de começar (obrigatório)

1. Cria o teu rascunho: copia o `TP1_Triagem_Manutencao.ipynb` da raiz para `grupo/David/TP1_David.ipynb`.
2. **Caminhos:** na célula da 3.1, troca `"dados/"` por `"../../dados/"` (5 sítios: o `Path(...)` e os 4 `pd.read_csv(...)`).
3. **Kernel:** `.venv` (Python 3.14.3) do projeto, no canto superior direito do VS Code.
4. Faz **Restart & Run All** para teres as variáveis (`treino`, `X_treino`, `y_val`, `NUMERICAS`…). Escreve as tuas células **no fim**.
5. No fim, o Henrique leva para o principal **só as tuas células novas**. Não alteres as secções 1–4.
6. **Restart & Run All** no fim de cada tarefa, depois commit/push.

---

## 1. Figura 2 · Pedidos por equipamento (5.2)

📄 Enunciado §5: *"pedidos por equipamento ou contexto, distinguindo contagens e proporções"*; *"Cada figura deve ter título, eixos, unidades e legenda quando necessária"*; barras a começar em 0; indicar o denominador.

**Requisitos:** dois painéis na mesma figura — à esquerda **contagens** (número de pedidos), à direita **proporções** (% do total de 1800). Título, eixos com unidades, `n` total no título, denominador indicado.

**Markdown antes do código** (adapta):
```markdown
### 5.2 · Figura 2 · Pedidos por equipamento

**Pergunta:** que tipos de equipamento aparecem mais nos pedidos, em número e em proporção?

**Porquê este gráfico:** barras, porque comparam quantidades entre categorias sem ordem natural. Mostramos contagens e proporções em painéis separados para não confundir as duas escalas.
```

**Código:**
```python
contagens = treino["equipamento"].value_counts()          # já vem do maior para o menor
proporcoes = contagens / len(treino) * 100                # denominador: os 1800 pedidos do treino
categorias = contagens.index.tolist()

fig, eixos = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

eixos[0].bar(categorias, contagens.tolist())
eixos[0].set_title(f"Figura 2a · Número de pedidos por equipamento (n = {len(treino)})")
eixos[0].set_xlabel("Equipamento")
eixos[0].set_ylabel("Número de pedidos")
eixos[0].set_ylim(0, 650)

eixos[1].bar(categorias, proporcoes.tolist())
eixos[1].set_title("Figura 2b · Proporção de pedidos por equipamento")
eixos[1].set_xlabel("Equipamento")
eixos[1].set_ylabel("% dos 1800 pedidos do treino")
eixos[1].set_ylim(0, 40)

for i in range(len(categorias)):
    eixos[0].text(i, contagens.tolist()[i] + 10, str(contagens.tolist()[i]))
    eixos[1].text(i, proporcoes.tolist()[i] + 0.6, f"{proporcoes.tolist()[i]:.1f}%")

plt.show()

assert contagens.sum() == len(treino)     # equipamento não tem omissões
```

**Valores esperados** (verificados no treino): computador 561 (31,2%), rede 415 (23,1%), climatização 328 (18,2%), projetor 327 (18,2%), elétrico 169 (9,4%).

**Interpretação (markdown):** o que é mais e menos frequente, com números; nota que o `equipamento` não tem omissões (n = 1800, 0 omitidos).
**Limitação:** sugestão — mostra só frequência, não urgência; poucos pedidos de `eletrico` (169) tornam as conclusões sobre essa categoria menos estáveis.

---

## 2. Figura 5 · % de urgentes por categoria (5.5)

📄 Enunciado §5: *"percentagem de pedidos urgentes por categoria… indicando o número total de cada categoria"*.

**Requisitos:** um painel por atributo categórico (6), barras com a **% de urgentes**, eixo de 0 a 100, o `n` de cada categoria escrito na barra, e a referência geral (24,6%) no título. O `groupby` ignora os NaN: indica quantos ficaram de fora (só `alternativa_disponivel`, 73).

**Markdown antes do código** (adapta):
```markdown
### 5.5 · Figura 5 · Percentagem de pedidos urgentes por categoria

**Pergunta:** em que categorias de cada atributo a percentagem de urgentes é maior ou menor do que no total (24,6%)?

**Porquê este gráfico:** barras com a percentagem de urgentes permitem comparar categorias com tamanhos diferentes; o `n` em cada barra mostra quantos pedidos sustentam cada percentagem.
```

**Código:**
```python
posicoes = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
taxa_geral = y_treino.mean() * 100

fig, eixos = plt.subplots(2, 3, figsize=(13, 7), sharey=True, layout="constrained")

for i in range(len(CATEGORICAS)):
    coluna = CATEGORICAS[i]
    ax = eixos[posicoes[i][0], posicoes[i][1]]

    taxa = treino.groupby(coluna)[ALVO].mean() * 100     # % de urgentes em cada categoria
    n = treino.groupby(coluna).size()                     # número de pedidos em cada categoria
    n_omitidos = treino[coluna].isna().sum()
    categorias = taxa.index.tolist()

    ax.bar(categorias, taxa.tolist())
    for j in range(len(categorias)):
        ax.text(j, taxa.tolist()[j] + 2, f"n = {n.tolist()[j]}")

    ax.set_title(f"{coluna} ({n_omitidos} omitidos)")
    ax.set_xlabel("Categoria")
    ax.set_ylabel("% de pedidos urgentes")
    ax.set_ylim(0, 100)

fig.suptitle(f"Figura 5 · Percentagem de urgentes por categoria (treino; total: {taxa_geral:.1f}%)")
plt.show()
```

⚠️ `fig.suptitle` não está confirmado nas fichas. Se não quiseres arriscar, tira essa linha e põe o título geral numa célula markdown por cima da figura.

**Valores esperados** (% urgentes; n): `sinal_seguranca` sim 46,2% (158), nao 22,5% (1642) · `interrupcao_total` sim 36,7% (783), nao 15,2% (1017) · `alternativa_disponivel` nao 32,9% (793), sim 17,6% (934), 73 omitidos · `equipamento` elétrico 29,0% … climatização 20,4% · `contexto` espaço comum 27,9% … serviços 21,7% · `periodo` letivo 24,1%, não letivo 25,8%.

**Interpretação:** quais os atributos com maior diferença entre categorias (os três sim/nao de cima) e quais quase não mudam (`periodo`). Chama a atenção para `sinal_seguranca = sim`: a percentagem é alta mas só há 158 pedidos.
**Limitação obrigatória a referir:** **uma relação preditiva não é causal** (Aula 7); e cada painel olha para um atributo de cada vez, sem ver combinações.

---

## 3. Funções de avaliação + teste do Anexo A (6.2)

📄 Enunciado §6/§8 e Anexo A: matriz de confusão, accuracy, precision, recall, F1, **taxa de sinalização** e **custo médio = (4·FN + FP)/N**; a taxa e o custo **implementados à mão**.

**Assinaturas fixas** (o Eduardo e o Henrique programam contra elas — não mudes nomes nem argumentos):

```python
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def prever_com_limiar(prob, limiar):
    # Urgente (1) quando a probabilidade é maior ou igual ao limiar (enunciado §7). Como na P12.
    return (prob >= limiar).astype(int)

def taxa_sinalizacao(y_prev):
    # Proporção de pedidos sinalizados como urgentes: carga de trabalho gerada
    y_prev = np.array(y_prev)
    return (y_prev == 1).sum() / len(y_prev)

def custo_medio(y_real, y_prev):
    # (4·FN + 1·FP) / N
    matriz = confusion_matrix(y_real, y_prev, labels=[0, 1])   # [[TN, FP], [FN, TP]]
    fp = matriz[0, 1]
    fn = matriz[1, 0]
    return (CUSTO_FN * fn + CUSTO_FP * fp) / len(y_real)

def metricas(y_real, y_prev):
    matriz = confusion_matrix(y_real, y_prev, labels=[0, 1])
    return {
        "tn": matriz[0, 0], "fp": matriz[0, 1], "fn": matriz[1, 0], "tp": matriz[1, 1],
        "accuracy": accuracy_score(y_real, y_prev),
        "precision": precision_score(y_real, y_prev, zero_division=0),
        "recall": recall_score(y_real, y_prev, zero_division=0),
        "f1": f1_score(y_real, y_prev, zero_division=0),
        "taxa": taxa_sinalizacao(y_prev),
        "custo": custo_medio(y_real, y_prev),
    }
```

**Teste com o Anexo A** (TN = 60, FP = 15, FN = 5, TP = 20; N = 100):
```python
y_real_a = []
y_prev_a = []
for i in range(60):          # TN: não urgente, previsto não urgente
    y_real_a.append(0)
    y_prev_a.append(0)
for i in range(15):          # FP: não urgente, previsto urgente
    y_real_a.append(0)
    y_prev_a.append(1)
for i in range(5):           # FN: urgente, previsto não urgente
    y_real_a.append(1)
    y_prev_a.append(0)
for i in range(20):          # TP: urgente, previsto urgente
    y_real_a.append(1)
    y_prev_a.append(1)

m = metricas(y_real_a, y_prev_a)
print(m)
assert m["tn"] == 60 and m["fp"] == 15 and m["fn"] == 5 and m["tp"] == 20
assert round(m["accuracy"], 3) == 0.800
assert round(m["precision"], 3) == 0.571
assert round(m["recall"], 3) == 0.800
assert round(m["f1"], 3) == 0.667
assert round(m["taxa"], 3) == 0.350
assert round(m["custo"], 3) == 0.350
print("As funções reproduzem os valores do Anexo A.")
```

**Markdown a escrever:** o que cada métrica mede neste problema; porque o custo pesa 4 vezes um FN (deixar passar uma urgência é pior do que um alarme a mais); que `zero_division=0` se usa quando não há previstos urgentes (assinalar quando acontecer).

---

## 4. Regra curta do grupo + ordem de preferência (6.3)

📄 Enunciado §6: a terceira referência é uma regra curta do grupo, **escrita antes de ver a validação**, com o tratamento das omissões definido. Enunciado §7: *"registem previamente uma ordem de preferência entre as configurações"*.

**4.1 A regra.** Escolhe-a **só com o treino** (a tua Figura 5 é a evidência). Requisitos:
- 1 ou 2 condições, usando atributos com diferença clara na Figura 5;
- dizer **o que acontece quando o atributo está em falta** (só a `alternativa_disponivel` tem NaN entre as categóricas; uma comparação `== "nao"` dá `False` num NaN, ou seja, conta como "não urgente" — tem de ficar escrito);
- escrita em markdown **numa célula antes de qualquer célula que use a validação**, e aprovada pelo grupo.

Formato do código (exemplo de estrutura, a condição é tua):
```python
def regra_do_grupo(X):
    # Urgente se <condição 1> ou <condição 2>. Omissões em <atributo>: <decisão>.
    urgente = (X["atributo_a"] == "sim") | ((X["atributo_b"] == "sim") & (X["atributo_c"] == "nao"))
    return urgente.astype(int)
```

**4.2 A ordem de preferência** (markdown, antes de treinar). Proposta do plano, a confirmar com o grupo:

| Família | 1.ª (mais simples) | 2.ª | Critério |
|---|---|---|---|
| Árvore | A1 (menor `max_depth`) | A2 | menor profundidade |
| Random Forest | R1 (menos árvores) | R2 | menos árvores |
| MLP | M1 `(8,)` | M2 `(16,)` | menos unidades |

E entre famílias: árvore > RF > MLP (enunciado §7).

---

## 5. As 3 referências na validação (6.4) — depois da 6.1

📄 Enunciado §6: avaliadas na validação, **sem limiares**; não contam para as 6–9 configurações.

```python
from sklearn.dummy import DummyClassifier

# 1. Classe maioritária do treino
ref_maioria = Pipeline([
    ("preparacao", criar_preparacao(padronizar=False)),
    ("modelo", DummyClassifier(strategy="most_frequent")),
])
ref_maioria.fit(X_treino, y_treino)
prev_maioria = ref_maioria.predict(X_val)        # aqui o predict é aceitável: o Dummy não tem probabilidades úteis

# 2. Todos urgentes
prev_todos = np.ones(len(y_val), dtype=int)

# 3. Regra do grupo (definida na 6.3, antes de ver a validação)
prev_regra = regra_do_grupo(X_val)

tabela_referencias = pd.DataFrame([
    metricas(y_val, prev_maioria),
    metricas(y_val, prev_todos),
    metricas(y_val, prev_regra),
], index=["Classe maioritária", "Todos urgentes", "Regra do grupo"])
tabela_referencias
```

⚠️ `np.ones(..., dtype=int)`: confirma na P4. Alternativa sem ela: `prever_com_limiar(np.array(y_val) * 0 + 1, 0.5)` não é legível — se não estiver na P4, pergunta.
**Esperado:** todos urgentes tem custo 0,755 (só FP: 453/600). Classe maioritária tem custo ≈ 0,98 (só FN: 4·147/600) e precision com `zero_division` — **assinalar**.

---

## 6. Duas configurações Random Forest (7.1) — depois da 6.1

📄 Aula 8 e P10: bagging, `max_features="sqrt"`, a floresta faz a **média das probabilidades**; não precisa de escala.

| ID | `n_estimators` | `min_samples_leaf` | Outros |
|---|---|---|---|
| **R1** | 100 | 10 | `max_features="sqrt"`, `random_state=SEED` |
| **R2** | 150 | 5 | iguais (é a configuração da P12) |

```python
from sklearn.ensemble import RandomForestClassifier

rf_r1 = Pipeline([
    ("preparacao", criar_preparacao(padronizar=False)),
    ("modelo", RandomForestClassifier(n_estimators=100, min_samples_leaf=10,
                                      max_features="sqrt", random_state=SEED)),
])
rf_r1.fit(X_treino, y_treino)

coluna_1 = list(rf_r1.classes_).index(1)
assert rf_r1.classes_[coluna_1] == 1
prob_treino_r1 = rf_r1.predict_proba(X_treino)[:, coluna_1]
prob_val_r1 = rf_r1.predict_proba(X_val)[:, coluna_1]

print("Treino a 0,5:", metricas(y_treino, prever_com_limiar(prob_treino_r1, 0.5)))
print("Validação a 0,5:", metricas(y_val, prever_com_limiar(prob_val_r1, 0.5)))
```
Repete para R2. **Markdown:** treino vs validação a 0,5 (sobreajustamento? Aula 7); o que `min_samples_leaf` controla.

---

## 7. Tabela de experiências, limiares e escolha (7.2) — quando houver as 6 configurações

📄 Enunciado §7: comparar treino e validação a 0,50; tabela com ID, família, hiperparâmetros, atributos, preparação, semente, limiar, métricas e avisos; **5 limiares sobre as mesmas probabilidades, sem voltar a treinar**; escolher o par (configuração, limiar) com **menor custo médio na validação entre todos**; desempates por ordem, **com valores não arredondados**.

**7.1 Juntar as probabilidades de validação** (vêm das secções dos três):
```python
prob_val = {"A1": prob_val_a1, "A2": prob_val_a2,
            "R1": prob_val_r1, "R2": prob_val_r2,
            "M1": prob_val_m1, "M2": prob_val_m2}
familia = {"A1": "Árvore", "A2": "Árvore", "R1": "Random Forest", "R2": "Random Forest", "M1": "MLP", "M2": "MLP"}
ordem_familia = {"Árvore": 1, "Random Forest": 2, "MLP": 3}
ordem_complexidade = {"A1": 1, "A2": 2, "R1": 1, "R2": 2, "M1": 1, "M2": 2}
```

**7.2 Todas as combinações:**
```python
linhas = []
for id_config, prob in prob_val.items():
    for limiar in LIMIARES:
        m = metricas(y_val, prever_com_limiar(prob, limiar))
        m["id"] = id_config
        m["familia"] = familia[id_config]
        m["limiar"] = limiar
        m["ordem_familia"] = ordem_familia[familia[id_config]]
        m["ordem_complexidade"] = ordem_complexidade[id_config]
        m["distancia_050"] = abs(limiar - 0.5)
        linhas.append(m)
resultados = pd.DataFrame(linhas)
assert len(resultados) == 6 * 5
resultados.sort_values("custo")
```

**7.3 Escolha com desempates, passo a passo** (cada passo só com `sort_values` de uma coluna e máscaras — dado na P7):
```python
melhor_custo = resultados.sort_values("custo")["custo"].tolist()[0]
candidatos = resultados[resultados["custo"] == melhor_custo]
print("Empatados no custo:", len(candidatos))

# 1. maior F1
melhor_f1 = candidatos.sort_values("f1", ascending=False)["f1"].tolist()[0]
candidatos = candidatos[candidatos["f1"] == melhor_f1]
# 2. família preferida
melhor = candidatos.sort_values("ordem_familia")["ordem_familia"].tolist()[0]
candidatos = candidatos[candidatos["ordem_familia"] == melhor]
# 3. menos complexa
melhor = candidatos.sort_values("ordem_complexidade")["ordem_complexidade"].tolist()[0]
candidatos = candidatos[candidatos["ordem_complexidade"] == melhor]
# 4. limiar mais próximo de 0,50
melhor = candidatos.sort_values("distancia_050")["distancia_050"].tolist()[0]
candidatos = candidatos[candidatos["distancia_050"] == melhor]
# 5. menor limiar
escolhido = candidatos.sort_values("limiar").head(1)
print(escolhido)
```
A comparação `==` usa os valores **não arredondados** (o enunciado exige). Só se arredonda nas tabelas para mostrar.

**Markdown obrigatório:** o par escolhido e porquê; se o vencedor **perde para uma referência simples**, apresenta-se na mesma e discute-se a limitação (enunciado); custo vs taxa de sinalização (o limiar baixo reduz FN mas aumenta a carga de trabalho). **A decisão fica registada antes de qualquer célula do teste.**

⚠️ `abs()` e `.items()`: `.items()` foi dado (P6, P11, P12); confirma `abs` na P1 — é uma função básica do Python.

---

## 8. O que se pode e não se pode usar (igual ao `CLAUDE.md` §3)

> Lista verificada a 26/12 contra as fichas P4–P12 e o enunciado. Três níveis: ✅ dado nas aulas · ⚠️ exceção justificada · ❌ não se usa.

### 8.1 Bibliotecas permitidas
Só **pandas**, **numpy**, **matplotlib** e **scikit-learn**, mais `pathlib`, `sys`, `warnings` e `inspect` da biblioteca padrão.
❌ Proibido: seaborn, plotly, statsmodels, scipy (diretamente), imbalanced-learn, xgboost, lightgbm, tensorflow/keras, pytorch.

### 8.2 Python, pandas e NumPy ✅ (P1, P2, P4, P7–P12)
- **Python:** listas, dicionários, `set`, `for`, `if`, `len`, `range`, `append`, `in` / `not in`, `assert`, f-strings (`:.1f`, `:.1%`), `%`, `round`, `.items()`, `def` / `return`.
- **Leitura e inspeção:** `pd.read_csv`, `.shape`, `.dtypes`, `.info()`, `.head()`, `.columns.tolist()`.
- **Omissões e contagens:** `.isna().sum()`, `.isna().mean()`, `.value_counts()`, `.value_counts().to_dict()`, `.duplicated()`, `.duplicated(subset=[...])`.
- **Seleção:** `df["coluna"]`, `df[lista]`, `.loc[...]`, máscaras com `<`, `>`, `==`, `!=`, `&` e `|` (cada condição entre parênteses).
- **Transformação:** `.copy()`, `.dropna(subset=[...])`, `.fillna(...)`, `.drop(columns=[...])`, `.sort_values(..., ascending=False)`, `.tolist()`, `.sum(axis=1)`, `df["nova"] = ...`.
- **Agregação:** `.groupby(...).mean()`, `.groupby(...).size()`, `pd.crosstab`, `.reindex`, `.mean()`.
- **Construção:** `pd.DataFrame({...})`, `pd.concat([a, b])` (só para **juntar linhas**).
- **NumPy:** `np.nan`, operações vetoriais, indexação 2D `matriz[0, 1]`.
- **Regra:** não usar ciclos por linha quando há uma operação vetorial.

### 8.3 Matplotlib ✅ (P8, P10–P12)
- **Figuras:** `fig, ax = plt.subplots(..., figsize=..., layout="constrained")`; vários painéis com `plt.subplots(1, 2)` / `(2, 2)` e `sharex` / `sharey`.
- **Tipos de gráfico:** `ax.bar`, `ax.barh`, `ax.hist(bins=..., edgecolor=...)`, `ax.plot` (só para sequências, como curvas de perda), `df.plot.bar` / `.barh`.
- **Texto e eixos:** `set_title`, `set_xlabel`, `set_ylabel`, `set_xticks`, `set_ylim(0, ...)`, `legend`, `ax.text` (para anotar `n`), `plt.show()`.

### 8.4 scikit-learn: só o que apareceu nas Fichas 9–12

| Módulo | Pode usar | Onde foi dado |
|---|---|---|
| `sklearn.pipeline` | `Pipeline` | P10, P11, P12 |
| `sklearn.compose` | `ColumnTransformer` (com `remainder="drop"`) | P10, P12 |
| `sklearn.impute` | `SimpleImputer(strategy="median")`, `"most_frequent"`, `"constant"` | P10, P12 |
| `sklearn.preprocessing` | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`, `StandardScaler`, `FunctionTransformer` | P10, P11, P12 |
| `sklearn.tree` | `DecisionTreeClassifier`, `export_text`, `plot_tree` | P9, P10, P12 |
| `sklearn.ensemble` | `RandomForestClassifier` | P10, P12 |
| `sklearn.neural_network` | `MLPClassifier` | P11, P12 |
| `sklearn.dummy` | `DummyClassifier(strategy="most_frequent")` | P9, P12 |
| `sklearn.metrics` | `confusion_matrix`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `log_loss` | P9, P11, P12, enunciado |
| `sklearn.base` | `clone` | P10, P11, P12 |
| `sklearn.utils.class_weight` | `compute_sample_weight("balanced", y)` (só no MLP, via `modelo__sample_weight`) | P12 |
| `sklearn.exceptions` | `ConvergenceWarning` (para **registar** avisos, não para os esconder) | P11 |

**Atributos e métodos dados:** `fit`, `predict`, `predict_proba`, `classes_`, `named_steps`, `named_transformers_`, `get_feature_names_out`, `statistics_`, `categories_`, `feature_importances_`, `get_depth`, `estimators_`, `coefs_`, `intercepts_`, `n_iter_`, `get_params`.

### 8.5 Proibido (fora da matéria ou contra o enunciado)
- ❌ `train_test_split` sobre os dados fornecidos. **A divisão já está feita e não se refaz.**
- ❌ `GridSearchCV`, `RandomizedSearchCV`, `cross_val_score`, `KFold`, qualquer validação cruzada ou otimização automática. O enunciado diz que não são exigidas, e são mais de 9 configurações.
- ❌ `OrdinalEncoder`, `LabelEncoder` ou `map` para números em categorias **sem ordem natural**.
- ❌ `KNNImputer`, `IterativeImputer`, PCA, seleção automática de atributos (`SelectKBest`, RFE, …).
- ❌ SMOTE ou reamostragem; `CalibratedClassifierCV`; `ConfusionMatrixDisplay`, `classification_report` e `roc_auc_score` como **critério** (a matéria usa matriz, precision, recall, F1 e custo).
- ❌ Modelos fora das três famílias (LogisticRegression, SVM, KNN, GradientBoosting, …).
- ❌ Calcular medianas, categorias ou escalas com validação ou teste durante a comparação.
- ❌ Usar `urgente` para preencher atributos.
- ❌ Esconder avisos com `warnings.filterwarnings("ignore")`. Os avisos do MLP **registam-se e analisam-se**.
- ❌ Decidir com `predict()`: decide-se sempre com `predict_proba` e o limiar.
- ❌ `fit` de transformadores ou modelos na validação ou no teste (exceção: ajuste final da 8.2, em treino + validação).
- ❌ Olhar para o teste antes do fim; usar `urgente` ou `id_pedido` como entradas; apagar linhas da validação ou do teste; apagar extremos ou linhas com omissões no treino; preencher NaN com zero ou `"nao"`; mudar a semente pelo resultado; alterar os CSV originais.
- ❌ Menos de 6 ou mais de 9 configurações, ou menos de 2 por família.

### 8.6 ⚠️ Exceções (não estão nas fichas ou são zona cinzenta; usam-se com justificação no notebook)

| O quê | Porque se pode usar | Onde |
|---|---|---|
| `ax.boxplot` | o enunciado exige *"caixas de bigodes"* | Figs. 3 e 4 |
| `.median()` | o enunciado exige *"a mediana dos valores observados"* | Fig. 3 |
| `pd.merge` | o `teste.csv` não traz `urgente`; os rótulos juntam-se por `id_pedido` | **só** na 8.2 |
| `class_weight="balanced"` / `compute_sample_weight` | dado na P12; **é uma configuração nova** e conta para o limite de 9; pesos só com os `y` do `fit` | só se o grupo decidir |
| `early_stopping=True` no MLP | apareceu na P11, mas separa internamente parte do treino; **por defeito `False`**, como na P12 | só se justificado |
| `SimpleImputer(strategy="constant")` | dado na P12; **não se usa**: o grupo escolheu `most_frequent` (registo 4.4) | — |
| Variáveis derivadas com `FunctionTransformer` | dado na P12, dentro do Pipeline, sem aprender estatísticas; conta como alteração de preparação | só se o grupo decidir |

### 8.7 ❌ Não foi dado nas fichas (usar a alternativa)

| Não usar | Usar em vez disso |
|---|---|
| `.describe()` | `.mean()`, `.median()`, `groupby(...).mean()` |
| `.nunique()` | `len(set(...))` |
| `.isin(...)` e `~` | máscaras com `==` e `\|` |
| `.quantile(...)` | não é preciso: a caixa de bigodes calcula os quartis |
| `.agg(...)` | `groupby(...).mean()` / `.size()` em separado |
| `.value_counts(normalize=True)` / `(dropna=False)` | `value_counts()` a dividir por `len(...)`; NaN com `isna().sum()` |
| `.min()` / `.max()` como métodos | `sort_values(...).head(...)` ou valores fixos do domínio |
| `pd.concat(..., axis=1, keys=...)` | prints separados |
| `enumerate` com desempacotamento duplo, expressões geradoras, list comprehensions complicadas | `for` simples com `append` |
| `lista1 + lista2` | escrever a lista à mão |
| `Path("pasta") / "ficheiro"` | `Path("pasta/" + ficheiro)` |
| formatação `:<14` | f-string simples |
| `iloc`, `ax.scatter`, `savefig`, `map`, `np.isclose` | não confirmados nas fichas: **perguntar antes de usar** |

**Na dúvida, pergunta-se antes de usar.** Cada um tem de saber explicar na defesa tudo o que está no seu código.

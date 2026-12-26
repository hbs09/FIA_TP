# Tarefas do Henrique · TP1 FIA

> Plano geral do grupo: `PLANO_TAREFAS.md` na raiz. Lista do que se pode usar: secção 7 deste ficheiro (igual ao `CLAUDE.md` §3).
> **Modo de trabalho:** estas tarefas fazem-se passo a passo com o Claude, que dá o código e explica; aqui fica o que tem de ser feito, onde e com que requisitos.
> **És o integrador:** trabalhas no `TP1_Triagem_Manutencao.ipynb` da raiz (caminhos `"dados/"`). A cópia em `grupo/Henrique/` é só segurança.

| # | Tarefa | Secção | Depende de | Estado |
|---|---|---|---|---|
| — | Leitura, verificações, X/y, auditoria, registo de decisões | 1–4 | — | ✅ feito |
| 1 | Figura 1: % em falta por atributo | 5.1 | nada | ⏭️ próximo |
| 2 | `criar_preparacao(padronizar)` | 6.1 | nada | **os outros esperam por isto** |
| 3 | Duas configurações de árvore de decisão | 7.1 (árvore) | 2 | — |
| 4 | Experiência controlada | 7.3 | 3 | — |
| 5 | Juntar tudo no principal + Restart & Run All | todas | todos | fim |
| 6 | Verificações finais + ZIP | entrega | 5 | fim |

---

## 1. Figura 1 · % em falta por atributo (5.1)

📄 Enunciado §5: figura de barras com a percentagem de valores em falta por atributo; título, eixos, unidades; barras a começar em 0; denominador indicado (1800 pedidos do treino).

**Requisitos:**
- os 10 atributos (incluindo os que têm 0%, para se ver que não faltam);
- eixo em % de 0 até um pouco acima do máximo (6,4%);
- o número de omissões escrito em cada barra (`ax.text`);
- markdown antes (pergunta + porquê barras) e depois (interpretação com números + 1 limitação).

**Valores esperados:** `horas_desde_deteccao` 115 (6,39%), `idade_anos` 112 (6,22%), `alternativa_disponivel` 73 (4,06%), `utilizadores_afetados` 71 (3,94%), `reincidencias_30d` 68 (3,78%); os outros 5 com 0.
**Construções:** `treino[ATRIBUTOS].isna().mean() * 100`, `sort_values`, `ax.bar` ou `ax.barh`, `ax.text`, `set_ylim(0, …)` — todas dadas (P7, P8, P12).
**Limitação a referir (sugestão):** a figura mostra quanto falta, mas não porquê nem se a falta está relacionada com a urgência.

---

## 2. `criar_preparacao(padronizar)` (6.1)

📄 Enunciado §4 e §6: transformações aprendidas **só no treino**; Pipeline (P10, P12); registo de decisões 4.4.

**Requisitos (fixados no `PLANO_TAREFAS.md` — não mudar a assinatura):**
- ramo numérico: `SimpleImputer(strategy="median")` e, só se `padronizar=True`, `StandardScaler()`;
- ramo categórico: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`;
- `ColumnTransformer` com `NUMERICAS` e `CATEGORICAS`, `remainder="drop"`;
- verificação: ajustar só com `X_treino` e confirmar com `assert` que a saída tem 1800 linhas, que não há NaN e quantas colunas saem do one-hot (`get_feature_names_out()`);
- confirmar que as medianas aprendidas (`named_transformers_["num"]…statistics_`) são as do treino (por exemplo 7,1 h em `horas_desde_deteccao`);
- markdown a explicar porque cada etapa (mediana: robusta a extremos; moda: decidido na 4.4; one-hot: categorias sem ordem natural; escala só no MLP: as árvores não precisam).

**Assim que estiver pronta:** commit + push e avisar o David e o Eduardo.

---

## 3. Duas configurações de árvore de decisão (7.1)

📄 Aula 8, P9, P10: Gini, estratégia gulosa, `max_depth`, `min_samples_leaf`; as árvores não precisam de escala; probabilidade da folha = proporção da classe.

| ID | `max_depth` | `min_samples_leaf` | Outros |
|---|---|---|---|
| **A1** | 3 | 10 | `random_state=SEED`, `criar_preparacao(padronizar=False)` |
| **A2** | 6 | 10 | iguais |

(Proposta; confirmar antes de treinar e registar a ordem de preferência: A1 antes de A2, menor profundidade.)

**Requisitos:**
- probabilidade da classe 1 com `classes_` + `assert`; guardar `prob_treino_a1`, `prob_val_a1`, `prob_treino_a2`, `prob_val_a2` (o David usa-as na 7.2);
- métricas de treino e validação a 0,50 com `metricas()` + `prever_com_limiar()` do David;
- `get_depth()` para confirmar a profundidade; `export_text` da A1 (opcional, ajuda a explicar na defesa);
- markdown: sinais de sobreajustamento (treino muito melhor do que validação?).

---

## 4. Experiência controlada (7.3)

📄 Enunciado §7: *"alteram um único fator e mantêm os restantes constantes… Expliquem o que esperavam observar, o que aconteceu na validação e o que concluíram"*. Pode usar duas configurações já previstas (não conta para o limite de 9).

**Proposta:** A1 vs A2 — **só muda `max_depth` (3 → 6)**; tudo o resto igual (atributos, preparação, `min_samples_leaf`, semente).
**Formato obrigatório:**
> Alterámos … Esperávamos … porque … Observámos … na validação. Concluímos …

Comparar com os mesmos números: custo médio, recall e F1 a 0,50 em treino e validação, e o melhor custo nos 5 limiares.

---

## 5. Juntar tudo no principal

Ordem das secções no principal:
1. Secções 1–4 (já lá estão).
2. **5.1** Fig. 1 (tua) · **5.2** Fig. 2 (David) · **5.3–5.4** Figs. 3 e 4 (Eduardo) · **5.5** Fig. 5 (David) · **5.6** Síntese (Eduardo).
3. **6.1** preparação (tua) · **6.2** funções (David) · **6.3** regra e ordem de preferência (David) · **6.4** referências (David).
4. **7.1** árvores (tua), RF (David), MLP (Eduardo — **apagar as cópias temporárias** dele) · **7.2** limiares e escolha (David) · **7.3** experiência controlada (tua).
5. **8.1** análise de erros · **8.2** ajuste final e teste (Eduardo).

**Ao colar:** só células novas; **nunca** a célula da 3.1 dos rascunhos (tem `"../../dados/"`); verificar que não há funções definidas duas vezes; no fim **Restart & Run All**.

---

## 6. Verificações finais + ZIP (CLAUDE.md §10)

- [ ] Restart & Run All sem erros; resultados visíveis.
- [ ] `grep` mental: nenhum `"../../dados/"` no principal.
- [ ] `urgente` e `id_pedido` fora de `X` (os `assert` da 3.4).
- [ ] Nenhuma célula usa `teste` / `X_teste` antes da 8.2 (só as verificações estruturais da 3.3).
- [ ] 6 a 9 configurações, pelo menos 2 por família; tabela de experiências completa, com avisos do MLP.
- [ ] Relatório em PDF (6–8 páginas, sem código) com contribuições individuais e declaração de IA.
- [ ] `README.txt` e `requirements.txt` na raiz.
- [ ] ZIP **sem** `.venv`, `.git`, `grupo/`, `CLAUDE.md`, `PLANO_TAREFAS.md` e `TAREFAS_*.md`.
- [ ] Extrair o ZIP noutra pasta, criar o ambiente e voltar a correr.
- [ ] Submeter no Moodle até 27/12.

---

## 7. O que se pode e não se pode usar (igual ao `CLAUDE.md` §3)

> Lista verificada a 26/12 contra as fichas P4–P12 e o enunciado. Três níveis: ✅ dado nas aulas · ⚠️ exceção justificada · ❌ não se usa.

### 7.1 Bibliotecas permitidas
Só **pandas**, **numpy**, **matplotlib** e **scikit-learn**, mais `pathlib`, `sys`, `warnings` e `inspect` da biblioteca padrão.
❌ Proibido: seaborn, plotly, statsmodels, scipy (diretamente), imbalanced-learn, xgboost, lightgbm, tensorflow/keras, pytorch.

### 7.2 Python, pandas e NumPy ✅ (P1, P2, P4, P7–P12)
- **Python:** listas, dicionários, `set`, `for`, `if`, `len`, `range`, `append`, `in` / `not in`, `assert`, f-strings (`:.1f`, `:.1%`), `%`, `round`, `.items()`, `def` / `return`.
- **Leitura e inspeção:** `pd.read_csv`, `.shape`, `.dtypes`, `.info()`, `.head()`, `.columns.tolist()`.
- **Omissões e contagens:** `.isna().sum()`, `.isna().mean()`, `.value_counts()`, `.value_counts().to_dict()`, `.duplicated()`, `.duplicated(subset=[...])`.
- **Seleção:** `df["coluna"]`, `df[lista]`, `.loc[...]`, máscaras com `<`, `>`, `==`, `!=`, `&` e `|` (cada condição entre parênteses).
- **Transformação:** `.copy()`, `.dropna(subset=[...])`, `.fillna(...)`, `.drop(columns=[...])`, `.sort_values(..., ascending=False)`, `.tolist()`, `.sum(axis=1)`, `df["nova"] = ...`.
- **Agregação:** `.groupby(...).mean()`, `.groupby(...).size()`, `pd.crosstab`, `.reindex`, `.mean()`.
- **Construção:** `pd.DataFrame({...})`, `pd.concat([a, b])` (só para **juntar linhas**).
- **NumPy:** `np.nan`, operações vetoriais, indexação 2D `matriz[0, 1]`.
- **Regra:** não usar ciclos por linha quando há uma operação vetorial.

### 7.3 Matplotlib ✅ (P8, P10–P12)
- **Figuras:** `fig, ax = plt.subplots(..., figsize=..., layout="constrained")`; vários painéis com `plt.subplots(1, 2)` / `(2, 2)` e `sharex` / `sharey`.
- **Tipos de gráfico:** `ax.bar`, `ax.barh`, `ax.hist(bins=..., edgecolor=...)`, `ax.plot` (só para sequências, como curvas de perda), `df.plot.bar` / `.barh`.
- **Texto e eixos:** `set_title`, `set_xlabel`, `set_ylabel`, `set_xticks`, `set_ylim(0, ...)`, `legend`, `ax.text` (para anotar `n`), `plt.show()`.

### 7.4 scikit-learn: só o que apareceu nas Fichas 9–12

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

### 7.5 Proibido (fora da matéria ou contra o enunciado)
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

### 7.6 ⚠️ Exceções (não estão nas fichas ou são zona cinzenta; usam-se com justificação no notebook)

| O quê | Porque se pode usar | Onde |
|---|---|---|
| `ax.boxplot` | o enunciado exige *"caixas de bigodes"* | Figs. 3 e 4 |
| `.median()` | o enunciado exige *"a mediana dos valores observados"* | Fig. 3 |
| `pd.merge` | o `teste.csv` não traz `urgente`; os rótulos juntam-se por `id_pedido` | **só** na 8.2 |
| `class_weight="balanced"` / `compute_sample_weight` | dado na P12; **é uma configuração nova** e conta para o limite de 9; pesos só com os `y` do `fit` | só se o grupo decidir |
| `early_stopping=True` no MLP | apareceu na P11, mas separa internamente parte do treino; **por defeito `False`**, como na P12 | só se justificado |
| `SimpleImputer(strategy="constant")` | dado na P12; **não se usa**: o grupo escolheu `most_frequent` (registo 4.4) | — |
| Variáveis derivadas com `FunctionTransformer` | dado na P12, dentro do Pipeline, sem aprender estatísticas; conta como alteração de preparação | só se o grupo decidir |

### 7.7 ❌ Não foi dado nas fichas (usar a alternativa)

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

# CLAUDE.md — TP1 de Fundamentos de Inteligência Artificial

> Regras para qualquer assistente de IA (Claude ou outro) que ajude neste trabalho.
> Objetivo: usar **apenas** o que foi dado na UC e cumprir **à letra** o enunciado.
> Na dúvida entre "mais sofisticado" e "dado nas aulas", escolhe sempre **o que foi dado nas aulas**.

---

## 0. Contexto

- **UC:** Fundamentos de Inteligência Artificial, Licenciatura em Informática e Multimédia (ESTCB, 2026/27, 1.º semestre).
- **Trabalho:** "Triagem de pedidos de manutenção": classificação binária de `urgente` (1 = intervenção no próprio dia).
- **Grupo:** Henrique, David e Eduardo.
- **Entrega:** ZIP no Moodle até **27 de dezembro de 2026**. Depois há defesa individual (10 dos 20 valores, **sem IA**).
- **Ambiente usado nas fichas:** Python 3.14.7 e scikit-learn 1.9.1, em Jupyter/VS Code (`.venv`).
- **Língua:** responde sempre em **português de Portugal**. O código usa nomes em português, como nas fichas.

### Divisão do trabalho (atualizada a 26/12; detalhe em `PLANO_TAREFAS.md`)

| | Henrique | David | Eduardo |
|---|---|---|---|
| Fase 1 | Verificações estruturais, auditoria, registo de decisões ✅, Figura 1 | Figuras 2 e 5 | Figuras 3 e 4 (correções), síntese |
| Base comum | `criar_preparacao()` (6.1) | Métricas, custo, taxa (6.2); regra do grupo (6.3); 3 referências (6.4) | README.txt; relatório (problema, dados, protocolo) |
| Modelos | Árvore de decisão (2) | Random Forest (2) | MLP (2) |
| Tarefa difícil | Experiência controlada | Limiares, seleção, desempates | Análise de erros, ajuste final, teste |
| Fim | Juntar tudo, verificações, ZIP | — | — |
| Revê | David | Eduardo | Henrique |

---|---|---|---|
| Fase 1 | Verificações estruturais, auditoria, Figura 1 | Figuras 2 e 5 | Figuras 3 e 4, síntese |
| Base comum | `Pipeline` + `ColumnTransformer` | Métricas, custo, taxa; 3 referências | — |
| Modelos | Árvore de decisão | Random Forest | MLP |
| Tarefa difícil | Experiência controlada | Limiares, seleção, desempates | Análise de erros, ajuste final, teste |
| Revê | David | Eduardo | Henrique |

---

## 1. Princípio mais importante: a defesa

Cada elemento tem de conseguir **explicar, localizar e alterar** qualquer parte do código sem ajuda.
Por isso, o assistente deve:

1. **Explicar o porquê** de cada decisão, em termos da matéria (aula ou ficha correspondente).
2. Preferir código **simples, legível e igual ao estilo das fichas** a código compacto ou "esperto".
3. Não usar nada que não esteja na lista do §3. Se algo for mesmo necessário, **avisar primeiro** e explicar.
4. **Nunca inventar** resultados, métricas, experiências ou fontes. Os números vêm sempre do notebook executado.
5. Quando escrever código, indicar em que secção do notebook entra e quem é o responsável (§0).
6. Registar no fim de cada sessão o que foi feito com IA, para a **declaração de utilização de IA** (§11).
7. **Verificar sempre no fim de cada passo.** Quando o aluno disser que acabou um passo, o assistente lê o notebook real na pasta `TP_FIA` e confirma:
   - que o código e o texto estão corretos;
   - que as saídas fazem sentido e não há erros;
   - que nada do que foi usado está fora da matéria (§3) ou contra o enunciado.
   Só depois disso se passa ao passo seguinte.
8. **Modo de trabalho combinado:** o assistente não escreve diretamente no notebook. Dá o código e as instruções (o que fazer e onde), indica de onde vem cada parte (secção do enunciado, ficha ou aula) e confirma que cada elemento foi dado nas aulas antes de o propor.

---

## 2. Dados

- **Ficheiros** (pasta `dados/`, caminhos relativos): `treino.csv` (1800), `validacao.csv` (600), `teste.csv` (600), `rotulos_teste.csv` (600).
- ⚠️ **Diferença face ao enunciado:** o `teste.csv` **não tem** a coluna `urgente`. Os rótulos estão em `rotulos_teste.csv` (`id_pedido`, `urgente`). Juntam-se por `id_pedido` **só na avaliação final**, com `merge` e confirmação do número de linhas.
- **Atributos preditivos (10):** `equipamento`, `contexto`, `utilizadores_afetados`, `interrupcao_total`, `alternativa_disponivel`, `horas_desde_deteccao`, `reincidencias_30d`, `idade_anos`, `sinal_seguranca`, `periodo`.
  - **Numéricos (4):** `utilizadores_afetados`, `horas_desde_deteccao`, `reincidencias_30d`, `idade_anos`.
  - **Categóricos (6):** `equipamento`, `contexto`, `interrupcao_total`, `alternativa_disponivel`, `sinal_seguranca`, `periodo`.
- **Nunca são entradas do modelo:** `id_pedido` e `urgente`. O `id_pedido` serve só para rastrear erros.
- **Ler com:** `pd.read_csv("dados/treino.csv")`. **Não** editar os CSV numa folha de cálculo.
- **Uma célula vazia não é zero nem "nao".** Contagens com omissões aparecem como `float`, mas os valores observados são inteiros.
- **Factos já verificados (só no treino):**
  - 24,6% de urgentes.
  - Não há IDs repetidos nem partilhados entre conjuntos, nem linhas duplicadas.
  - Omissões em 5 colunas (3,8–6,4%).
  - `utilizadores_afetados` vai até 240 (mediana 14). É raro, mas está no domínio, por isso **não é erro**.

---

## 3. O que se pode usar

> Lista verificada a 26/12 contra as fichas P4–P12 e o enunciado. Três níveis: ✅ dado nas aulas · ⚠️ exceção justificada · ❌ não se usa.

### 3.1 Bibliotecas permitidas
Só **pandas**, **numpy**, **matplotlib** e **scikit-learn**, mais `pathlib`, `sys`, `warnings` e `inspect` da biblioteca padrão.
❌ Proibido: seaborn, plotly, statsmodels, scipy (diretamente), imbalanced-learn, xgboost, lightgbm, tensorflow/keras, pytorch.

### 3.2 Python, pandas e NumPy ✅ (P1, P2, P4, P7–P12)
- **Python:** listas, dicionários, `set`, `for`, `if`, `len`, `range`, `append`, `in` / `not in`, `assert`, f-strings (`:.1f`, `:.1%`), `%`, `round`, `.items()`, `def` / `return`.
- **Leitura e inspeção:** `pd.read_csv`, `.shape`, `.dtypes`, `.info()`, `.head()`, `.columns.tolist()`.
- **Omissões e contagens:** `.isna().sum()`, `.isna().mean()`, `.value_counts()`, `.value_counts().to_dict()`, `.duplicated()`, `.duplicated(subset=[...])`.
- **Seleção:** `df["coluna"]`, `df[lista]`, `.loc[...]`, máscaras com `<`, `>`, `==`, `!=`, `&` e `|` (cada condição entre parênteses).
- **Transformação:** `.copy()`, `.dropna(subset=[...])`, `.fillna(...)`, `.drop(columns=[...])`, `.sort_values(..., ascending=False)`, `.tolist()`, `.sum(axis=1)`, `df["nova"] = ...`.
- **Agregação:** `.groupby(...).mean()`, `.groupby(...).size()`, `pd.crosstab`, `.reindex`, `.mean()`.
- **Construção:** `pd.DataFrame({...})`, `pd.concat([a, b])` (só para **juntar linhas**).
- **NumPy:** `np.nan`, operações vetoriais, indexação 2D `matriz[0, 1]`.
- **Regra:** não usar ciclos por linha quando há uma operação vetorial.

### 3.3 Matplotlib ✅ (P8, P10–P12)
- **Figuras:** `fig, ax = plt.subplots(..., figsize=..., layout="constrained")`; vários painéis com `plt.subplots(1, 2)` / `(2, 2)` e `sharex` / `sharey`.
- **Tipos de gráfico:** `ax.bar`, `ax.barh`, `ax.hist(bins=..., edgecolor=...)`, `ax.plot` (só para sequências, como curvas de perda), `df.plot.bar` / `.barh`.
- **Texto e eixos:** `set_title`, `set_xlabel`, `set_ylabel`, `set_xticks`, `set_ylim(0, ...)`, `legend`, `ax.text` (para anotar `n`), `plt.show()`.

### 3.4 scikit-learn: só o que apareceu nas Fichas 9–12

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

### 3.5 Proibido (fora da matéria ou contra o enunciado)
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

### 3.6 ⚠️ Exceções (não estão nas fichas ou são zona cinzenta; usam-se com justificação no notebook)

| O quê | Porque se pode usar | Onde |
|---|---|---|
| `ax.boxplot` | o enunciado exige *"caixas de bigodes"* | Figs. 3 e 4 |
| `.median()` | o enunciado exige *"a mediana dos valores observados"* | Fig. 3 |
| `pd.merge` | o `teste.csv` não traz `urgente`; os rótulos juntam-se por `id_pedido` | **só** na 8.2 |
| `class_weight="balanced"` / `compute_sample_weight` | dado na P12; **é uma configuração nova** e conta para o limite de 9; pesos só com os `y` do `fit` | só se o grupo decidir |
| `early_stopping=True` no MLP | apareceu na P11, mas separa internamente parte do treino; **por defeito `False`**, como na P12 | só se justificado |
| `SimpleImputer(strategy="constant")` | dado na P12; **não se usa**: o grupo escolheu `most_frequent` (registo 4.4) | — |
| Variáveis derivadas com `FunctionTransformer` | dado na P12, dentro do Pipeline, sem aprender estatísticas; conta como alteração de preparação | só se o grupo decidir |

### 3.7 ❌ Não foi dado nas fichas (usar a alternativa)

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

---

## 4. Conceitos da matéria (usar este vocabulário)

- **Agente/PEAS (Aula 1, Ficha 2):** Desempenho, Ambiente, Atuadores, Sensores. No TP:
  - **P:** custo médio (4·FN + FP)/N, recall de urgências e taxa de sinalização (carga de trabalho).
  - **E:** o campus e o fluxo de pedidos, com dados incompletos e incerteza.
  - **A:** a recomendação "urgente / não urgente" entregue à triagem humana.
  - **S:** os 10 atributos registados no pedido.
  - Também se discutem as propriedades do ambiente: parcialmente observável, estocástico, episódico (cada pedido é independente).
- **Aprendizagem supervisionada (Aula 7):**
  - classificação, atributos e variável-alvo; treino e inferência; parâmetros e hiperparâmetros;
  - os papéis de treino, validação e teste;
  - generalização, subajustamento, sobreajustamento e fuga de informação;
  - referência simples; matriz de confusão (VP, FN, FP, VN), accuracy, precision, recall, especificidade, F1;
  - **uma relação preditiva não é causal.**
- **Árvores e Random Forest (Aula 8, Ficha 10):**
  - impureza de Gini e Gini ponderado; estratégia gulosa;
  - `max_depth`, `min_samples_leaf`, poda;
  - instabilidade das árvores; bagging/bootstrap; `max_features="sqrt"`;
  - a floresta faz a **média das probabilidades**, não uma votação;
  - as árvores não precisam de escala;
  - a probabilidade numa folha é a proporção da classe nessa folha (Anexo A).
- **MLP (Aulas 9–10, Ficha 11):**
  - camadas, pesos, vieses; `hidden_layer_sizes`;
  - ReLU nas camadas escondidas e sigmoide na saída binária;
  - entropia cruzada binária; propagação direta e retropropagação; taxa de aprendizagem; épocas;
  - **o MLP precisa de escala** (`StandardScaler`);
  - regularização L2 (`alpha`), paragem antecipada;
  - contagem de parâmetros (n+1)·m;
  - o aviso de não convergência é para analisar.

---

## 5. Protocolo experimental (regras do enunciado)

1. **Treino:** análise exploratória e ajuste das transformações e dos modelos.
2. **Validação:** comparar configurações e escolher o modelo e o limiar. Nunca se faz `fit` dos transformadores na validação.
3. **Teste:** **não se explora**, não se compara e não se escolhe nada com ele. Só verificações estruturais (linhas, colunas, IDs). As métricas de teste aparecem **só no fim**, depois de a decisão ficar registada.
4. Separar sempre `X` (os 10 atributos) e `y` (`urgente`). Fazer `assert` de que `id_pedido` e `urgente` não estão em `X`.
5. **Não remover linhas** da validação nem do teste. Tem de haver uma previsão para cada pedido.
6. **Semente fixa** `SEED = 42`, definida uma vez no início e usada em `random_state`. **Não escolher sementes pelo resultado.**
7. **Ajuste final:** `clone(...)` da configuração escolhida, `fit` de raiz em treino + validação (`pd.concat`), com os mesmos atributos, métodos, hiperparâmetros e limiar. Só depois se prevê o teste.

---

## 6. Fase 1: limpeza e visualização (só treino)

- **Tabela de auditoria:** coluna, tipo, unidade, domínio esperado, nº e % de omissões, valores fora do domínio, categorias inesperadas.
- **Registo de decisões:** problema → evidência → decisão → linhas afetadas → efeito. Registar também as decisões de **não** alterar.
- **Casos raros:** não se removem extremos nem duplicados "de atributos" (podem ser pedidos diferentes).
- **Experiência da mediana:** numa **cópia**, preencher uma coluna numérica com a mediana do treino. Comparar antes e depois com os **mesmos intervalos e escalas**. Os dados originais não se alteram.
- **5 figuras obrigatórias:**
  1. % em falta por atributo (barras).
  2. Pedidos por equipamento ou contexto, com contagens e proporções distinguidas.
  3. Histograma + caixa de bigodes antes e depois da imputação, em painéis da mesma figura.
  4. Numérico × equipamento ou contexto, comparando distribuições.
  5. % de urgentes por categoria, com o `n` total de cada categoria.
- **Cada figura tem:**
  - título, eixos com unidades e legenda quando necessária;
  - barras a começar em 0, denominador indicado e `n` usado/omitido;
  - a pergunta a que responde, porquê este tipo de gráfico, a interpretação e **uma limitação**.
- **Síntese final:** 300–500 palavras, com 3 observações concretas e 2 questões para a modelação.

---

## 7. Preparação e modelos

- **Estrutura** (estilo P12):
  ```python
  def criar_preparacao(padronizar):
      etapas_num = [("imputar", SimpleImputer(strategy="median"))]
      if padronizar:
          etapas_num.append(("escala", StandardScaler()))
      ramo_cat = Pipeline([
          ("imputar", SimpleImputer(strategy="most_frequent")),  # decidido no registo 4.4
          ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
      ])
      return ColumnTransformer([
          ("num", Pipeline(etapas_num), numericas),
          ("cat", ramo_cat, categoricas),
      ], remainder="drop")
  ```
- **Escala:** `padronizar=True` **só no MLP**.
- **Três referências** (avaliadas na validação, sem limiares; não contam para as 9):
  1. Classe maioritária do treino (`DummyClassifier(strategy="most_frequent")`).
  2. Todos urgentes.
  3. Regra curta do grupo, **escrita, com o tratamento das omissões definido, antes de ver a validação**.
- **Configurações:** árvore, Random Forest e MLP, com **pelo menos 2 de cada** e **6 a 9 no total**. Uma configuração é uma combinação de atributos + preparação + hiperparâmetros.
- **Ordem de preferência:** escrita **antes** de treinar, dentro de cada família, da mais simples para a mais complexa (menor profundidade, menos árvores, menos unidades).
- **Experiência controlada:** muda-se **um só fator**. Regista-se: "Alterámos… Esperávamos… porque… Observámos… na validação. Concluímos…".
- **Tabela de experiências:**
  - ID, família, hiperparâmetros, atributos, preparação, semente, limiar, métricas de treino e validação, avisos;
  - incluir também as experiências que correram mal.

---

## 8. Limiares, métricas e escolha

- **Probabilidade da classe 1:** `modelo.predict_proba(X)[:, coluna]`, em que a coluna se obtém de `list(modelo.classes_).index(1)`, com `assert`.
- **Regra de decisão:** urgente se `prob >= limiar`. **Não** usar `predict()` para isto.
- **Os 5 limiares:** 0,20, 0,35, 0,50, 0,65 e 0,80, aplicados às **mesmas** probabilidades, sem voltar a treinar. Primeiro compara-se treino e validação a 0,50 (sinais de sobreajustamento).
- **Métricas obrigatórias:**
  - matriz de confusão (`confusion_matrix(y, y_prev, labels=[0, 1])` → `[[TN, FP], [FN, TP]]`);
  - accuracy, precision, recall e F1 (`zero_division=0`, assinalando quando isso acontece);
  - **taxa de sinalização** = previstos urgentes / N;
  - **custo médio** = (4·FN + FP) / N.
  - A taxa e o custo são **implementados à mão**.
- **Teste das funções:** confirmar com o Anexo A (TN=60, FP=15, FN=5, TP=20 → accuracy 0,80; precision ≈ 0,571; recall 0,80; F1 ≈ 0,667; taxa 0,35; custo 0,35).
- **Escolha:** o par (configuração aprendida, limiar) com **menor custo médio na validação**, entre **todas** as configurações e limiares.
- **Desempates, por ordem e com valores não arredondados:**
  1. maior F1;
  2. família preferida (árvore > RF > MLP);
  3. configuração menos complexa;
  4. limiar mais próximo de 0,50;
  5. menor limiar.
- **Se o modelo escolhido perder para uma referência simples:** apresenta-se mesmo assim e discute-se a limitação.
- **Análise de erros:**
  - 3 FP e 3 FN da validação, com o modelo treinado **só no treino**;
  - para cada um: `id_pedido`, atributos, probabilidade, limiar e consequência;
  - separar o que se observa das hipóteses.

---

## 9. Convenções de código (estilo das fichas)

- **Topo do notebook:** imports, `SEED = 42`, `LIMIARES = [0.20, 0.35, 0.50, 0.65, 0.80]`, `CUSTO_FN = 4`, `CUSTO_FP = 1`.
- **Nomes de variáveis:** `treino`, `validacao`, `teste`, `X_treino`, `y_treino`, `X_val`, `y_val`, `X_teste`, `y_teste`, `X_dev`, `y_dev`.
- **Nomes de funções:** `criar_preparacao()`, `metricas()`, `custo_medio()`, `taxa_sinalizacao()`, `prever_com_limiar()`.
- **`assert`** depois de cada passo importante, como nas fichas.
- **Cópias:** `.copy()` antes de modificar uma tabela. Os DataFrames originais nunca se alteram.
- **Organização:** células de texto antes de cada secção (objetivo e decisão) e depois de cada resultado (interpretação com números).
- **Reprodutibilidade:** o notebook tem de correr de início a fim com *Restart & Run All*, sem variáveis de execuções anteriores.

---

## 10. Entrega (ZIP)

- **Notebook `.ipynb`** com os resultados visíveis.
- **Relatório de 6–8 páginas** (sem capa nem referências; **sem código**), com:
  - problema e PEAS; dados e auditoria; protocolo e preparação;
  - tabela comparativa; experiência controlada; análise de erros; teste;
  - limitações; contribuições individuais (2 de cada um + 1 parte revista); declaração de IA; fontes.
- **README.txt** (e `requirements.txt`) com a versão do Python, as versões das bibliotecas, a estrutura de pastas e os passos para executar.
- **Verificações finais:**
  - correr *Restart & Run All*;
  - extrair o ZIP noutra pasta e voltar a correr;
  - confirmar que `urgente` e `id_pedido` estão fora de `X`;
  - confirmar que o teste só aparece no fim.

---

## 11. Utilização de IA (registo para a declaração)

O enunciado permite IA para compreender conceitos, programar, depurar e rever, mas exige uma **declaração** com quatro elementos:
- a ferramenta;
- a finalidade;
- a parte incorporada no trabalho;
- como se verificou que estava correta.

Em cada sessão, o assistente deve terminar com uma linha neste formato, para colar no registo:

> `[data] [quem] Ferramenta: Claude. Finalidade: … Parte incorporada: secção X do notebook. Verificação: …`

O assistente **não** deve:
- escrever o relatório como se fosse o grupo sem que o grupo reveja e reescreva;
- produzir respostas para a defesa;
- inventar contribuições individuais.

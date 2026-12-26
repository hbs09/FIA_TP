# Tarefas do Eduardo · TP1 FIA

> Revisão feita a 26/12 sobre o `grupo/Eduardo/TP1_Eduardo.ipynb`.
> Plano geral do grupo: `PLANO_TAREFAS.md` na raiz.
> Todas as tarefas desta lista **podem começar já**: nenhuma espera pelo Henrique ou pelo David.

| # | Tarefa | Secção no notebook | Tempo estimado |
|---|---|---|---|
| 1 | Corrigir as Figuras 3 e 4 | 5.3 e 5.4 | 45 min |
| 2 | Duas configurações MLP (**ver revisão 2-A**) | 7.1 (MLP) | 1 h 30 |
| 3 | Relatório: problema/PEAS, dados/auditoria, protocolo/preparação | relatório | 1 h 30 |
| 4 | README.txt | entrega | 20 min |
| — | *Mais tarde:* síntese (5.6), análise de erros (8.1), ajuste final e teste (8.2) | — | quando houver as dependências |

---

## 0. Antes de começar (obrigatório)

1. **Kernel:** o teu notebook correu com **Python 3.13.7 (global)**. Muda para o kernel **`.venv` (Python 3.14.3)** do projeto, no canto superior direito do VS Code.
2. **Caminhos:** como o notebook está em `grupo/Eduardo/`, a célula da 3.1 tem de ler de `"../../dados/..."` (5 sítios: o `Path(...)` e os 4 `pd.read_csv(...)`).
3. **Secções 1 a 4:** o principal já tem a 4.1–4.4 (auditoria e registo de decisões). Não precisas de as copiar; quando se juntar tudo, o Henrique só leva **as tuas células novas**.
4. Faz **Restart & Run All** no fim de cada tarefa e só depois commit/push.

---

## 1. Correções das Figuras 3 e 4

O que está **bem** (não mexer): as duas figuras respondem ao §5; a mediana é só do treino; a imputação é numa cópia com `assert`; os `bins` são iguais antes e depois; os números das interpretações estão todos certos (verificados de forma independente: 115 omissões; média 9,05 → 8,92; barra 6–8 h de 209 para 324; medianas 14/13/14/13; serviços com média 22,5; máximo 240).

### 1.1 O que está errado e porquê

| Problema | Onde | Porque é um problema | O que fazer |
|---|---|---|---|
| `.describe()` | Fig. 3 e Fig. 4 | **não aparece em nenhuma ficha** (P4–P12) | usar `.mean()` e `groupby(...).mean()` (P7); a mediana fica, porque o enunciado a exige (ver exceções na secção 6) |
| `pd.concat([...], axis=1, keys=[...])` | Fig. 3 | a P7 só usa `concat` para juntar linhas | prints simples |
| `treino[coluna].max()` | Fig. 3 (intervalos) | `.max()` como método não aparece nas fichas | intervalos fixos `range(0, 54, 2)` (o máximo observado é 51,6 h) |
| `for linha, (dados, nome) in enumerate([...])` | Fig. 3 | desempacotamento duplo dentro do `enumerate` não foi dado | escrever os 4 painéis um a um |
| `sum(len(g) for g in grupos)` | Fig. 4 | expressão geradora, não foi dada | ciclo `for` com `append` |
| Falta o título "Figura 3" | Fig. 3 | §5: *"Cada figura deve ter título, eixos, unidades…"* | título em cada painel com "Figura 3a…3d" |
| Falta a unidade nos eixos | Fig. 3 e Fig. 4 | §5 exige unidades | "Horas desde a deteção (h)", "Utilizadores afetados (número de pessoas)" |
| "1" sem significado no eixo x da caixa | Fig. 3 | ruído na figura | `set_xticks([1], ["horas_desde_deteccao"])` |
| Os 71 omitidos só aparecem no `print` | Fig. 4 | §5: *"indiquem quantas observações foram usadas ou omitidas"* — tem de estar na figura | pôr `n` usado e omitido no título |
| Falta explicar a escolha da coluna | Fig. 3 | o leitor não sabe porquê `horas_desde_deteccao` | é a coluna numérica com mais omissões (115, 6,4%) |
| Falta uma observação importante | Fig. 3 (interpretação) | depois da imputação a caixa estreita, o bigode superior desce de ≈26 h para ≈24 h e os pedidos marcados como extremos passam de **59 para 80**, sem nenhum valor ter mudado | acrescentar à interpretação: é o *"um valor extremo numa caixa de bigodes não é automaticamente um erro"* do §5 |
| Numeração | Fig. 3 e Fig. 4 | no principal, as figuras ficam na secção 5 | títulos `### 5.3 · Figura 3 …` e `### 5.4 · Figura 4 …` |

O `ax.boxplot` **também não aparece nas fichas**, mas fica: o enunciado exige *"caixas de bigodes"*. Tens de o saber explicar na defesa (caixa = Q1 a Q3; linha = mediana; bigodes até 1,5 × (Q3 − Q1); bolinhas = valores extremos).

### 1.2 Figura 3 corrigida

**Markdown antes do código:**
```markdown
### 5.3 · Figura 3 · Efeito da imputação pela mediana

**Pergunta:** como muda a distribuição de `horas_desde_deteccao` quando preenchemos as omissões com a mediana do treino?

**Porquê esta coluna:** é o atributo numérico com mais valores em falta (115, 6,4% do treino), por isso é onde o efeito da imputação é mais visível.

**Porquê estes gráficos:** o histograma mostra a forma da distribuição; a caixa de bigodes mostra a mediana, os quartis e os valores extremos. A imputação é feita numa cópia, só para esta experiência; os dados originais não são alterados.
```

**Código:**
```python
coluna = "horas_desde_deteccao"
mediana = treino[coluna].median()
n_omissas = treino[coluna].isna().sum()

# Antes: só os valores observados. Depois: uma cópia com as omissões preenchidas pela mediana
antes = treino.dropna(subset=[coluna])[coluna]
depois = treino[coluna].copy().fillna(mediana)

assert treino[coluna].isna().sum() == n_omissas   # o original não mudou
assert depois.isna().sum() == 0

intervalos = range(0, 54, 2)   # os mesmos intervalos de 2 h antes e depois (máximo observado: 51,6 h)

fig, eixos = plt.subplots(2, 2, figsize=(11, 7), sharex="col", sharey="col",
                          layout="constrained")

eixos[0, 0].hist(antes, bins=intervalos, edgecolor="white")
eixos[0, 0].set_title(f"Figura 3a · Antes da imputação (n = {len(antes)}; {n_omissas} omitidos)")
eixos[0, 0].set_ylabel("Número de pedidos")

eixos[1, 0].hist(depois, bins=intervalos, edgecolor="white")
eixos[1, 0].set_title(f"Figura 3b · Depois da imputação (n = {len(depois)}; {n_omissas} preenchidos com {mediana} h)")
eixos[1, 0].set_ylabel("Número de pedidos")
eixos[1, 0].set_xlabel("Horas desde a deteção (h)")

eixos[0, 1].boxplot(antes)
eixos[0, 1].set_title("Figura 3c · Caixa de bigodes antes")
eixos[0, 1].set_ylabel("Horas desde a deteção (h)")

eixos[1, 1].boxplot(depois)
eixos[1, 1].set_title("Figura 3d · Caixa de bigodes depois")
eixos[1, 1].set_ylabel("Horas desde a deteção (h)")
eixos[1, 1].set_xticks([1], ["horas_desde_deteccao"])

plt.show()

print("Mediana do treino:", mediana, "h")
print("Média antes:", round(antes.mean(), 2), "h | depois:", round(depois.mean(), 2), "h")
```

**Interpretação (markdown depois do código):**
```markdown
**O que vemos:** faltavam 115 valores (6,4%) e foram todos preenchidos com 7,1 h, a mediana do treino. No histograma, a barra entre 6 e 8 h passa de 209 para 324 pedidos, mas não porque existam mais pedidos com esses tempos: são os 115 valores imputados. A mediana mantém-se e a média desce ligeiramente (9,05 h → 8,92 h). Na caixa de bigodes, a caixa fica um pouco mais estreita e o bigode superior desce de cerca de 26 h para cerca de 24 h, pelo que **mais pedidos passam a aparecer como valores extremos**, embora nenhum desses valores tenha mudado. Em ambos os casos a distribuição é assimétrica: a maioria dos pedidos é registada poucas horas após a deteção e só alguns muito depois.

**Limitação:** não sabemos porque faltam estes valores; ao preencher todos com 7,1 h criamos um pico artificial e reduzimos a variação. Por isso, na modelação, a imputação é feita dentro do Pipeline, aprendida só com o treino, e esta experiência não substitui os dados originais.
```

### 1.3 Figura 4 corrigida

**Markdown antes do código:** o teu, só com o título `### 5.4 · Figura 4 · Utilizadores afetados por contexto`.

**Código:**
```python
coluna = "utilizadores_afetados"
dados_fig4 = treino.dropna(subset=[coluna])   # só para este gráfico
n_omitidos = len(treino) - len(dados_fig4)

contextos = ["aula", "laboratorio", "servicos", "espaco_comum"]
grupos = []
nomes = []
for contexto in contextos:
    valores = dados_fig4.loc[dados_fig4["contexto"] == contexto, coluna]
    grupos.append(valores)
    nomes.append(f"{contexto}\n(n = {len(valores)})")

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
ax.boxplot(grupos)
ax.set_xticks([1, 2, 3, 4], nomes)
ax.set_title(f"Figura 4 · Utilizadores afetados por contexto (treino, n = {len(dados_fig4)}; {n_omitidos} omitidos)")
ax.set_xlabel("Contexto do pedido")
ax.set_ylabel("Utilizadores afetados (número de pessoas)")
plt.show()

print("Mediana por contexto:")
print(dados_fig4.groupby("contexto")[coluna].median())
print("\nMédia por contexto:")
print(dados_fig4.groupby("contexto")[coluna].mean().round(1))
```

**Interpretação:**
```markdown
**O que vemos:** os quatro contextos são muito parecidos. A mediana é de 13 ou 14 pessoas em todos, e as caixas (metade central dos pedidos) vão de cerca de 7 a cerca de 25 pessoas. Os serviços têm uma média um pouco mais alta (22,5 contra cerca de 20,5 nos outros), puxada por alguns pedidos com muitos utilizadores. Em todos os contextos há pedidos que afetam muitas pessoas (até 240); não foram removidos porque estão dentro do domínio do enunciado e podem ser casos reais.

**Limitação:** ficaram de fora 71 pedidos sem valor. Além disso, os valores extremos comprimem as caixas, o que dificulta comparar as diferenças pequenas, e o gráfico não mostra a relação com a urgência.
```

**Tudo no código corrigido foi dado:** `plt.subplots(2, 2, sharex, sharey)` (P8, P11); `eixos[0, 0]` (indexação 2D, P4); `hist(bins=..., edgecolor=...)` e `range` (P8); `set_xticks` (P8, P12); `.loc` com máscara (P7); `append` (P1, P2); `groupby(...).mean()` (P7); `fillna` (P7). Exceções justificadas: `boxplot` (o enunciado exige caixas de bigodes) e `.median()` (o enunciado exige a mediana do treino na Fig. 3).

---

## 2. Duas configurações MLP (secção 7.1)

📄 Enunciado §6: pelo menos **2 configurações de cada família**, 6 a 9 no total; cada configuração = atributos + preparação + hiperparâmetros.

### 2.1 O que fica decidido para o MLP

| ID | `hidden_layer_sizes` | `alpha` | `max_iter` | Outros |
|---|---|---|---|---|
| **M1** | `(8,)` | `0.01` | `800` | `n_iter_no_change=25`, `tol=0.001`, `random_state=SEED`, `early_stopping=False` |
| **M2** | `(16,)` | `0.01` | `800` | iguais |

- Base: a configuração da **P12** (`(16,)`, `alpha=0.01`, `max_iter=800`, `n_iter_no_change=25`, `tol=0.001`, `early_stopping=False`).
- **Ordem de preferência** (do mais simples para o mais complexo, escrita antes de treinar): M1 antes de M2, porque tem menos unidades.
- Atributos: os 10 (`ATRIBUTOS`). Preparação: `criar_preparacao(padronizar=True)` — **o MLP precisa de escala** (Aula 10, P11).
- Sem `class_weight` / `sample_weight` nesta fase (seria uma configuração nova, conta para o limite de 9).
- `early_stopping=False`, como na P12 (com `True` separava-se uma parte do treino; teria de ser justificado).

### 2.2 Para não esperares pelo Henrique e pelo David: cópias temporárias

Cola no **topo da tua secção 7.1**, numa célula marcada assim. Quando a 6.1 e a 6.2 oficiais chegarem ao GitHub, **apagas esta célula** e usas as deles (as assinaturas são as mesmas — ver `PLANO_TAREFAS.md`).

```python
# ⚠️ CÓPIA TEMPORÁRIA — substituir pela 6.1 (Henrique) e 6.2 (David) quando estiverem prontas
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, log_loss

def criar_preparacao(padronizar):
    etapas_num = [("imputar", SimpleImputer(strategy="median"))]
    if padronizar:
        etapas_num.append(("escala", StandardScaler()))
    ramo_cat = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(etapas_num), NUMERICAS),
        ("cat", ramo_cat, CATEGORICAS),
    ], remainder="drop")

def custo_temporario(y_real, y_prev):
    matriz = confusion_matrix(y_real, y_prev, labels=[0, 1])   # [[TN, FP], [FN, TP]]
    fp = matriz[0, 1]
    fn = matriz[1, 0]
    return (CUSTO_FN * fn + CUSTO_FP * fp) / len(y_real)
```

### 2.3 Treinar e registar (código a escrever por ti)

```python
mlp_m1 = Pipeline([
    ("preparacao", criar_preparacao(padronizar=True)),
    ("modelo", MLPClassifier(hidden_layer_sizes=(8,), alpha=0.01, max_iter=800,
                             n_iter_no_change=25, tol=0.001,
                             random_state=SEED, early_stopping=False)),
])
mlp_m1.fit(X_treino, y_treino)

coluna_1 = list(mlp_m1.classes_).index(1)
assert mlp_m1.classes_[coluna_1] == 1
prob_treino_m1 = mlp_m1.predict_proba(X_treino)[:, coluna_1]
prob_val_m1 = mlp_m1.predict_proba(X_val)[:, coluna_1]

print("Iterações:", mlp_m1.named_steps["modelo"].n_iter_, "de 800")
print("Log-loss treino:", round(log_loss(y_treino, prob_treino_m1), 4))
print("Log-loss validação:", round(log_loss(y_val, prob_val_m1), 4))

prev_treino = (prob_treino_m1 >= 0.5).astype(int)
prev_val = (prob_val_m1 >= 0.5).astype(int)
print("Custo médio a 0,5 — treino:", round(custo_temporario(y_treino, prev_treino), 4),
      "| validação:", round(custo_temporario(y_val, prev_val), 4))
```

Repete para **M2** (`(16,)`), com nomes `mlp_m2`, `prob_treino_m2`, `prob_val_m2`.

**Regras:**
- Probabilidade da classe 1 sempre com `classes_` + `assert` (CLAUDE.md §8). **Não** usar `predict()` para decidir.
- O `fit` é **só no treino**. A validação serve só para comparar.
- **Não esconder avisos.** Se aparecer `ConvergenceWarning`, fica na saída e regista-se (P11: o aviso diz que o limite de iterações foi atingido; *"exige análise"*). Confirma com `n_iter_`: se for 800, não convergiu.
- Guarda `prob_val_m1` e `prob_val_m2`: o David vai precisar delas para a tabela dos 5 limiares (7.2).

**Markdown a escrever depois (com os teus números):**
- comparação treino vs validação a 0,5 (sinais de sobreajustamento? Aula 7);
- se houve aviso de convergência e o que significa;
- número de parâmetros de cada rede: (n + 1) · m por camada (Aula 10). Para saber `n` (entradas depois do one-hot): `mlp_m1.named_steps["preparacao"].get_feature_names_out()`.

---

## 2-A. Revisão do `mlp.ipynb` (26/12, 17:05) — corrigir antes de continuar

O `grupo/Eduardo/mlp.ipynb` é um início, mas foge às instruções da secção 2. O que está **bem**: `early_stopping=False`, `random_state=SEED`, `padronizar=True` e a ideia de registar o `n_iter_`.

| # | Problema | Porque é um problema | O que fazer |
|---|---|---|---|
| 1 | Nunca foi executado | sem saídas não há resultados para verificar | correr no kernel `.venv` |
| 2 | `compute_sample_weight("balanced")` em todas as configurações | zona cinzenta: na P12 aparece só como *"possibilidade para melhorar"*, comparada uma alteração de cada vez; muda a comparação com a árvore e a RF, que não têm pesos; não foi combinado | **tirar os pesos**; se o grupo os quiser testar, é uma configuração **extra** (conta para o limite de 9) |
| 3 | Configurações `(8,)` e `(32, 16)`, `max_iter=500`, sem `alpha`, `n_iter_no_change`, `tol` | o plano fixou M1 `(8,)` e M2 `(16,)` com `alpha=0.01`, `max_iter=800`, `n_iter_no_change=25`, `tol=0.001` (base da P12); `(32, 16)` são duas camadas e muitos mais parâmetros | usar M1 e M2 da tabela 2.1 |
| 4 | `warnings.catch_warnings(record=True)`, `simplefilter`, `[str(a.message) for a in registo]` | não aparecem em nenhuma ficha; a P11 só diz que o aviso *"exige análise"*; list comprehension também não foi dada | deixar o aviso aparecer na saída (sem o esconder) e confirmar com `n_iter_`: se for igual a `max_iter`, não convergiu |
| 5 | `NUMERICAS + CATEGORICAS` | concatenação de listas, que o grupo decidiu não usar; e fica com ordem diferente de `ATRIBUTOS` | `treino[ATRIBUTOS]` |
| 6 | Notebook à parte, que relê os dados e redefine tudo | não tem as secções 1–4, `ATRIBUTOS`, `X_val`, `y_val` | trabalhar no `TP1_Eduardo.ipynb` (secção 0 deste ficheiro) |
| 7 | Falta a parte principal | não há probabilidades com `classes_` + `assert`, nem `prob_val_m1` / `prob_val_m2`, log-loss e métricas de treino/validação a 0,5 | seguir a secção 2.3 |
| 8 | `criar_preparacao` copiada à mão | a versão oficial já está no principal (6.1, com `ramo_num`) | copiar a oficial e **apagar a cópia temporária** da secção 2.2 (fica só o `custo_temporario` até o David entregar a 6.2) |

---

## 3. Relatório: as 3 primeiras partes

📄 Enunciado §10: relatório de 6–8 páginas, **sem código**, sem capa nem referências na contagem. Estas três partes já se podem escrever porque as secções 1–4 do notebook estão feitas:

| Parte | O que tem de ter | De onde tirar |
|---|---|---|
| **Problema e PEAS** | o que é a triagem; tabela PEAS; propriedades do ambiente (parcialmente observável, estocástico, episódico); porque é aprendizagem supervisionada | secção 1 do notebook; Aula 1, Ficha 2, Aula 7 |
| **Dados e auditoria** | ficheiros e tamanhos; 24,6% urgentes no treino e 24,5% na validação; a diferença do `teste.csv` sem `urgente`; tabela de auditoria resumida; o registo de decisões (4.4) | secções 3 e 4 do principal |
| **Protocolo e preparação** | papéis de treino/validação/teste; fuga de informação; semente 42; imputação mediana / `most_frequent` no Pipeline; one-hot; escala só no MLP | §4 do enunciado; registo 4.4; `PLANO_TAREFAS.md` |

**Regras:** escreve com as tuas palavras; os números **só do notebook executado** (nada de memória); não meter código. Num documento à parte (ou Google Docs do grupo), para depois se juntar.

---

## 4. README.txt (na raiz do projeto)

📄 Enunciado §10: versão do Python, versões das bibliotecas, estrutura de pastas e passos para executar. Modelo:

```text
TP1 · Fundamentos de Inteligência Artificial · Triagem de pedidos de manutenção
Henrique Matos (20221057) · David Geraldes (20250573) · Eduardo Paulino (20231244)

Versões usadas
  Python 3.14.3 · pandas 3.1.2 · NumPy 2.5.5 · Matplotlib 3.11.2 · scikit-learn 1.10.0

Estrutura
  TP1_Triagem_Manutencao.ipynb   notebook com todo o trabalho e resultados
  dados/                         treino.csv, validacao.csv, teste.csv, rotulos_teste.csv
  requirements.txt               bibliotecas e versões
  relatorio/                     relatório em PDF

Como executar
  1. python -m venv .venv
  2. Ativar: .venv\Scripts\activate (Windows) ou source .venv/bin/activate (Linux/macOS)
  3. pip install -r requirements.txt
  4. Abrir o notebook a partir da pasta onde está, escolher o kernel .venv
     e fazer "Restart & Run All". Os caminhos são relativos (dados/...).
```

Confirma também que o `requirements.txt` tem `pandas`, `numpy`, `matplotlib`, `scikit-learn` e `ipykernel` (gerado com `pip freeze`).

---

## 5. Mais tarde (dependem de outros)

| Tarefa | Espera por | O que vai ser |
|---|---|---|
| Síntese (5.6), 300–500 palavras | Fig. 1 (Henrique), Figs. 2 e 5 (David) | 3 observações concretas + 2 questões para a modelação. Já podes ir tomando notas das Figs. 3 e 4 (ex.: a imputação de `alternativa_disponivel` com `sim`, a moda, junta 73 pedidos com 23,3% de urgentes ao grupo de 17,6%). |
| Análise de erros (8.1) | escolha final (David, 7.2) | 3 FP e 3 FN da validação, modelo treinado só no treino; `id_pedido`, atributos, probabilidade, limiar, consequência; separar observação de hipótese |
| Ajuste final e teste (8.2) | escolha final | `clone(...)`, `fit` em `pd.concat([X_treino, X_val])` / `pd.concat([y_treino, y_val])`, mesmo limiar; juntar `rotulos_teste` com `merge` por `id_pedido` e confirmar 600 linhas; só aqui aparecem métricas de teste |

---

## 6. O que se pode e não se pode usar (igual ao `CLAUDE.md` §3)

> Lista verificada a 26/12 contra as fichas P4–P12 e o enunciado. Três níveis: ✅ dado nas aulas · ⚠️ exceção justificada · ❌ não se usa.

### 6.1 Bibliotecas permitidas
Só **pandas**, **numpy**, **matplotlib** e **scikit-learn**, mais `pathlib`, `sys`, `warnings` e `inspect` da biblioteca padrão.
❌ Proibido: seaborn, plotly, statsmodels, scipy (diretamente), imbalanced-learn, xgboost, lightgbm, tensorflow/keras, pytorch.

### 6.2 Python, pandas e NumPy ✅ (P1, P2, P4, P7–P12)
- **Python:** listas, dicionários, `set`, `for`, `if`, `len`, `range`, `append`, `in` / `not in`, `assert`, f-strings (`:.1f`, `:.1%`), `%`, `round`, `.items()`, `def` / `return`.
- **Leitura e inspeção:** `pd.read_csv`, `.shape`, `.dtypes`, `.info()`, `.head()`, `.columns.tolist()`.
- **Omissões e contagens:** `.isna().sum()`, `.isna().mean()`, `.value_counts()`, `.value_counts().to_dict()`, `.duplicated()`, `.duplicated(subset=[...])`.
- **Seleção:** `df["coluna"]`, `df[lista]`, `.loc[...]`, máscaras com `<`, `>`, `==`, `!=`, `&` e `|` (cada condição entre parênteses).
- **Transformação:** `.copy()`, `.dropna(subset=[...])`, `.fillna(...)`, `.drop(columns=[...])`, `.sort_values(..., ascending=False)`, `.tolist()`, `.sum(axis=1)`, `df["nova"] = ...`.
- **Agregação:** `.groupby(...).mean()`, `.groupby(...).size()`, `pd.crosstab`, `.reindex`, `.mean()`.
- **Construção:** `pd.DataFrame({...})`, `pd.concat([a, b])` (só para **juntar linhas**).
- **NumPy:** `np.nan`, operações vetoriais, indexação 2D `matriz[0, 1]`.
- **Regra:** não usar ciclos por linha quando há uma operação vetorial.

### 6.3 Matplotlib ✅ (P8, P10–P12)
- **Figuras:** `fig, ax = plt.subplots(..., figsize=..., layout="constrained")`; vários painéis com `plt.subplots(1, 2)` / `(2, 2)` e `sharex` / `sharey`.
- **Tipos de gráfico:** `ax.bar`, `ax.barh`, `ax.hist(bins=..., edgecolor=...)`, `ax.plot` (só para sequências, como curvas de perda), `df.plot.bar` / `.barh`.
- **Texto e eixos:** `set_title`, `set_xlabel`, `set_ylabel`, `set_xticks`, `set_ylim(0, ...)`, `legend`, `ax.text` (para anotar `n`), `plt.show()`.

### 6.4 scikit-learn: só o que apareceu nas Fichas 9–12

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

### 6.5 Proibido (fora da matéria ou contra o enunciado)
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

### 6.6 ⚠️ Exceções (não estão nas fichas ou são zona cinzenta; usam-se com justificação no notebook)

| O quê | Porque se pode usar | Onde |
|---|---|---|
| `ax.boxplot` | o enunciado exige *"caixas de bigodes"* | Figs. 3 e 4 |
| `.median()` | o enunciado exige *"a mediana dos valores observados"* | Fig. 3 |
| `pd.merge` | o `teste.csv` não traz `urgente`; os rótulos juntam-se por `id_pedido` | **só** na 8.2 |
| `class_weight="balanced"` / `compute_sample_weight` | dado na P12; **é uma configuração nova** e conta para o limite de 9; pesos só com os `y` do `fit` | só se o grupo decidir |
| `early_stopping=True` no MLP | apareceu na P11, mas separa internamente parte do treino; **por defeito `False`**, como na P12 | só se justificado |
| `SimpleImputer(strategy="constant")` | dado na P12; **não se usa**: o grupo escolheu `most_frequent` (registo 4.4) | — |
| Variáveis derivadas com `FunctionTransformer` | dado na P12, dentro do Pipeline, sem aprender estatísticas; conta como alteração de preparação | só se o grupo decidir |

### 6.7 ❌ Não foi dado nas fichas (usar a alternativa)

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

---

## Para a declaração de IA

> `[26/12/2026] [Henrique] Ferramenta: Claude. Finalidade: revisão das Figuras 3 e 4 do Eduardo e preparação das instruções de tarefas. Parte incorporada: correções das secções 5.3 e 5.4; modelos de código das secções 7.1 (MLP) e README. Verificação: números recalculados de forma independente com o treino; construções comparadas com as fichas P4–P12.`

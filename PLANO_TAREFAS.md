# Plano de tarefas · TP1 FIA · Triagem de pedidos de manutenção

**Entrega: domingo, 27 de dezembro de 2026 (ZIP no Moodle).**
Estado em 26/12, 13:30: secções 1 a 4 (leitura, verificações, auditoria, registo de decisões) **feitas** no notebook principal.

---

## Regras de trabalho (para todos)

1. **O notebook principal é o `TP1_Triagem_Manutencao.ipynb` na raiz.** Só o Henrique o edita.
2. Cada um trabalha **no seu rascunho** em `grupo/<nome>/`. No fim, o Henrique cola no principal **só as células novas** de cada um.
3. Nos rascunhos dentro de `grupo/`, os caminhos de leitura são `"../../dados/..."`. No principal ficam `"dados/..."`.
4. Kernel: **`.venv` do projeto (Python 3.14.3)**, não o Python global.
5. **Nunca a mesma secção em dois ficheiros.** Cada secção tem um só dono (tabela abaixo).
6. Nomes de variáveis iguais ao principal: `treino`, `validacao`, `X_treino`, `y_treino`, `X_val`, `y_val`, `NUMERICAS`, `CATEGORICAS`, `ATRIBUTOS`, `SEED`, `LIMIARES`, `CUSTO_FN`, `CUSTO_FP`.
7. Só se usa o que foi dado nas aulas. **A lista oficial está no `CLAUDE.md`, §3** (✅ dado · ⚠️ exceções justificadas · ❌ não dado / proibido), verificada a 26/12 contra as fichas P4–P12. Na dúvida, pergunta-se antes.
8. Commit e push no fim de cada tarefa.

---

## Decisões já fixadas (não mudar sem falar com o grupo)

- `SEED = 42`; limiares `[0.20, 0.35, 0.50, 0.65, 0.80]`; custo médio = (4·FN + FP) / N.
- Imputação **dentro do Pipeline**: mediana nas numéricas, **`most_frequent`** nas categóricas (4.4).
- `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` nas categóricas.
- `StandardScaler` **só no MLP**.
- Família preferida nos desempates: árvore > Random Forest > MLP.

### Interface comum (para ninguém ficar à espera de ninguém)

Todos programam contra **estas assinaturas**. Quem precisar delas antes de o dono as entregar, copia temporariamente a versão de referência para o seu rascunho; quando se juntar tudo, fica só a do dono.

```python
def criar_preparacao(padronizar):          # dono: Henrique (6.1)
    ...  # devolve um ColumnTransformer (ver CLAUDE.md §7)

def metricas(y_real, y_prev):              # dono: David (6.2)
    ...  # devolve dict com tn, fp, fn, tp, accuracy, precision, recall, f1, taxa, custo

def prever_com_limiar(prob, limiar):       # dono: David (6.2)
    ...  # devolve (prob >= limiar).astype(int)
```

---

## Divisão

| # | Tarefa | Secção | Dono | Depende de | Quando |
|---|---|---|---|---|---|
| 1 | Correções das Figuras 3 e 4 | 5.3, 5.4 | **Eduardo** | nada | **já** |
| 2 | Configurações MLP (2) + registo de avisos | 7.1 (MLP) | **Eduardo** | nada (usa a interface comum) | **já** |
| 3 | Relatório: problema e PEAS, dados e auditoria, protocolo e preparação | relatório | **Eduardo** | nada (secções 1–4 já feitas) | **já** |
| 4 | README.txt e confirmação do `requirements.txt` | entrega | **Eduardo** | nada | **já** |
| 5 | Figura 1: % em falta por atributo | 5.1 | Henrique | nada | já |
| 6 | `criar_preparacao()` | 6.1 | Henrique | nada | já |
| 7 | Configurações árvore de decisão (2) | 7.1 (árvore) | Henrique | 6 | depois de 6 |
| 8 | Experiência controlada (um só fator) | 7.3 | Henrique | 7 | depois de 7 |
| 9 | Figura 2: pedidos por equipamento/contexto | 5.2 | David | nada | já |
| 10 | Figura 5: % urgentes por categoria, com `n` | 5.5 | David | nada | já |
| 11 | `metricas()`, `custo_medio()`, `taxa_sinalizacao()`, `prever_com_limiar()` + teste do Anexo A | 6.2 | David | nada | já |
| 12 | Regra curta do grupo + ordem de preferência das configurações (escritas **antes** de ver a validação) | 6.3 | David (o grupo aprova) | nada | já |
| 13 | As 3 referências na validação | 6.4 | David | 11, 12 | depois de 11 |
| 14 | Configurações Random Forest (2) | 7.1 (RF) | David | 6 | depois de 6 |
| 15 | Tabela de experiências, 5 limiares, escolha com desempates | 7.2 | David | 2, 7, 11, 14 | quando houver todas as configurações |
| 16 | Síntese de 300–500 palavras | 5.6 | Eduardo | 1, 5, 9, 10 | quando houver as 5 figuras |
| 17 | Análise de erros: 3 FP e 3 FN da validação | 8.1 | Eduardo | 15 | depois da escolha |
| 18 | Ajuste final em treino + validação e avaliação no teste | 8.2 | Eduardo | 15 | depois da escolha |
| 19 | Juntar tudo no principal + Restart & Run All | — | Henrique | tudo | fim |
| 20 | Relatório: tabela comparativa, experiência, erros, teste, limitações | relatório | cada um a sua parte | 15–18 | fim |
| 21 | Contribuições individuais + declaração de IA | relatório | cada um | — | fim |
| 22 | Verificações finais + ZIP | entrega | Henrique | tudo | fim |

**Configurações:** 2 árvores + 2 RF + 2 MLP = **6** (mínimo do enunciado; máximo 9). Uma 7.ª pode vir da experiência controlada.

### Revisões cruzadas (como no CLAUDE.md)
Henrique revê o David · David revê o Eduardo · Eduardo revê o Henrique.

---

## Ordem sugerida de hoje

1. **Agora, em paralelo:** Eduardo (1–4), Henrique (5, 6), David (9–12).
2. Assim que a 6.1 e a 6.2 estiverem no GitHub: árvores (Henrique), RF (David), e o Eduardo troca as cópias temporárias no rascunho pelas oficiais.
3. Com as 6 configurações: tabela e escolha (David) → experiência controlada (Henrique) → erros e teste (Eduardo).
4. Juntar, correr, relatório, ZIP.

> Nota: estes ficheiros `.md` de planeamento não fazem parte da entrega; não os incluir no ZIP.

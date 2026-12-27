TRIAGEM DE PEDIDOS DE MANUTENÇÃO
Trabalho prático de Fundamentos de Inteligência Artificial, 2026/27
Licenciatura em Informática e Multimédia

Henrique Matos    20221057
David Geraldes    20250573
Eduardo Paulino   20231244


1. VERSÕES UTILIZADAS

Python         3.14.3
pandas         3.1.2
NumPy          2.5.5
Matplotlib     3.11.2
scikit-learn   1.10.0

O ficheiro requirements.txt tem a lista completa das bibliotecas.


2. ORGANIZAÇÃO DOS FICHEIROS

TP1_Triagem_Manutencao.ipynb    notebook com todo o trabalho
Relatorio_TP1.pdf               relatório
README.txt                      este ficheiro
requirements.txt                bibliotecas e versões
dados/
    treino.csv                  1800 pedidos
    validacao.csv               600 pedidos
    teste.csv                   600 pedidos, sem a coluna urgente
    rotulos_teste.csv           respostas do teste, usadas só na avaliação final

O notebook lê os dados com caminhos relativos (dados/treino.csv, etc.).
Por isso, a pasta dados tem de estar ao lado do notebook.


3. COMO EXECUTAR

1) Extrair o ZIP para uma pasta e abrir um terminal nessa pasta
   (a que contém o notebook).

2) Criar um ambiente virtual e instalar as bibliotecas.

   Windows (PowerShell):
      py -3.14 -m venv .venv
      .venv\Scripts\python -m pip install -r requirements.txt

   Linux ou macOS:
      python3.14 -m venv .venv
      .venv/bin/python -m pip install -r requirements.txt

3) Abrir a pasta no VS Code, com as extensões Python e Jupyter
   instaladas, e abrir o TP1_Triagem_Manutencao.ipynb.

4) Em "Select Kernel", escolher o ambiente .venv.

5) Carregar em "Restart" e depois em "Run All".

O notebook deve correr do início ao fim sem erros. A semente aleatória
está fixa (SEED = 42), para os resultados se repetirem.

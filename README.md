# rag-eval-pt

Independent demo, not affiliated with Jump (cliente não diz).

Um avaliador de busca em português que roda offline. Você dá um conjunto de documentos e uma lista de perguntas com a resposta certa. Ele mede quanto cada ajuste de texto melhora ou piora a recuperação de documentos (BM25, o passo de busca de um RAG).

Compara quatro configurações, uma sobre a outra: só minúsculas, mais remoção de acentos, mais remoção de stopwords, mais corte leve de sufixos. Mostra Recall@k e MRR, e lista quais perguntas passaram a falhar ou a acertar a cada passo.

Escrevi porque um número médio de Recall esconde o que trocou de lugar. Aqui dá para ver pergunta por pergunta.

## Como rodar

Só Python 3.10 ou mais novo, sem instalar nada.

```
python -m rag_eval_pt data/example_corpus.jsonl data/example_questions.jsonl -k 3
python -m unittest discover -s tests
```

Formato dos arquivos (uma linha JSON por item):

- documentos: `{"id": "d01", "text": "..."}`
- perguntas: `{"question": "...", "relevant": ["d01"]}`

## Exemplo de saída

Nos dados de exemplo (15 trechos de FAQ de seguro de carro e casa, todos inventados por mim, 16 perguntas):

| Config | Recall@3 | MRR | Falhas |
|---|---|---|---|
| só minúsculas | 0,88 | 0,82 | 2 |
| + acentos | 0,88 | 0,82 | 2 |
| + stopwords | 0,91 | 0,80 | 2 |
| + sufixos | 0,84 | 0,79 | 3 |

Cada passo trocou uma pergunta por outra. Remover stopwords acertou "quanto tempo tenho para comunicar o sinistro" e errou "por que o preço da renovação subiu?". O corte de sufixos voltou a errar a primeira. Nenhuma configuração ganhou em tudo.

## What was tested

- 11 testes unitários, todos offline: normalização de acentos, stopwords, BM25, Recall e MRR, e a regra de que a mesma entrada dá sempre o mesmo resultado.
- Um caso pequeno em que remover acentos muda o resultado de 0 para 1.
- O CI roda os testes e o comando de exemplo no GitHub Actions (Python 3.12).

## What was not tested

- Dados reais. O corpus e as perguntas são inventados e pequenos. Os números acima mostram como a ferramenta funciona, não qual ajuste é melhor para um cliente.
- Embeddings, busca vetorial, reranker. Só BM25 puro.
- O corte de sufixos é uma regra simples feita à mão, não um stemmer completo (como o RSLP). Ele pode errar mais do que um stemmer de verdade.
- Corpora grandes e desempenho.

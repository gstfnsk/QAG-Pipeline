# Geração de perguntas e respostas a partir de projetos de pesquisa

Código do TCC (UFRGS) que constrói um dataset de perguntas e respostas a partir de um corpus de projetos de pesquisa, para avaliar sistemas de busca e RAG.

**O corpus é confidencial e não está neste repositório.** Pelo mesmo motivo, os exemplos few-shot usados nos prompts foram substituídos por exemplos **fictícios** no mesmo formato (pasta `examples/`). Com os exemplos originais, os scripts seguem o mesmo procedimento do trabalho. As saídas podem não ser idênticas: temperatura 0 e semente fixa não garantem o mesmo resultado entre execuções, e versões diferentes do Ollama ou do modelo também podem mudá-lo.

Todos os modelos rodam **localmente** com o [Ollama](https://ollama.com). Os scripts recusam URLs que não sejam `localhost`, então nenhum texto do corpus sai da máquina.

## Etapas

Os scripts ficam na pasta `scripts/`, e os exemplos fictícios, em `examples/`. Os comandos abaixo rodam a partir da raiz do repositório.

| # | Script | Entrada → saída |
|---|---|---|
| 1 | `clean_corpus.py` | corpus original → corpus só com o código do projeto e os campos de texto, sem as palavras-chave. Os campos de título ficam no corpus e são pulados na etapa 2, sem chamar o modelo |
| 2 | `run_batches.py` + `select_passages.py` | corpus limpo → passagens selecionadas pelo LLM, em lotes de 100 projetos |
| 3 | `verify_passages.py`, `processing_stats.py` | confere que toda passagem está no texto original; estatísticas de tempo, chamadas e saída |
| 4 | `merge_passages.py` | lotes → `{código do projeto: [passagens]}` |
| 5 | `filter_passages.py` | remove passagens curtas que só nomeiam uma ação ("Avaliação de...", "Avaliar...", "Serão avaliados...") |
| 6 | `generate_qa.py` | passagens filtradas → até 2 perguntas e respostas por projeto, com evidência e checagens automáticas |
| 7 | `analyze_qa.py` | resume e compara saídas da etapa 6 |
| 8 | `build_dataset.py` + `check_near_duplicates.py` | saídas da etapa 6 → dataset final `{código do projeto: [{pergunta, resposta, passagem}]}`, com a regra de inclusão das perguntas (ver o próprio script); a checagem compara todas as perguntas de cada projeto do dataset, porque as perguntas marcadas que entram nele não passaram pela checagem de quase iguais da geração |
| 9 | `compare_annotations.py` + `acceptance_agreement.py` | concordância entre os dois anotadores: concordância exata, kappa de Cohen (ponderado e Sim × não-Sim), alfa de Krippendorff ordinal e AC1 de Gwet, com intervalos de 95% por bootstrap; concordância na decisão de aceitar a pergunta (estrito e flexível), também com o juiz da etapa 10 |
| 10 | `judge_qa.py` + `compare_judge.py` | um LLM local (qwen3:14b) avalia as mesmas perguntas com os quatro critérios; a concordância dele com cada anotador é medida como na etapa 9 |
| 11 | `bm25_retrieval.py` + `cross_bm25_annotation.py` | busca esparsa: cada pergunta busca o seu projeto e a sua passagem com BM25 (Hit@k, MRR@10); o cruzamento compara a recuperação das perguntas aceitas e não aceitas na anotação |
| 12 | `dense_retrieval.py` + `cross_dense_annotation.py` | busca densa no nível da passagem, com o modelo de embeddings `embeddinggemma`; mesmas métricas e regras da etapa 11, e comparação pergunta a pergunta com o BM25; o cruzamento faz a mesma comparação da etapa 11 com a busca densa, ao lado do BM25 |
| 13 | `lexical_overlap.py` | quanto cada pergunta copia as palavras da sua passagem (lemas das palavras de conteúdo e pares de palavras seguidas), no dataset e, para comparação, no PT-SQuAD (Paula et al., 2024), em que cada pergunta é comparada com a frase que contém a resposta |

`passage_results.py` reúne as funções de leitura usadas nas etapas 3 e 4.

## Como rodar

```bash
# 1. Limpeza
python scripts/clean_corpus.py corpus.json > corpus_clean.json

# 2. Seleção de passagens (gera corpus_clean.batch001.json, batch002, ...)
python scripts/run_batches.py corpus_clean.json --examples examples/selection_examples_fictional.txt
#    Campos que falharam podem ser refeitos com chunks menores:
python scripts/select_passages.py corpus_clean.json --examples examples/selection_examples_fictional.txt \
    --projects <projeto>.json --fields <campo> --chunk-chars 10000 > corpus_clean.retry_failed.json

# 3. Verificação e estatísticas
python scripts/verify_passages.py corpus_clean.json > verification.json
python scripts/processing_stats.py corpus_clean.json > stats.json

# 4. Junção
python scripts/merge_passages.py corpus_clean.json > passages.json

# 5. Filtro (N = 10 palavras)
python scripts/filter_passages.py passages.json --max-palavras 10 \
    --removidas passages_removed_N10.json > passages_filtered_N10.json

# 6. Perguntas e respostas
python scripts/generate_qa.py passages_filtered_N10.json --exemplos examples/qa_examples_fictional.json > qa.json

# 7. Resumo
python scripts/analyze_qa.py qa.json --amostra 20

# 8. Dataset final e perguntas quase iguais
#    O generate_qa.py deixa de fora os projetos dos exemplos few-shot. No trabalho, esses projetos
#    foram gerados numa rodada à parte, que não está neste repositório. Com mais de uma saída da
#    etapa 6, passe todas e --exemplos.
python scripts/build_dataset.py qa.json > qa_dataset.json
python scripts/check_near_duplicates.py qa_dataset.json --geracao qa.json \
    --saida-pares near_duplicate_pairs.txt > near_duplicates.txt

# 9. Concordância entre anotadores (formato dos arquivos de anotação: ver abaixo)
python scripts/compare_annotations.py anotacao/respostas_anotacao_autora.json \
    anotacao/respostas_anotacao_especialista.json > agreement.txt
#    Concordância na decisão de aceitar (o --juiz usa a saída da etapa 10)
python scripts/acceptance_agreement.py anotacao/respostas_anotacao_especialista.json \
    --autora anotacao/respostas_anotacao_autora.json --juiz judge_qwen3-14b.json > acceptance_agreement.txt

# 10. LLM como juiz
python scripts/judge_qa.py anotacao/amostra_anotacao.json --modelo qwen3:14b > judge_qwen3-14b.json
python scripts/compare_judge.py anotacao/respostas_anotacao_especialista.json judge_qwen3-14b.json > judge_x_expert.txt

# 11. BM25 (o corpus completo é usado para o índice de projetos)
python scripts/bm25_retrieval.py passages_filtered_N10.json qa_dataset.json --corpus corpus.json \
    --por-pergunta bm25_per_question.jsonl > bm25_results.txt
python scripts/cross_bm25_annotation.py anotacao/amostra_anotacao.json \
    anotacao/respostas_anotacao_especialista.json bm25_per_question.jsonl > bm25_x_annotation.txt

# 12. Busca densa (primeiro um teste de tempo; depois a rodada completa continua dos vetores salvos)
python scripts/dense_retrieval.py passages_filtered_N10.json qa_dataset.json --vetores vectors_embeddinggemma \
    --limite-passagens 1000
python scripts/dense_retrieval.py passages_filtered_N10.json qa_dataset.json --vetores vectors_embeddinggemma \
    --por-pergunta dense_per_question.jsonl --bm25 bm25_per_question.jsonl > dense_results.txt
python scripts/cross_dense_annotation.py anotacao/amostra_anotacao.json \
    anotacao/respostas_anotacao_especialista.json dense_per_question.jsonl \
    --bm25 bm25_per_question.jsonl > dense_x_annotation.txt

# 13. Cópia de palavras (PT-SQuAD: pt_train-v1.1.json, em https://github.com/felipesfpaula/qgen_submission)
python scripts/lexical_overlap.py --dataset qa_dataset.json > overlap.txt
python scripts/lexical_overlap.py --squad pt_train-v1.1.json --amostra-squad 5000 > overlap_squad.txt
```

Os scripts nunca alteram os arquivos de entrada. Os resultados vão para a saída padrão (`>`), e o progresso aparece no terminal. As etapas 2, 6, 10 e 12 salvam o progresso: rodar o mesmo comando de novo continua de onde parou. Os scripts de avaliação (9 a 13) e a checagem de quase iguais (etapa 8) imprimem só números e códigos, nunca texto do corpus; só o arquivo opcional `--saida-pares` da etapa 8 traz as perguntas, para leitura.

## Configuração padrão

- Seleção e geração: `gpt-oss:20b` (Ollama), temperatura 0, seed 42, raciocínio `low`. Contexto: 32.768 tokens na seleção e 16.384 na geração de perguntas.
- Filtro: spaCy `pt_core_news_md`.
- Juiz: `qwen3:14b` (Ollama), com raciocínio, temperatura 0,6, top_p 0,95, top_k 20, min_p 0 (os valores recomendados pelo model card do Qwen3), seed 42.
- BM25: k1 = 1,2 e b = 0,75; texto em minúsculas, sem acentos, sem pontuação e sem as stopwords do spaCy.
- Busca densa: `embeddinggemma` (Ollama), vetores de 768 dimensões, similaridade do cosseno, busca exata. Passagens maiores que o contexto do modelo (2.048 tokens) são divididas em subtrechos, sem corte, e a nota da passagem é a maior nota dos subtrechos.

A configuração de cada execução fica registrada no próprio arquivo de saída.

## Requisitos

- Python 3.9 ou mais recente.
- Ollama com os modelos instalados: `ollama pull gpt-oss:20b` (etapas 2 e 6), `ollama pull qwen3:14b` (etapa 10) e `ollama pull embeddinggemma` (etapa 12).
- Etapas 5, 6, 11, 12 e 13: `pip install -r requirements.txt`; etapas 5, 6 e 13 também precisam de `python -m spacy download pt_core_news_md`.

## Formato dos exemplos

- `examples/selection_examples_fictional.txt`: texto inserido no prompt de seleção, antes do formato de saída.
- `examples/qa_examples_fictional.json`: `positivos` (passagem, tipo, pergunta, resposta, evidência literal, justificativa) e `negativos` (passagem, justificativa). Os projetos dos exemplos ficam de fora da geração.

## Formato da anotação humana

As etapas 9 a 11 usam uma amostra do dataset anotada por pessoas. A anotação foi feita fora deste repositório; os scripts esperam estes arquivos JSON:

- **Amostra** (`amostra_anotacao.json`): `{"itens": [{"id", "projeto", "indice", "pergunta", "resposta", "passagem"}]}`, em que `indice` é a posição da pergunta na lista do projeto no dataset.
- **Respostas de cada anotador**: `{"anotador": "<nome>", "respostas": [{"id", "pergunta", "clara", "correta", "especifica", "natural", "observacoes"}]}`, com cada critério igual a `"sim"`, `"parcialmente"` ou `"nao"`.

Os quatro critérios:

1. **Clara:** a pergunta é bem escrita e tem uma só leitura possível.
2. **Correta:** a resposta responde à pergunta, e está de acordo com a passagem.
3. **Específica:** alguém que não conhece o projeto entende a pergunta, e a resposta é definida.
4. **Natural:** um especialista do domínio faria essa pergunta a um sistema de busca.

Esses arquivos contêm o texto das perguntas e das passagens, por isso o `.gitignore` bloqueia arquivos `.json` (fora os exemplos fictícios) e `.html`.

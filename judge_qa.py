#!/usr/bin/env python3
"""Evaluate the annotated questions with a local LLM judge (Ollama chat API).

The judge sees, for each question, the passage, the question and the answer,
and marks each of the 4 annotation criteria as sim / parcialmente / nao. The
definitions start from those shown to the human annotators (see "Formato da
anotação humana" in the README), with clarifications (METHOD_VERSION 2). It runs only against a local Ollama.

Usage:
    python judge_qa.py anotacao/amostra_anotacao.json --modelo qwen3:14b > judge_qwen3-14b.json
    python judge_qa.py anotacao/amostra_anotacao.json --modelo qwen3:14b --limite 3 > test.json

Input: the annotation sample, {"itens": [{"id", "pergunta", "resposta", "passagem", ...}]}. Output (stdout):
{"config": {...}, "avaliacoes": [{"id", "clara", "correta", "especifica",
"natural", "justificativa", "segundos", "tokens_prompt", "tokens_saida"}, ...]}.
An item that fails (context exceeded, runaway answer) gets "erro" instead of
the marks. The terminal shows only progress, never the marks, so the human
annotators stay blind to the judge. Progress is saved after every item in
<input>.juiz_<model>.jsonl; running the same command again resumes, reusing
only items judged with the same configuration. The input file is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from passage_results import load_json, log
from select_passages import OllamaUnavailable, ensure_local_url, http_json, installed_models

METHOD_VERSION = 2
LEVELS = ["sim", "parcialmente", "nao"]
CRITERIA = ["clara", "correta", "especifica", "natural"]
MAX_OUTPUT_TOKENS = 8192
RETRY_WAIT_SECONDS = 10
HEARTBEAT_SECONDS = 30

SYSTEM_PROMPT = (
    "Você avalia perguntas e respostas geradas automaticamente a partir de passagens de projetos de pesquisa "
    "agropecuária, em português brasileiro. Siga os critérios literalmente e retorne somente o JSON solicitado."
)

# Based on the definitions and support examples shown to the human annotators, with the
# clarifications decided on 17/11/2026 and the tense rule of 14/11/2026.
INSTRUCTIONS = """Avalie a pergunta e a resposta abaixo, que foram geradas a partir da passagem.

Para cada critério, responda "sim", "parcialmente" ou "nao". Use "parcialmente" quando o critério é atendido em parte.

Critérios:
1. clara: a pergunta é bem escrita e tem uma só leitura possível.
   - "nao": erro de gramática que atrapalha o entendimento; frase cortada; duas perguntas numa só.
   - Erro pequeno que não atrapalha (ex.: uma vírgula): "sim".
2. correta: a resposta responde à pergunta, e a passagem sustenta a resposta. A resposta pode parafrasear a passagem.
   - "nao": a passagem não sustenta a resposta; a resposta está errada; a resposta fala de outra coisa que não a pergunta.
   - "parcialmente": a resposta traz informação sustentada pela passagem, mas deixa de responder a uma parte do que foi pedido.
   - Julgue só pela passagem, não pelo que você sabe do assunto.
3. especifica: alguém que não conhece o projeto entende a pergunta, e a resposta é definida.
   - Avalie este critério lendo a pergunta isoladamente, como se ela tivesse sido digitada num sistema de busca por alguém que não viu a passagem. Não use a passagem para descobrir a que a pergunta se refere.
   - "nao": depende de contexto ausente ("o sistema", "o projeto", "os tratamentos"); usa um rótulo interno ("tratamento 2", "subprojeto 3"); entrega a resposta, ou parte dela; a resposta é conhecimento geral, que se acerta sem buscar.
   - Citar o assunto, a cultura, o local ou o código do projeto para localizar o que se procura é uma pista legítima, não "entregar a resposta". Entregar a resposta é a pergunta já conter a informação que ela pede.
4. natural: é plausível que alguém da área formule a pergunta dessa maneira ao consultar o acervo.
   - "nao": parece a frase da passagem com um ponto de interrogação; é estranha ou artificial.
   - O tempo verbal no futuro não afeta este critério: uma pergunta no futuro ("Que cultivar será usada...?") pode ser natural.

"justificativa": explique em uma ou duas frases curtas os critérios que não receberam "sim".

Passagem:
{passagem}

Pergunta: {pergunta}
Resposta: {resposta}
"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        **{criterion: {"type": "string", "enum": LEVELS} for criterion in CRITERIA},
        "justificativa": {"type": "string"},
    },
    "required": CRITERIA + ["justificativa"],
    "additionalProperties": False,
}


def call_judge(args: argparse.Namespace, prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": args.modelo,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "stream": False,
        "format": OUTPUT_SCHEMA,
        "think": args.pensar,
        "keep_alive": "10m",
        "options": {
            "temperature": args.temperatura,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "seed": args.seed,
            "num_ctx": args.num_ctx,
            "num_predict": MAX_OUTPUT_TOKENS,
        },
    }
    attempt = 1
    while True:
        try:
            response = http_json(f"{args.ollama_url}/api/chat", payload=payload, timeout=args.timeout)
            break
        except OllamaUnavailable as error:
            log(f"    tentativa {attempt} falhou ({error}); nova tentativa em {RETRY_WAIT_SECONDS}s")
            time.sleep(RETRY_WAIT_SECONDS)
            attempt += 1
    content = response.get("message", {}).get("content", "")
    parsed = json.loads(content) if isinstance(content, str) and content.strip() else {}
    return parsed, response


class Heartbeat:
    """Logs a line every HEARTBEAT_SECONDS while a question is being judged, so a long call does not look stuck."""

    def __init__(self, question_id: str) -> None:
        self.question_id = question_id
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        started = time.monotonic()
        while not self.stop.wait(HEARTBEAT_SECONDS):
            log(f"    {self.question_id}: o modelo ainda está pensando ({time.monotonic() - started:.0f}s)")

    def __enter__(self) -> "Heartbeat":
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join()


def judge(item: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    prompt = INSTRUCTIONS.format(passagem=item["passagem"], pergunta=item["pergunta"], resposta=item["resposta"])
    started = time.monotonic()
    result: dict[str, Any] = {"id": item["id"]}
    try:
        parsed, response = call_judge(args, prompt)
    except Exception as error:  # timeout or HTTP error: recorded, not fatal
        result["erro"] = f"chamada: {error}"
        result["segundos"] = round(time.monotonic() - started, 1)
        return result
    prompt_tokens = response.get("prompt_eval_count") or 0
    output_tokens = response.get("eval_count") or 0
    result.update({"segundos": round(time.monotonic() - started, 1),
                   "tokens_prompt": prompt_tokens, "tokens_saida": output_tokens})
    if prompt_tokens + output_tokens >= args.num_ctx:
        # Ollama silently cuts prompts longer than num_ctx: the marks would come from a truncated passage.
        result["erro"] = "contexto_excedido"
    elif response.get("done_reason") == "length":
        result["erro"] = f"saida_passou_de_{MAX_OUTPUT_TOKENS}_tokens"
    elif not all(parsed.get(criterion) in LEVELS for criterion in CRITERIA):
        result["erro"] = "resposta_invalida"
    else:
        result.update({criterion: parsed[criterion] for criterion in CRITERIA})
        result["justificativa"] = parsed.get("justificativa", "")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("amostra_json", type=Path)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--pensar", action=argparse.BooleanOptionalAction, default=True,
                        help="Liga (--pensar, padrão) ou desliga (--no-pensar) o raciocínio do modelo.")
    # Sampling settings recommended by Qwen for the thinking mode (Qwen3-14B model card, "Best Practices":
    # temperature 0.6, top_p 0.95, top_k 20, min_p 0; no greedy decoding), fixed here
    # so they do not depend on the package defaults; the seed makes the run repeatable on this machine.
    parser.add_argument("--temperatura", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--limite", type=int, help="Avalia só as N primeiras perguntas (teste).")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    args.ollama_url = ensure_local_url(args.ollama_url)

    items = load_json(args.amostra_json)["itens"]
    if args.limite:
        items = items[: args.limite]
    if args.modelo not in installed_models(args.ollama_url, args.timeout):
        sys.exit(f"Modelo {args.modelo!r} não está instalado no Ollama.")

    config = {"versao": METHOD_VERSION, "modelo": args.modelo, "pensar": args.pensar, "temperatura": args.temperatura,
              "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p, "seed": args.seed, "num_ctx": args.num_ctx}
    fingerprint = hashlib.sha256(
        json.dumps([config, SYSTEM_PROMPT, INSTRUCTIONS, OUTPUT_SCHEMA], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "-", args.modelo)
    progress_path = args.amostra_json.with_name(f"{args.amostra_json.stem}.juiz_{safe_model}.jsonl")
    done: dict[str, dict[str, Any]] = {}
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("config") == fingerprint and "erro" not in record:
                done[record["id"]] = record
    log(f"Juiz: {args.modelo} | pensar: {args.pensar} | temperatura: {args.temperatura} | top_p: {args.top_p} | "
        f"top_k: {args.top_k} | min_p: {args.min_p} | seed: {args.seed} | contexto: {args.num_ctx}")
    log(f"Perguntas: {len(items)} | já avaliadas (reaproveitadas): {sum(item['id'] in done for item in items)}")
    log(f"Progresso salvo em: {progress_path}")

    results = []
    to_judge = sum(item["id"] not in done for item in items)
    judged_seconds: list[float] = []
    with progress_path.open("a", encoding="utf-8") as progress:
        for number, item in enumerate(items, start=1):
            prefix = f"[{number}/{len(items)}] {item['id']}"
            if item["id"] in done:
                result = done[item["id"]]
                log(f"{prefix} | reaproveitada")
            else:
                log(f"{prefix} | avaliando (passagem com {len(item['passagem'].split())} palavras)...")
                with Heartbeat(item["id"]):
                    result = judge(item, args)
                result["config"] = fingerprint
                progress.write(json.dumps(result, ensure_ascii=False) + "\n")
                progress.flush()
                # Marks and justification are not printed: the annotators stay blind to the judge.
                judged_seconds.append(result.get("segundos", 0))
                status = f"erro: {result['erro']}" if "erro" in result else "ok"
                tokens = (f"tokens: prompt {result['tokens_prompt']}, saída {result['tokens_saida']} (com raciocínio)"
                          if "tokens_prompt" in result else "")
                average = sum(judged_seconds) / len(judged_seconds)
                left = (to_judge - len(judged_seconds)) * average
                finish = datetime.now() + timedelta(seconds=left)
                log(f"{prefix} | {status} | {result.get('segundos', 0)}s | {tokens}")
                log(f"    média {average:.0f}s por pergunta | faltam {to_judge - len(judged_seconds)} "
                    f"(~{left / 60:.0f} min, previsão {finish:%H:%M})")
            results.append({key: value for key, value in result.items() if key != "config"})

    errors = sum(1 for r in results if "erro" in r)
    log(f"Concluído: {len(results) - errors} avaliadas, {errors} com erro")
    json.dump({"config": {**config, "config_hash": fingerprint}, "avaliacoes": results}, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

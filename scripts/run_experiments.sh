#!/usr/bin/env bash
# Прогоны экспериментов для notebooks/ML.ipynb (ноутбук только читает runs/).
# Нужны поднятый стек (docker compose up -d) и .env с LLM_API_KEY:
#   scripts/run_experiments.sh [index|retrieval|augment|ragas|all]    (по умолчанию all)
#
# Готовые прогоны и коллекции пропускаются, если их параметры не изменились; OVERWRITE=1 —
# пересчитать всё. Раздел ragas в конце досуживает оценки, где был сбой судьи (NaN).
# Имена коллекций и прогонов — контракт с ML.ipynb. Опорные прогоны — mode_<режим>: exp_chunks_512,
# k=10, candidates=15; остальные меняют один параметр (chunk_, cand_, k_, novlm_, corpus_, aug_).
# ragas_best_rep3 — 3 повтора лучшей конфигурации: BEST_MODE (пусто — лучший по MRR@10 среди
# mode_*), BEST_COLLECTION, BEST_K (пусто — из config.yaml). ragas_hybrid_rep3 — те же 3 повтора для
# hybrid, чтобы сравнивать его с реранкером на равных.
set -euo pipefail

cd "$(dirname "$0")/.."

SECTION="${1:-all}"
OVERWRITE="${OVERWRITE:-0}"
BEST_MODE="${BEST_MODE:-}"
BEST_COLLECTION="${BEST_COLLECTION:-exp_chunks_512}"
BEST_K="${BEST_K:-}"
RUNS_DIR="${RAG_PATHS__RUNS:-runs}"
DOCS_DIR=data/documents
MODES=(bm25 dense hybrid hybrid_rerank)
CLI=(uv run python -m rag.cli)

section() {  # section <заголовок> <оценка времени>
  printf '\n=== %s\n    оценка времени (CPU, грубо): %s\n' "$1" "$2"
}

helper() {  # служебные проверки на Python (читают runs/, config.yaml и Qdrant)
  uv run python - "$@" <<'PY'
import csv
import json
import sys
from pathlib import Path

from rag.config import get_settings

cmd, args = sys.argv[1], sys.argv[2:]
settings = get_settings()

if cmd in ("collection-check", "collection-mark"):  # runs docs коллекция size pictures
    runs, docs_dir, name, size, pictures = args
    files = sorted(
        p.name
        for p in Path(docs_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in settings.parsing.suffixes
    )
    need = {"chunk_size": int(size), "pictures": pictures == "1", "files": files}
    marker = Path(runs) / "_collections" / f"{name}.json"
    if cmd == "collection-mark":
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(need, ensure_ascii=False, indent=2), encoding="utf-8")
    elif not marker.exists():
        print("нет маркера успешной индексации")
    elif (saved := json.loads(marker.read_text(encoding="utf-8"))) != need:
        print(f"маркер {saved} не совпадает с нужным {need}")
    else:
        from rag.search.store import VectorStore, connect

        store = VectorStore(connect(settings.qdrant), name)
        indexed = {c.source_file for c in store.chunks()} if store.exists() else set()
        missing = sorted(set(files) - indexed)
        extra = sorted(indexed - set(files))
        if extra:
            print(f"ВНИМАНИЕ: в {name} есть файлы не из {docs_dir}: {extra}", file=sys.stderr)
        print(f"в коллекции нет файлов {missing}" if missing else "ok")
elif cmd == "best-mode":  # runs -> режим с лучшим mrr@10 (group all) или пусто
    scores = {}
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        path = Path(args[0]) / f"mode_{mode}" / "summary.csv"
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["metric"] == "mrr@10" and row["group"] == "all":
                        scores[mode] = float(row["value"])
    print(max(scores, key=scores.__getitem__) if scores else "")
elif cmd == "params-match":  # runs имя mode collection k -> ok | причина
    runs, name, mode, collection, k = args
    need = {"mode": mode, "collection": collection, "k": int(k or settings.retrieval.k)}
    params = json.loads((Path(runs) / name / "params.json").read_text(encoding="utf-8"))
    have = {key: params.get(key) for key in need}
    print("ok" if have == need else f"параметры {have} не совпадают с нужными {need}")
else:
    sys.exit(f"неизвестная команда: {cmd}")
PY
}

index_collection() {  # index_collection <коллекция> <chunk_size> <картинки 1|0>
  local name=$1 size=$2 pictures=$3 state
  local opts=()
  if [[ $pictures == 0 ]]; then
    opts=(--no-pictures)
  fi
  if [[ $OVERWRITE != 1 ]]; then
    state=$(helper collection-check "$RUNS_DIR" "$DOCS_DIR" "$name" "$size" "$pictures")
    if [[ $state == ok ]]; then
      echo "пропуск: коллекция $name уже проиндексирована"
      return
    fi
    echo "$name: $state — индексирую"
  fi
  echo "-> индексация $name (chunk_size $size)"
  "${CLI[@]}" index "$DOCS_DIR" --collection "$name" --chunk-size "$size" \
    ${opts[@]+"${opts[@]}"}
  helper collection-mark "$RUNS_DIR" "$DOCS_DIR" "$name" "$size" "$pictures"
}

invoke() {  # invoke <experiment|ragas> <имя прогона> [опции CLI]
  local cmd=$1 name=$2
  local extra=()
  shift 2
  # каталог есть: прерванный или устаревший прогон; CLI без --overwrite его не перезапишет
  if [[ -d $RUNS_DIR/$name ]]; then
    extra=(--overwrite)
  fi
  echo "-> $name"
  "${CLI[@]}" "$cmd" --name "$name" "$@" ${extra[@]+"${extra[@]}"}
}

run() {  # run <имя прогона> [опции experiment]
  local name=$1
  if [[ -f $RUNS_DIR/$name/summary.csv && $OVERWRITE != 1 ]]; then
    echo "пропуск: $name (уже есть $RUNS_DIR/$name/summary.csv)"
    return
  fi
  invoke experiment "$@"
}

ragas_run() {  # ragas_run <имя> <режим> <коллекция> <k или ""> [опции ragas]
  local name=$1 mode=$2 collection=$3 k=$4 state
  shift 4
  local opts=(--mode "$mode" --collection "$collection")
  if [[ -n $k ]]; then
    opts+=(--k "$k")
  fi
  if [[ -f $RUNS_DIR/$name/summary.csv && $OVERWRITE != 1 ]]; then
    state=$(helper params-match "$RUNS_DIR" "$name" "$mode" "$collection" "$k")
    if [[ $state == ok ]]; then
      echo "пропуск: $name (уже есть, параметры совпадают)"
      return
    fi
    echo "$name: $state — пересчёт"
  fi
  invoke ragas "$name" "${opts[@]}" "$@"
}

do_index() {
  section "Коллекции экспериментов" \
    "1–3 мин на коллекцию при готовом кэше разбора data/parsed; без кэша +20–40 мин на VLM"
  for size in 256 512 1024; do
    index_collection "exp_chunks_$size" "$size" 1
  done
  index_collection exp_chunks_512_novlm 512 0
}

do_retrieval() {
  section "Retrieval-прогоны (25 прогонов)" \
    "bm25/dense/hybrid — до 1 мин на прогон, hybrid_rerank — 2–6 мин; всего ~40–90 мин"
  for mode in "${MODES[@]}"; do
    run "mode_$mode" --collection exp_chunks_512 --mode "$mode" --k 10
  done
  for size in 256 1024; do
    run "chunk_$size" --collection "exp_chunks_$size" --mode hybrid_rerank --k 10
  done
  for n in 10 30; do
    run "cand_$n" --collection exp_chunks_512 --mode hybrid_rerank --k 10 \
      --candidates "$n"
  done
  for k in 3 5 8 12; do
    run "k_$k" --collection exp_chunks_512 --mode hybrid_rerank --k "$k"
  done
  for mode in "${MODES[@]}"; do
    run "novlm_$mode" --collection exp_chunks_512_novlm --mode "$mode" --k 10
  done
  for mode in bm25 dense hybrid_rerank; do
    # доли записаны строками: форматирование дробей в shell зависит от локали (0,25)
    for pair in 0:0 25:0.25 50:0.5; do
      run "corpus_${pair%%:*}_$mode" --collection exp_chunks_512 --mode "$mode" --k 10 \
        --corpus-fraction "${pair#*:}"
    done
  done
}

do_augment() {
  section "Аугментации запроса (11 прогонов, нужен LLM_API_KEY)" \
    "первый проход ~30–60 мин (вызовы LLM, кэш runs/_cache/augment.jsonl), повторный быстрее"
  run aug_en_bm25 --collection exp_chunks_512 --mode bm25 --k 10 --augment en
  for mode in hybrid hybrid_rerank; do
    for aug in en paraphrase typos hyde; do
      run "aug_${aug}_$mode" --collection exp_chunks_512 --mode "$mode" --k 10 \
        --augment "$aug"
    done
    run "aug_all_$mode" --collection exp_chunks_512 --mode "$mode" --k 10 \
      --augment en,paraphrase,typos,hyde
  done
}

do_ragas() {
  section "Ragas (6 прогонов, нужен LLM_API_KEY)" \
    "~5–15 мин на прогон (llm.concurrency запросов параллельно, потолок — llm.requests_per_minute), прогоны *_rep3 ~15–40 мин; всего ~1–2 ч"
  local best=$BEST_MODE name
  local names=()
  for mode in "${MODES[@]}"; do
    ragas_run "ragas_$mode" "$mode" exp_chunks_512 ""
    names+=("ragas_$mode")
  done
  ragas_run ragas_hybrid_rep3 hybrid exp_chunks_512 "" --repeats 3 --temperature 0.7
  names+=(ragas_hybrid_rep3)
  if [[ -z $best ]]; then
    best=$(helper best-mode "$RUNS_DIR")
    if [[ -z $best ]]; then
      echo "пропуск: ragas_best_rep3 — нет $RUNS_DIR/mode_*/summary.csv; сначала" \
        "scripts/run_experiments.sh retrieval (или задайте BEST_MODE)"
    else
      echo "лучший режим по MRR@10 среди $RUNS_DIR/mode_*: $best"
    fi
  fi
  if [[ -n $best ]]; then
    ragas_run ragas_best_rep3 "$best" "$BEST_COLLECTION" "$BEST_K" --repeats 3 --temperature 0.7
    names+=(ragas_best_rep3)
  fi

  section "Ragas: досуживание оценок со сбоем судьи (NaN) по answers.jsonl" \
    "секунды на прогон без сбоев; ~10–30 с на каждую пропущенную оценку"
  for name in "${names[@]}"; do
    if [[ -f $RUNS_DIR/$name/summary.csv && -f $RUNS_DIR/$name/answers.jsonl ]]; then
      "${CLI[@]}" ragas-rejudge --name "$name"
    fi
  done
}

case "$SECTION" in
  index) do_index ;;
  retrieval) do_retrieval ;;
  augment) do_augment ;;
  ragas) do_ragas ;;
  all)
    do_index
    do_retrieval
    do_augment
    do_ragas
    ;;
  *)
    echo "использование: scripts/run_experiments.sh [index|retrieval|augment|ragas|all]" >&2
    exit 2
    ;;
esac
echo "Готово: раздел $SECTION"

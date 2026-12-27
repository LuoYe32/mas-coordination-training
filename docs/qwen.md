# Qwen2.5-Instruct на одном узле с 8 A100

Запускайте из корня mas-coordination-training один процесс в выделении с 8 видимыми GPU. Скрипт сам вызывает torchrun. Нужны Linux, совместимые CUDA и PyTorch, зависимости requirements-train.txt и DeepSpeed. Модель должна быть локальной в формате Hugging Face с индексом safetensors. Используйте один неизменяемый снимок Instruct и сохраните его revision вместе с версиями зависимостей. Проверка архитектуры и наличия файлов не проверяет содержимое весов или вариант Instruct.

| Профиль | Веса BF16 на GPU при идеальном разделении, GiB | Параметров LoRA |
|---|---:|---:|
| 32 | 7.63 | 67 108 864 |
| 72 | 16.93 | 105 267 200 |

Расчёт включает эмбеддинги и отдельную выходную матрицу. Размеры взяты из [конфига 32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json) и [конфига 72B](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/config.json). К весам добавятся активации, логиты, адаптер, градиенты, оптимизатор, сборка слоёв и буферы связи. Отдельно проверьте RAM и диск при сохранении. Данные токенизируются и хранятся каждым процессом. Пик VRAM надо измерить на узле.

Оба профиля используют одинаковые стартовые гиперпараметры, чтобы сопоставить размеры моделей. Общий LoRA для двух ролей, r=8, alpha=16, семь проекций внимания и MLP, LR 5e-5, seed 42, 1 эпоха, 1 пример на GPU × 8 GPU × 4 накопления = 32 действия на полный шаг. Значения требуют проверки на validation.

## Проверка и запуск

Замените пути. Для 72B поменяйте SIZE и путь к модели. Запускайте этапы по очереди.

```bash
SIZE=32
MODEL=/models/Qwen2.5-32B-Instruct
DATA=outputs/shared-v2
RUN=outputs/qwen-$SIZE-v1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python -m scripts.qwen "$SIZE" budget
python -m scripts.qwen "$SIZE" check --model "$MODEL" --data "$DATA"
python -m scripts.qwen "$SIZE" smoke --model "$MODEL" --data "$DATA" --out "$RUN-check"
python -m scripts.qwen "$SIZE" smoke --model "$MODEL" --data "$DATA" --out "$RUN-check" --resume
```

check читает shared_train.jsonl токенизатором указанной модели, проверяет обе роли, шаблон и лимит 4096 без обрезки. При необходимости передайте одинаковый --limit всем командам. smoke повторяет по одному самому длинному примеру каждой роли в отдельном каталоге, делает два шага с сохранением и при --resume продолжает до третьего. Это проверка восстановления с изменённым горизонтом расписания LR. Качество по ней не оценивают.

Проверьте checkpoint-3/trainer_state.json, adapter_model.safetensors, повторную загрузку адаптера для обеих ролей и восемь memory-step3-rank*.json. Возьмите максимум peak_reserved_bytes по процессам и дополнительно проверьте nvidia-smi во время запуска. PyTorch не учитывает все внешние аллокации. При нехватке памяти проверьте длины и повторите на 32B. Не используйте адаптер smoke для итогового прогона.

```bash
python -m scripts.qwen "$SIZE" train --model "$MODEL" --data "$DATA" --out "$RUN"
```

При прерывании повторите последнюю команду с --resume. По умолчанию сохранение каждые 100 шагов, хранятся два чекпоинта. Для восстановления нужен полный checkpoint с состоянием оптимизатора, неизменные данные, конфиг, путь модели и число процессов. Если чекпоинтов ещё нет, используйте новый RUN. Для замеров сравнивайте исходную модель и этот же снимок с адаптером на одинаковых отложенных задачах и бюджетах.

Для основного обучения можно задать --epochs и --save-steps. При наличии shared_validation.jsonl в корень запуска экспортируется адаптер с минимальным eval_loss. В режиме smoke проверяется только обучение и восстановление.

## Один узел и экспорт mas_labeling v1

Запускать после освобождения GPU сервером разметки. Это обучение в BF16. Укажите локальные исходные веса Qwen2.5-Instruct BF16, а не квантованный снимок vLLM. Запускайте один процесс этой команды в выделении узла. Не запускайте восемь отдельных копий скрипта.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
SIZE=32
GPUS=8
MODEL=/models/Qwen2.5-32B-Instruct
SOURCE=/path/to/labeling/run/sft
DATA=outputs/pilot-data
RUN=outputs/pilot-qwen
python -m scripts.prepare_shared "$SOURCE" "$DATA"
args=(--gpus "$GPUS" --model "$MODEL" --data "$DATA" --config "configs/qwen${SIZE}.toml" --zero3 configs/zero3.json --limit 8192)
python -m scripts.qwen "$SIZE" check "${args[@]}"
python -m scripts.qwen "$SIZE" smoke "${args[@]}" --out "$RUN-check"
python -m scripts.qwen "$SIZE" smoke "${args[@]}" --out "$RUN-check" --resume
```

После проверки логов и запаса памяти запустить из той же оболочки:

```bash
python -m scripts.qwen "$SIZE" train "${args[@]}" --out "$RUN" --epochs 1 --save-steps 10
```

При смене числа GPU пересчитайте эффективный batch через команду budget с тем же --gpus и --config. Значения памяти в таблице выше приведены для 8 GPU. Меняйте gradient_accumulation_steps в TOML, если нужно сохранить размер batch. Оценка числа параметров адаптера в budget рассчитана для семи проекций из стандартных профилей.

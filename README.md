# Классификация видео HowTo100M

Проект выполняет zero-shot-классификацию видео по кадрам с помощью модели `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`. Модель не дообучается: она получает кадр и текстовый промпт, генерирует название класса, после чего ответы по кадрам агрегируются в оценку классов для всего видео.

## Датасет и подготовка

[HowTo100M](https://openaccess.thecvf.com/content_ICCV_2019/papers/Miech_HowTo100M_Learning_a_Text-Video_Embedding_by_Watching_Hundred_Million_Narrated_ICCV_2019_paper.pdf) — крупный корпус видеоинструкций: оригинальная работа описывает около 1,22 млн видео с YouTube и 136 млн фрагментов, сопоставленных с речевыми подписями. В этом проекте используется опубликованная на Hugging Face выборка [`TornadoLabs/howto100m`](https://huggingface.co/datasets/TornadoLabs/howto100m), а не весь оригинальный корпус.

Скрипт подготовки оставляет записи категории `Pets and Animals`, у которых задана подкатегория и доступна прямая ссылка на видео, и удаляет дубликаты по `video_id`. Загрузчик пропускает категории менее чем с пятью видео и файлы размером более 1 ГБ. Видео хранятся в `data/video/<категория>/`; по этой выборке классификатор определяет восемь классов животных, заданных в `src/smolvlm_video_classifier.py`.

При классификации кадры извлекаются примерно с частотой 0,1 кадра в секунду. Ответ модели сопоставляется с названием класса; оценки ответов усредняются по кадрам. Если ответ не совпадает ни с одним названием класса, он учитывается как равномерная оценка для всех классов. Текст промпта выбирается из `prompts/`.

## Установка

Для запуска требуется Python 3.10 или новее. Ниже команды для Windows PowerShell из корня проекта; PyTorch устанавливается отдельно, чтобы при необходимости можно было выбрать сборку, совместимую с CUDA.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch
.\.venv\Scripts\python.exe -m pip install "transformers>=4.47" opencv-python Pillow numpy tqdm pandas huggingface_hub pyarrow matplotlib
```

Если планируется использовать GPU, установите сборку PyTorch для своей версии CUDA по инструкции на [официальной странице PyTorch](https://pytorch.org/get-started/locally/). Классификатор автоматически выбирает CUDA, если она доступна, и иначе работает на CPU. При первом запуске Hugging Face загрузит веса модели.

Зависимости перечислены по использованию в коде: `torch`, `transformers`, `opencv-python`, `Pillow`, `numpy` и `tqdm` нужны для классификации; `pandas`, `huggingface_hub` и `pyarrow` — для подготовки метаданных из Parquet; `matplotlib` — для сохранения матрицы ошибок. Модули стандартной библиотеки Python устанавливать отдельно не нужно.

## Запуск

Все команды выполняются из корня репозитория.

1. Подготовить метаданные HowTo100M и CSV с доступными видео:

   ```powershell
   .\.venv\Scripts\python.exe src\prepare_metadata.py
   ```

2. Скачать доступные видео в `data/video/` (этот шаг можно пропустить, если видео уже находятся там):

   ```powershell
   .\.venv\Scripts\python.exe src\load_video.py
   ```

3. Классифицировать видео по промпту `prompts/prompt1.txt`:

   ```powershell
   .\.venv\Scripts\python.exe src\main.py prompt1
   ```

   Промежуточные оценки сохраняются в `results/prompt1_middle/`.

4. Рассчитать метрики и создать матрицу ошибок:

   ```powershell
   .\.venv\Scripts\python.exe src\metrics.py prompt1
   ```

   Скрипт также сохраняет `results/top_k_accuracy.csv` и `results/prompt1_error_matrix.png`. Сейчас имя JSON, создаваемого этим скриптом, — `results/prompt1_metrix.json` (опечатка в `src/metrics.py`); приведённый ниже снимок результатов находится в `results/prompt1_metrics.json`.

5. Необязательно: сохранить примеры правильно и неправильно классифицированных кадров в `examples/`:

   ```powershell
   .\.venv\Scripts\python.exe src\example.py prompt1
   ```

Чтобы использовать другой промпт, добавьте файл `prompts/<имя>.txt` и передайте его имя без расширения в `main.py`, `metrics.py` или `example.py`.

## Результаты

Метрики ниже взяты из `results/prompt1_metrics.json`. Они рассчитаны на 178 видео; macro-метрики усредняются по классам.

| Метрика | Результат |
| --- | ---: |
| Всего видео | 178 |
| Оценено видео | 178 |
| Accuracy | 46,63% |
| Macro precision | 63,26% |
| Macro recall | 34,88% |
| Macro F1 | 36,46% |

### Top-k accuracy

По горизонтали показано число лучших предсказаний `k`, по вертикали — `accuracy` от 0 до 1.

```mermaid
xychart-beta
    title "Top-k accuracy"
    x-axis "k" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "Accuracy" 0 --> 1
    line [0.4663, 0.6461, 0.7640, 0.8820, 0.8989, 0.9438, 0.9719, 1.0000]
```

### Матрица ошибок

Матрица нормирована по истинным классам: строки соответствуют предсказанным классам, столбцы — истинным; цвет показывает долю от 0 до 100%.

![Матрица ошибок классификации prompt1](results/prompt1_error_matrix.png)
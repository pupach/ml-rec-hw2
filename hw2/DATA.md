# Данные Дзена

**Студент:** Левков Александр Александрович

Архив: https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0

1. Скачайте `zen_dataset.tar.gz` и распакуйте (`tar -xzf zen_dataset.tar.gz`).
2. Поместите `user_ratings.gz` и `item_meta.gz` в `hw2/data/` или задайте `ZEN_DATA_DIR` на папку, в которой лежат оба файла. В PowerShell: `$env:ZEN_DATA_DIR = 'C:\path\to\zen_dataset'`. В bash: `export ZEN_DATA_DIR=/path/to/zen_dataset`.
3. Запускайте из папки `hw2`: `python -m pip install -r requirements.txt`, затем `jupyter lab` и Run All для `experiments.ipynb`. Для командной строки: `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 experiments.ipynb`.
4. **GPU.** При наличии NVIDIA GPU и совместимого драйвера рекомендуется установить CUDA-сборку PyTorch, например для протестированного окружения: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126`. Выполните это перед установкой остальных зависимостей. По умолчанию `Config(device='auto')` автоматически использует CUDA для ALS, плотного cosine и CatBoost. `Config(device='CPU')` отключает GPU. Если CUDA недоступна, ALS и CatBoost сразу выбирают CPU. Если обучение на выбранном устройстве завершается ошибкой, она показывается без перехвата и повторного обучения. Некоторые метрики CatBoostRanker вычисляются на CPU даже при GPU-обучении.

Исходные данные, локальные кеши, веса моделей и персональные выдачи не следует загружать в GitHub. Скрипт `models/data.py` читает архив потоково, фиксирует seed 42, выбирает пользователей только по train и сохраняет их testRatings. Каталог строится только по истории и метаданным. Первый запуск создаёт локальные кеши в `cache/`. Удалите их для чистого повторения, особенно если изменили параметры или данные.

Проверки на небольших синтетических данных (архив не нужен): `python -m unittest discover -s tests -v`. Проверенная среда: Python 3.13.9, RTX 4070 Laptop GPU (8 ГБ), PyTorch 2.6.0+cu126, CatBoost 1.2.10. Зерно 42 фиксировано; GPU-обучение может давать малые численные различия. Точные версии зависимостей в requirements.txt.

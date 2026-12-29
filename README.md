# MOBOD GNN 2026

Из корня репозитория выполните команды:

```bash
brew install uv libomp
uv venv --python 3.11.17
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python reproduce.py --data data --work work --output work/submission.csv
cmp submission.csv work/submission.csv
```

`reproduce.py` строит признаки, обучает модели и сохраняет прогнозы в `work/submission.csv`. Метрики ансамбля записываются в `work/submission.json`, метрики отдельных моделей — в `work/runs`. Метрики контрольного запуска лежат в `metrics` и `submission.json`.

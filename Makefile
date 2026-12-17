.PHONY: tudo apresentar
tudo:
	uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/Dengue.ipynb
	$(MAKE) apresentar

apresentar:
	uv run python scripts/apresentar.py

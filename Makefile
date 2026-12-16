.PHONY: tudo
tudo:
	@set -e; for n in notebooks/*.ipynb; do uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 $$n; done

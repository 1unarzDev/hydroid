PY ?= .venv/bin/python

.PHONY: dashboard test test-fast
dashboard:
	$(PY) -m bench.dashboard

test:
	$(PY) -m pytest test lab/tests world/tests bench/tests -q -p no:cacheprovider -n 8

test-fast:
	$(PY) -m pytest world/tests bench/tests lab/tests/test_data.py -q -p no:cacheprovider

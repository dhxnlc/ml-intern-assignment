PYTHON ?= python

.PHONY: install train stream test

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) notebook_runtime.py train --notebook model.ipynb

stream:
	$(PYTHON) stream_pipeline.py --notebook model.ipynb --interval 0.01

test:
	$(PYTHON) -m unittest discover -s tests -v

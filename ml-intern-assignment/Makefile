PYTHON ?= python

.PHONY: install train stream test

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) train_model.py

stream:
	$(PYTHON) stream_pipeline.py --interval 0.01

test:
	$(PYTHON) -m unittest discover -s tests -v

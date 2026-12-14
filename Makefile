.PHONY: install etl detect all dashboard test

install:
	pip install -r requirements.txt && pip install -e .

etl:
	python -m anomaly.etl

detect:
	python -m anomaly.detect

all: etl detect

dashboard:
	streamlit run app/dashboard.py

test:
	pytest -q

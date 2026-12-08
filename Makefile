.PHONY: install lint test train train-quick serve docker

install:
	pip install -e ".[dev,tf]"

lint:
	ruff check .

test:
	pytest -q

train:
	salescast-train

train-quick:
	salescast-train --quick

serve:
	salescast-serve

docker:
	docker build -t salescast:local .

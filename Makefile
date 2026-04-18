.PHONY: all install data train quantize eval demo

all: data train quantize eval

install:
	pip install -r requirements.txt

data:
	python generate_data.py

train:
	python train.py

quantize:
	python quantize.py

eval:
	python eval.py

demo:
	python demo.py

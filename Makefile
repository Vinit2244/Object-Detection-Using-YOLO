PYTHON = python3
VENV_DIR = venv
VENV_PIP = $(VENV_DIR)/bin/pip
VENV_PYTHON = $(VENV_DIR)/bin/python
REQUIREMENTS = requirements.txt
MAIN_SCRIPT = src/main.py
DATASET_PATH = ../dataset
MODEL = yolov9c.pt
FPS_SAMPLE = 5
MODE = cam # or 'vid'

# Create virtual environment
.PHONY: venv
venv:
	$(PYTHON) -m venv $(VENV_DIR)

# Install requirements
.PHONY: install
install: venv
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r $(REQUIREMENTS)

# Run the main script
.PHONY: run
run: $(VENV_DIR)
	$(VENV_PYTHON) $(MAIN_SCRIPT) --mode $(MODE) --model $(MODEL) --dataset_path $(DATASET_PATH) --fps_sample $(FPS_SAMPLE)

#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = nygaardcodecommentclassification
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python
# Default values for API test target; allow override via environment
BASE ?= http://localhost:9001
OUT_DIR ?= $(CURDIR)
export BASE OUT_DIR

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	uv sync --all-extras


## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format


## Run tests
.PHONY: test
test:
	python -m pytest tests


## Run quick API curl tests and save outputs
.PHONY: api-curl-tests
api-curl-tests:
	@echo "Running API curl tests. BASE=$(BASE) OUT_DIR=$(OUT_DIR)"
	@BASE=$(BASE) OUT_DIR=$(OUT_DIR) bash $(CURDIR)/tests/run_api_curl_tests.sh


## Run API curl tests and pretty-print JSON bodies using `jq` (if available)
.PHONY: api-curl-tests-jq
api-curl-tests-jq: api-curl-tests
	@command -v jq >/dev/null 2>&1 || { echo "jq not found, skipping pretty-printing"; exit 0; }
	@echo "Formatting JSON bodies in OUT_DIR (default 'scripts')..."
	@OUT_DIR=${OUT_DIR:-.}; \
	f=$$(ls -1 $$OUT_DIR/api_curl_*.txt 2>/dev/null | tail -n 1 || true); \
	if [ -n "$$f" ]; then \
		echo "Formatting file: $$f"; \
		awk 'BEGIN{p=0} /^$$/{p=1; next} p{print}' "$$f" | jq . > "$$f.json" 2>/dev/null || true; \
	else \
		echo "No api_curl_*.txt file found in $$OUT_DIR"; \
	fi; \
	echo "Done. Pretty-printed outputs in $$OUT_DIR/*.json"


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION)
	@echo ">>> New uv virtual environment created. Activate with:"
	@echo ">>> Windows: .\\\\.venv\\\\Scripts\\\\activate"
	@echo ">>> Unix/macOS: source ./.venv/bin/activate"


## Build Docker image for API backend
.PHONY: docker-build
docker-build:
	sudo docker build -f Dockerfile.backend -t api:latest .


## Run Docker container with GPU support
## Loads environment variables from .env file
.PHONY: docker-run
docker-run:
	@test -f .env || (echo "Error: .env file not found" && exit 1)
	sudo docker run -it --rm --gpus "device=0" -p 9001:9001 --env-file .env api:latest
	

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) nygaardcodecommentclassification/dataset.py


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

# Run from the root of the submission.
export OMP_NUM_THREADS ?= 1
export OPENBLAS_NUM_THREADS ?= 1
.PHONY: venv test slides
PYTHON ?= python3
PY := .venv/bin/python

# LightGBM's macOS wheel links @rpath/libomp.dylib; reuse the copy bundled with scikit-learn.
# It is set inline on each command because macOS strips DYLD_* variables when make starts /bin/sh.
ifeq ($(shell uname -s),Darwin)
PY := DYLD_FALLBACK_LIBRARY_PATH="$(CURDIR)/.venv/lib/python3.14/site-packages/sklearn/.dylibs" .venv/bin/python
endif

venv: .venv/.installed
.venv/.installed: requirements.txt
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	touch .venv/.installed

test:
	$(PY) -m pytest -q

slides:
	$(PY) report/slides/build.py

.PHONY: public-check serve-public bank-public
public-check:
	$(PY) -m demo.challenge

serve-public:
	$(PY) -m demo.public --serve

bank-public:
	$(PY) -m demo.public --bank

.PHONY: checkout-public
checkout-public:
	$(PY) -m demo.checkout

.PHONY: direct-check serve-direct bank-direct
direct-check:
	$(PY) -m demo.challenge --direct
	$(PY) -m demo.checkout --direct

serve-direct:
	$(PY) -m demo.public --serve --direct

bank-direct:
	$(PY) -m demo.public --bank --direct

.PHONY: verify-receipts
RECEIPTS ?= data/dev/public-rehearsal-v3/receipts/decisions.jsonl
verify-receipts:
	$(PY) -m kya.receipts verify --log "$(RECEIPTS)" $(if $(KID),--expect-kid "$(KID)")

.PHONY: demo
demo: venv
	$(PY) -m demo.live

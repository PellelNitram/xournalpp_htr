docs:
	uv run --group docs mkdocs build --clean

tests-installation:
	uv run pytest -v -k "installation"

tests-all:
	uv run pytest -v --durations=0

tests-not-slow:
	uv run pytest -v --durations=0 -m "not slow"

tests-plugin:
	uv run pytest -v tests/test_plugin_lua.py

tests-docker:
	uv run --no-project --python 3.11 --with pytest --with testcontainers pytest -m slow tests/test_docker.py -v -s --log-cli-level=INFO

# The release binary (ADR 009). On Linux it is built in a container, which needs
# Docker; on Windows it is built directly.
BUILD_IMAGE = xournalpp-htr-build
# Embedded in the binary, with the commit; the release workflows set it.
RELEASE_VERSION ?= dev

build-image:
	docker build -t $(BUILD_IMAGE) - < packaging/linux_build.Dockerfile

check-plugin-syntax: build-image
	docker run --rm -v "$(CURDIR)/plugin:/plugin:ro" $(BUILD_IMAGE) sh -c 'luac5.3 -p /plugin/*.lua'

ifeq ($(OS),Windows_NT)
build-binary:
	uv run python scripts/build_windows.py
else
build-binary: build-image
	mkdir -p dist
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(CURDIR):/src:ro" -v "$(CURDIR)/dist:/out" \
		-e HOME=/tmp -e UV_PROJECT_ENVIRONMENT=/tmp/venv \
		-e UV_PYTHON=3.11 -e UV_PYTHON_PREFERENCE=only-managed \
		-e RELEASE_VERSION="$(RELEASE_VERSION)" -e COMMIT="$$(git rev-parse --short=7 HEAD)" \
		$(BUILD_IMAGE) bash /src/packaging/build_linux.sh
endif

smoke-test-binary:
	uv run python scripts/smoke_test_binary.py

# Installs the locally built zip for your user, like a release.
install-local:
ifeq ($(OS),Windows_NT)
	powershell -NoProfile -ExecutionPolicy Bypass -File packaging/install.ps1 -FromZip dist/xournalpp-htr-windows-x86_64.zip
else
	bash packaging/install.sh --from-zip "dist/xournalpp-htr-linux-$$(uname -m).zip"
endif

# Installs, updates and uninstalls the zip in a throwaway home directory.
install-test:
	uv run python scripts/install_test.py

run-pre-commit-hooks:
	pre-commit run --all-files

serve-data-annotation-tool:
	uv run python -m http.server 8000 --directory tools/data_annotation_tool

.PHONY: docs tests-plugin tests-installation tests-all tests-not-slow run-pre-commit-hooks serve-data-annotation-tool build-image check-plugin-syntax build-binary smoke-test-binary install-local install-test

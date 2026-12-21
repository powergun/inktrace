# Bare `just` errors; name a recipe.
[private]
default:
    @echo "ERROR: no recipe specified"
    @exit 1

set shell := ["bash", "-euo", "pipefail", "-c"]
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]

test:
    @uv run pytest

lint:
    @uv run ruff check .
    @uv run ruff format --check .

fmt:
    @uv run ruff format .

# trace PNG drawings: just trace art/ --llm PROVIDER/MODEL
trace *ARGS:
    @uv run inktrace {{ARGS}}

retmp:
    coreutils rm -rf .tmp
    coreutils mkdir -p .tmp/in
    coreutils mkdir -p .tmp/out

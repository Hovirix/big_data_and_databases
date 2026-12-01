default:
    @just --list

sync:
    uv sync --locked

test:
    uv run --locked python -m unittest discover -v

package destination="telco-analysis.zip":
    uv run --locked python -c 'import sys; from legacy.src.package_project import package; package(sys.argv[1])' "{{destination}}"

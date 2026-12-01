default:
    @just --list

sync:
    uv sync --locked

test:
    uv run --locked python -m unittest discover -v

audit:
    uv run --locked python -m src.audit_project

view:
    uv run --locked python -m src.view_data

report:
    uv run --locked --with-requirements requirements-reporting.txt python -m src.report_analysis
    uv run --locked --with-requirements requirements-reporting.txt python -m src.make_figures_extra
    uv run --locked python -m src.write_evidence_notes

package destination="telco-analysis.zip":
    uv run --locked python -c 'import sys; from src.package_project import package; package(sys.argv[1])' "{{destination}}"

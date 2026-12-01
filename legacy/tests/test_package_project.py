from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from legacy.src.package_project import package


class PackageProjectTest(unittest.TestCase):
    def test_package_excludes_local_state_and_archives_but_keeps_evidence(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            included = [
                "README.md", ".envrc", ".gitignore", "legacy/src/prepare.py",
                "data/Telco-Customer-Churn.csv", "knime/core.knwf",
                "outputs/python_reference/final/models/model.joblib",
                "outputs/modelling/final/test_metrics.csv",
            ]
            excluded = [
                ".git/config", ".direnv/state", ".venv/pyvenv.cfg",
                "legacy/src/__pycache__/prepare.pyc", "working/draft.txt",
                "old.zip", ".DS_Store",
            ]
            for name in included + excluded:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"evidence")

            with patch("legacy.src.package_project.ROOT", root):
                destination = package()
                self.assertEqual(destination, root / "telco-analysis.zip")
                with ZipFile(destination) as archive:
                    self.assertEqual(
                        set(archive.namelist()),
                        {f"{root.name}/{name}" for name in included},
                    )
                # A non-ZIP suffix must not cause the package to include itself.
                custom = package(root / "custom.archive")
                with ZipFile(custom) as archive:
                    self.assertEqual(
                        set(archive.namelist()),
                        {f"{root.name}/{name}" for name in included},
                    )

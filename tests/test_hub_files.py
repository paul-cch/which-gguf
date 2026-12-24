"""The Hub viewer treats every configuration as Parquet, including a stray CSV."""

import tempfile
import unittest
from pathlib import Path

from tools.hub_files import check, files


class HubTables(unittest.TestCase):
    def test_published_tables(self):
        check("dataset", files("dataset"))

    def test_csv_is_download_only(self):
        manifest = files("dataset")
        with tempfile.TemporaryDirectory() as directory:
            card = Path(directory) / "README.md"
            card.write_text(
                "---\nconfigs:\n  - config_name: scoring_memory\n"
                "    data_files:\n      - split: test\n"
                "        path: verification/scoring-memory.csv\n---\n"
            )
            with self.assertRaisesRegex(ValueError, "must be Parquet"):
                check("dataset", {**manifest, "README.md": card})

    def test_renamed_csv(self):
        manifest = files("dataset")
        manifest["data/context_loaded.parquet"] = manifest[
            "verification/context-loaded.csv"
        ]
        with self.assertRaisesRegex(ValueError, "Invalid Parquet header"):
            check("dataset", manifest)

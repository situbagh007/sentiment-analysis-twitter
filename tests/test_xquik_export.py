import json
import tempfile
import unittest
from pathlib import Path

from xquik_export import load_xquik_rows


class XquikExportTest(unittest.TestCase):
    def test_loads_nested_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            export_path = Path(temp_dir) / "xquik.json"
            export_path.write_text(
                json.dumps({"data": [{"full_text": "Great launch", "sentiment": "positive"}]}),
                encoding="utf-8",
            )

            rows = load_xquik_rows(export_path)

        self.assertEqual(rows, [{"tweet": "Great launch", "sentiment": "positive"}])

    def test_loads_jsonl_without_label(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            export_path = Path(temp_dir) / "xquik.jsonl"
            export_path.write_text('{"text":"First"}\n{"tweet":"Second"}\n', encoding="utf-8")

            rows = load_xquik_rows(export_path)

        self.assertEqual(rows, [{"tweet": "First"}, {"tweet": "Second"}])

    def test_rejects_missing_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            export_path = Path(temp_dir) / "xquik.json"
            export_path.write_text(json.dumps({"data": [{"id": "1"}]}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "tweet text"):
                load_xquik_rows(export_path)


if __name__ == "__main__":
    unittest.main()

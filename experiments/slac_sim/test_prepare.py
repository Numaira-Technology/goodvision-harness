"""Exercise a fresh model directory without making network requests."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare


class ModelSetupTests(unittest.TestCase):
    def setUp(self):
        manifest = prepare.here / "checksums.json"
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        self.rows = [
            r for r in rows if r["file"].startswith(("config/cs66/", "config/cs612/"))
        ]
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "elite"

    def test_clean_shared_directory_and_cached_hash(self):
        expected = {
            r["file"]: (prepare.fp(r["id"]) / r["file"]).read_bytes() for r in self.rows
        }
        self.assertIn("config/cs66/visual_parameters.yaml", expected)

        def respond(url, timeout):
            for series in ("cs66", "cs612"):
                self.assertTrue((self.root / "config" / series).is_dir())
            return io.BytesIO(expected["config/" + url.split("/config/")[1]])

        with patch("prepare.fp", return_value=self.root):
            with patch("prepare.urlopen", side_effect=respond) as request:
                prepare.fetch_models(self.rows)
                prepare.fetch_models(self.rows)
                self.assertEqual(request.call_count, len(expected))
            target = self.root / "config/cs66/visual_parameters.yaml"
            target.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differs from manifest"):
                prepare.fetch_models(self.rows)

    def test_invalid_manifest_stops_before_download(self):
        row = self.rows[0]
        with (
            patch("prepare.fp", return_value=self.root),
            patch("prepare.urlopen") as get,
        ):
            for bad in ("../escape", "/root", "D:/outside", r"..\outside"):
                with self.subTest(bad), self.assertRaisesRegex(ValueError, "path"):
                    prepare.fetch_models([row, row | {"file": bad}])
            with self.assertRaisesRegex(ValueError, "source"):
                prepare.fetch_models([row | {"source": "https://example.invalid/"}])
            get.assert_not_called()

    def test_wrong_download_hash_never_installed(self):
        row = self.rows[0]
        with (
            patch("prepare.fp", return_value=self.root),
            patch("prepare.urlopen", return_value=io.BytesIO(b"truncated")),
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            prepare.fetch_models([row])
        self.assertFalse((self.root / row["file"]).exists())

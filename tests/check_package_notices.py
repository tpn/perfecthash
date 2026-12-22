# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Verify that a split pair of notices cannot pass the archive check."""

import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PackageNoticesTest(unittest.TestCase):
    def test_notice_pair(self):
        checker = ROOT / "scripts/check-package-notices.py"
        with tempfile.TemporaryDirectory() as directory:
            for second in ("package", "other"):
                with self.subTest(second=second):
                    with zipfile.ZipFile(
                        Path(directory) / "release.zip", "w"
                    ) as archive:
                        archive.write(ROOT / "LICENSE", "package/LICENSE")
                        notice = "THIRD-PARTY-NOTICES.md"
                        archive.write(ROOT / notice, f"{second}/{notice}")
                    result = subprocess.run(
                        [sys.executable, str(checker), directory],
                        capture_output=True,
                        text=True,
                    )
                    if second == "package":
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("both license files together", result.stderr)


if __name__ == "__main__":
    unittest.main()

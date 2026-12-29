import os
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vsm import VSM, _extract_filename  # noqa: E402


def _make_vsm_folder(folder_path, sample_name):
    folder_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Field(Oe)": [[0.0, 1.0]],
            "Moment(emu)": [[0.0, 0.5]],
        }
    ).to_pickle(folder_path / f"{sample_name}.pkl")
    (folder_path / f"{sample_name}_Log.txt").write_text(
        "line0\n"
        "line1\n"
        "line2\n"
        "line3\n"
        "Profile: TestProfile\n"
        "line5\n"
        "line6\n"
        "\n"
        "Hysteresis began at 12:00:00\n",
        encoding="utf-8",
    )


class TestExtractFilename(unittest.TestCase):
    def test_any_number_of_forward_slashes(self):
        cases = [
            ("SampleA (ProfileData)", "SampleA"),
            ("data/SampleA (ProfileData)", "SampleA"),
            ("/SampleA (ProfileData)", "SampleA"),
            ("./SampleA (ProfileData)", "SampleA"),
            ("a/b/SampleA (ProfileData)", "SampleA"),
            ("/a/b/SampleA (ProfileData)", "SampleA"),
            ("/a/b/c/d/e/SampleA (ProfileData)", "SampleA"),
        ]
        for folder, expected in cases:
            with self.subTest(folder=folder):
                self.assertEqual(_extract_filename(folder), expected)

    def test_trailing_slashes_and_windows_separators(self):
        cases = [
            ("SampleA (ProfileData)/", "SampleA"),
            ("data/SampleA (ProfileData)///", "SampleA"),
            (r"C:\data\SampleA (ProfileData)", "SampleA"),
            (r"C:\data\2026\SampleA (ProfileData)\\", "SampleA"),
            (r"data\sub/SampleA (ProfileData)/", "SampleA"),
            (Path("a/b/c/SampleA (ProfileData)"), "SampleA"),
        ]
        for folder, expected in cases:
            with self.subTest(folder=folder):
                self.assertEqual(_extract_filename(folder), expected)

    def test_parent_with_profiledata_and_parentheses_in_sample_name(self):
        folder = "/archive (ProfileData)/Fe3O4 (batch 2) (ProfileData)"
        self.assertEqual(_extract_filename(folder), "Fe3O4 (batch 2)")

    def test_fallback_without_profiledata_suffix(self):
        self.assertEqual(_extract_filename("SampleA"), "SampleA")
        self.assertEqual(_extract_filename("data/SampleA/"), "SampleA")
        self.assertEqual(_extract_filename("(ProfileData)"), "(ProfileData)")

    def test_dot_resolves_current_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "DotSample (ProfileData)"
            folder.mkdir()
            prev = os.getcwd()
            try:
                os.chdir(folder)
                self.assertEqual(_extract_filename("."), "DotSample")
                self.assertEqual(_extract_filename("./"), "DotSample")
            finally:
                os.chdir(prev)


class TestVSMFolderPaths(unittest.TestCase):
    def test_vsm_loads_with_zero_one_two_and_many_slashes_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev = os.getcwd()
            try:
                os.chdir(root)
                paths_to_test = [
                    ("Sample0 (ProfileData)", "Sample0"),
                    ("d1/Sample1 (ProfileData)", "Sample1"),
                    ("d1/d2/Sample2 (ProfileData)", "Sample2"),
                    ("d1/d2/d3/d4/Sample4 (ProfileData)", "Sample4"),
                    ("d1/SampleTrail (ProfileData)/", "SampleTrail"),
                    ("plain_folder", "plain_folder"),
                ]
                for rel_str, expected_name in paths_to_test:
                    with self.subTest(folder=rel_str):
                        _make_vsm_folder(
                            root / rel_str.rstrip("/"), expected_name
                        )
                        vsm = VSM(rel_str)
                        self.assertEqual(vsm.filename, expected_name)
                        self.assertEqual(vsm.name, expected_name)
                        self.assertEqual(vsm.profile, "TestProfile")
                        self.assertEqual(len(vsm.df), 1)

                path_obj = root / "d1" / "PathObj (ProfileData)"
                _make_vsm_folder(path_obj, "PathObj")
                vsm = VSM(path_obj)
                self.assertEqual(vsm.filename, "PathObj")
                self.assertEqual(vsm.profile, "TestProfile")
            finally:
                os.chdir(prev)


if __name__ == "__main__":
    unittest.main()

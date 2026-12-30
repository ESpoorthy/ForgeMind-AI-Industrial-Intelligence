import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from engine.measured import TARGETS, evaluate, load


class TestMeasured(unittest.TestCase):
    def test_partitions(self):
        for name, groups in (("pump", ["run_id"]), ("hydraulic", list(TARGETS["hydraulic"])),
                             ("bearings", ["bearing_id"])):
            data, features = load(name)
            self.assertEqual(data.groupby(groups).split.nunique().max(), 1)
            self.assertFalse(data.duplicated(features).any())
            self.assertFalse(set(features) & set(groups + ["split", "timestamp", "cycle_id", "snapshot"]))

    def test_missing_files_stop_loading(self):
        with patch("pathlib.Path.read_bytes", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                load("pump")

    def test_dashboard(self):
        app = AppTest.from_file("app.py", default_timeout=120).run()
        for name, tasks in TARGETS.items():
            app.sidebar.selectbox[0].set_value(name).run()
            for task in tasks:
                app.sidebar.selectbox[1].set_value(task).run()
                self.assertFalse(app.exception or app.error)
                self.assertEqual(app.title[0].value, "Industrial intelligence")
                val, _, _ = evaluate(name, task)
                self.assertTrue(val.prediction.notna().all())
                self.assertEqual(set(val.split), {"validation"})
                self.assertIn(tasks[task], " ".join(c.value for c in app.caption))

"""Partial public installations never silently score unprepared cases."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from drillbench.studio import fixtures
from drillbench.studio.catalog import Catalog
from drillbench.studio.core import Runtime
from drillbench.studio.serve import Service, Rejected
from drillbench.studio.rig import Rig


class QuickSetup(unittest.TestCase):
    def test_catalogue_survives_moving_to_a_partial_installation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Catalog(Path(tmp) / "studio.sqlite")
            project = Runtime().open("111", "rig_intact")
            doc = dict(project=project, index=0, compare=0, tick=60)
            saved = store.save("Untouched", "", doc)
            pending = store.submit(
                "Needs more cases",
                dict(
                    cases=["111"],
                    policies=["rig_intact"],
                    lags=[0],
                    rigs=[Rig().data()],
                ),
            )
            with (
                patch(
                    "drillbench.studio.serve.ready_cases", return_value=("005", "034")
                ),
                patch(
                    "drillbench.studio.core.asset_id",
                    side_effect=ValueError("Missing CT"),
                ),
                patch("drillbench.studio.serve.Worker.start") as start,
            ):
                service = Service(tmp)
                try:
                    self.assertEqual(
                        service.store.study(pending["id"])["state"], "paused"
                    )
                    start.assert_not_called()
                    self.assertEqual(
                        service.request(dict(op="projects"))["items"][0]["title"],
                        "Untouched",
                    )
                    self.assertEqual(
                        service.request(dict(op="project", id=saved["id"]))["document"],
                        doc,
                    )
                    for command in [
                        dict(op="resume", id=pending["id"]),
                        dict(op="seek", **doc),
                    ]:
                        with self.assertRaisesRegex(Rejected, "unprepared"):
                            service.request(command)
                    self.assertEqual(service.store.study(pending["id"])["errors"], 0)
                finally:
                    service.close()

    def test_pair_is_advertised_only_after_both_hashes_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = fixtures.pair("005")
            src = root / first
            src.write_bytes(b"1")
            other = root / second
            other.write_bytes(b"2")
            pins = root / "manifest.json"
            pins.write_text(
                json.dumps(
                    {first: fixtures.digest(src), second: fixtures.digest(other)}
                )
            )
            with (
                patch.object(fixtures, "ASSETS", root),
                patch.object(fixtures, "PINS", pins),
            ):
                self.assertEqual(fixtures.ready_cases(("005",)), ("005",))
                other.write_bytes(b"3")
                self.assertEqual(fixtures.ready_cases(("005",)), ())
                other.unlink()
                self.assertEqual(fixtures.ready_cases(("005",)), ())

    def test_quick_only_service_is_consistent(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("drillbench.studio.serve.ready_cases", return_value=("005", "034")),
        ):
            service = Service(tmp)
            try:
                env = service.status()
                self.assertEqual(env["ct"], 2)
                self.assertEqual(set(env["cases"]), {"005", "034"})
                self.assertEqual(list(env["tracks"]), ["quick"])
                config = json.loads(service.scene.decode().split("=", 1)[1].rstrip(";"))
                self.assertEqual(config["tracks"], ["quick"])
                self.assertEqual(config["cases"], ["005", "034"])
                self.assertEqual(config["development"], ["005", "034"])
                board = service.request(dict(op="leaders", protocol="quick"))
                self.assertEqual(len(board["items"]), 5)
                ref = service.request(dict(op="study", id=board["items"][0]["id"]))
                self.assertEqual(ref["total"], 4)
                for request in (
                    dict(op="leaders", protocol="precision"),
                    dict(op="open", policy="rig_goal", lag=0, tick=0, case="111"),
                    dict(
                        op="submit",
                        title="Missing",
                        spec={
                            "cases": ["111"],
                            "policies": ["rig_intact"],
                            "lags": [0],
                            "rigs": [Rig().data()],
                        },
                    ),
                    dict(op="challenge", protocol="stress", policy="rig_goal"),
                ):
                    with self.assertRaisesRegex(Rejected, "unprepared"):
                        service.request(request)
                self.assertFalse(service.store.studies())
            finally:
                service.close()

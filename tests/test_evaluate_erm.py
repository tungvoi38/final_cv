"""Check exact AP and event metrics for the validation-only Vanilla ERM path."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch


@unittest.skipUnless(
    all(find_spec(dependency) for dependency in ("torch", "pyarrow", "rasterio", "matplotlib")),
    "requires the U-Net evaluation dependencies",
)
class VanillaValidationTest(unittest.TestCase):
    def test_loader_identity_lookup_after_rename(self):
        from scripts.SCRIPT_PROJECT import evaluate_erm as vanilla

        # Reach the real producer/consumer boundary without external run artifacts.
        hashes = vanilla.evaluation_code_hashes()
        protocol = {
            "training": {"loader_sha256": hashes["dataset_kuro.py"]},
            "member_training_overrides": {},
        }
        reference = {
            "protocol": protocol,
            "selection_metric": "validation_pooled_miou",
            "online": [],
        }
        recipe = {"selection": "unused.json", "selection_sha256": "fixture"}
        with (
            patch.object(vanilla, "load_json", side_effect=[recipe, reference]),
            patch.object(vanilla, "digest", return_value="fixture"),
            patch.object(vanilla, "check_protocol"),
        ):
            # Correct lookup reaches member validation; the stale key raised KeyError.
            with self.assertRaisesRegex(ValueError, "one checkpoint for each seed"):
                vanilla.audit_members()

    def test_fresh_cli_uses_new_runs_without_opening_historical_selection(self):
        from pathlib import Path

        from scripts.SCRIPT_PROJECT import evaluate_erm as vanilla

        member = {"weights_key": "model", "seed": 42}
        runs = [(member, {}, {}, Path("train.log"))]
        with (
            patch.object(
                vanilla, "audit_members", side_effect=AssertionError("historical selection")
            ),
            patch.object(
                vanilla, "audit_new_members", return_value=({"raw": "new"}, runs)
            ) as audit,
            patch.object(vanilla, "evaluate_members") as evaluate,
        ):
            vanilla.individual_main(
                ["evaluate", "--fresh-root", "training", "--seeds", "42", "--out", "evaluation"]
            )
        audit.assert_called_once_with(Path("training").resolve(), [42])
        evaluate.assert_called_once_with(
            Path("evaluation").resolve(), None, {"raw": "new"}, runs, reuse=False
        )

    def test_tied_ap_and_ignored_pixels(self):
        import torch

        from scripts.SCRIPT_PROJECT import evaluate_erm as vanilla

        # Two batches tie at margin zero. An ignored pixel has the highest score.
        logits = [
            torch.tensor([[[[1.0, 1.0, 0.0]], [[0.0, 0.0, 0.0]], [[3.0, 1.0, 99.0]]]]),
            torch.tensor([[[[1.0, 2.0]], [[0.0, 0.0]], [[1.0, 1.0]]]]),
        ]
        targets = [torch.tensor([[[2, 0, 255]]]), torch.tensor([[[2, 0]]])]
        batches = [
            dict(event_id=["411"], x=logits[0], y=targets[0]),
            dict(event_id=["445"], x=logits[1], y=targets[1]),
        ]
        with (
            patch.object(vanilla, "move", lambda batch, device: (batch["x"], batch["y"])),
            patch.object(vanilla, "pre_variability_inputs", lambda x: (x, None)),
        ):
            metrics, events = vanilla.evaluate(torch.nn.Identity(), batches, torch.device("cpu"))
        expected = dict(
            pooled_flood_ap=0.5 + 0.5 * 2 / 3,
            pooled_flood_iou=0.5,
            pooled_flood_precision=1,
            pooled_flood_recall=0.5,
            pooled_flood_f1=2 / 3,
            pooled_miou=(2 / 3 + 0 + 0.5) / 3,
            event_macro_flood_iou=0.5,
            event_flood_iou_std=0.5,
        )
        for key, value in expected.items():
            self.assertAlmostEqual(metrics[key], value, msg=key)
        self.assertEqual(events["411"]["flood_tp"], 1)
        self.assertEqual(events["445"]["flood_fn"], 1)

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from experiments.config import ExperimentConfig
from experiments.runner import run_experiment


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class ApplicationValidationTests(unittest.TestCase):
    def _open_page(self, page: str) -> AppTest:
        app = AppTest.from_file(str(APP_PATH), default_timeout=30)
        app.query_params["page"] = page
        app.run()
        self.assertFalse(app.exception, f"{page} raised {app.exception}")
        return app

    def test_all_navigation_routes_render(self) -> None:
        for page in (
            "dashboard",
            "activation-explorer",
            "mathematical-analysis",
            "experiment-lab",
            "results",
        ):
            with self.subTest(page=page):
                self._open_page(page)

    def test_analysis_controls_update_diagnostic_output(self) -> None:
        app = self._open_page("mathematical-analysis")

        app.multiselect[0].set_value(["Normalized-Zeta"]).run()
        app.slider[0].set_value(7).run()
        app.slider[1].set_value(1.5).run()
        app.slider[2].set_value(3.5).run()

        conditions = [
            item.value
            for item in app.markdown
            if "Evaluation conditions" in item.value
        ]
        self.assertEqual(len(conditions), 1)
        self.assertIn("N = 7", conditions[0])
        self.assertIn("α = 1.50", conditions[0])
        self.assertIn("[-3.5, 3.5]", conditions[0])

        diagnostics = app.dataframe[0].value
        self.assertEqual(diagnostics["Activation"].tolist(), ["Normalized-Zeta"])
        self.assertEqual(diagnostics.loc[0, "Finite outputs"], "401 / 401")
        self.assertEqual(diagnostics.loc[0, "Finite derivatives"], "401 / 401")
        self.assertEqual(diagnostics.loc[0, "Finite second derivatives"], "401 / 401")

    def test_experiment_action_is_enabled_for_valid_defaults(self) -> None:
        app = self._open_page("experiment-lab")

        run_button = app.button(key="run_experiment")
        self.assertFalse(run_button.disabled)
        self.assertFalse(app.success)

    def test_invalid_seed_configuration_disables_run_action(self) -> None:
        app = self._open_page("experiment-lab")

        app.text_input[0].set_value("1, invalid").run()

        self.assertTrue(app.button(key="run_experiment").disabled)
        self.assertTrue(
            any("Seeds must be comma-separated integers" in item.value for item in app.error)
        )

    def test_experiment_lab_runs_and_displays_configured_results(self) -> None:
        app = self._open_page("experiment-lab")
        app.multiselect(key="experiment_activations").set_value(["ReLU"]).run()
        app.number_input[1].set_value(2).run()
        app.text_input[0].set_value("7").run()

        with patch("components.experiment_lab.save_experiment"):
            app.button(key="run_experiment").click().run()

        self.assertFalse(app.exception, str(app.exception))
        self.assertEqual(len(app.success), 1)
        self.assertIn("1 run(s) succeeded", app.success[0].value)
        self.assertTrue(any("Run results" in item.value for item in app.markdown))
        self.assertEqual(app.dataframe[0].value.loc[0, "Activation"], "ReLU")
        self.assertEqual(app.dataframe[1].value.loc[0, "Status"], "Success")

    def test_results_preserve_historical_values_and_nan_record(self) -> None:
        app = self._open_page("results")

        ledger = app.dataframe[0].value
        self.assertEqual(
            ledger["Recorded measurement"].tolist(),
            [
                "0.00010474 ± 0.00005579",
                "0.00038811 ± 0.00011265",
                "NaN recorded",
            ],
        )
        self.assertEqual(ledger["Training target"].tolist(), ["x²", "x²", "x³"])
        self.assertTrue(
            any("not application-generated results" in item.value for item in app.caption)
        )

    def test_application_runs_are_listed_separately_from_history(self) -> None:
        result = run_experiment(
            ExperimentConfig(activations=("ReLU",), seeds=(9,), epochs=2)
        )
        with patch("components.results.list_experiments", return_value=[result]):
            app = self._open_page("results")

        application_rows = app.dataframe[1].value
        self.assertEqual(application_rows.loc[0, "Activation"], "ReLU")
        self.assertEqual(application_rows.loc[0, "Target"], "x²")
        self.assertEqual(application_rows.loc[0, "Successful runs"], "1 / 1")
        self.assertTrue(
            any("application results" in item.value.lower() for item in app.caption)
        )


if __name__ == "__main__":
    unittest.main()

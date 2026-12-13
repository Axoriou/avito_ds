"""Небольшие проверки метрики, групповой нормировки и границ истории."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ranking.features import history_features
from ranking.trees import Groups
from recipe_v4 import previous_scores, submit


class ValidationTest(unittest.TestCase):
    def test_base_scores_follow_keys(self):
        test = Groups(pd.DataFrame({"search_id": ["a", "a", "b"], "item_id": ["1", "2", "1"]}))
        saved = test.keys.assign(score=[0.1, 0.2, 0.3]).iloc[::-1]
        with patch("recipe_v4.pd.read_csv", return_value=saved):
            np.testing.assert_array_equal(previous_scores(test), [0.1, 0.2, 0.3])
        with patch("recipe_v4.pd.read_csv", return_value=saved.iloc[:-1]):
            with self.assertRaises(ValueError):
                previous_scores(test)

    def test_retrained_base_needs_no_csv(self):
        test = Groups(pd.DataFrame({"search_id": ["a", "a"], "item_id": ["1", "2"]}))
        with (
            patch("recipe_v4.split_data", return_value=(None, test, None, None)),
            patch("recipe_v4.previous_scores") as saved,
            patch("recipe_v4.blend", side_effect=[np.array([2, 1]), np.array([4, 3])]),
            patch("recipe_v4.write_submission") as write,
        ):
            submit(retrain_base=True)
        saved.assert_not_called()
        write.assert_called_once()
        self.assertEqual(write.call_args.args[1].argmax(), 0)

    def test_metric(self):
        # Одинаковые скоры. Строка "10" раньше "2", последний контакт за пределами топ-10.
        keys = pd.DataFrame(
            {
                "search_id": ["a"] * 11 + ["b"],
                "item_id": ["2", "10"] + list("abcdefghi") + ["1"],
                "target": [1, 3] + [0] * 8 + [3] + [1],
            }
        )
        groups = Groups(keys)
        scores = np.zeros(len(keys))
        d = 1 / np.log2(3)
        expected = (3 + d) / (3 + 3 * d + 0.5)
        np.testing.assert_allclose(groups.per_search(scores), [expected, 1])
        np.testing.assert_array_equal(groups.norm(scores), scores)
        self.assertAlmostEqual(groups.norm(np.arange(len(keys)))[:11].std(ddof=1), 1.0)

    def test_history(self):
        past = pd.DataFrame(
            {
                "item_id": ["i"] * 5,
                "title": ["a"] * 5,
                "day": range(5),
                "pctr": [0.1, 0.2, 0.3, 0.4, 0.5],
                "target": [1, 0, 3, 3, 3],
            }
        )
        current = past.iloc[[2, 3, 4]].copy()
        h = history_features(past, current, 3)
        np.testing.assert_array_equal(h.item_id_actions, [1, 1, 4])
        np.testing.assert_array_equal(h.title_count, [2, 3, 3])
        # Метки валидации не должны менять ни один признак.
        past.loc[past.day >= 3, "target"] = 0
        pd.testing.assert_frame_equal(history_features(past, current, 3), h)


if __name__ == "__main__":
    unittest.main()

"""Небольшие проверки метрики, групповой нормировки и границ истории."""

import unittest

import numpy as np
import pandas as pd

from feature_search import history_features
from train_v3 import Groups


class ValidationTest(unittest.TestCase):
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

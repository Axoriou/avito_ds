"""Проверки признаков, относящихся к заголовку и времени публикации."""

import unittest

import numpy as np
import pandas as pd

from ranking.title_features import folds, peer_features, reference_features
from recipe_v4 import combine
from ranking.trees import Groups


class TitleTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "search_id": ["a"] * 3 + ["b"],
            "item_id": ["012", "abc", "345", "012"],
            "query": ["куртка зимняя"] * 3 + [""],
            "title": ["Зимняя куртка", "Куртка", "Куртка", None],
            "price": [1500, 1000, 1000, 900],
            "item_age_days": [1.0, 2.0, 2 + 5 / 86400, 1.0],
            "pctr": [0.2, 0.3, 0.1, 0.4],
            "user_item_views_7d": [0, 1, 0, 0],
            "user_logcat_median_view_price_7d": [1800, 1800, 1800, np.nan],
        })

    def test_local_comparisons(self):
        x = peer_features(self.data)
        self.assertGreater(x.cover_idf[0], x.cover_idf[1])
        np.testing.assert_array_equal(x.near_minute, [0, 1, 1, 0])
        self.assertAlmostEqual(x.time_gap[1], np.log1p(5), places=5)
        self.assertEqual(x.lex_seen[1], 0)
        self.assertAlmostEqual(x.lex_seen[2], 1, places=5)
        self.assertTrue((x.iloc[3] == 0).all())

    def test_shuffle_and_other_searches(self):
        x = peer_features(self.data)
        perm = self.data.iloc[[1, 3, 0, 2]].reset_index(drop=True)
        y = peer_features(perm).iloc[[2, 0, 3, 1]]
        np.testing.assert_allclose(x, y, atol=1e-5, equal_nan=True)
        np.testing.assert_allclose(x.iloc[:3], peer_features(self.data.iloc[:3]), equal_nan=True)

    def test_reference(self):
        np.testing.assert_array_equal(folds(self.data), [True, False, True, True])
        estimates = np.tile([np.log(1000), -2, 1], (4, 1))
        x = reference_features(self.data, estimates)
        self.assertAlmostEqual(x.value_surprise[0], np.log(1.5), places=5)
        self.assertAlmostEqual(x.value_surprise[1], 0)
        self.assertAlmostEqual(x.value_surprise_rel[3], 0)
        self.assertTrue(np.isnan(x.value_user_match[3]))

    def test_scales_and_single_item(self):
        groups = Groups(self.data[["search_id", "item_id"]])
        a = np.array([3, 5, 1, 0], dtype=float)
        b = np.array([-1, 1, 0, 7], dtype=float)
        pred = combine(groups, a, b)
        np.testing.assert_allclose(pred, combine(groups, 2 * a + 8, b / 10 - 1), atol=1e-6)
        self.assertEqual(pred[-1], 0)
        self.assertEqual(pred.argmax(), 1)

    def test_empty_titles(self):
        x = peer_features(self.data.assign(query="", title=""))
        np.testing.assert_array_equal(x.cover_idf, 0)
        np.testing.assert_array_equal(x.closest_lex, 0)
        self.assertTrue(np.isfinite(x.lex_price).all())


if __name__ == "__main__":
    unittest.main()

import unittest

from .pages import PageTable


class PageTest(unittest.TestCase):
    def test_pinned_prefix_survives_eviction(self):
        pool = PageTable(2, 8, 4)
        ids = list(range(8))
        self.assertEqual(pool.match(0, ids), 0)
        pool.addresses([0], [0], 8)
        pool.publish(0, ids)
        self.assertEqual(pool.match(1, ids[:4] + [42]), 4)
        pool.addresses([1], [4], 1)
        self.assertEqual(pool.stats()["shared_pages"], 1)
        pinned = pool.tables[1][0]
        pool.release(0)
        for i in range(10):
            prompt = [20 + i] * 8
            pool.match(0, prompt)
            pool.addresses([0], [0], 8)
            pool.publish(0, prompt)
            self.assertNotIn(pinned, pool.tables[0])
            pool.release(0)
        self.assertGreater(pool.evicted, 0)
        self.assertEqual(pool.match(0, ids[:4] + [19]), 4)
        self.assertEqual(pool.tables[0][0], pinned)
        pool.release(0)
        pool.release(1)
        self.assertEqual(pool.stats()["active_pages"], 0)
        self.assertEqual(len(pool.keys) + len(pool.free), pool.capacity)

    def test_separate_tenant_prefixes(self):
        pool = PageTable(3, 8, 4)
        prompt = list(range(7))
        for slot, name in enumerate(("alpha", "beta")):
            self.assertEqual(pool.match(slot, prompt, name), 0)
            pool.addresses([slot], [0], len(prompt))
            pool.publish(slot, prompt, name)
        self.assertNotEqual(pool.tables[0][0], pool.tables[1][0])
        self.assertEqual(pool.match(2, prompt, "alpha"), 4)
        self.assertEqual(pool.tables[2][0], pool.tables[0][0])

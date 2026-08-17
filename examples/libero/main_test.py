import unittest

from examples.libero import main


class TaskSelectionTest(unittest.TestCase):
    def test_selects_first_five_tasks(self):
        self.assertTrue(hasattr(main, "_select_task_ids"))
        self.assertEqual(list(main._select_task_ids(num_tasks=10, start_id=0, count=5)), [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()

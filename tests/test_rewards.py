import unittest
from contextlib import closing

from text_to_sql import create_student_database, execution_overlap_reward
from text_to_sql.evaluator import compare_queries
from text_to_sql.learning.rewards import sql_overlap_reward, sql_reward


class OverlapRewardTests(unittest.TestCase):
    def test_subsets_and_extra_rows_receive_partial_credit(self):
        reference = "SELECT id FROM students WHERE id <= 10"
        subset = "SELECT id FROM students WHERE id <= 7"
        self.assertAlmostEqual(execution_overlap_reward(subset, reference), 0.7)
        self.assertAlmostEqual(execution_overlap_reward(reference, subset), 0.7)
        different = "SELECT id FROM students WHERE id BETWEEN 4 AND 12"
        self.assertAlmostEqual(execution_overlap_reward(different, reference), 7 / 12)

    def test_duplicates_are_counted_by_occurrence(self):
        reference = "SELECT 1 FROM students WHERE id <= 4"
        candidate = "SELECT 1 FROM students WHERE id <= 2"
        self.assertEqual(execution_overlap_reward(candidate, reference), 0.5)

    def test_ordered_results_preserve_relative_order(self):
        reference = "SELECT id FROM students WHERE id <= 10 ORDER BY id"
        later_rows = "SELECT id FROM students WHERE id BETWEEN 4 AND 10 ORDER BY id"
        reversed_rows = reference + " DESC"
        self.assertAlmostEqual(execution_overlap_reward(later_rows, reference, ordered=True), 0.7)
        self.assertAlmostEqual(execution_overlap_reward(reversed_rows, reference, ordered=True), 1 / 19)
        self.assertEqual(execution_overlap_reward(reversed_rows, reference), 1.0)

    def test_population_scores_are_averaged(self):
        reference = "SELECT id FROM students"
        candidate = "SELECT id FROM students WHERE id <= 14"
        self.assertEqual(execution_overlap_reward(candidate, reference), (14 / 16 + 1) / 2)

    def test_empty_results_and_execution_failures(self):
        empty = "SELECT id FROM students WHERE 0"
        self.assertEqual(execution_overlap_reward(empty, empty), 1.0)
        self.assertEqual(execution_overlap_reward("SELECT id FROM students", empty), 0.0)
        self.assertEqual(execution_overlap_reward("SELECT id, name FROM students WHERE 0", empty), 0.0)
        self.assertEqual(execution_overlap_reward("SELECT missing FROM students", empty), 0.0)
        self.assertEqual(execution_overlap_reward("DELETE FROM students", empty), 0.0)
        with self.assertRaisesRegex(ValueError, "Reference query failed"):
            execution_overlap_reward(empty, "SELECT missing FROM students")

    def test_grpo_callbacks_share_sql_extraction(self):
        reference = "SELECT id FROM students WHERE id <= 10"
        completions = [
            [{"role": "assistant", "content": "```sql\nSELECT id FROM students WHERE id <= 7\n```"}],
            [{"role": "assistant", "content": reference}],
        ]
        self.assertEqual(sql_overlap_reward(completions, [reference] * 2, [False] * 2), [0.7, 1.0])
        self.assertEqual(sql_reward(completions, [reference] * 2, [False] * 2), [0.0, 1.0])


class LargeTableTests(unittest.TestCase):
    def test_large_populations_preserve_original_rows_and_add_enrollments(self):
        for population, original_size in (("primary", 16), ("alternate", 14)):
            with (
                self.subTest(population=population),
                closing(create_student_database(population)) as original,
                closing(create_student_database(population, large_table=True)) as expanded,
            ):
                original_students = original.execute("SELECT * FROM students ORDER BY id").fetchall()
                all_students = expanded.execute("SELECT * FROM students ORDER BY id").fetchall()
                self.assertEqual(len(original_students), original_size)
                self.assertEqual(len(all_students), 1_000)
                self.assertEqual(all_students[:original_size], original_students)
                self.assertEqual(
                    expanded.execute(
                        "SELECT * FROM enrollments WHERE student_id <= ? ORDER BY student_id, course_code",
                        (original_size,),
                    ).fetchall(),
                    original.execute("SELECT * FROM enrollments ORDER BY student_id, course_code").fetchall(),
                )
                self.assertEqual(expanded.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_grpo_rewards_switch_populations_with_large_table(self):
        reference = "SELECT id FROM students"
        completions = [[{"role": "assistant", "content": reference + " WHERE id <= 700"}]]
        self.assertEqual(sql_overlap_reward(completions, [reference], [False]), [1.0])
        self.assertEqual(sql_overlap_reward(completions, [reference], [False], large_table=True), [0.7])
        self.assertEqual(sql_reward(completions, [reference], [False], large_table=True), [0.0])

    def test_large_join_results_can_exceed_one_thousand_rows(self):
        query = "SELECT * FROM students JOIN enrollments ON students.id = enrollments.student_id"
        with closing(create_student_database(large_table=True)) as connection:
            size = connection.execute(f"SELECT COUNT(*) FROM ({query})").fetchone()[0]
        self.assertGreater(size, 1_000)
        self.assertTrue(compare_queries(query, query, large_table=True).matches)

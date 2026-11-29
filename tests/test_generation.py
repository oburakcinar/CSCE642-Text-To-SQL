import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from text_to_sql.learning.__main__ import main
from text_to_sql.learning.data import SPLITS, load_questions, validate_data
from text_to_sql.learning.generation import TOPICS, sql_shape, validate_generated_sql
from text_to_sql.learning.generation.client import API_KEY_ENV, TamuClient


class DatasetGenerationTests(unittest.TestCase):
    def test_fresh_run_requests_every_category_and_publishes_to_a_new_directory(self):
        data_dir = Path(__file__).resolve().parents[1] / "data"
        original = [(split, item) for split in SPLITS for item in load_questions(split, data_dir=data_dir)]
        fixtures = {}
        used_shapes = set()
        for topic, spec in TOPICS.items():
            usable = []
            for split, item in original:
                if item.category != spec.category:
                    continue
                if spec.category == "compound_filters" and item.template.removesuffix(f"_{split}") != topic:
                    continue
                shape = sql_shape(item.sql)
                if shape in used_shapes:
                    continue
                try:
                    validate_generated_sql(topic, item.sql)
                except ValueError:
                    continue
                used_shapes.add(shape)
                usable.append(item)
                if len(usable) == len(SPLITS):
                    break
            self.assertEqual(len(usable), len(SPLITS), topic)
            for split, item in zip(SPLITS, usable, strict=True):
                fixtures[f"{topic}_{split}-001"] = item

        reviewed = set()

        def complete(_client, body):
            prompt = body["messages"][-1]["content"]
            items = json.loads(prompt.split("Input items\n", 1)[1])
            results = []
            for item in items:
                item_id = item["id"]
                fixture = fixtures[item_id]
                if "question" in item:
                    reviewed.add(item_id)
                    results.append({"id": item_id, "decision": "accept", "reason": ""})
                else:
                    results.append({"id": item_id, "question": fixture.question, "sql": fixture.sql})
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"items": results})}}],
            }

        count = str(len(TOPICS))
        args = ["learning", "generate-data", "--train-count", count, "--validation-count", count, "--test-count", count]
        categories = {"filtering", "counting", "averages", "grouping", "sorting", "limits", "exclusions", "compound_filters"}
        cwd = Path.cwd()
        with TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                old_run = Path("runs/generated-data")
                old_run.mkdir(parents=True)
                with (
                    patch.object(sys, "argv", args),
                    patch.dict(os.environ, {API_KEY_ENV: "mock-token"}),
                    patch.object(TamuClient, "complete", complete),
                    redirect_stdout(StringIO()),
                ):
                    main()
                output = Path("runs/generated-data-2")
                self.assertEqual(validate_data(output), dict.fromkeys(SPLITS, len(TOPICS)))
                self.assertEqual(reviewed, fixtures.keys())
                self.assertEqual(list(old_run.iterdir()), [])
                self.assertFalse(Path("data").exists())
                for split in SPLITS:
                    rows = load_questions(split, data_dir=output)
                    self.assertEqual({row.category for row in rows}, categories)
                    self.assertTrue(all(row.sql == fixtures[row.id].sql for row in rows))
            finally:
                os.chdir(cwd)

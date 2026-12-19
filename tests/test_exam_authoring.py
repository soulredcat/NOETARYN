# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.evaluator.author_b1_exam import answers, author, excerpt, prompt, requirement, write_private, private_path


class ExamAuthoring(unittest.TestCase):
    def test_exact_excerpt_and_answers(self):
        text = "An ocean is a body of water. Café visitors walked along the beach."
        ctx = excerpt(text, 45)
        self.assertIn(ctx, text)
        self.assertLessEqual(len(ctx.encode("utf-8")), 45)
        self.assertEqual(answers('["BODY of water"]', ctx, True), ["BODY of water"])
        with self.assertRaises(ValueError):
            answers('["mountain"]', ctx, True)
        self.assertEqual(answers('["Unknown"]', ctx, False), ["Unknown"])
        with self.assertRaises(ValueError):
            answers('[""]', ctx, False)

    def test_requirements_and_prompt_limit(self):
        self.assertEqual(requirement('{"type":"json_array","length":0}')["length"], 0)
        self.assertEqual(requirement('{"type":"lines","count":3}')["count"], 3)
        for invalid in ('{"type":"json_object","keys":["same","same"]}',
                        '{"type":"json_array","length":true}', '{"type":"lines","count":0}'):
            with self.assertRaises(ValueError):
                requirement(invalid)
        with patch('builtins.input', side_effect=['Write a JSON array.', '{"type":"json_array","length":2}']):
            task = author('format', 0, [], 100)
        self.assertEqual(prompt(task), 'Write a JSON array.')
        with patch('builtins.input', side_effect=['Too long', '{"type":"lines","count":1}']):
            with self.assertRaises(ValueError):
                author('format', 0, [], 4)

    def test_private_draft_replacement_and_final_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'exam.json'
            uid, gid = os.getuid(), os.getgid()
            digest = write_private(path, {'tasks': []}, uid, gid)
            private_path(path, uid)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            with self.assertRaises(FileExistsError):
                write_private(path, {'tasks': [1]}, uid, gid)
            self.assertEqual(json.loads(path.read_text()), {'tasks': []})
            write_private(path, {'tasks': [1]}, uid, gid, replace=True)
            self.assertEqual(json.loads(path.read_text()), {'tasks': [1]})


if __name__ == '__main__':
    unittest.main()

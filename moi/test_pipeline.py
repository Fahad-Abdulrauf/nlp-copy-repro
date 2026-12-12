"""Small CPU checks for isolated runner accounting and retrieval construction."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic_exps"))

import run_experiments as runner
from data_utils import get_tokenizer


class Args:
    vocab_size = 26


class RunnerChecks(unittest.TestCase):
    def test_copy_packing_counts_complete_and_cutoff_examples(self):
        a = runner.parse_args([
            "--task", "copy", "--model", "lstm", "--seed", "7", "--output_dir", "/tmp/unused",
            "--max_train_len", "4", "--min_train_len", "4", "--context_len", "24", "--batch_size", "2",
        ])
        tokenizer, _, _ = get_tokenizer(Args)
        np.random.seed(3)
        batch, count = runner.build_batch(a, tokenizer)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 24))
        self.assertEqual(count["packed_contexts"], 2)
        self.assertEqual(count["complete"], 4)
        self.assertEqual(count["generated"], 6)
        self.assertEqual(count["excluded"], 2)
        self.assertEqual(count["valid_input_tokens"], 44)
        self.assertEqual(count["context_tokens"], 48)
        self.assertEqual(count["target_tokens"], 20)

    def test_lookup_sampler_uses_unique_key_and_round_trips_prompt(self):
        a = runner.parse_args([
            "--task", "suffix_ngram", "--model", "lstm", "--seed", "2", "--output_dir", "/tmp/unused",
            "--max_train_len", "12", "--min_train_len", "8", "--context_len", "64", "--n_gram", "2",
        ])
        runner.set_seed(2)
        for _ in range(8):
            text = runner.sample_task_string(12, a)
            prompt, answer = runner.split_example(text, a.task, a.n_gram)
            source, query = text[1:-1].split("|")
            self.assertEqual(prompt, "$" + source + "|" + query[:2])
            self.assertEqual(answer, query[2:])
            self.assertEqual(source.count(query[:2]), 1)

    def test_vocabulary_ids_match_released_tokenizer(self):
        _, tokens, _ = get_tokenizer(Args)
        self.assertEqual(len(tokens), 30)
        self.assertEqual([tokens[x] for x in "$|.*"], [26, 27, 28, 29])


if __name__ == "__main__":
    unittest.main()

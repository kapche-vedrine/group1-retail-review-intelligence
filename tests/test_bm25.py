import unittest
from src.bm25_search import BM25, tokenize, load_reviews


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {'review_id': 'a', 'review_text': 'This lotion caused skin irritation and a rash.'},
            {'review_id': 'b', 'review_text': 'Great smell and soft hair.'},
            {'review_id': 'c', 'review_text': 'Skin irritation after using this lotion.'},
        ]
        self.index = BM25(self.rows)

    def test_tokenization(self):
        self.assertEqual(tokenize("Skin, redness!"), ['skin', 'redness'])

    def test_relevant_reviews_first(self):
        results = self.index.search('skin irritation', top_k=2)
        self.assertEqual({row['review_id'] for row, _ in results}, {'a', 'c'})
        self.assertTrue(all(score > 0 for _, score in results))

    def test_no_match(self):
        self.assertEqual(self.index.search('nonexistentword'), [])

    def test_empty_index(self):
        self.assertEqual(BM25([]).search('hello'), [])

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            self.index.search('skin', top_k=0)


if __name__ == '__main__':
    unittest.main()

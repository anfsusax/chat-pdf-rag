import unittest

import numpy as np

from rag import load_documents, retrieve, split_documents


class RagTests(unittest.TestCase):
    def test_loads_text_document_and_preserves_source(self):
        documents = load_documents([("notas.txt", b"Conteudo de teste.")])

        self.assertEqual(
            documents,
            [{"text": "Conteudo de teste.", "source": "notas.txt", "page": None}],
        )

    def test_split_documents_keeps_source_and_overlaps_chunks(self):
        chunks = split_documents(
            [{"text": "abcdefghij", "source": "artigo.pdf", "page": 2}],
            chunk_size=6,
            overlap=2,
        )

        self.assertEqual([chunk["text"] for chunk in chunks], ["abcdef", "efghij"])
        self.assertTrue(all(chunk["source"] == "artigo.pdf" for chunk in chunks))
        self.assertTrue(all(chunk["page"] == 2 for chunk in chunks))

    def test_retrieve_returns_most_similar_chunk_first(self):
        class FakeEmbeddings:
            def create(self, model, input):
                return type(
                    "Response",
                    (),
                    {"data": [type("Embedding", (), {"embedding": [1.0, 0.0]})()]},
                )()

        client = type("Client", (), {"embeddings": FakeEmbeddings()})()
        chunks = [
            {"text": "less relevant", "source": "a.txt", "page": None},
            {"text": "most relevant", "source": "b.txt", "page": None},
        ]
        vectors = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

        matches = retrieve(client, "question", chunks, vectors)

        self.assertEqual(matches[0]["text"], "most relevant")


if __name__ == "__main__":
    unittest.main()

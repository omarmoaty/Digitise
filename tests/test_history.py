import unittest
from unittest.mock import Mock, patch

from app.generator import Generator
from app.rag_pipeline import RAGPipeline


class HistoryTests(unittest.TestCase):
    def setUp(self):
        with patch("app.rag_pipeline.Retriever"), patch("app.rag_pipeline.Generator"):
            self.rag = RAGPipeline()
        self.rag.retriever.search.return_value = [{"text": "Retrieved evidence"}]
        self.rag.generator.generate.return_value = "William Shakespeare"

    def test_followup_receives_question_and_answer(self):
        self.rag.ask("Who wrote Romeo and Juliet?", conversation_id="a")
        self.rag.ask("Where was he born?", conversation_id="a")
        retrieval_query = self.rag.retriever.search.call_args.args[0]
        self.assertIn("William Shakespeare", retrieval_query)
        self.assertIn("where was he born", retrieval_query)
        history = self.rag.generator.generate.call_args.kwargs["history"]
        self.assertEqual(history, [
            {"role": "user", "content": "who wrote romeo and juliet"},
            {"role": "assistant", "content": "William Shakespeare"},
        ])

    def test_conversations_are_isolated(self):
        self.rag.ask("Who wrote Romeo and Juliet?", conversation_id="a")
        self.rag.ask("Where was he born?", conversation_id="b")
        self.assertEqual(self.rag.generator.generate.call_args.kwargs["history"], [])
        self.assertEqual(self.rag.retriever.search.call_args.args[0], "where was he born")

    def test_failed_generation_does_not_add_turn(self):
        self.rag.ask("First question", conversation_id="a")
        before = list(self.rag.histories["a"])
        self.rag.generator.generate.side_effect = RuntimeError("Service unavailable")
        with self.assertRaises(RuntimeError):
            self.rag.ask("Failed question", conversation_id="a")
        self.assertEqual(self.rag.histories["a"], before)

    def test_history_is_bounded(self):
        for i in range(8):
            self.rag.ask(f"Question {i}", conversation_id="a")
        self.assertEqual(len(self.rag.histories["a"]), 12)
        self.assertEqual(self.rag.histories["a"][0]["content"], "question 2")

    def test_generator_sends_history_as_chat_messages(self):
        generator = Generator.__new__(Generator)
        generator.client = Mock()
        generator.client.chat.completions.create.return_value.choices = [
            Mock(message=Mock(content="Answer"))
        ]
        history = [{"role": "user", "content": "Previous question"},
                   {"role": "assistant", "content": "Previous answer"}]
        generator.generate("Follow-up", ["Evidence"], history=history)
        messages = generator.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(messages[1:3], history)
        self.assertIn("Evidence", messages[-1]["content"])
        self.assertEqual(len(history), 2)

    def test_api_creates_and_reuses_conversation_ids(self):
        from fastapi.testclient import TestClient
        with patch("app.rag_pipeline.RAGPipeline"):
            from app import api
        with patch.object(api, "rag", self.rag):
            client = TestClient(api.app)
            first = client.post("/ask-question", json={"question": "Who wrote Romeo and Juliet?"})
            self.assertEqual(first.status_code, 200)
            conversation_id = first.json()["conversation_id"]
            followup = client.post("/ask-question", json={
                "question": "Where was he born?", "conversation_id": conversation_id,
            })
            self.assertEqual(followup.json()["conversation_id"], conversation_id)
            self.assertEqual(len(self.rag.generator.generate.call_args.kwargs["history"]), 2)
            fresh = client.post("/ask-question", json={"question": "Where was he born?"})
            self.assertNotEqual(fresh.json()["conversation_id"], conversation_id)
            self.assertEqual(self.rag.generator.generate.call_args.kwargs["history"], [])


if __name__ == "__main__":
    unittest.main()

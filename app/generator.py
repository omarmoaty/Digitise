import os
from openai import OpenAI


class Generator:

    def __init__(self, api_key: str, base_url="https://api.groq.com/openai/v1"):
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def build_prompt(self, query, contexts):
        context_text = "\n\n".join(contexts)

        return f"""
        You are a helpful QA assistant.

        Use the context below to answer the question.
        If the answer is not in the context, say you don't know.

        Context:
        {context_text}

        Question: {query}

        Answer:
        """

    def generate(self, query, contexts, history=None):
        prompt = self.build_prompt(query, contexts)
        messages = [{
            "role": "system",
            "content": (
                "Use conversation history to understand follow-up questions and references. "
                "Treat history as conversational context, not verified evidence. "
                "Answer factual questions using only the retrieved context in the latest "
                "message. If it does not support an answer, say you don't know."
            ),
        }]
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            messages=messages,
            temperature=0.2,
        )

        return response.choices[0].message.content.strip()

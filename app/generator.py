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

    def generate(self, query, contexts):
        prompt = self.build_prompt(query, contexts)

        response = self.client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )

        return response.choices[0].message.content.strip()
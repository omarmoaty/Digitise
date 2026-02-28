import os
import sys
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.data_loader import QADataProcessor
from app.chunker import TextChunker
from app.embeddings import FAISSIndexer
from app.retriever import Retriever
from app.generator import Generator
from app.rag_pipeline import RAGPipeline

# if __name__ == "__main__":
#     print(torch.cuda.is_available())
#     processor = QADataProcessor(data_path=r"data\frankossai\natural-questions-dataset\versions\1\Natural-Questions-Base.csv")

#     df = processor.process()

#     chunker = TextChunker(chunk_size=400, overlap=50)
#     docs = chunker.create_documents(df)

#     indexer = FAISSIndexer(batch_size=64)
#     indexer.build_from_documents(docs)
#     indexer.save()


# if __name__ == "__main__":
#     retriever = Retriever()
#     generator = Generator(api_key=os.getenv("GROQ_API_KEY"))

#     query = input("Ask something: ")
#     results = retriever.search(query, top_k=3)
#     contexts = [r["text"] for r in results]
#     answer = generator.generate(query, contexts)
#     print("\nAnswer:\n", answer)



if __name__ == "__main__":
    rag = RAGPipeline()

    while True:
        q = input("\nAsk a question: ")
        result = rag.ask(q)

        print("\nAnswer:\n", result["answer"])
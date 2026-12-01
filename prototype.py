from archive_app.archive_db import VectorHandler
from archive_app.document_llm import local_chat_model
from archive_app.embedding import Embedder
from archive_app.embedding import chunk_document as _chunk_document
from config import config


if __name__ == "__main__":
    from archive_app.agent_handler import AgentHandler

    agent = AgentHandler(
        local_chat_model(), Embedder(), VectorHandler(), passage_mode=config.chat_passage_mode
    )
    print(agent.chat("Find the document about a computer vision developer."))

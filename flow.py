from pocketflow import AsyncFlow
from nodes import (
    SentenceBasedChunkNode,
    FinalChunkingNode,
    EmbedChunksNode,
    CreateVectorDBNode,
    EmbedQueryNode,
    SearchNode,
    RerankingNode,
    AsyncGenerateAnswerNode,
)


def vector_flow():
    senttenc_chunk = SentenceBasedChunkNode()
    final_chunk = FinalChunkingNode()
    embed = EmbedChunksNode()
    vdb = CreateVectorDBNode()
    senttenc_chunk >> final_chunk >> embed >> vdb

    return AsyncFlow(start=senttenc_chunk)


def async_query_flow():
    embed = EmbedQueryNode()
    search = SearchNode()
    ranking = RerankingNode()
    answer = AsyncGenerateAnswerNode()
    embed >> search >> ranking >> answer

    return AsyncFlow(start=embed)

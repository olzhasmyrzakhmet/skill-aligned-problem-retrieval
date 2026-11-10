"""Hybrid-baseline rerank kernel (deviation 93): pilot embed.run rerank = Qwen3-Reranker-0.6B, same recipe as the pilot's rerank job."""


def main() -> None:
    import embed
    embed.run("rerank")

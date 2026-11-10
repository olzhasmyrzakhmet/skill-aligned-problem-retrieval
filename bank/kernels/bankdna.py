"""Solution DNA field embeddings: same recipe as bankemb (Qwen3-Embedding-4B, normalised), empty instruction so docs and queries are symmetric."""


def main() -> None:
    import embed
    embed.run("embed")

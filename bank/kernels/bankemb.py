"""Bank embedding kernel: reuses pilot embed.run (Z_txt = Qwen3-Embedding-4B, docs + instruction queries)."""


def main() -> None:
    import embed
    embed.run("embed")

"""Z_fig kernel: same recipe as bankemb (Z_txt = Qwen3-Embedding-4B) on 'text + [그림] description' for items with a figure."""


def main() -> None:
    import embed
    embed.run("embed")

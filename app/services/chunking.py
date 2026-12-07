
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_markdown(content: str) -> list[str]:
    """
    Split Markdown note content into smaller text chunks.
    """

    if not content or not content.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=[
            "\n\n",
            "\n",
            " ",
            "",
        ],
    )

    chunks = splitter.split_text(content)

    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]

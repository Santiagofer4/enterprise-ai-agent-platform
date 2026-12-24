
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """Splits documents into overlapping text chunks using LangChain."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""

        if not text.strip():
            return []

        return self._splitter.split_text(text)

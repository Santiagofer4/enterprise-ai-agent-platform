from pathlib import Path

from app.documents.loaders.base import BaseDocumentLoader


class TextLoader(BaseDocumentLoader):
    """Loads text from UTF-8 TXT files."""

    def load(self, file_path: str | Path) -> str:
        """Read and return the contents of a TXT file."""

        path = self.validate_file(file_path)

        if path.suffix.lower() != ".txt":
            raise ValueError(
                f"TextLoader only supports .txt files: {path}"
            )

        return path.read_text(encoding="utf-8")
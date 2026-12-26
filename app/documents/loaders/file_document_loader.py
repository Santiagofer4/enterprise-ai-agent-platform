from pathlib import Path

from app.documents.loaders.base import (
    BaseDocumentLoader,
    UnsupportedFileError,
)
from app.documents.loaders.pdf_loader import PDFLoader
from app.documents.loaders.text_loader import TextLoader


class FileDocumentLoader:
    """Dispatches files to the appropriate document loader."""

    def __init__(
        self,
        text_loader: TextLoader | None = None,
        pdf_loader: PDFLoader | None = None,
    ) -> None:
        self._text_loader = text_loader or TextLoader()
        self._pdf_loader = pdf_loader or PDFLoader()

    def load(self, file_path: str | Path) -> str:
        """Load a file and return its extracted text."""

        path = BaseDocumentLoader.validate_file(file_path)
        extension = path.suffix.lower()

        if extension == ".txt":
            return self._text_loader.load(path)

        if extension == ".pdf":
            return self._pdf_loader.load(path)

        raise UnsupportedFileError(
            f"Unsupported file extension: {extension}"
        )
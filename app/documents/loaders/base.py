from abc import ABC, abstractmethod
from pathlib import Path


class DocumentLoaderError(Exception):
    """Base exception for document loading errors."""


class UnsupportedFileError(DocumentLoaderError):
    """Raised when a file extension is not supported."""


class PDFWithoutTextError(DocumentLoaderError):
    """Raised when a PDF does not contain extractable text."""


class BaseDocumentLoader(ABC):
    """Defines the common contract for document loaders."""

    @abstractmethod
    def load(self, file_path: str | Path) -> str:
        """Extract text from a file."""
        raise NotImplementedError

    @staticmethod
    def validate_file(file_path: str | Path) -> Path:
        """Validate that the provided path points to an existing file."""

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

        return path
from pathlib import Path

from pypdf import PdfReader

from app.documents.loaders.base import (
    BaseDocumentLoader,
    PDFWithoutTextError,
)


class PDFLoader(BaseDocumentLoader):
    """Extracts text from PDF files using pypdf."""

    def load(self, file_path: str | Path) -> str:
        """Extract and return text from all pages of a PDF."""

        path = self.validate_file(file_path)

        if path.suffix.lower() != ".pdf":
            raise ValueError(
                f"PDFLoader only supports .pdf files: {path}"
            )

        reader = PdfReader(str(path))

        extracted_pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        extracted_text = "\n\n".join(extracted_pages).strip()

        if not extracted_text:
            raise PDFWithoutTextError(
                f"No extractable text found in PDF: {path}"
            )

        return extracted_text
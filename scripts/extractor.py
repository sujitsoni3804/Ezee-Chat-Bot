import fitz
import requests
from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import io

# Global reader initialized lazily
_easyocr_reader = None

def _get_ocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        print("Initializing EasyOCR (this may download model weights on first run)...")
        _easyocr_reader = easyocr.Reader(['en'])
    return _easyocr_reader

def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        text = ""
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page_num, page in enumerate(doc):
                page_text = page.get_text().strip()

                if not page_text:
                    # Attempt OCR fallback
                    try:
                        reader = _get_ocr_reader()
                        pix = page.get_pixmap(dpi=150)
                        img = Image.open(io.BytesIO(pix.tobytes())).convert('RGB')
                        img_np = np.array(img)
                        results = reader.readtext(img_np, detail=0)
                        text += "\n".join(results) + "\n"
                    except Exception as ocr_e:
                        print(f"OCR failed on page {page_num}: {ocr_e}")
                        raise RuntimeError(f"OCR processing failed: {ocr_e}")
                else:
                    text += page_text + "\n"
        return text.strip()
    except RuntimeError as re:
        raise Exception(str(re))
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""

def extract_text_from_url(url: str) -> str:
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')

        # Strip out scripts, styles, and other non-content tags
        for unwanted in soup(["script", "style", "header", "footer", "nav", "aside"]):
            unwanted.decompose()

        # Extract text mostly from paragraphs to ensure readability
        paragraphs = soup.find_all('p')
        text = "\n".join(p.get_text(separator=' ', strip=True) for p in paragraphs)

        return text.strip()
    except Exception as e:
        print(f"Error extracting text from URL {url}: {e}")
        return ""

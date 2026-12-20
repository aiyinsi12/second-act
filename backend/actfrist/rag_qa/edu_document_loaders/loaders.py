"""Load data as LangChain Documents; source content is never executed."""
import io
import logging
import re
import threading

from langchain_core.documents import Document

EXTENSIONS = {'.txt','.md','.pdf','.docx','.pptx','.png','.jpg','.jpeg','.webp','.bmp'}
_ocr = None
_ocr_lock = threading.Lock()
logger = logging.getLogger(__name__)


def ocr_image(image):
    global _ocr
    with _ocr_lock:
        if _ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR(intra_op_num_threads=4,inter_op_num_threads=1)
        result,_ = _ocr(image)
        return '\n'.join(line[1] for line in result or [])


def load_documents(raw,extension):
    sections = []
    if extension not in EXTENSIONS:
        raise ValueError('资料格式不受支持。')
    if extension in {'.txt','.md'}:
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = raw.decode('gb18030')
        heading,lines = '全文',[]
        for line in text.splitlines():
            if extension=='.md' and re.match(r'^#{1,6}\s+',line):
                if lines:
                    sections.append((heading,'\n'.join(lines)))
                heading,lines = re.sub(r'^#{1,6}\s+','',line).strip(),[]
            else:
                lines.append(line)
        if lines:
            sections.append((heading,'\n'.join(lines)))
    elif extension=='.pdf':
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise ValueError('PDF 已加密，请上传可读取的 PDF。')
        raster = None
        for i,page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ''
            except Exception as error:
                logger.warning('PDF page text extraction degraded to OCR (%s)',type(error).__name__)
                text = ''
            if not text.strip():
                import pypdfium2 as pdfium
                import numpy as np
                if raster is None:
                    raster = pdfium.PdfDocument(raw)
                raster_page = raster[i]
                bitmap = raster_page.render(scale=1.5)
                try:
                    text = ocr_image(np.asarray(bitmap.to_pil()))
                finally:
                    bitmap.close()
                    raster_page.close()
            sections.append((f'第 {i+1} 页',text))
        if raster is not None:
            raster.close()
    elif extension=='.docx':
        from docx import Document as WordDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        document = WordDocument(io.BytesIO(raw))
        heading,lines = '文档正文',[]
        for block in document.element.body:
            if block.tag.endswith('}p'):
                paragraph = Paragraph(block,document)
                if paragraph.style and paragraph.style.name.startswith('Heading'):
                    if lines:
                        sections.append((heading,'\n'.join(lines)))
                    heading,lines = paragraph.text,[]
                else:
                    lines.append(paragraph.text)
            elif block.tag.endswith('}tbl'):
                lines.extend(' | '.join(cell.text for cell in row.cells)
                             for row in Table(block,document).rows)
        if lines:
            sections.append((heading,'\n'.join(lines)))
    elif extension=='.pptx':
        from pptx import Presentation
        def iter_shapes(shapes):
            for shape in shapes:
                if shape.shape_type==6:
                    yield from iter_shapes(shape.shapes)
                else:
                    yield shape
        for i,slide in enumerate(Presentation(io.BytesIO(raw)).slides):
            texts = []
            for shape in iter_shapes(slide.shapes):
                if shape.has_text_frame:
                    texts.append(shape.text)
                if shape.has_table:
                    texts.extend(' | '.join(cell.text for cell in row.cells) for row in shape.table.rows)
                if shape.shape_type==13:
                    texts.append(ocr_image(shape.image.blob))
            sections.append((f'第 {i+1} 页幻灯片','\n'.join(texts)))
    else:
        sections = [('图片 OCR',ocr_image(raw))]
    return [Document(page_content=text.strip(),metadata={'locator':locator})
            for locator,text in sections if text.strip()]

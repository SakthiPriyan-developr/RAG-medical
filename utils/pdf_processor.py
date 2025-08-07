"""
PDF Processing utilities for medical documents
"""
import io
import logging
from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path
import json
import tempfile

import fitz  # PyMuPDF
import pdfplumber
import pandas as pd
from PIL import Image
import numpy as np

try:
    import tabula
    TABULA_AVAILABLE = True
except ImportError:
    TABULA_AVAILABLE = False
    logging.warning("tabula-py not available. Table extraction will be limited.")

try:
    import camelot
    CAMELOT_AVAILABLE = True
except ImportError:
    CAMELOT_AVAILABLE = False
    logging.warning("camelot-py not available. Advanced table extraction disabled.")

from .ocr_handler import OCRHandler
from .visual_content import VisualContentExtractor
from config.settings import PDF_CONFIG, MEDICAL_CONFIG

logger = logging.getLogger(__name__)

class PDFProcessor:
    """Comprehensive PDF processor for medical documents"""
    
    def __init__(self):
        self.pdf_config = PDF_CONFIG
        self.medical_config = MEDICAL_CONFIG
        self.ocr_handler = OCRHandler()
        self.visual_extractor = VisualContentExtractor()
        logger.info("PDF processor initialized")
        
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Process a PDF file and extract all content types
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary containing extracted content
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        try:
            # Initialize result structure
            result = {
                "file_path": pdf_path,
                "file_name": Path(pdf_path).name,
                "pages": [],
                "metadata": {},
                "text_content": "",
                "images": [],
                "tables": [],
                "handwritten_text": [],
                "structure": {},
                "processing_errors": []
            }
            
            # Extract metadata
            result["metadata"] = self._extract_metadata(pdf_path)
            
            # Extract visual content (images, tables, page previews)
            logger.info("Extracting visual content...")
            result["visual_content"] = self.visual_extractor.extract_all_visual_content(pdf_path)
            
            # Process with PyMuPDF for images and basic text
            pymupdf_result = self._process_with_pymupdf(pdf_path)
            
            # Process with pdfplumber for enhanced text and tables
            pdfplumber_result = self._process_with_pdfplumber(pdf_path)
            
            # Merge results
            result = self._merge_extraction_results(result, pymupdf_result, pdfplumber_result)
            
            # Post-process medical content
            result = self._post_process_medical_content(result)
            
            logger.info(f"Successfully processed PDF: {pdf_path}")
            return result
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise
    
    def _extract_metadata(self, pdf_path: str) -> Dict[str, Any]:
        """Extract PDF metadata"""
        try:
            doc = fitz.open(pdf_path)
            metadata = doc.metadata
            
            # Add file statistics
            metadata.update({
                "page_count": doc.page_count,
                "file_size": Path(pdf_path).stat().st_size,
                "is_encrypted": doc.is_encrypted,
                "is_pdf": doc.is_pdf
            })
            
            doc.close()
            return metadata
            
        except Exception as e:
            logger.error(f"Error extracting metadata: {e}")
            return {}
    
    def _process_with_pymupdf(self, pdf_path: str) -> Dict[str, Any]:
        """Process PDF with PyMuPDF for images and text"""
        result = {
            "pages": [],
            "images": [],
            "text_blocks": []
        }
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(doc.page_count):
                page = doc[page_num]
                
                page_result = {
                    "page_number": page_num + 1,
                    "text": "",
                    "images": [],
                    "text_blocks": [],
                    "drawings": []
                }
                
                # Extract text blocks with positioning
                blocks = page.get_text("dict")
                for block in blocks.get("blocks", []):
                    if "lines" in block:
                        block_text = ""
                        for line in block["lines"]:
                            for span in line["spans"]:
                                block_text += span["text"]
                        
                        if block_text.strip():
                            page_result["text_blocks"].append({
                                "text": block_text.strip(),
                                "bbox": block["bbox"],
                                "font_info": self._extract_font_info(block)
                            })
                            page_result["text"] += block_text + "\n"
                
                # Extract images
                image_list = page.get_images()
                for img_index, img in enumerate(image_list):
                    try:
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            img_data = pix.tobytes("png")
                            
                            # Convert to PIL Image for OCR
                            pil_image = Image.open(io.BytesIO(img_data))
                            
                            # Perform OCR on image
                            ocr_result = self.ocr_handler.extract_text_from_image(pil_image)
                            
                            page_result["images"].append({
                                "index": img_index,
                                "xref": xref,
                                "width": pix.width,
                                "height": pix.height,
                                "image_data": img_data,
                                "ocr_text": ocr_result.get("text", ""),
                                "ocr_confidence": ocr_result.get("confidence", 0.0),
                                "page_number": page_num + 1
                            })
                        
                        pix = None
                    except Exception as e:
                        logger.warning(f"Error processing image {img_index} on page {page_num + 1}: {e}")
                
                result["pages"].append(page_result)
                result["images"].extend(page_result["images"])
            
            doc.close()
            return result
            
        except Exception as e:
            logger.error(f"Error in PyMuPDF processing: {e}")
            return result
    
    def _process_with_pdfplumber(self, pdf_path: str) -> Dict[str, Any]:
        """Process PDF with pdfplumber for enhanced text and tables"""
        result = {
            "pages": [],
            "tables": [],
            "enhanced_text": ""
        }
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_result = {
                        "page_number": page_num + 1,
                        "text": "",
                        "tables": [],
                        "chars": [],
                        "lines": []
                    }
                    
                    # Extract text with character-level information
                    page_result["text"] = page.extract_text() or ""
                    page_result["chars"] = page.chars
                    
                    # Extract tables
                    tables = page.extract_tables()
                    for table_index, table in enumerate(tables):
                        if table:
                            # Convert table to DataFrame for better handling
                            df = pd.DataFrame(table[1:], columns=table[0] if table[0] else None)
                            
                            table_info = {
                                "page_number": page_num + 1,
                                "table_index": table_index,
                                "data": table,
                                "dataframe": df,
                                "shape": df.shape,
                                "bbox": page.bbox  # Could be more specific with table detection
                            }
                            
                            page_result["tables"].append(table_info)
                            result["tables"].append(table_info)
                    
                    # Try advanced table extraction if available
                    if TABULA_AVAILABLE or CAMELOT_AVAILABLE:
                        additional_tables = self._extract_tables_advanced(pdf_path, page_num + 1)
                        page_result["tables"].extend(additional_tables)
                        result["tables"].extend(additional_tables)
                    
                    result["pages"].append(page_result)
                    result["enhanced_text"] += page_result["text"] + "\n"
            
            return result
            
        except Exception as e:
            logger.error(f"Error in pdfplumber processing: {e}")
            return result
    
    def _extract_tables_advanced(self, pdf_path: str, page_number: int) -> List[Dict]:
        """Extract tables using advanced methods (tabula/camelot)"""
        tables = []
        
        # Try Camelot first (more accurate but slower)
        if CAMELOT_AVAILABLE:
            try:
                camelot_tables = camelot.read_pdf(pdf_path, pages=str(page_number))
                for i, table in enumerate(camelot_tables):
                    tables.append({
                        "page_number": page_number,
                        "table_index": f"camelot_{i}",
                        "data": table.df.values.tolist(),
                        "dataframe": table.df,
                        "shape": table.df.shape,
                        "accuracy": table.accuracy,
                        "method": "camelot"
                    })
            except Exception as e:
                logger.debug(f"Camelot table extraction failed for page {page_number}: {e}")
        
        # Try Tabula as fallback
        if TABULA_AVAILABLE and not tables:
            try:
                tabula_tables = tabula.read_pdf(pdf_path, pages=page_number, multiple_tables=True)
                for i, df in enumerate(tabula_tables):
                    if not df.empty:
                        tables.append({
                            "page_number": page_number,
                            "table_index": f"tabula_{i}",
                            "data": df.values.tolist(),
                            "dataframe": df,
                            "shape": df.shape,
                            "method": "tabula"
                        })
            except Exception as e:
                logger.debug(f"Tabula table extraction failed for page {page_number}: {e}")
        
        return tables
    
    def _merge_extraction_results(self, base_result: Dict, pymupdf_result: Dict, pdfplumber_result: Dict) -> Dict:
        """Merge results from different extraction methods"""
        
        # Merge page-level results
        for i, page in enumerate(base_result.get("pages", [])):
            if i < len(pymupdf_result.get("pages", [])):
                pymupdf_page = pymupdf_result["pages"][i]
                page.update({
                    "pymupdf_text": pymupdf_page.get("text", ""),
                    "pymupdf_blocks": pymupdf_page.get("text_blocks", []),
                    "images": pymupdf_page.get("images", [])
                })
            
            if i < len(pdfplumber_result.get("pages", [])):
                pdfplumber_page = pdfplumber_result["pages"][i]
                page.update({
                    "pdfplumber_text": pdfplumber_page.get("text", ""),
                    "tables": pdfplumber_page.get("tables", []),
                    "chars": pdfplumber_page.get("chars", [])
                })
            
            # Choose best text extraction
            page["text"] = self._choose_best_text(
                page.get("pymupdf_text", ""),
                page.get("pdfplumber_text", "")
            )
        
        # Merge global results
        base_result["images"] = pymupdf_result.get("images", [])
        base_result["tables"] = pdfplumber_result.get("tables", [])
        base_result["text_content"] = pdfplumber_result.get("enhanced_text", "")
        
        return base_result
    
    def _choose_best_text(self, pymupdf_text: str, pdfplumber_text: str) -> str:
        """Choose the best text extraction between methods"""
        
        # Simple heuristic: choose the longer text that's not just whitespace
        pymupdf_clean = pymupdf_text.strip()
        pdfplumber_clean = pdfplumber_text.strip()
        
        if not pymupdf_clean and not pdfplumber_clean:
            return ""
        elif not pymupdf_clean:
            return pdfplumber_clean
        elif not pdfplumber_clean:
            return pymupdf_clean
        else:
            # Choose the longer one, or pdfplumber as default (usually better)
            return pdfplumber_clean if len(pdfplumber_clean) >= len(pymupdf_clean) else pymupdf_clean
    
    def _extract_font_info(self, block: Dict) -> Dict:
        """Extract font information from a text block"""
        font_info = {
            "fonts": [],
            "sizes": [],
            "styles": []
        }
        
        try:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font_info["fonts"].append(span.get("font", ""))
                    font_info["sizes"].append(span.get("size", 0))
                    font_info["styles"].append(span.get("flags", 0))
        except Exception as e:
            logger.debug(f"Error extracting font info: {e}")
        
        return font_info
    
    def _post_process_medical_content(self, result: Dict) -> Dict:
        """Post-process content for medical domain specifics"""
        
        # Expand medical abbreviations in text content
        if self.medical_config["expand_abbreviations"]:
            result["text_content"] = self._expand_medical_abbreviations(result["text_content"])
            
            # Also expand in page-level text
            for page in result["pages"]:
                page["text"] = self._expand_medical_abbreviations(page["text"])
        
        # Extract medical entities and structure
        result["medical_entities"] = self._extract_medical_entities(result["text_content"])
        
        # Create document structure based on medical document patterns
        result["structure"] = self._create_document_structure(result)
        
        return result
    
    def _expand_medical_abbreviations(self, text: str) -> str:
        """Expand medical abbreviations in text"""
        expanded_text = text
        
        for abbrev, expansion in self.medical_config["medical_abbreviations"].items():
            # Use word boundaries to avoid partial replacements
            import re
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            replacement = f"{abbrev} ({expansion})"
            expanded_text = re.sub(pattern, replacement, expanded_text, flags=re.IGNORECASE)
        
        return expanded_text
    
    def _extract_medical_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract medical entities from text"""
        entities = {
            "medications": [],
            "conditions": [],
            "procedures": [],
            "anatomy": [],
            "lab_values": []
        }
        
        # This would ideally use a medical NER model
        # For now, we'll implement basic pattern matching
        import re
        
        # Basic patterns for common medical entities
        patterns = {
            "medications": [
                r'\b\w+cillin\b',  # antibiotics
                r'\b\w+zole\b',    # various medications
                r'\bmg\b|\bml\b',  # dosages
            ],
            "lab_values": [
                r'\d+\s*mg/dl\b',
                r'\d+\s*mmHg\b',
                r'\d+\s*bpm\b',
                r'\d+\.\d+\s*%\b'
            ]
        }
        
        for entity_type, pattern_list in patterns.items():
            for pattern in pattern_list:
                matches = re.findall(pattern, text, re.IGNORECASE)
                entities[entity_type].extend(matches)
        
        # Remove duplicates
        for entity_type in entities:
            entities[entity_type] = list(set(entities[entity_type]))
        
        return entities
    
    def _create_document_structure(self, result: Dict) -> Dict:
        """Create a structured representation of the medical document"""
        
        structure = {
            "sections": [],
            "section_map": {},
            "hierarchy": {}
        }
        
        # Common medical document sections
        medical_sections = [
            "chief complaint", "history of present illness", "past medical history",
            "medications", "allergies", "social history", "family history",
            "review of systems", "physical examination", "assessment", "plan"
        ]
        
        text = result["text_content"].lower()
        
        # Simple section detection
        for section in medical_sections:
            if section in text:
                # Find approximate location
                start_pos = text.find(section)
                structure["section_map"][section] = {
                    "found": True,
                    "position": start_pos,
                    "content": ""  # Could extract section content here
                }
            else:
                structure["section_map"][section] = {"found": False}
        
        return structure
    
    def chunk_document(self, result: Dict, chunk_size: int = None, chunk_overlap: int = None) -> List[Dict]:
        """
        Chunk the processed document for embedding
        
        Args:
            result: Processed document result
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of document chunks
        """
        chunk_size = chunk_size or self.pdf_config["chunk_size"]
        chunk_overlap = chunk_overlap or self.pdf_config["chunk_overlap"]
        
        chunks = []
        text = result["text_content"]
        
        # Simple sentence-aware chunking
        sentences = self._split_into_sentences(text)
        current_chunk = ""
        current_length = 0
        chunk_id = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > chunk_size and current_chunk:
                # Create chunk
                chunk = self._create_chunk(
                    chunk_id, current_chunk, result, chunk_size, chunk_overlap
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk, chunk_overlap)
                current_chunk = overlap_text + sentence
                current_length = len(current_chunk)
                chunk_id += 1
            else:
                current_chunk += sentence + " "
                current_length += sentence_length + 1
        
        # Add final chunk
        if current_chunk.strip():
            chunk = self._create_chunk(
                chunk_id, current_chunk, result, chunk_size, chunk_overlap
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences, preserving medical context"""
        import re
        
        # Simple sentence splitting on periods followed by space and capital letter
        # This avoids the variable-width lookbehind issue with medical abbreviations
        sentences = re.split(r'\. (?=[A-Z])', text)
        
        return [s.strip() for s in sentences if s.strip()]
    
    def _get_overlap_text(self, text: str, overlap_size: int) -> str:
        """Get overlap text from the end of a chunk"""
        if len(text) <= overlap_size:
            return text
        
        # Try to get complete sentences for overlap
        sentences = self._split_into_sentences(text)
        overlap_text = ""
        
        for sentence in reversed(sentences):
            if len(overlap_text) + len(sentence) <= overlap_size:
                overlap_text = sentence + " " + overlap_text
            else:
                break
        
        return overlap_text.strip()
    
    def _create_chunk(self, chunk_id: int, text: str, document_result: Dict, 
                     chunk_size: int, chunk_overlap: int) -> Dict:
        """Create a document chunk with metadata"""
        
        return {
            "chunk_id": chunk_id,
            "text": text.strip(),
            "length": len(text),
            "source_file": document_result["file_name"],
            "file_path": document_result["file_path"],
            "page_range": self._determine_page_range(text, document_result),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "medical_entities": self._extract_medical_entities(text),
            "metadata": {
                "document_title": document_result["metadata"].get("title", ""),
                "creation_date": document_result["metadata"].get("creationDate", ""),
                "page_count": document_result["metadata"].get("page_count", 0)
            }
        }
    
    def _determine_page_range(self, chunk_text: str, document_result: Dict) -> List[int]:
        """Determine which pages a chunk spans"""
        # Simple heuristic: check which pages contain portions of the chunk text
        pages_found = []
        
        for page in document_result.get("pages", []):
            if any(line in page.get("text", "") for line in chunk_text.split('\n')[:3]):
                pages_found.append(page["page_number"])
        
        return pages_found or [1]  # Default to page 1 if no match found

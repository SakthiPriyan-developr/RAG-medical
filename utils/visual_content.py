"""
Enhanced Visual Content Extractor for Medical RAG System
Handles images, diagrams, tables, and page previews
"""

import os
import io
import base64
import json
from typing import Dict, List, Optional, Any, Tuple
import fitz  # PyMuPDF
import pdfplumber
from PIL import Image, ImageDraw, ImageFont
import logging

logger = logging.getLogger(__name__)

class VisualContentExtractor:
    """Extract and process visual content from PDFs including images, tables, and page previews"""
    
    def __init__(self, output_dir: str = "data/visual_content"):
        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.tables_dir = os.path.join(output_dir, "tables")
        self.previews_dir = os.path.join(output_dir, "previews")
        
        # Create directories
        for directory in [self.output_dir, self.images_dir, self.tables_dir, self.previews_dir]:
            os.makedirs(directory, exist_ok=True)
    
    def extract_all_visual_content(self, pdf_path: str) -> Dict[str, Any]:
        """Extract all visual content from PDF"""
        filename = os.path.basename(pdf_path)
        base_name = os.path.splitext(filename)[0]
        
        visual_content = {
            "source_file": filename,
            "images": [],
            "tables": [],
            "page_previews": [],
            "diagrams": []
        }
        
        try:
            # Extract images and diagrams
            images_info = self.extract_images(pdf_path, base_name)
            visual_content["images"] = images_info
            
            # Extract tables
            tables_info = self.extract_tables(pdf_path, base_name)
            visual_content["tables"] = tables_info
            
            # Generate page previews
            previews_info = self.generate_page_previews(pdf_path, base_name)
            visual_content["page_previews"] = previews_info
            
            # Detect diagrams (images with text content)
            diagrams_info = self.detect_diagrams(images_info)
            visual_content["diagrams"] = diagrams_info
            
            logger.info(f"Extracted visual content: {len(images_info)} images, {len(tables_info)} tables, {len(previews_info)} previews")
            
        except Exception as e:
            logger.error(f"Error extracting visual content from {pdf_path}: {e}")
        
        return visual_content
    
    def extract_images(self, pdf_path: str, base_name: str) -> List[Dict[str, Any]]:
        """Extract images from PDF pages"""
        images_info = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                for img_index, img in enumerate(image_list):
                    try:
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        # Convert to PIL Image
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            img_data = pix.tobytes("png")
                            pil_image = Image.open(io.BytesIO(img_data))
                            
                            # Save image
                            img_filename = f"{base_name}_page{page_num + 1}_img{img_index + 1}.png"
                            img_path = os.path.join(self.images_dir, img_filename)
                            pil_image.save(img_path)
                            
                            # Get image dimensions and properties
                            bbox = page.get_image_bbox(img)
                            
                            image_info = {
                                "filename": img_filename,
                                "path": img_path,
                                "page_number": page_num + 1,
                                "image_index": img_index + 1,
                                "width": pil_image.width,
                                "height": pil_image.height,
                                "bbox": list(bbox) if bbox else None,
                                "format": "PNG",
                                "size_bytes": os.path.getsize(img_path),
                                "base64": self.image_to_base64(img_path)
                            }
                            
                            images_info.append(image_info)
                        
                        pix = None
                        
                    except Exception as e:
                        logger.warning(f"Failed to extract image {img_index} from page {page_num + 1}: {e}")
                        continue
            
            doc.close()
            
        except Exception as e:
            logger.error(f"Error extracting images from {pdf_path}: {e}")
        
        return images_info
    
    def extract_tables(self, pdf_path: str, base_name: str) -> List[Dict[str, Any]]:
        """Extract tables from PDF with enhanced formatting"""
        tables_info = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    
                    for table_index, table in enumerate(tables):
                        if table and len(table) > 1:  # Ensure it's a meaningful table
                            try:
                                # Process table data
                                cleaned_table = []
                                for row in table:
                                    cleaned_row = [cell.strip() if cell else "" for cell in row]
                                    if any(cleaned_row):  # Skip empty rows
                                        cleaned_table.append(cleaned_row)
                                
                                if len(cleaned_table) > 1:  # Must have header + at least one data row
                                    # Generate table visualization
                                    table_filename = f"{base_name}_page{page_num + 1}_table{table_index + 1}.png"
                                    table_path = os.path.join(self.tables_dir, table_filename)
                                    
                                    # Create table image
                                    table_image = self.create_table_image(cleaned_table)
                                    table_image.save(table_path)
                                    
                                    # Save table data as JSON
                                    json_filename = f"{base_name}_page{page_num + 1}_table{table_index + 1}.json"
                                    json_path = os.path.join(self.tables_dir, json_filename)
                                    
                                    table_data = {
                                        "headers": cleaned_table[0] if cleaned_table else [],
                                        "rows": cleaned_table[1:] if len(cleaned_table) > 1 else [],
                                        "num_columns": len(cleaned_table[0]) if cleaned_table else 0,
                                        "num_rows": len(cleaned_table) - 1 if len(cleaned_table) > 1 else 0
                                    }
                                    
                                    with open(json_path, 'w') as f:
                                        json.dump(table_data, f, indent=2)
                                    
                                    table_info = {
                                        "filename": table_filename,
                                        "path": table_path,
                                        "json_path": json_path,
                                        "page_number": page_num + 1,
                                        "table_index": table_index + 1,
                                        "num_columns": table_data["num_columns"],
                                        "num_rows": table_data["num_rows"],
                                        "headers": table_data["headers"],
                                        "data": cleaned_table,
                                        "base64": self.image_to_base64(table_path)
                                    }
                                    
                                    tables_info.append(table_info)
                                    
                            except Exception as e:
                                logger.warning(f"Failed to process table {table_index} on page {page_num + 1}: {e}")
                                continue
        
        except Exception as e:
            logger.error(f"Error extracting tables from {pdf_path}: {e}")
        
        return tables_info
    
    def generate_page_previews(self, pdf_path: str, base_name: str, dpi: int = 150) -> List[Dict[str, Any]]:
        """Generate page preview images"""
        previews_info = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Render page as image
                mat = fitz.Matrix(dpi / 72, dpi / 72)  # Scale for DPI
                pix = page.get_pixmap(matrix=mat)
                
                # Convert to PIL Image
                img_data = pix.tobytes("png")
                pil_image = Image.open(io.BytesIO(img_data))
                
                # Save preview
                preview_filename = f"{base_name}_page{page_num + 1}_preview.png"
                preview_path = os.path.join(self.previews_dir, preview_filename)
                pil_image.save(preview_path)
                
                # Create thumbnail
                thumbnail = pil_image.copy()
                thumbnail.thumbnail((300, 400), Image.Resampling.LANCZOS)
                thumbnail_filename = f"{base_name}_page{page_num + 1}_thumb.png"
                thumbnail_path = os.path.join(self.previews_dir, thumbnail_filename)
                thumbnail.save(thumbnail_path)
                
                preview_info = {
                    "filename": preview_filename,
                    "path": preview_path,
                    "thumbnail_filename": thumbnail_filename,
                    "thumbnail_path": thumbnail_path,
                    "page_number": page_num + 1,
                    "width": pil_image.width,
                    "height": pil_image.height,
                    "dpi": dpi,
                    "base64": self.image_to_base64(preview_path),
                    "thumbnail_base64": self.image_to_base64(thumbnail_path)
                }
                
                previews_info.append(preview_info)
                
                pix = None
        
            doc.close()
            
        except Exception as e:
            logger.error(f"Error generating page previews for {pdf_path}: {e}")
        
        return previews_info
    
    def detect_diagrams(self, images_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Detect which images are likely to be diagrams vs photos"""
        diagrams = []
        
        for img_info in images_info:
            try:
                # Load image
                pil_image = Image.open(img_info["path"])
                
                # Simple heuristics to detect diagrams
                is_diagram = False
                
                # Check image properties
                width, height = pil_image.size
                aspect_ratio = width / height if height > 0 else 1
                
                # Diagrams often have:
                # - Specific aspect ratios
                # - Limited color palette
                # - Sharp edges (not photographic)
                
                if 0.5 <= aspect_ratio <= 3.0:  # Reasonable diagram proportions
                    # Check if image has limited colors (typical for diagrams)
                    colors = pil_image.getcolors(maxcolors=256)
                    if colors and len(colors) <= 50:  # Limited color palette
                        is_diagram = True
                
                if is_diagram:
                    diagram_info = img_info.copy()
                    diagram_info["type"] = "diagram"
                    diagram_info["confidence"] = 0.8  # Simple confidence score
                    diagrams.append(diagram_info)
                    
            except Exception as e:
                logger.warning(f"Error analyzing image {img_info['filename']}: {e}")
                continue
        
        return diagrams
    
    def create_table_image(self, table_data: List[List[str]], 
                          cell_width: int = 150, cell_height: int = 30) -> Image.Image:
        """Create a visual representation of table data"""
        if not table_data:
            return Image.new('RGB', (100, 50), 'white')
        
        num_rows = len(table_data)
        num_cols = max(len(row) for row in table_data) if table_data else 0
        
        # Calculate image dimensions
        img_width = num_cols * cell_width
        img_height = num_rows * cell_height
        
        # Create image
        img = Image.new('RGB', (img_width, img_height), 'white')
        draw = ImageDraw.Draw(img)
        
        # Try to load a font, fallback to default
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
        except:
            try:
                font = ImageFont.load_default()
            except:
                font = None
        
        # Draw table
        for row_idx, row in enumerate(table_data):
            for col_idx, cell in enumerate(row):
                # Calculate cell position
                x = col_idx * cell_width
                y = row_idx * cell_height
                
                # Draw cell border
                draw.rectangle([x, y, x + cell_width, y + cell_height], 
                             outline='black', width=1)
                
                # Draw cell text
                if cell and font:
                    # Truncate long text
                    display_text = str(cell)[:20] + "..." if len(str(cell)) > 20 else str(cell)
                    
                    # Center text in cell
                    bbox = draw.textbbox((0, 0), display_text, font=font)
                    text_width = bbox[2] - bbox[0]
                    text_height = bbox[3] - bbox[1]
                    
                    text_x = x + (cell_width - text_width) // 2
                    text_y = y + (cell_height - text_height) // 2
                    
                    draw.text((text_x, text_y), display_text, fill='black', font=font)
        
        return img
    
    def image_to_base64(self, image_path: str) -> str:
        """Convert image to base64 string for web display"""
        try:
            with open(image_path, "rb") as img_file:
                return base64.b64encode(img_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error converting image to base64: {e}")
            return ""
    
    def get_visual_content_for_chunk(self, chunk_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Get visual content related to a specific document chunk"""
        source_file = chunk_metadata.get("source_file", "")
        page_range = chunk_metadata.get("page_range", "[]")
        
        if isinstance(page_range, str):
            try:
                page_numbers = json.loads(page_range)
            except:
                page_numbers = []
        else:
            page_numbers = page_range
        
        base_name = os.path.splitext(source_file)[0]
        
        related_visual = {
            "images": [],
            "tables": [],
            "page_previews": [],
            "diagrams": []
        }
        
        # Find visual content for relevant pages
        for page_num in page_numbers:
            # Look for images
            for img_file in os.listdir(self.images_dir):
                if f"{base_name}_page{page_num}_" in img_file:
                    img_path = os.path.join(self.images_dir, img_file)
                    related_visual["images"].append({
                        "filename": img_file,
                        "path": img_path,
                        "page_number": page_num,
                        "base64": self.image_to_base64(img_path)
                    })
            
            # Look for tables
            for table_file in os.listdir(self.tables_dir):
                if f"{base_name}_page{page_num}_table" in table_file and table_file.endswith('.png'):
                    table_path = os.path.join(self.tables_dir, table_file)
                    related_visual["tables"].append({
                        "filename": table_file,
                        "path": table_path,
                        "page_number": page_num,
                        "base64": self.image_to_base64(table_path)
                    })
            
            # Look for page previews
            for preview_file in os.listdir(self.previews_dir):
                if f"{base_name}_page{page_num}_preview" in preview_file:
                    preview_path = os.path.join(self.previews_dir, preview_file)
                    related_visual["page_previews"].append({
                        "filename": preview_file,
                        "path": preview_path,
                        "page_number": page_num,
                        "base64": self.image_to_base64(preview_path)
                    })
        
        return related_visual

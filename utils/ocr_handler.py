"""
OCR and handwriting recognition handler for medical documents
"""
import logging
from typing import Dict, List, Any, Optional, Tuple
import io
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    logging.warning("PaddleOCR not available. OCR functionality will be limited.")

from config.settings import OCR_CONFIG

logger = logging.getLogger(__name__)

class OCRHandler:
    """Handle OCR operations for medical documents with handwriting support"""
    
    def __init__(self):
        self.config = OCR_CONFIG
        self.ocr_engine = None
        self._initialize_ocr()
    
    def _initialize_ocr(self):
        """Initialize the OCR engine"""
        if PADDLEOCR_AVAILABLE:
            try:
                # Try to initialize PaddleOCR with minimal config
                self.ocr_engine = PaddleOCR(
                    use_angle_cls=self.config["use_angle_cls"],
                    lang=self.config["lang"]
                )
                logger.info("PaddleOCR initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize PaddleOCR: {e}")
                logger.warning("OCR functionality will be limited")
                self.ocr_engine = None
        else:
            logger.warning("PaddleOCR not available. OCR functionality will be limited")
            self.ocr_engine = None
    
    def extract_text_from_image(self, image: Image.Image) -> Dict[str, Any]:
        """
        Extract text from an image using OCR
        
        Args:
            image: PIL Image object
            
        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            # Preprocess image for better OCR
            processed_image = self._preprocess_image(image)
            
            if self.ocr_engine:
                # Use PaddleOCR
                result = self._extract_with_paddleocr(processed_image)
            else:
                # Use fallback method
                result = self._extract_with_fallback(processed_image)
            
            # Post-process for medical content
            result = self._post_process_medical_ocr(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error in OCR text extraction: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "word_boxes": [],
                "line_boxes": [],
                "processing_error": str(e)
            }
    
    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR results
        
        Args:
            image: Original PIL Image
            
        Returns:
            Preprocessed PIL Image
        """
        try:
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Enhance contrast for medical documents (often scanned/photocopied)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.5)
            
            # Enhance sharpness for handwritten text
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            # Apply slight noise reduction
            image = image.filter(ImageFilter.MedianFilter(size=3))
            
            # Resize if too small (helps with OCR accuracy)
            width, height = image.size
            if width < 300 or height < 300:
                scale_factor = max(300 / width, 300 / height)
                new_size = (int(width * scale_factor), int(height * scale_factor))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            return image
            
        except Exception as e:
            logger.warning(f"Error in image preprocessing: {e}")
            return image  # Return original if preprocessing fails
    
    def _extract_with_paddleocr(self, image: Image.Image) -> Dict[str, Any]:
        """Extract text using PaddleOCR"""
        try:
            # Convert PIL image to numpy array
            img_array = np.array(image)
            
            # Run OCR
            ocr_result = self.ocr_engine.ocr(img_array, cls=True)
            
            # Parse results
            text_lines = []
            word_boxes = []
            line_boxes = []
            confidences = []
            
            if ocr_result and ocr_result[0]:
                for line in ocr_result[0]:
                    if line:
                        # Extract bounding box and text
                        bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                        text_info = line[1]  # (text, confidence)
                        
                        text = text_info[0]
                        confidence = text_info[1]
                        
                        if confidence >= self.config["confidence_threshold"]:
                            text_lines.append(text)
                            confidences.append(confidence)
                            
                            # Store bounding boxes
                            line_boxes.append({
                                "bbox": bbox,
                                "text": text,
                                "confidence": confidence
                            })
                            
                            # Extract word-level boxes if possible
                            words = text.split()
                            if len(words) > 1:
                                # Approximate word positions
                                word_width = (bbox[1][0] - bbox[0][0]) / len(words)
                                for i, word in enumerate(words):
                                    word_x1 = bbox[0][0] + i * word_width
                                    word_x2 = bbox[0][0] + (i + 1) * word_width
                                    word_bbox = [
                                        [word_x1, bbox[0][1]],
                                        [word_x2, bbox[1][1]],
                                        [word_x2, bbox[2][1]],
                                        [word_x1, bbox[3][1]]
                                    ]
                                    word_boxes.append({
                                        "bbox": word_bbox,
                                        "text": word,
                                        "confidence": confidence
                                    })
                            else:
                                word_boxes.append({
                                    "bbox": bbox,
                                    "text": text,
                                    "confidence": confidence
                                })
            
            # Combine all text
            full_text = " ".join(text_lines)
            avg_confidence = np.mean(confidences) if confidences else 0.0
            
            return {
                "text": full_text,
                "confidence": float(avg_confidence),
                "word_boxes": word_boxes,
                "line_boxes": line_boxes,
                "method": "paddleocr",
                "preprocessing_applied": True
            }
            
        except Exception as e:
            logger.error(f"PaddleOCR extraction failed: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "word_boxes": [],
                "line_boxes": [],
                "extraction_error": str(e)
            }
    
    def _extract_with_fallback(self, image: Image.Image) -> Dict[str, Any]:
        """Fallback OCR method when PaddleOCR is not available"""
        logger.warning("Using fallback OCR method - results may be limited")
        
        try:
            # Try pytesseract if available
            try:
                import pytesseract
                
                # Configure for medical documents
                config = '--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,/:;()-+ '
                
                text = pytesseract.image_to_string(image, config=config)
                confidence = 0.5  # Default confidence for pytesseract
                
                return {
                    "text": text.strip(),
                    "confidence": confidence,
                    "word_boxes": [],
                    "line_boxes": [],
                    "method": "pytesseract_fallback"
                }
                
            except ImportError:
                # Ultimate fallback - return empty result
                logger.warning("No OCR engine available")
                return {
                    "text": "",
                    "confidence": 0.0,
                    "word_boxes": [],
                    "line_boxes": [],
                    "method": "no_ocr_available"
                }
                
        except Exception as e:
            logger.error(f"Fallback OCR failed: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "word_boxes": [],
                "line_boxes": [],
                "fallback_error": str(e)
            }
    
    def _post_process_medical_ocr(self, ocr_result: Dict[str, Any]) -> Dict[str, Any]:
        """Post-process OCR results for medical content"""
        
        text = ocr_result.get("text", "")
        
        if not text:
            return ocr_result
        
        # Medical-specific text cleaning
        cleaned_text = self._clean_medical_text(text)
        
        # Detect potential handwritten sections
        handwriting_indicators = self._detect_handwriting_indicators(ocr_result)
        
        # Medical entity recognition in OCR text
        medical_entities = self._extract_medical_entities_ocr(cleaned_text)
        
        # Update result
        ocr_result.update({
            "text": cleaned_text,
            "original_text": text,
            "is_likely_handwritten": handwriting_indicators["is_handwritten"],
            "handwriting_confidence": handwriting_indicators["confidence"],
            "medical_entities": medical_entities,
            "medical_keywords_found": len(medical_entities) > 0
        })
        
        return ocr_result
    
    def _clean_medical_text(self, text: str) -> str:
        """Clean OCR text with medical context awareness"""
        import re
        
        # Common OCR errors in medical documents
        medical_corrections = {
            r'\bO\b': '0',  # O often misread as 0 in vitals
            r'\bl\b': '1',  # l often misread as 1 in numbers
            r'mg/di': 'mg/dl',  # Common lab unit
            r'mm/Hg': 'mmHg',   # Blood pressure unit
            r'bpm\b': 'bpm',    # Heart rate unit
            r'\bDx\b': 'Dx',    # Diagnosis
            r'\bRx\b': 'Rx',    # Prescription
            r'\bHx\b': 'Hx',    # History
        }
        
        cleaned_text = text
        
        # Apply corrections
        for pattern, replacement in medical_corrections.items():
            cleaned_text = re.sub(pattern, replacement, cleaned_text, flags=re.IGNORECASE)
        
        # Remove excessive whitespace
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
        
        # Fix common spacing issues around punctuation
        cleaned_text = re.sub(r'\s+([,.;:])', r'\1', cleaned_text)
        cleaned_text = re.sub(r'([,.;:])\s*', r'\1 ', cleaned_text)
        
        return cleaned_text.strip()
    
    def _detect_handwriting_indicators(self, ocr_result: Dict[str, Any]) -> Dict[str, Any]:
        """Detect if the OCR text is likely from handwriting"""
        
        indicators = {
            "is_handwritten": False,
            "confidence": 0.0,
            "indicators": []
        }
        
        # Low OCR confidence often indicates handwriting
        if ocr_result.get("confidence", 1.0) < 0.6:
            indicators["indicators"].append("low_ocr_confidence")
        
        # Irregular character spacing in bounding boxes
        word_boxes = ocr_result.get("word_boxes", [])
        if word_boxes:
            # Calculate spacing variations (simplified)
            spacing_variations = len([box for box in word_boxes if box.get("confidence", 1.0) < 0.7])
            if spacing_variations > len(word_boxes) * 0.3:
                indicators["indicators"].append("irregular_spacing")
        
        # Presence of medical abbreviations (often handwritten)
        text = ocr_result.get("text", "")
        medical_abbrevs = ["Dx", "Rx", "Hx", "PE", "CC", "HPI", "PMH"]
        if any(abbrev in text for abbrev in medical_abbrevs):
            indicators["indicators"].append("medical_abbreviations")
        
        # Calculate overall confidence
        indicator_count = len(indicators["indicators"])
        if indicator_count >= 2:
            indicators["is_handwritten"] = True
            indicators["confidence"] = min(0.8, indicator_count * 0.3)
        elif indicator_count == 1:
            indicators["confidence"] = 0.4
        
        return indicators
    
    def _extract_medical_entities_ocr(self, text: str) -> List[Dict[str, str]]:
        """Extract medical entities from OCR text"""
        entities = []
        
        # Simple patterns for medical entities in OCR text
        import re
        
        patterns = {
            "vital_signs": [
                (r'BP:?\s*(\d+/\d+)', 'blood_pressure'),
                (r'HR:?\s*(\d+)', 'heart_rate'),
                (r'RR:?\s*(\d+)', 'respiratory_rate'),
                (r'Temp:?\s*(\d+\.?\d*)', 'temperature'),
                (r'O2:?\s*(\d+)%?', 'oxygen_saturation')
            ],
            "medications": [
                (r'(\w+cillin)\s*(\d+\s*mg)', 'antibiotic'),
                (r'(\w+zole)\s*(\d+\s*mg)', 'medication'),
                (r'(\w+)\s+(\d+\s*mg)', 'medication_dose')
            ],
            "lab_values": [
                (r'(\d+\.?\d*)\s*mg/dl', 'lab_value'),
                (r'(\d+\.?\d*)\s*mmHg', 'pressure_value'),
                (r'(\d+\.?\d*)\s*%', 'percentage_value')
            ]
        }
        
        for category, pattern_list in patterns.items():
            for pattern, entity_type in pattern_list:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entities.append({
                        "text": match.group(0),
                        "category": category,
                        "type": entity_type,
                        "start": match.start(),
                        "end": match.end()
                    })
        
        return entities
    
    def extract_handwritten_prescriptions(self, image: Image.Image) -> Dict[str, Any]:
        """
        Specialized extraction for handwritten prescriptions
        
        Args:
            image: PIL Image of prescription
            
        Returns:
            Dictionary with prescription information
        """
        try:
            # Enhanced preprocessing for prescriptions
            processed_image = self._preprocess_prescription_image(image)
            
            # Extract text with specialized settings
            ocr_result = self.extract_text_from_image(processed_image)
            
            # Parse prescription-specific information
            prescription_info = self._parse_prescription_info(ocr_result["text"])
            
            # Combine results
            result = {
                **ocr_result,
                "prescription_info": prescription_info,
                "is_prescription": True
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error extracting handwritten prescription: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "prescription_info": {},
                "extraction_error": str(e)
            }
    
    def _preprocess_prescription_image(self, image: Image.Image) -> Image.Image:
        """Specialized preprocessing for prescription images"""
        
        # Apply standard preprocessing
        processed = self._preprocess_image(image)
        
        # Additional prescription-specific enhancements
        try:
            # Increase contrast more aggressively for handwriting
            enhancer = ImageEnhance.Contrast(processed)
            processed = enhancer.enhance(2.0)
            
            # Convert to grayscale for better handwriting recognition
            processed = processed.convert('L').convert('RGB')
            
            return processed
            
        except Exception as e:
            logger.warning(f"Prescription preprocessing error: {e}")
            return image
    
    def _parse_prescription_info(self, text: str) -> Dict[str, Any]:
        """Parse prescription-specific information from OCR text"""
        import re
        
        prescription_info = {
            "medications": [],
            "dosages": [],
            "frequencies": [],
            "durations": [],
            "patient_name": "",
            "doctor_name": "",
            "date": ""
        }
        
        # Medication patterns
        med_patterns = [
            r'(\w+cillin)\s*(\d+\s*mg)',
            r'(\w+)\s+(\d+\s*mg)\s+(once|twice|three times|QD|BID|TID|QID)',
            r'Take\s+(\w+)\s+(\d+\s*mg)'
        ]
        
        for pattern in med_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                prescription_info["medications"].append(match.group(1))
                if len(match.groups()) > 1:
                    prescription_info["dosages"].append(match.group(2))
        
        # Frequency patterns
        freq_patterns = [
            r'\b(once|twice|three times|QD|BID|TID|QID)\b',
            r'\b(\d+)\s*times?\s*(daily|per day|a day)\b'
        ]
        
        for pattern in freq_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            prescription_info["frequencies"].extend([match[0] if isinstance(match, tuple) else match for match in matches])
        
        # Duration patterns
        duration_patterns = [
            r'for\s+(\d+)\s*(days?|weeks?|months?)',
            r'(\d+)\s*(day|week|month)\s*(supply|course)'
        ]
        
        for pattern in duration_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            prescription_info["durations"].extend([f"{match[0]} {match[1]}" for match in matches])
        
        return prescription_info

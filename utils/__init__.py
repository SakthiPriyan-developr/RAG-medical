"""
Utility functions for the medical RAG system
"""
import logging
import os
from typing import Dict, Any, List, Optional
import json
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

def setup_directories():
    """Ensure all required directories exist"""
    from config.settings import BASE_DIR, DATA_DIR, VECTOR_DB_DIR, LOGS_DIR
    
    directories = [DATA_DIR, VECTOR_DB_DIR, LOGS_DIR]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {directory}")

def validate_file_type(file_path: str, allowed_extensions: List[str] = None) -> bool:
    """
    Validate file type against allowed extensions
    
    Args:
        file_path: Path to the file
        allowed_extensions: List of allowed extensions (e.g., ['.pdf', '.txt'])
        
    Returns:
        True if file type is allowed
    """
    if allowed_extensions is None:
        allowed_extensions = ['.pdf']
    
    file_extension = Path(file_path).suffix.lower()
    return file_extension in allowed_extensions

def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename for safe storage
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    import re
    
    # Remove or replace dangerous characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove multiple underscores
    sanitized = re.sub(r'_+', '_', sanitized)
    
    # Ensure it's not too long
    if len(sanitized) > 200:
        name_part = sanitized[:150]
        ext_part = Path(sanitized).suffix
        sanitized = name_part + ext_part
    
    return sanitized

def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human readable format
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted size string
    """
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f} {size_names[i]}"

def format_processing_time(seconds: float) -> str:
    """
    Format processing time in human readable format
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def save_processing_report(results: List[Dict[str, Any]], output_path: str):
    """
    Save processing results to a JSON report
    
    Args:
        results: List of processing results
        output_path: Path to save the report
    """
    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_files": len(results),
            "successful": sum(1 for r in results if r.get("status") == "success"),
            "failed": sum(1 for r in results if r.get("status") == "error"),
            "total_pages": sum(r.get("pages_processed", 0) for r in results if r.get("status") == "success"),
            "total_chunks": sum(r.get("chunks_created", 0) for r in results if r.get("status") == "success")
        },
        "results": results
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    
    logger.info(f"Processing report saved to: {output_path}")

def load_processing_report(report_path: str) -> Dict[str, Any]:
    """
    Load processing report from JSON file
    
    Args:
        report_path: Path to the report file
        
    Returns:
        Report data
    """
    try:
        with open(report_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading processing report: {e}")
        return {}

def extract_patient_info(text: str) -> Dict[str, Any]:
    """
    Extract basic patient information from medical text
    
    Args:
        text: Medical document text
        
    Returns:
        Dictionary with extracted patient info
    """
    import re
    
    patient_info = {
        "name": None,
        "age": None,
        "gender": None,
        "mrn": None,  # Medical Record Number
        "dob": None   # Date of Birth
    }
    
    # Simple pattern matching for common patient info
    patterns = {
        "name": [
            r"Patient\s*:\s*([A-Za-z\s,]+)",
            r"Name\s*:\s*([A-Za-z\s,]+)",
            r"Pt\s*:\s*([A-Za-z\s,]+)"
        ],
        "age": [
            r"Age\s*:\s*(\d+)",
            r"(\d+)\s*year[s]?\s*old",
            r"(\d+)\s*y/o",
            r"Age\s+(\d+)"
        ],
        "gender": [
            r"\b(male|female|M|F)\b",
            r"Gender\s*:\s*(male|female|M|F)"
        ],
        "mrn": [
            r"MRN\s*:\s*(\w+)",
            r"Medical\s+Record\s*:\s*(\w+)",
            r"ID\s*:\s*(\w+)"
        ]
    }
    
    for field, pattern_list in patterns.items():
        for pattern in pattern_list:
            match = re.search(pattern, text, re.IGNORECASE)
            if match and not patient_info[field]:
                patient_info[field] = match.group(1).strip()
                break
    
    return patient_info

def anonymize_patient_data(text: str, replacement: str = "[PATIENT]") -> str:
    """
    Basic anonymization of patient data in text
    
    Args:
        text: Original text
        replacement: Replacement string for patient identifiers
        
    Returns:
        Anonymized text
    """
    import re
    
    # Patterns for common patient identifiers
    patterns = [
        r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',  # Names (basic)
        r'\b\d{3}-\d{2}-\d{4}\b',           # SSN
        r'\b\d{10,}\b',                     # Long numbers (could be MRN)
        r'\b[A-Z]{2}\d{8}\b'                # ID patterns
    ]
    
    anonymized_text = text
    
    for pattern in patterns:
        anonymized_text = re.sub(pattern, replacement, anonymized_text)
    
    return anonymized_text

def validate_medical_document(text: str) -> Dict[str, Any]:
    """
    Validate if text appears to be from a medical document
    
    Args:
        text: Document text
        
    Returns:
        Validation results
    """
    medical_indicators = [
        # Common medical terms
        r'\b(patient|diagnosis|treatment|medication|prescription)\b',
        r'\b(blood pressure|heart rate|temperature|weight|height)\b',
        r'\b(history|examination|assessment|plan)\b',
        r'\b(mg|ml|kg|lbs|°F|°C|mmHg|bpm)\b',
        
        # Medical abbreviations
        r'\b(BP|HR|RR|O2|Dx|Rx|Hx|PE|CC|HPI|PMH)\b',
        
        # Common medical sections
        r'\b(chief complaint|present illness|medical history|physical exam)\b'
    ]
    
    matches = 0
    total_patterns = len(medical_indicators)
    
    import re
    
    for pattern in medical_indicators:
        if re.search(pattern, text, re.IGNORECASE):
            matches += 1
    
    confidence = matches / total_patterns
    
    return {
        "is_medical": confidence > 0.2,  # At least 20% of patterns match
        "confidence": confidence,
        "matches": matches,
        "total_patterns": total_patterns
    }

def chunk_text_smartly(text: str, max_chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Intelligently chunk text while preserving medical context
    
    Args:
        text: Text to chunk
        max_chunk_size: Maximum size of each chunk
        overlap: Overlap between chunks
        
    Returns:
        List of text chunks
    """
    if len(text) <= max_chunk_size:
        return [text]
    
    chunks = []
    
    # Split on medical section headers first
    section_patterns = [
        r'\n\s*(CHIEF COMPLAINT|HISTORY OF PRESENT ILLNESS|PAST MEDICAL HISTORY|MEDICATIONS|ALLERGIES|PHYSICAL EXAMINATION|ASSESSMENT|PLAN)\s*:?\s*\n',
        r'\n\s*(CC|HPI|PMH|PE|A&P)\s*:?\s*\n'
    ]
    
    import re
    
    # Try to split on sections first
    current_text = text
    sections = []
    
    for pattern in section_patterns:
        if re.search(pattern, current_text, re.IGNORECASE):
            sections = re.split(pattern, current_text, flags=re.IGNORECASE)
            break
    
    if not sections:
        sections = [current_text]
    
    # Chunk each section
    for section in sections:
        if not section.strip():
            continue
            
        if len(section) <= max_chunk_size:
            chunks.append(section.strip())
        else:
            # Split large sections by sentences
            sentences = re.split(r'(?<=[.!?])\s+', section)
            
            current_chunk = ""
            
            for sentence in sentences:
                if len(current_chunk + sentence) <= max_chunk_size:
                    current_chunk += sentence + " "
                else:
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    
                    # Start new chunk with overlap
                    if chunks and overlap > 0:
                        overlap_text = chunks[-1][-overlap:] if len(chunks[-1]) > overlap else chunks[-1]
                        current_chunk = overlap_text + " " + sentence + " "
                    else:
                        current_chunk = sentence + " "
            
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
    
    return chunks

def estimate_processing_time(file_size: int, num_pages: int = None) -> float:
    """
    Estimate processing time based on file characteristics
    
    Args:
        file_size: File size in bytes
        num_pages: Number of pages (if known)
        
    Returns:
        Estimated time in seconds
    """
    # Base time estimation (rough estimates)
    base_time = 5  # Base processing time
    size_factor = file_size / (1024 * 1024)  # Per MB
    page_factor = (num_pages or 10) * 0.5    # Per page
    
    estimated_time = base_time + (size_factor * 2) + page_factor
    
    return max(estimated_time, 10)  # Minimum 10 seconds

def create_backup(file_path: str, backup_dir: str = None) -> str:
    """
    Create a backup of a file
    
    Args:
        file_path: Path to file to backup
        backup_dir: Directory to store backup (default: same directory)
        
    Returns:
        Path to backup file
    """
    file_path = Path(file_path)
    
    if backup_dir:
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"{file_path.stem}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}{file_path.suffix}"
    else:
        backup_path = file_path.parent / f"{file_path.stem}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}{file_path.suffix}"
    
    import shutil
    shutil.copy2(file_path, backup_path)
    
    logger.info(f"Created backup: {backup_path}")
    return str(backup_path)

# Context manager for temporary files
from contextlib import contextmanager
import tempfile

@contextmanager
def temporary_file(suffix: str = ".tmp", delete: bool = True):
    """
    Context manager for temporary files
    
    Args:
        suffix: File suffix
        delete: Whether to delete file on exit
        
    Yields:
        Path to temporary file
    """
    temp_file = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            temp_file = tf.name
        yield temp_file
    finally:
        if delete and temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)

class ProgressTracker:
    """Simple progress tracking utility"""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = datetime.now()
    
    def update(self, increment: int = 1):
        """Update progress"""
        self.current += increment
    
    def get_progress(self) -> Dict[str, Any]:
        """Get current progress info"""
        elapsed = (datetime.now() - self.start_time).total_seconds()
        percentage = (self.current / self.total) * 100 if self.total > 0 else 0
        
        # Estimate remaining time
        if self.current > 0:
            rate = elapsed / self.current
            remaining = (self.total - self.current) * rate
        else:
            remaining = 0
        
        return {
            "current": self.current,
            "total": self.total,
            "percentage": percentage,
            "elapsed": elapsed,
            "remaining": remaining,
            "description": self.description
        }
    
    def is_complete(self) -> bool:
        """Check if processing is complete"""
        return self.current >= self.total

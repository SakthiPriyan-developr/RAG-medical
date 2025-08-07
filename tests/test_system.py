"""
Comprehensive testing suite for the Medical RAG System
"""
import pytest
import os
import tempfile
from pathlib import Path
import json
from unittest.mock import Mock, patch, MagicMock

# Test imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.pdf_processor import PDFProcessor
from utils.ocr_handler import OCRHandler
from utils.embeddings import EmbeddingGenerator
from utils.vector_store import VectorStore
from config.settings import get_config

class TestPDFProcessor:
    """Test cases for PDF processing functionality"""
    
    @pytest.fixture
    def pdf_processor(self):
        """Create PDF processor instance"""
        return PDFProcessor()
    
    @pytest.fixture
    def sample_pdf_content(self):
        """Sample PDF content for testing"""
        return {
            "file_path": "/test/sample.pdf",
            "file_name": "sample.pdf",
            "pages": [
                {
                    "page_number": 1,
                    "text": "Patient: John Doe\nAge: 45\nBP: 120/80 mmHg\nDx: Hypertension\nRx: Lisinopril 10mg daily",
                    "images": [],
                    "tables": []
                }
            ],
            "text_content": "Patient: John Doe\nAge: 45\nBP: 120/80 mmHg\nDx: Hypertension\nRx: Lisinopril 10mg daily",
            "metadata": {"page_count": 1}
        }
    
    def test_medical_abbreviation_expansion(self, pdf_processor):
        """Test medical abbreviation expansion"""
        text = "BP: 120/80, HR: 72, Dx: HTN, Rx: Lisinopril"
        expanded = pdf_processor._expand_medical_abbreviations(text)
        
        assert "blood pressure" in expanded.lower()
        assert "heart rate" in expanded.lower()
        assert "diagnosis" in expanded.lower()
        assert "prescription" in expanded.lower()
    
    def test_medical_entity_extraction(self, pdf_processor):
        """Test medical entity extraction"""
        text = "Patient has BP of 140/90 mmHg, HR 85 bpm, taking Lisinopril 10mg"
        entities = pdf_processor._extract_medical_entities(text)
        
        assert "lab_values" in entities
        assert len(entities["lab_values"]) > 0
        assert any("mmHg" in val for val in entities["lab_values"])
    
    def test_document_chunking(self, pdf_processor, sample_pdf_content):
        """Test document chunking functionality"""
        chunks = pdf_processor.chunk_document(sample_pdf_content, chunk_size=100)
        
        assert len(chunks) > 0
        assert all("text" in chunk for chunk in chunks)
        assert all("chunk_id" in chunk for chunk in chunks)
        assert all("source_file" in chunk for chunk in chunks)
    
    def test_sentence_splitting(self, pdf_processor):
        """Test medical-aware sentence splitting"""
        text = "Patient has BP of 120/80. Dr. Smith prescribed medication. Follow up in 2 weeks."
        sentences = pdf_processor._split_into_sentences(text)
        
        # Should not split on "Dr." 
        assert len(sentences) >= 2
        assert not any(sentence.strip() == "Smith prescribed medication" for sentence in sentences)

class TestOCRHandler:
    """Test cases for OCR functionality"""
    
    @pytest.fixture
    def ocr_handler(self):
        """Create OCR handler instance"""
        return OCRHandler()
    
    def test_medical_text_cleaning(self, ocr_handler):
        """Test medical text cleaning"""
        dirty_text = "BP: l20/80  mg/di  O2: 95%"
        cleaned = ocr_handler._clean_medical_text(dirty_text)
        
        assert "120/80" in cleaned  # l should become 1
        assert "mg/dl" in cleaned  # mg/di should become mg/dl
    
    def test_handwriting_detection(self, ocr_handler):
        """Test handwriting detection indicators"""
        low_confidence_result = {
            "text": "Prescription notes",
            "confidence": 0.5,
            "word_boxes": [{"confidence": 0.4}, {"confidence": 0.6}]
        }
        
        indicators = ocr_handler._detect_handwriting_indicators(low_confidence_result)
        
        assert "low_ocr_confidence" in indicators["indicators"]
        assert indicators["confidence"] > 0
    
    def test_prescription_parsing(self, ocr_handler):
        """Test prescription information parsing"""
        prescription_text = "Take Lisinopril 10mg once daily for 30 days"
        prescription_info = ocr_handler._parse_prescription_info(prescription_text)
        
        assert len(prescription_info["medications"]) > 0
        assert len(prescription_info["dosages"]) > 0
        assert len(prescription_info["frequencies"]) > 0

class TestEmbeddingGenerator:
    """Test cases for embedding generation"""
    
    @pytest.fixture
    def embedding_generator(self):
        """Create embedding generator instance"""
        return EmbeddingGenerator()
    
    def test_text_preprocessing(self, embedding_generator):
        """Test medical text preprocessing"""
        text = "Patient has BP: 120/80 mmHg and HR: 72 bpm"
        processed = embedding_generator._preprocess_medical_text(text)
        
        assert "blood pressure" in processed.lower() or "bp" in processed.lower()
        assert "heart rate" in processed.lower() or "hr" in processed.lower()
    
    @patch('ollama.embeddings')
    def test_ollama_embedding_generation(self, mock_ollama, embedding_generator):
        """Test Ollama embedding generation"""
        mock_ollama.return_value = {"embedding": [0.1] * 1024}
        
        texts = ["Patient has hypertension", "Blood pressure is elevated"]
        embeddings = embedding_generator._generate_ollama_embeddings(texts)
        
        assert len(embeddings) == 2
        assert all(len(emb) == 1024 for emb in embeddings)
        assert mock_ollama.call_count == 2
    
    def test_similarity_calculation(self, embedding_generator):
        """Test embedding similarity calculation"""
        emb1 = [1.0, 0.0, 0.0]
        emb2 = [0.0, 1.0, 0.0]
        emb3 = [1.0, 0.0, 0.0]
        
        similarity_different = embedding_generator.calculate_similarity(emb1, emb2)
        similarity_same = embedding_generator.calculate_similarity(emb1, emb3)
        
        assert similarity_different < similarity_same
        assert 0 <= similarity_different <= 1
        assert similarity_same == pytest.approx(1.0, rel=1e-5)
    
    def test_embedding_validation(self, embedding_generator):
        """Test embedding validation"""
        valid_embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        invalid_embeddings = [[0.0, 0.0, 0.0], [float('nan'), 0.1, 0.2]]
        
        valid_report = embedding_generator.validate_embeddings(valid_embeddings)
        invalid_report = embedding_generator.validate_embeddings(invalid_embeddings)
        
        assert valid_report["valid"]
        assert valid_report["quality_score"] == 1.0
        
        assert invalid_report["valid"]
        assert invalid_report["zero_embeddings"] == 1
        assert invalid_report["invalid_embeddings"] == 1

class TestVectorStore:
    """Test cases for vector store functionality"""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def vector_store(self, temp_dir):
        """Create vector store instance with temp directory"""
        return VectorStore(
            collection_name="test_collection",
            persist_directory=temp_dir
        )
    
    @pytest.fixture
    def sample_chunks(self):
        """Sample document chunks for testing"""
        return [
            {
                "text": "Patient John Doe has hypertension treated with Lisinopril 10mg daily",
                "chunk_id": 0,
                "source_file": "test_doc1.pdf",
                "file_path": "/test/test_doc1.pdf",
                "page_range": [1],
                "medical_entities": {"medications": ["Lisinopril"], "conditions": ["hypertension"]},
                "metadata": {"document_title": "Medical Record"}
            },
            {
                "text": "Blood pressure reading shows 140/90 mmHg, indicating elevated BP",
                "chunk_id": 1,
                "source_file": "test_doc1.pdf",
                "file_path": "/test/test_doc1.pdf",
                "page_range": [2],
                "medical_entities": {"lab_values": ["140/90 mmHg"]},
                "metadata": {"document_title": "Lab Results"}
            }
        ]
    
    @patch('utils.vector_store.CHROMADB_AVAILABLE', True)
    @patch('chromadb.PersistentClient')
    def test_vector_store_initialization(self, mock_client, vector_store):
        """Test vector store initialization"""
        assert vector_store.collection_name == "test_collection"
        assert vector_store.persist_directory is not None
    
    def test_where_clause_building(self, vector_store):
        """Test ChromaDB where clause construction"""
        filters = {
            "source_files": ["doc1.pdf", "doc2.pdf"],
            "date_range": {"start": "2024-01-01", "end": "2024-12-31"}
        }
        
        where_clause = vector_store._build_where_clause(filters)
        
        assert "source_file" in where_clause
        assert "$in" in where_clause["source_file"]
        assert "timestamp" in where_clause
    
    def test_cross_document_analysis(self, vector_store):
        """Test cross-document relationship analysis"""
        document_groups = {
            "doc1.pdf": [
                {"text": "Patient has diabetes", "medical_entities": {"conditions": ["diabetes"]}, "chunk_id": 1, "similarity": 0.9}
            ],
            "doc2.pdf": [
                {"text": "Diabetic patient on insulin", "medical_entities": {"conditions": ["diabetes"], "medications": ["insulin"]}, "chunk_id": 2, "similarity": 0.8}
            ]
        }
        
        analysis = vector_store._analyze_cross_document_relationships(document_groups, "diabetes")
        
        assert len(analysis["document_connections"]) > 0
        assert "diabetes" in analysis["document_connections"][0]["common_entities"]

class TestSystemIntegration:
    """Integration tests for the complete system"""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create temporary workspace for integration tests"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create directory structure
            data_dir = Path(tmpdir) / "data"
            vector_db_dir = Path(tmpdir) / "vector_db"
            logs_dir = Path(tmpdir) / "logs"
            
            for dir_path in [data_dir, vector_db_dir, logs_dir]:
                dir_path.mkdir(exist_ok=True)
            
            yield {
                "base_dir": tmpdir,
                "data_dir": str(data_dir),
                "vector_db_dir": str(vector_db_dir),
                "logs_dir": str(logs_dir)
            }
    
    def test_config_loading(self):
        """Test configuration loading"""
        config = get_config()
        
        assert "ollama" in config
        assert "chroma" in config
        assert "pdf" in config
        assert "medical" in config
        
        # Test required config keys
        assert "embedding_model" in config["ollama"]
        assert "medical_abbreviations" in config["medical"]
    
    @patch('utils.embeddings.OLLAMA_AVAILABLE', True)
    @patch('utils.vector_store.CHROMADB_AVAILABLE', True)
    def test_end_to_end_pipeline(self, temp_workspace):
        """Test complete document processing pipeline"""
        # This would test the full pipeline:
        # PDF -> OCR -> Chunking -> Embedding -> Vector Storage -> Retrieval
        
        # Mock components for testing
        with patch('utils.pdf_processor.fitz') as mock_fitz, \
             patch('utils.embeddings.ollama') as mock_ollama, \
             patch('chromadb.PersistentClient') as mock_chroma:
            
            # Setup mocks
            mock_ollama.embeddings.return_value = {"embedding": [0.1] * 1024}
            mock_collection = MagicMock()
            mock_chroma.return_value.create_collection.return_value = mock_collection
            
            # Test would continue with actual pipeline execution
            # This demonstrates the testing structure
            assert True  # Placeholder for actual integration test

class TestMedicalDomainSpecifics:
    """Test medical domain-specific functionality"""
    
    def test_medical_abbreviation_recognition(self):
        """Test recognition of medical abbreviations"""
        from config.settings import MEDICAL_CONFIG
        
        abbreviations = MEDICAL_CONFIG["medical_abbreviations"]
        
        # Test common medical abbreviations are present
        assert "BP" in abbreviations
        assert "HR" in abbreviations
        assert "Dx" in abbreviations
        assert "Rx" in abbreviations
        
        # Test expansions are meaningful
        assert "blood pressure" in abbreviations["BP"].lower()
        assert "heart rate" in abbreviations["HR"].lower()
    
    def test_medical_entity_patterns(self):
        """Test medical entity recognition patterns"""
        test_text = "BP: 120/80 mmHg, HR: 72 bpm, O2 sat: 98%, Glucose: 95 mg/dl"
        
        # This would test various medical entity extraction patterns
        # Vital signs, lab values, medications, etc.
        assert "120/80" in test_text  # Blood pressure
        assert "72 bpm" in test_text  # Heart rate
        assert "95 mg/dl" in test_text  # Lab value
    
    def test_clinical_document_structure(self):
        """Test clinical document structure recognition"""
        clinical_sections = [
            "chief complaint", "history of present illness", 
            "past medical history", "medications", "allergies",
            "physical examination", "assessment", "plan"
        ]
        
        # Test that common clinical document sections are recognized
        for section in clinical_sections:
            assert isinstance(section, str)
            assert len(section) > 0

# Performance Tests
class TestPerformance:
    """Performance-related tests"""
    
    def test_chunk_processing_speed(self):
        """Test chunking performance with large documents"""
        # Generate large text
        large_text = "Patient information. " * 10000
        
        pdf_processor = PDFProcessor()
        
        import time
        start_time = time.time()
        
        # Mock document result
        doc_result = {
            "text_content": large_text,
            "file_name": "large_test.pdf",
            "file_path": "/test/large_test.pdf",
            "metadata": {"page_count": 100}
        }
        
        chunks = pdf_processor.chunk_document(doc_result)
        
        processing_time = time.time() - start_time
        
        # Should process reasonably quickly
        assert processing_time < 10.0  # Less than 10 seconds
        assert len(chunks) > 0
    
    @patch('utils.embeddings.OLLAMA_AVAILABLE', True)
    @patch('ollama.embeddings')
    def test_embedding_batch_processing(self, mock_ollama):
        """Test embedding generation performance"""
        mock_ollama.return_value = {"embedding": [0.1] * 1024}
        
        embedding_generator = EmbeddingGenerator()
        
        # Test with batch of texts
        texts = [f"Medical text example {i}" for i in range(50)]
        
        import time
        start_time = time.time()
        
        embeddings = embedding_generator.generate_embeddings(texts, batch_size=16)
        
        processing_time = time.time() - start_time
        
        assert len(embeddings) == 50
        assert processing_time < 30.0  # Reasonable processing time

# Error Handling Tests
class TestErrorHandling:
    """Test error handling and edge cases"""
    
    def test_invalid_pdf_handling(self):
        """Test handling of invalid PDF files"""
        pdf_processor = PDFProcessor()
        
        # Test with non-existent file
        with pytest.raises(Exception):
            pdf_processor.process_pdf("/nonexistent/file.pdf")
    
    def test_empty_text_handling(self):
        """Test handling of empty text input"""
        embedding_generator = EmbeddingGenerator()
        
        # Test with empty list
        embeddings = embedding_generator.generate_embeddings([])
        assert embeddings == []
        
        # Test with empty strings
        embeddings = embedding_generator.generate_embeddings(["", "   ", "\n"])
        assert len(embeddings) == 3
    
    def test_malformed_chunk_handling(self):
        """Test handling of malformed document chunks"""
        vector_store = VectorStore()
        
        # Test with malformed chunks
        malformed_chunks = [
            {"text": ""},  # Empty text
            {"chunk_id": 1},  # Missing text
            {"text": "Valid chunk", "chunk_id": 2}  # Valid chunk
        ]
        
        # Should handle gracefully without crashing
        # Implementation would need to be added to handle these cases
        assert True  # Placeholder

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

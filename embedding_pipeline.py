"""
Embedding Pipeline for Deal Flow Analyzer
==========================================

This script processes 10-K JSON filings and creates a company-separated vector index.

Key Features:
- Loads parsed 10-K JSON files
- Chunks text from item_1, item_1A, and item_7 (text sections)
- Special handling for item_8: Creates a pointer chunk with table data in metadata
- Tags each chunk with rich metadata (company, filing_date, section)
- Embeds chunks using OpenAI's text-embedding-3-small
- Stores in ChromaDB with metadata filtering enabled
"""

import os
import json
import glob
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

# Configuration
FILINGS_DIR = "extracted_filings/10-K"
VECTOR_INDEX_DIR = "vector_index"
EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Sections to process as text (will be chunked and embedded)
TEXT_SECTIONS = ["item_1", "item_1A", "item_7"]

# Section with tables (special handling - pointer chunk only)
TABLE_SECTION = "item_8"


class EmbeddingPipeline:
    """Processes 10-K filings and creates a company-separated vector index."""

    def __init__(self):
        """Initialize the embedding pipeline."""
        # Check for OpenAI API key
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        # Initialize OpenAI embeddings
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

        print(f"✓ Initialized embedding pipeline")
        print(f"  - Model: {EMBEDDING_MODEL}")
        print(f"  - Chunk size: {CHUNK_SIZE}")
        print(f"  - Chunk overlap: {CHUNK_OVERLAP}")

    def load_json_files(self) -> List[str]:
        """Load all JSON files from the filings directory."""
        pattern = os.path.join(FILINGS_DIR, "*.json")
        files = glob.glob(pattern)

        if not files:
            raise FileNotFoundError(f"No JSON files found in {FILINGS_DIR}")

        print(f"\n✓ Found {len(files)} JSON files to process")
        return files

    def extract_global_metadata(self, filing_data: Dict[str, Any]) -> Dict[str, str]:
        """Extract global metadata that applies to all chunks from this filing."""
        return {
            "company": filing_data.get("company", "Unknown"),
            "cik": filing_data.get("cik", "Unknown"),
            "filing_type": filing_data.get("filing_type", "10-K"),
            "filing_date": filing_data.get("filing_date", "Unknown"),
            "period_of_report": filing_data.get("period_of_report", "Unknown")
        }

    def process_text_section(
        self,
        section_text: str,
        section_name: str,
        global_metadata: Dict[str, str]
    ) -> List[Document]:
        """
        Process a text section: chunk the text and tag with metadata.

        Args:
            section_text: The text content of the section
            section_name: The section identifier (e.g., "item_1A")
            global_metadata: Global metadata for this filing

        Returns:
            List of Document objects with text and metadata
        """
        if not section_text or not section_text.strip():
            return []

        # Chunk the text
        chunks = self.text_splitter.split_text(section_text)

        # Create Document objects with metadata
        documents = []
        for i, chunk in enumerate(chunks):
            # Combine global metadata with section-specific metadata
            metadata = {
                **global_metadata,
                "section": section_name,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }

            doc = Document(
                page_content=chunk,
                metadata=metadata
            )
            documents.append(doc)

        return documents

    def create_table_pointer(
        self,
        section_text: str,
        global_metadata: Dict[str, str]
    ) -> Document:
        """
        Create a single pointer chunk for item_8 financial tables.

        Instead of embedding the table text directly (which LLMs can't read),
        we create a pointer chunk that stores the table data in its metadata.
        The agent will retrieve this pointer and query the structured data.

        Args:
            section_text: The raw text of item_8 (contains tables)
            global_metadata: Global metadata for this filing

        Returns:
            Single Document with pointer text and table data in metadata
        """
        # Create a descriptive pointer text that will be embedded
        # This helps the agent find this chunk when searching for financial data
        company = global_metadata['company']
        period = global_metadata['period_of_report']

        pointer_text = f"""
        Financial Statements and Supplementary Data (Item 8) for {company}
        Period: {period}

        This section contains structured financial tables including:
        - Consolidated Statements of Operations
        - Consolidated Balance Sheets
        - Consolidated Statements of Cash Flows
        - Consolidated Statements of Shareholders' Equity

        Note: This is a pointer to structured financial data.
        To access specific numbers, query the table_data in metadata.
        """

        # Store the raw table text in metadata
        # In a production system, you would parse this into structured JSON
        # For now, we store the raw text - you can enhance this later
        metadata = {
            **global_metadata,
            "section": TABLE_SECTION,
            "content_type": "financial_tables",
            "table_data": section_text[:10000]  # Store first 10k chars to avoid metadata limits
        }

        return Document(
            page_content=pointer_text.strip(),
            metadata=metadata
        )

    def process_filing(self, file_path: str) -> List[Document]:
        """
        Process a single 10-K filing JSON file.

        Args:
            file_path: Path to the JSON file

        Returns:
            List of Document objects ready for embedding
        """
        print(f"\nProcessing: {os.path.basename(file_path)}")

        # Load the JSON file
        with open(file_path, 'r', encoding='utf-8') as f:
            filing_data = json.load(f)

        # Extract global metadata
        global_metadata = self.extract_global_metadata(filing_data)
        print(f"  Company: {global_metadata['company']}")
        print(f"  Filing Date: {global_metadata['filing_date']}")

        all_documents = []

        # Process text sections (item_1, item_1A, item_7)
        for section_name in TEXT_SECTIONS:
            section_text = filing_data.get(section_name, "")

            if not section_text:
                print(f"  ⚠ {section_name}: No content found")
                continue

            # Process the section as text
            documents = self.process_text_section(
                section_text,
                section_name,
                global_metadata
            )

            all_documents.extend(documents)
            print(f"  ✓ {section_name}: Created {len(documents)} chunks")

        # Special handling for item_8 (financial tables)
        item_8_text = filing_data.get(TABLE_SECTION, "")
        if item_8_text:
            # Create a single pointer chunk (DO NOT embed the tables as text)
            pointer_doc = self.create_table_pointer(item_8_text, global_metadata)
            all_documents.append(pointer_doc)
            print(f"  ✓ {TABLE_SECTION}: Created 1 pointer chunk (tables in metadata)")
        else:
            print(f"  ⚠ {TABLE_SECTION}: No content found")

        print(f"  Total chunks for this filing: {len(all_documents)}")
        return all_documents

    def create_vector_index(self, all_documents: List[Document]) -> Chroma:
        """
        Create a ChromaDB vector index from all documents.

        Args:
            all_documents: List of all Document objects to embed

        Returns:
            Chroma vectorstore instance
        """
        print(f"\n{'='*60}")
        print(f"Creating vector index with {len(all_documents)} total chunks")
        print(f"{'='*60}")

        # Create the vector store
        vectorstore = Chroma.from_documents(
            documents=all_documents,
            embedding=self.embeddings,
            persist_directory=VECTOR_INDEX_DIR,
            collection_name="company_filings"
        )

        print(f"\n✓ Vector index created successfully")
        print(f"  Location: {VECTOR_INDEX_DIR}")
        print(f"  Collection: company_filings")

        return vectorstore

    def run(self):
        """Run the complete embedding pipeline."""
        print("\n" + "="*60)
        print("DEAL FLOW ANALYZER - EMBEDDING PIPELINE")
        print("="*60)

        # Load all JSON files
        json_files = self.load_json_files()

        # Process each filing
        all_documents = []
        for file_path in json_files:
            documents = self.process_filing(file_path)
            all_documents.extend(documents)

        # Create vector index
        if all_documents:
            vectorstore = self.create_vector_index(all_documents)

            # Verify the index
            print(f"\n{'='*60}")
            print("VERIFICATION")
            print(f"{'='*60}")

            # Get unique companies
            companies = set(doc.metadata['company'] for doc in all_documents)
            print(f"✓ Companies in index: {len(companies)}")
            for company in sorted(companies):
                company_chunks = sum(1 for doc in all_documents if doc.metadata['company'] == company)
                print(f"  - {company}: {company_chunks} chunks")

            # Show section distribution
            print(f"\n✓ Section distribution:")
            for section in TEXT_SECTIONS + [TABLE_SECTION]:
                section_chunks = sum(1 for doc in all_documents if doc.metadata['section'] == section)
                print(f"  - {section}: {section_chunks} chunks")

            print(f"\n{'='*60}")
            print("PIPELINE COMPLETE")
            print(f"{'='*60}")
            print(f"\nYour vector index is ready at: ./{VECTOR_INDEX_DIR}")
            print(f"You can now run main.py to query the index with the ReAct agent.")

        else:
            print("\n⚠ No documents were created. Check your JSON files.")


def main():
    """Main entry point."""
    try:
        pipeline = EmbeddingPipeline()
        pipeline.run()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()

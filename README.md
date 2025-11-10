# Deal Flow Analyzer

An AI-powered system for analyzing and comparing 10-K financial filings using Retrieval-Augmented Generation (RAG) with metadata-based company separation.

## Overview

This project solves a critical problem in financial document analysis: preventing data contamination when querying multiple company filings. Traditional RAG systems that ingest 10-Ks from multiple companies into a single vector store will return mixed results - a query for "Amazon's risks" might retrieve chunks from Apple's or Google's risk sections, leading to hallucinated answers.

Our solution uses metadata tagging to separate company data at the embedding level, ensuring queries return information from the correct company.

## Key Features

- **Company-Separated RAG**: Each text chunk is tagged with company metadata, enabling filtered retrieval
- **Hybrid Approach**: Text sections are embedded for semantic search; financial tables are stored as structured data
- **ReAct Agent**: Uses GPT-4 with reasoning and action steps to answer complex queries
- **Web Interface**: Streamlit frontend with real-time agent reasoning visualization
- **LangSmith Integration**: Optional tracing for debugging and optimization

## Architecture

### Data Pipeline

1. **Data Acquisition**: Raw 10-K filings fetched from SEC EDGAR
2. **Parsing**: Filings parsed into structured JSON by section (Item 1, 1A, 7, 8, etc.)
3. **Embedding**: Text sections chunked and embedded with company metadata
4. **Retrieval**: Metadata-filtered vector search ensures company separation

### Components

- `embedding_pipeline.py`: Processes JSON filings and creates ChromaDB vector index
- `main.py`: Command-line interface with ReAct agent
- `streamlit_app.py`: Web-based UI with reasoning visualization
- `vector_index/`: ChromaDB storage (created after running pipeline)
- `extracted_filings/10-K/`: Parsed company filings in JSON format

## Setup

### Prerequisites

- Python 3.8+
- OpenAI API key
- LangSmith API key (optional, for tracing)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Deal_flow_analyzer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file with your API keys:
```
OPENAI_API_KEY=your_openai_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here
```

### Running the Embedding Pipeline

Process the 10-K filings and create the vector index:

```bash
python embedding_pipeline.py
```

This will:
- Load JSON files from `extracted_filings/10-K/`
- Chunk text from items 1, 1A, and 7
- Create metadata-tagged embeddings
- Store in `vector_index/` directory

Expected output: 981 chunks across 4 companies (Apple, Amazon, Alphabet, Meta)

## Usage

### Command Line Interface

Run queries via the terminal:

```bash
python main.py
```

The script will:
- Run an example query comparing Apple and Amazon
- Enter interactive mode for additional questions
- Display agent reasoning steps (Thought/Action/Observation)

### Web Interface

Launch the Streamlit app:

```bash
streamlit run streamlit_app.py
```

Or use the provided script:

```bash
./run_app.sh
```

Features:
- Interactive query interface
- Real-time agent reasoning visualization
- Example questions with one-click insertion
- Toggle to show/hide reasoning steps
- Collapsible observations for long outputs

## How It Works

### Company Separation Strategy

Each text chunk is embedded with metadata:

```json
{
  "page_content": "Apple faces intense competition in smartphones...",
  "metadata": {
    "company": "Apple Inc.",
    "section": "item_1A",
    "filing_date": "2024-11-01",
    "period_of_report": "2024-09-28"
  }
}
```

When querying, the agent uses metadata filters:

```python
retriever = vectorstore.as_retriever(
    search_kwargs={
        "filter": {"company": "Apple Inc."}
    }
)
```

This ensures semantic search only occurs within the filtered company's chunks, eliminating cross-contamination.

### Agent Tools

The ReAct agent has access to two tools:

1. **search_company_filings**: Search across all companies (returns results with company labels)
2. **search_specific_company**: Filter to a single company (guarantees no contamination)

The agent decides which tool to use based on the query. For comparisons, it queries each company separately.

## Project Structure

```
Deal_flow_analyzer/
├── embedding_pipeline.py       # Create vector index from JSON filings
├── main.py                      # CLI with ReAct agent
├── streamlit_app.py            # Web UI
├── requirements.txt            # Python dependencies
├── run_app.sh                  # Helper script to launch Streamlit
├── .env                        # API keys (not in repo)
├── extracted_filings/
│   └── 10-K/                   # Parsed JSON filings
│       ├── apple.json
│       ├── amazon.json
│       ├── google.json
│       └── meta.json
├── vector_index/               # ChromaDB storage (created by pipeline)
└── README.md
```

## Configuration

Key parameters in `embedding_pipeline.py`:

- `CHUNK_SIZE`: 1000 characters
- `CHUNK_OVERLAP`: 200 characters
- `EMBEDDING_MODEL`: text-embedding-3-small
- `TEXT_SECTIONS`: item_1, item_1A, item_7

Key parameters in `main.py` and `streamlit_app.py`:

- `LLM_MODEL`: gpt-4o
- `VECTOR_INDEX_DIR`: vector_index
- Agent max iterations: 10

## Technical Details

### Sections Processed

- **Item 1 (Business)**: Company overview, products, strategy
- **Item 1A (Risk Factors)**: Business risks and uncertainties
- **Item 7 (MD&A)**: Management discussion and analysis
- **Item 8 (Financial Statements)**: Tables stored as pointers (not embedded as text)

### Why Item 8 is Different

Financial tables cannot be accurately embedded as text because LLMs struggle with numerical data in text format. Item 8 is stored as a pointer chunk with table data in metadata for future structured querying.

### Custom Instructions

The agent includes custom instructions for financial analysis:
- Always cite company name and filing date
- Use clear sections when comparing companies
- Focus on material risks for investors
- Query companies separately to avoid contamination

These can be modified in the `custom_instructions` variable in both `main.py` and `streamlit_app.py`.

## Example Queries

- "Compare the business risks for Apple and Amazon. What are their top 3 risks?"
- "What is Apple's main business strategy according to their 10-K?"
- "How does Meta describe competition in their industry?"
- "Compare the revenue streams of Apple and Amazon"
- "What supply chain risks does Apple face?"

## Limitations

- Currently only processes text sections (items 1, 1A, 7)
- Item 8 financial tables not yet parsed into structured JSON
- Limited to 4 companies in the current dataset
- Requires OpenAI API access

## Future Enhancements

- Parse item 8 tables into structured JSON for numerical queries
- Add more companies and filing types
- Implement cross-year analysis
- Add visualization of financial trends
- Support for direct PDF/HTML ingestion

## Dependencies

Core libraries:
- langchain (0.3.0+): Agent framework and RAG pipeline
- langchain-chroma (0.1.0+): Vector store integration
- chromadb (0.4.22+): Vector database
- openai (via langchain-openai): LLM and embeddings
- streamlit (1.31.0+): Web interface

See `requirements.txt` for complete list.

## License

MIT

## Contributing

Contributions welcome. Please open an issue to discuss proposed changes before submitting a pull request.

## Acknowledgments

- 10-K data sourced from SEC EDGAR
- Built with LangChain and ChromaDB
- Uses OpenAI's GPT-4 and text-embedding-3-small models

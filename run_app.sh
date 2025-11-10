#!/bin/bash

# Run the Deal Flow Analyzer Streamlit App

echo "🚀 Starting Deal Flow Analyzer..."
echo ""

# Check if vector index exists
if [ ! -d "vector_index" ]; then
    echo "⚠️  Warning: vector_index directory not found!"
    echo "Please run: python embedding_pipeline.py first"
    echo ""
    exit 1
fi

# Launch Streamlit
streamlit run streamlit_app.py

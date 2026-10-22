#!/bin/bash
# Quick setup script for aviation-rag

set -e

echo "Aviation RAG - Setup"
echo "===================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.12"

echo "Python version: $python_version"

if [[ $(echo -e "$python_version\n$required_version" | sort -V | head -n1) != "$required_version" ]]; then
    echo "Error: Python 3.12+ required"
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv .venv

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Check for .env file
echo ""
if [ ! -f .env ]; then
    echo "Creating .env from template..."
    cp .env.example .env
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and add your GROQ_API_KEY"
    echo "   Get key from: https://console.groq.com/keys"
else
    echo "✓ .env file exists"
fi

# Check for docs directory
if [ ! -d docs ]; then
    echo ""
    echo "Creating docs/ directory..."
    mkdir docs
    echo "⚠️  Add your PDF documents to docs/ folder"
else
    echo "✓ docs/ directory exists"
fi

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env and add GROQ_API_KEY"
echo "2. Place PDF documents in docs/ folder"
echo "3. Run: python ingest.py"
echo "4. Run: streamlit run app.py"

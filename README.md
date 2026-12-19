
# TraceLens

AI-powered application log anomaly detection and evidence-based incident investigation.

## Overview

TraceLens is a Python-based application designed to analyse system logs, identify unusual behaviour using machine learning, retrieve relevant troubleshooting documentation, and generate evidence-backed incident reports using Large Language Models.

## Planned Features

- Real-world HDFS log dataset ingestion
- Log parsing and structured event extraction
- Block-level anomaly detection
- Statistical baseline and Isolation Forest comparison
- Troubleshooting document retrieval
- Embeddings and Retrieval-Augmented Generation (RAG)
- AI-generated incident investigation reports
- FastAPI backend
- SQLite persistence
- Streamlit dashboard
- Docker packaging

## Technology Stack

- Python
- Pandas
- Scikit-learn
- LogHub HDFS_v1
- FastAPI
- SQLite
- Sentence Transformers
- ChromaDB
- LLM API / Local LLM
- Streamlit
- Pytest
- Docker

## Project Structure

```text
TraceLens/
├── data/
├── ingestion/
├── ml/
├── rag/
├── llm/
├── api/
├── database/
├── frontend/
└── tests/
```

## Setup

### Requirements

- Python
- Git
- VS Code (recommended)

### Windows PowerShell

```powershell
git clone https://github.com/NightOwl2011/Tracelens.git
cd TraceLens

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

## Dataset

This project will use the LogHub HDFS_v1 dataset.

Dataset provenance, attribution, licence information, and the exact files used will be documented during implementation.

## Project Status

Under active development.

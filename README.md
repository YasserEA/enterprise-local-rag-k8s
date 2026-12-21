# Enterprise Self-Hosted RAG Chatbot (Docker & Kubernetes)

A privacy-first, 100% self-hosted *Retrieval-Augmented Generation (RAG)* microservice architecture designed for regulated enterprise environments (GDPR-compliant / Air-gapped deployments).

Built and deployed across both *Docker Compose* and *Kubernetes (k3s)* on an Ubuntu Linux Server.

## Core Components
- *Backend & UI (FastAPI):* Handles document ingestion, vector retrieval, and prompt orchestration.
- *Vector Database (Qdrant):* Stores document embeddings and executes cosine-similarity search with source attribution.
- *Local LLM & Embeddings (Ollama):* Runs nomic-embed-text and qwen2.5:1.5b locally with zero external data leakage.
- *Orchestration:* Packaged with *Docker* and deployed via *Docker Compose* and *Kubernetes (k3s)* manifests.

## Quick Start

1. Deploy with Docker Compose:
   docker compose up -d --build
   (Open http://localhost:8000)

2. Deploy on Kubernetes (k3s / K8s):
   kubectl apply -f k8s/qdrant.yaml
   kubectl apply -f k8s/rag-api.yaml
   kubectl get pods,svc
   (Open http://localhost:30080)

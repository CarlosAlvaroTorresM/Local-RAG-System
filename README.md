Why This Project Exists

Sensitive documents cannot always be uploaded to third-party platforms. For many users, privacy requirements, ownership concerns, or organizational policies make cloud-based AI solutions impractical.
The usual alternative is enterprise-class hardware capable of running very large language models locally. For most individuals and small organizations, that approach is unrealistic.
This project explores a different solution:
Improve retrieval quality instead of scaling hardware.
Rather than attempting to fit entire documents into increasingly larger models, the system focuses on finding the right information at the right time and supplying it to a local model in a grounded and verifiable way.
A core architectural decision was the separation of retrieval and generation, allowing failures to be isolated, diagnosed, and improved independently.

Repository Structure

Local-RAG-System/

├── editor-final-v3.1.py

├── ask-final-v3.3.e.py

├── build_index_v2.py

├── cli_index_reader.py

├── test-two.txt

├── test-two-story.txt

└── README.md

└── Building a Retrieval-Augmented Generation-Whitepaper

Core Components
editor-final-v3.1.py
Index Construction Engine
Converts source documents into a searchable knowledge base.
Responsibilities:
Reads the source document
Splits text into overlapping chunks
Generates semantic embeddings using Qwen3-Embedding-4B
Builds the FAISS vector index
Stores embeddings and retrieval artifacts
Creates the searchable knowledge base used by the pipeline
Workflow:
Plain Text
Source Document
↓
Chunking
↓
Qwen3-Embedding-4B
↓
FAISS Index

ask-final-v3.3.e.py
Retrieval and Inference Orchestrator
Accepts natural-language questions and produces grounded answers.
Responsibilities:
Query processing
Intent detection
Query embedding generation
FAISS retrieval
Top-K context retrieval
Context filtering and smart-slicing
Prompt construction
Local inference through Ollama
Retrieval diagnostics
Generation diagnostics
Workflow:
Plain Text
Question
↓
Intent Detection
↓
Embedding Generation
↓
FAISS Retrieval
↓
Context Assembly
↓
Qwen 2.5 7B
↓
Grounded Response

Legacy Development Artifacts
build_index_v2.py
Early index construction script used during initial pipeline development and retrieval experimentation.
cli_index_reader.py
Utility developed for inspecting index contents, verifying retrieval behavior, and validating chunk boundaries during testing.

Validation Corpus
test-two.txt
The Story of the Glowing Bridge
A simplified narrative corpus used for baseline validation.
Used to verify:
Retrieval behavior
Chunking behavior
Context reconstruction
Grounded question answering
If retrieval fails on this corpus, the failure is architectural rather than semantic.

test-two-story.txt
The Protocol of the Burning Columns
An expanded version of the same narrative containing aliases, indirect references, and more complex thematic relationships.
Used to evaluate:
Alias Resolution
The same entity appears under multiple names and descriptions.
Thematic Relationships
Questions can be answered through related events rather than direct references.
Semantic Recall
Relevant passages should be retrieved even when questions are phrased differently from the source material.

Validated Results
Retrieval Depth
Top-K = 4, increased from Top-K = 1.
The original configuration produced retrieval starvation and false "I cannot find it" responses despite the answer existing within the indexed corpus.
Context Construction
Chunking strategy:
Plain Text
1,000 characters
150-character overlap
The overlap preserves contextual continuity across chunk boundaries.
Final implementation: The published scripts use 50-word chunks with a 10-word overlap and adaptive retrieval (Top-K = 5 factual / 8 creative), as detailed in Section 6 of the whitepaper.
Embedding Selection
Qwen3-Embedding-4B was selected over MiniLM after evaluation against:
Alias resolution
Thematic relationships
Semantic recall
Hardware Validation
Successfully designed and validated on:
Plain Text
Intel i3 CPU
8 GB RAM
No dedicated GPU

Security
The platform was designed around the assumption that source documents remain under local control.
Security measures include:
Offline execution
Localhost-only communication
Infrastructure-level network controls
Locally hosted embedding models
Locally hosted generation models
The goal was not simply avoiding cloud usage, but ensuring document processing remained entirely within a controlled local environment.

Whitepaper
Building a Retrieval-Augmented Generation Platform Under Constraint
A first-principles account of the project's design, failures, architectural decisions, optimizations, and validation process.
The central argument is simple:
Many apparent AI failures are not AI failures at all. They are retrieval failures, context failures, architectural failures, or validation failures that happen to surface through an AI interface. [Building a...r ver3.pdf | PDF]

Scope and Limitations
This repository contains representative artifacts from the validated implementation described in the accompanying whitepaper.
It is not a turnkey deployment package and does not provide a complete reproduction guide.
The platform was developed and tested within a Windows-based environment using Ollama, FAISS, locally hosted embedding models, and infrastructure-level network controls.
The objective was not maximizing model size.
The objective was understanding how retrieval quality, context construction, architectural separation, and grounding controls influence answer quality under strict privacy, hardware, and infrastructure constraints.

Final Note
The documents were the vehicle. Retrieval was the challenge. Architecture was the solution.
The project was not an attempt to build a larger model. It was an attempt to understand how information becomes accessible, how systems fail, and how reliable behavior can emerge from constrained components.


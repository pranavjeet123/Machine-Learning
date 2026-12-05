# Advanced RAG Concepts: Questions and Answers
 
> **Created by Pranavjeet**
 
A reference guide to vector search, indexing (IVF, PQ, IVF+PQ), vector databases and how they fit into Retrieval-Augmented Generation (RAG). Each answer has been reviewed and corrected for technical accuracy.
 
---
 
## Table of Contents
 
1. [Vector Search Fundamentals](#1-vector-search-fundamentals)
2. [IVF: Inverted File Index](#2-ivf-inverted-file-index)
3. [PQ: Product Quantization](#3-pq-product-quantization)
4. [IVF + PQ Combined](#4-ivf--pq-combined)
5. [Offline vs Online Processing](#5-offline-vs-online-processing)
6. [Vector Databases and Tools](#6-vector-databases-and-tools)
7. [LLMs, Data Storage and Confidentiality](#7-llms-data-storage-and-confidentiality)
8. [Why the Math Matters](#8-why-the-math-matters)
9. [Quick Reference Cheat Sheet](#9-quick-reference-cheat-sheet)
 
---
 
## 1. Vector Search Fundamentals
 
### Q1.1: What is the difference between an embedding, vectorization and a vector database?
 
| Term | Meaning |
|---|---|
| **Embedding** | A dense numerical vector (e.g. 768 or 1536 floats) that represents text, an image or other content so that similar meanings end up close together in vector space. |
| **Vectorization** | The *process* of turning content into vectors. In modern RAG this usually means running an embedding model (e.g. OpenAI `text-embedding-3`, BGE, E5). Classic methods such as TF-IDF also count as vectorization, but they produce sparse vectors rather than semantic embeddings. |
| **Vector database** | A system that stores vectors along with their metadata, builds indexes over them, and returns the nearest neighbours to a query vector quickly (Approximate Nearest Neighbour, or ANN, search). |
 
**In short:** vectorization produces embeddings, and a vector database stores and searches them.
 
### Q1.2: Why not just use a "spatial window" (grid) search that only checks cells near the query point?
 
In low dimensions (2D/3D maps, for example), grid and tree structures such as KD-trees work well. In high dimensions they break down. This is called the **curse of dimensionality**:
 
- **Neighbour cells grow exponentially.** A grid cell in *d* dimensions has 3ᵈ − 1 neighbours. With d = 768 that number is astronomically large.
- **Most cells are empty.** The data is sparse, so you would probe a huge number of empty cells.
- **Distances concentrate.** In high dimensions the nearest and farthest points are at similar distances, so a fixed "window" captures either nothing or almost everything.
- **Tree methods degrade.** KD-trees end up visiting most of their nodes and perform close to brute force once d goes beyond roughly 20.
 
**IVF avoids this** by partitioning space with *data-driven* clusters (k-means), so partitions exist only where data actually is. Graph methods such as **HNSW** take a different approach and navigate a proximity graph.
 
---
> *Created by Pranavjeet*
 
---
 
## 2. IVF: Inverted File Index
 
### Q2.1: How does IVF work?
 
1. **Training (offline):** run k-means on the corpus vectors to get `nlist` centroids (e.g. 1,024).
2. **Indexing:** assign each vector to its nearest centroid and store it in that centroid's list (the "inverted list").
3. **Query:** compare the query with all centroids, pick the `nprobe` closest ones (e.g. 10), and search only the vectors inside those lists.
 
**Trade-off:** a higher `nprobe` gives better recall but slower search. IVF is *approximate* because the true nearest neighbour can sit in a cluster you did not probe, typically when it lies near a cluster boundary.
 
### Q2.2: Real-world example of IVF
 
Picture a library with 1 million books. Instead of checking every shelf, the books are grouped into 1,000 sections by topic (the centroids). For a question about "transformer architectures", you go to the 10 most relevant sections (`nprobe = 10`) and search only those, which covers about 1% of the library.
 
---
> *Created by Pranavjeet*
 
---
 
## 3. PQ: Product Quantization
 
### Q3.1: What is Product Quantization? (step by step)
 
PQ **compresses** vectors so that millions or billions of them fit in memory, and it makes distance computation very cheap.
 
**Step 1: split.** Divide each D-dimensional vector into **m** equal sub-vectors.
Example: D = 128, m = 8, so each sub-vector has 16 dimensions.
 
**Step 2: train a codebook per subspace.** Run k-means *separately in each of the m subspaces*, usually with k = 256 centroids. That gives m codebooks of 256 entries each.
 
**Step 3: encode.** Replace each sub-vector with the **ID** of its nearest centroid in that subspace. With 256 centroids, an ID fits in **1 byte**.
 
```
Original: 128 floats × 4 bytes = 512 bytes
PQ code :   8 IDs    × 1 byte  =   8 bytes   → 64× compression
```
 
**Step 4: search with Asymmetric Distance Computation (ADC).**
- Split the query into m sub-vectors. The query itself is **not** quantized.
- For each subspace, precompute the distance from the query sub-vector to all 256 centroids. This gives m lookup tables of 256 entries each.
- The distance to any database vector is then **m table lookups plus a sum**, with no floating-point dot products over the full vector.
 
### Q3.2: Real-world example of PQ
 
Think of describing a person by 4 features: hair, eyes, height and build. Each feature has a catalogue of 256 standard "types". Instead of storing a full photograph, you store 4 catalogue numbers such as `[17, 203, 45, 99]`. You lose some detail, but storage is tiny and comparing people becomes a matter of comparing catalogue entries.
 
### Q3.3: If k-means runs on sub-vectors separately, don't we lose the semantic relationship between them and hurt retrieval quality?
 
> **Correction:** the loss does **not** come from "breaking semantic meaning between sub-vectors".
 
**Why:** squared Euclidean distance decomposes **exactly** across subspaces:
 
```
‖x − q‖² = Σᵢ ‖xᵢ − qᵢ‖²     (sum over the m sub-vectors)
```
 
Computing distance per subspace and adding the results gives the *same* value as the full computation. Splitting itself loses nothing.
 
**The real loss is quantization error.** Each sub-vector is replaced by its nearest centroid, an approximation. That is a genuine accuracy trade-off (speed and memory versus recall), and it can be mitigated:
 
- **Re-ranking:** retrieve the top-k candidates with PQ, then re-score them using the original full-precision vectors.
- **OPQ (Optimized PQ):** learn a rotation before splitting so information is balanced across subspaces. Correlated dimensions that fall into different sub-vectors are a real source of extra error, and OPQ reduces it.
- **More sub-vectors (larger m) or larger codebooks:** less error, but more memory.
 
> Note: for cosine similarity, normalize the vectors first. Inner product also decomposes across subspaces.
 
---
> *Created by Pranavjeet*
 
---
 
## 4. IVF + PQ Combined
 
### Q4.1: How do IVF and PQ work together?
 
- **IVF** decides *where* to search (which clusters to probe).
- **PQ** decides *how cheaply* to compare vectors inside those clusters.
 
**Pipeline:**
1. Coarse k-means produces `nlist` centroids (IVF).
2. For each vector, compute its **residual**: `r = x − centroid(x)`.
3. Encode the residual with PQ.
4. At query time, probe `nprobe` clusters, compute the query residual for each probed centroid, and use ADC lookup tables on the PQ codes.
5. Optionally re-rank the top candidates with full vectors.
 
### Q4.2: Why is the difference from the centroid (the residual) encoded instead of the original vector?
 
- Once a vector is assigned to a cluster, its centroid already captures the "coarse" position.
- The **residual** is small and similar in scale across clusters, so it has much lower variance than the raw vector.
- PQ codebooks trained on low-variance residuals approximate them far more precisely with the same 8 bytes, so the quantization error drops.
 
**Analogy:** instead of storing the full GPS coordinates of every house, store which neighbourhood it is in (IVF) plus a short offset from the neighbourhood centre (PQ on the residual). Small offsets can be stored much more precisely.
 
### Q4.3: Real-world scale example
 
1 billion vectors × 768 dims × 4 bytes ≈ **3 TB** of raw floats, which does not fit in RAM.
With IVF-PQ (m = 96, 1 byte each) that becomes about **96 GB** plus overhead, enough to fit on one large server. Each query scans only a few percent of the clusters.
 
---
> *Created by Pranavjeet*
 
---
 
## 5. Offline vs Online Processing
 
### Q5.1: Why is indexing called "offline" when the query vector is created at runtime?
 
Both statements are true; they refer to different stages.
 
| Stage | When | What happens |
|---|---|---|
| **Offline (indexing time)** | Before users query | Chunk documents → embed them → train IVF centroids and PQ codebooks → build and store the index |
| **Online (inference time)** | Per user request | Embed **only the query** → search the index → retrieve chunks → send them to the LLM |
 
The expensive work (embedding millions of documents, running k-means) happens once, offline. At runtime only one embedding call (the query) and one index lookup take place. **Important:** the query must use the **same embedding model** as the documents.
 
### Q5.2: When files (documents, images) are uploaded, are they converted to vectors immediately or only when a query runs?
 
They are converted at **ingestion time**, not at query time. A typical ingestion pipeline:
 
```
Upload → Parse/extract text → Chunk → Embed (embedding model) → Store vector + metadata + original text → Update index
```
 
- Some vector databases have built-in vectorizers (e.g. Weaviate modules, Azure AI Search integrated vectorization). Otherwise your application calls the embedding model and inserts the vectors.
- Images need a multimodal embedding model (e.g. CLIP). Alternatively, you extract text or captions from them first.
- The original content (or a reference to it) is stored alongside the vector so it can be returned to the LLM.
 
---
> *Created by Pranavjeet*
 
---
 
## 6. Vector Databases and Tools
 
### Q6.1: Are IVF and PQ already implemented in vector databases, or do we have to build them?
 
You don't build them yourself. They are implemented and maintained by the vector database or library:
 
- **FAISS:** `IndexIVFFlat`, `IndexIVFPQ`, `IndexPQ`, `IndexHNSWFlat`, and more.
- **Milvus:** `IVF_FLAT`, `IVF_PQ`, `IVF_SQ8`, `HNSW`, `DiskANN`, and more.
- **Others** (Qdrant, Weaviate, pgvector, Pinecone, Azure AI Search) default mainly to **HNSW**, often with optional quantization (scalar, binary or PQ).
 
> **Clarification:** not every vector database uses IVF-PQ. You usually *choose* the index type and tune its parameters (`nlist`, `nprobe`, `m`, `ef`, etc.), and the database handles building and maintaining it.
 
### Q6.2: FAISS uses indexing, and IndexFlatL2 is its main indexing approach. So why is FAISS said not to be an indexer?
 
> **Correction:** `IndexFlatL2` is not FAISS's "main" approach. It is the **simplest** one: exact brute-force search with no compression and no partitioning.
 
- **FAISS is a library**, not a database. It provides many index *types* (Flat, IVF, PQ, HNSW, LSH and combinations) for similarity search, but it does **not** offer persistence management, metadata filtering, CRUD APIs, replication or access control the way a vector database does.
- **`IndexFlatL2`** compares the query with every vector. It gives 100% recall and is great as a baseline or for small datasets, but it is O(N) per query.
- For scale you would use `IndexIVFFlat`, `IndexIVFPQ` or `IndexHNSWFlat`.
- The useful distinction: FAISS is an **index library**, while a vector database is a **full data system** (often using FAISS-like indexes inside).
 
### Q6.3: Which is the best vector database for LLM applications?
 
There is no single best; it depends on the requirements:
 
| Need | Common choices |
|---|---|
| Prototyping / local | FAISS, Chroma |
| Already on PostgreSQL | pgvector |
| Managed / serverless | Pinecone, Azure AI Search, Weaviate Cloud |
| Billion-scale, self-hosted | Milvus, Qdrant |
| Hybrid (keyword + vector) search | Elasticsearch/OpenSearch, Azure AI Search, Weaviate, Qdrant |
 
Evaluate on scale, latency, filtering, hybrid search, cost, operations overhead and compliance.
 
### Q6.4: Are vector databases only for LLMs? Can deep learning models be trained on vectors?
 
- **Not only for LLMs.** Vector databases power recommendation systems, image and audio similarity, deduplication, anomaly detection and semantic search.
- **Deep learning produces vectors.** This is **representation learning**: models such as BERT, CLIP and autoencoders learn embeddings.
- **Models can also be trained on vectors** (e.g. a classifier on top of embeddings). Things to watch:
  - Use the same embedding model and version for training and inference.
  - Normalize consistently when using cosine similarity.
  - Re-embed and re-index when the embedding model changes, because vectors from different models are not comparable.
 
### Q6.5: What vector optimizations are available? (summary)
 
| Category | Techniques |
|---|---|
| **Partitioning** | IVF (clustering), sharding |
| **Graph-based** | HNSW, DiskANN / Vamana |
| **Compression** | PQ, OPQ, Scalar Quantization (SQ8 / int8), Binary Quantization, Matryoshka (truncated) embeddings |
| **Dimensionality reduction** | PCA, random projection |
| **Retrieval quality** | Re-ranking (cross-encoders), hybrid search (BM25 + vector), metadata filtering, MMR for diversity |
| **Hardware** | GPU indexes (FAISS GPU, CAGRA), SIMD, memory-mapped / disk indexes |
 
---
> *Created by Pranavjeet*
 
---
 
## 7. LLMs, Data Storage and Confidentiality
 
### Q7.1: Does an LLM such as GPT store our data for retrieval?
 
> **Refined answer:** the **model** does not store your documents for retrieval. Inference does not change its weights, and it has no memory of your files between calls.
 
- In RAG, **your vector database** stores the data. The LLM only sees the retrieved chunks that are placed in the prompt for that request.
- However, the **service provider** may log requests or keep them for a period, depending on its data policy. Enterprise and API tiers (e.g. Azure OpenAI, OpenAI API, Anthropic API) generally do not train on customer data by default, but retention terms vary, so check the contract.
- Some products add their own memory or file-storage features. That is an application feature, not the model itself.
 
### Q7.2: How are confidential documents handled with an LLM?
 
Key controls for a RAG system:
 
- **Deployment:** use enterprise endpoints with no-training and zero/limited-retention terms, private networking, or self-hosted open models for highly sensitive data.
- **Access control in retrieval:** store ACLs and roles as metadata and filter at query time (security trimming), so users only retrieve chunks they are allowed to see.
- **Data protection:** encryption at rest and in transit, PII detection and redaction before embedding, and tenant isolation.
- **Guardrails:** prompt-injection defences, output filtering, audit logging.
- **Remember:** embeddings can leak information (inversion attacks are possible), so protect the vector store like the source data.
 
---
> *Created by Pranavjeet*
 
---
 
## 8. Why the Math Matters
 
### Q8.1: What is the purpose of learning this math, and where will it be used?
 
- **Scaling decisions:** when traffic grows 10× (or to billions of vectors), the math lets you estimate memory (e.g. 512 B to 8 B per vector with PQ), latency and recall *before* building anything.
- **Tuning:** choosing `nlist`, `nprobe`, `m` or HNSW `M`/`ef` requires understanding what each parameter trades off.
- **Debugging:** when recall drops, you can reason about whether the cause is quantization error, too few probed clusters, normalization issues or embedding drift.
- **Architecture choices:** picking IVF-PQ vs HNSW vs a flat index, or cosine vs L2 vs dot product, depends on the underlying math.
 
AI tools make building easy; understanding the layer *beneath* the abstraction is what lets you build systems that scale reliably.
 
---
> *Created by Pranavjeet*
 
---
 
## 9. Quick Reference Cheat Sheet
 
| Concept | One-line summary |
|---|---|
| Curse of dimensionality | Grid and tree search fail in high dimensions; use clustering or graphs |
| IVF | k-means clusters; search only the `nprobe` nearest clusters |
| PQ | Split into m sub-vectors, k-means per subspace, store 1-byte codes |
| ADC | Query stays exact; distance = sum of lookup-table values |
| PQ accuracy loss | Comes from quantization error, not from splitting (L2 decomposes exactly) |
| Residual in IVF-PQ | Encode `x − centroid`; lower variance gives better compression accuracy |
| Offline vs online | Index documents offline; embed only the query online |
| FAISS | An index **library** (Flat = exact brute force), not a database |
| Recall boosters | Higher `nprobe`, re-ranking, OPQ, hybrid search |
| Same model rule | Query and documents must use the same embedding model |
 
---
 
> **Created by Pranavjeet** · Advanced RAG Concepts: Learning Reference
 

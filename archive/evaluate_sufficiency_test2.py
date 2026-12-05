"""LEGACY benchmark: evaluates the historical action-based sufficiency judge, not the active agent judge.
Use current screening/assessment evaluations for the active pipeline.
"""
"""Sufficiency smoke test using actual Test 2 worksheet records.
Human relevance labels are used as relevance scores, not sufficiency ground truth.
"""
from archive.sufficiency_judge import evaluate_sufficiency

research_question = "How can intelligent agents improve academic literature exploration?"
subquestion = "How can intelligent agents support academic literature retrieval and exploration?"
publications = [{'publication_id': 'https://openalex.org/W7215411055',
  'title': 'Intelligent Biomedical Literature Filtering Using Agentic AI for Enhanced Research '
           'Discovery',
  'abstract': 'Biomedical literatures are published on PubMed create a challenge for exponential '
              'growth in medical research orpharmaceutical analysis because they have to find '
              'relevant research article related to their research topic. This papershows the '
              'development and evaluation of PubMed inteligent article filtration API. This is a '
              'Agentic AI-based platform thatautomate the discover biomedical research and filter '
              'the data that is required according to requirement.This system integrate NCBI '
              'E-utilities API that help to show real time article retrieval, it is a custom Large '
              'language modelthat is made up on semantic analysis on Python and PyTorch and openAI '
              'powered engine that is used for scoring, categoryorganization and drug detection. '
              'The backend of this platform is based on Node.js and Express, MongoDB database '
              'inwhich 385+ drugs are there.In this system the key innovation are automated '
              'relevant scoring, drug interaction safety, category based researchorganization and '
              'CSV/JSON export functionality are present. Evaluation result show that the '
              'reauction in manualscreening of drugs, and improve decision making accuracy and '
              'system scaled performance. This platform play a crucialrole in biomedical '
              'literature review and medical decision .',
  'publication_year': 2026,
  'cited_by_count': 0,
  'work_type': 'article',
  'relevance_score': 5},
 {'publication_id': 'https://openalex.org/W7214432694',
  'title': 'A COMPREHENSIVE REVIEW ON AI DRIVEN LITERATURE RETRIEVAL-AUGMENTED REVIEW, GENERATION, '
           'KNOWLEDGE GRAPHS, AND RESEARCH GAP DETECTION',
  'abstract': 'Literature review is a core task in academic and industry research, but the usual '
              'process takes major effort to find relevant papers, screen them, pull out '
              'information, compare results, trace citations, combine themes and spot research '
              'directions that remain unexplored.Recent progress in artificial intelligence, '
              'natural language processing, large language models, retrieval-augmented generation, '
              'knowledge graphs and autonomous agent workflows creates a chance to support this '
              'process.This paper reviews research related to IRIS (Intelligent Research & '
              'Information System), a proposed AI-based research assistant which aims to combine '
              'paper retrieval, scientific information extraction, summarization, citation-aware '
              'synthesis, knowledge-graph building, research-gap detection and structured report '
              'generation.We reviewed eighteen representative papers for five technical areas: '
              'AI-assisted systematic literature review (SLR), Scientific natural language '
              'processing (NLP), semantic search, RAG, agent reasoning and KN.We observed that '
              'existing approaches typically handle individual subproblems well but struggle with '
              'integration, provenance detection, long-context processing, explainability, '
              'systematic gap detection, etc.With these observations, we propose a conceptual IRIS '
              'framework.It consists of several domainspecialized autonomous agents agenting over '
              'a citation aware scholarly corpus, and a researchy knowledge graph.we summarize '
              'some evidence as to why IRIS is better considered as a human-in-the-loop system '
              'rather than a fully automated system of retrieving literature reviews, consistent '
              'with common understandings in research.',
  'publication_year': 2026,
  'cited_by_count': 0,
  'work_type': 'article',
  'relevance_score': 5},
 {'publication_id': 'https://openalex.org/W7163131347',
  'title': 'TechRAG: Evidence-Gated Multimodal Agentic RAG for Technical Literature Reasoning',
  'abstract': 'This paper presents an agentic multimodal retrieval-augmented generation (RAG) '
              'framework for domain-specific literature reasoning, instantiated on a curated '
              'corpus of several thousand papers in intelligent tires, vehicle dynamics, vehicle '
              'control, sensing, estimation, and machine learning. Unlike conventional single-pass '
              'RAG systems, the proposed architecture uses an autonomous, evidence-gated pipeline '
              'that classifies query intent, generates separate text and visual query rewrites, '
              'performs hybrid text retrieval with FAISS and BM25 followed by cross-encoder '
              'reranking, expands evidence through graph-guided chunk traversal over a Neo4j '
              'knowledge graph, and retrieves visual document evidence using ColSmol '
              'late-interaction embeddings with MUVERA fixed-dimensional encoding, approximate '
              'nearest-neighbor search, and MaxSim reranking. The framework scores evidence '
              'sufficiency using a 100-point rubric with hybrid rule-based/LLM review, retries '
              'retrieval through drift-guarded reformulation, searches external academic databases '
              'through optimize--search--vet loops, merges and deduplicates multimodal evidence, '
              'verifies citation integrity, and generates cited answers through Planner, '
              'Researcher, Writer, and Critic agents with self-correcting revision. Key '
              'contributions include: (i) a scalable multimodal retrieval architecture combining '
              'text, graph, and visual evidence over 40,000 document pages; (ii) an interpretable '
              'evidence sufficiency and retry mechanism; (iii) a multi-agent generation pipeline '
              'with evidence mapping and critic-driven revision; (iv) a domain knowledge graph '
              'with LLM-based entity extraction, OpenAlex author validation, and intra-corpus '
              'citation resolution; and (v) a route-dependent external search architecture for '
              'targeted literature expansion. The result is a practical, evidence-gated, '
              'multimodal agentic RAG architecture for technical reasoning over specialized '
              'research corpora.',
  'publication_year': 2026,
  'cited_by_count': 0,
  'work_type': 'preprint',
  'relevance_score': 5},
 {'publication_id': 'https://openalex.org/W4402474032',
  'title': 'HINTs: Sensemaking on Large Collections of Documents With Hypergraph Visualization and '
           'INTelligent Agents',
  'abstract': 'Sensemaking on a large collection of documents (corpus) is a challenging task often '
              'found in fields such as market research, legal studies, intelligence analysis, '
              'political science, or computational linguistics. Previous works approach this '
              'problem from topic- and entity-based perspectives, but the capability of the '
              'underlying NLP model limits their effectiveness. Recent advances in prompting with '
              'LLMs present opportunities to enhance such approaches with higher accuracy and '
              'customizability. However, poorly designed prompts and visualizations could mislead '
              "users into falsely interpreting the visualizations and hinder the system's "
              'trustworthiness. In this paper, we address this issue by taking into account the '
              'user analysis tasks and visualization goals in the prompt-based data extraction '
              'stage, thereby extending the concept of Model Alignment. We present HINTs, a VA '
              'system for supporting sensemaking on large collections of documents, combining '
              'previous entity-based and topic-based approaches. The visualization pipeline of '
              'HINTs consists of three stages. First, entities and topics are extracted from the '
              'corpus with prompts. Then, the result is modeled as a hypergraph and hierarchically '
              'clustered. Finally, an enhanced space-filling curve layout is applied to visualize '
              'the hypergraph for interactive exploration. The system further integrates an '
              'LLM-based intelligent chatbot agent in the interface to facilitate the sensemaking '
              'of interested documents. To demonstrate the generalizability and effectiveness of '
              'the HINTs system, we present two case studies on different domains and a '
              'comparative user study. We report our insights on the behavior patterns and '
              'challenges when intelligent agents are used to facilitate sensemaking. We find that '
              'while intelligent agents can address many challenges in sensemaking, the visual '
              'hints that visualizations provide are still necessary. We discuss limitations and '
              'future work for combining interactive visualization and LLMs more profoundly to '
              'better support corpus analysis.',
  'publication_year': 2024,
  'cited_by_count': 5,
  'work_type': 'article',
  'relevance_score': 4}]



def main():
    print("LEGACY benchmark: results are not comparable to the current active judges.")
    result = evaluate_sufficiency(
        research_question=research_question,
        subquestion=subquestion,
        coverage_percentage=100,  # Illustrative; calculate from actual mapping in integrated agent
        publications=publications,
        retrieval_history="Initial retrieval only.",
    )
    print(result.model_dump_json(indent=2))

if __name__ == "__main__":
    main()

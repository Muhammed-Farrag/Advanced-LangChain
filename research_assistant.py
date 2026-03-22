"""
Academic Research Assistant
============================
A LangChain-based research assistant that synthesises information from
multiple sources and generates structured reports.

Features:
    - Multi-source research (ArXiv, Wikipedia, DuckDuckGo)
    - Information synthesis using a Map-Reduce LCEL pipeline
    - Configurable report generation (``ReportConfig`` dataclass)
    - Source tracking and citation management
    - Relevance filtering via cosine-similarity scoring
    - Professional Gradio web interface

Tech Stack:
    - LLM: Groq (LLaMA 3.3 70B via ChatGroq)
    - Embeddings: HuggingFace sentence-transformers
    - Research APIs: arxiv, wikipedia, duckduckgo-search
    - UI: Gradio

Author: Lab Work 4 — Advanced LangChain Applications
Python: 3.10+
"""

import os
import json
import logging
import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path
from enum import Enum

import numpy as np
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# LangChain imports
# ---------------------------------------------------------------------------
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings

# Research-source wrappers
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

try:
    import gradio as gr
except ImportError:
    gr = None  # Flask mode — Gradio not required

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("ResearchAssistant")


# ============================================================================
# Data Classes
# ============================================================================

class SynthesisMethod(str, Enum):
    """Available document synthesis strategies."""
    MAP_REDUCE = "map_reduce"
    REFINE = "refine"


@dataclass
class ReportConfig:
    """
    Controls which sections to include in the generated report and
    global synthesis parameters.

    Attributes:
        include_abstract:          Whether to generate an abstract section.
        include_key_findings:      Whether to list key findings.
        include_methodology:       Whether to describe methodology.
        include_detailed_analysis: Whether to include deep analysis.
        include_limitations:       Whether to note limitations.
        include_citations:         Whether to append citations.
        synthesis_method:          ``map_reduce`` or ``refine``.
        relevance_threshold:       Minimum cosine similarity for chunks.
        max_sources_per_query:     Cap on sources fetched per provider.
        output_format:             ``markdown`` or ``json``.
    """
    include_abstract: bool = True
    include_key_findings: bool = True
    include_methodology: bool = True
    include_detailed_analysis: bool = True
    include_limitations: bool = True
    include_citations: bool = True
    synthesis_method: SynthesisMethod = SynthesisMethod.MAP_REDUCE
    relevance_threshold: float = 0.2
    max_sources_per_query: int = 5
    output_format: str = "markdown"


@dataclass
class Citation:
    """
    Represents a single citable source.

    Every claim in the final report is traceable back to one or more
    ``Citation`` instances.
    """
    title: str
    authors: str
    source_type: str  # e.g. "ArXiv", "Wikipedia", "Web"
    url: str
    snippet: str
    relevance_score: float = 0.0
    accessed_date: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d")
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary."""
        return asdict(self)

    def format_markdown(self, index: int) -> str:
        """Render as a numbered Markdown citation."""
        return (
            f"{index}. **{self.title}**  \n"
            f"   *{self.authors}* — {self.source_type}  \n"
            f"   [Link]({self.url}) · Relevance: {self.relevance_score:.2f} · "
            f"Accessed: {self.accessed_date}"
        )


@dataclass
class ResearchResult:
    """Container for a single research-source result."""
    content: str
    source_type: str
    title: str
    url: str
    authors: str = "N/A"
    relevance_score: float = 0.0


# ============================================================================
# Research Tools
# ============================================================================

class ResearchTools:
    """
    Wraps multiple research-source APIs and exposes a uniform
    ``search(query)`` interface.

    Supported sources:
        - **ArXiv**: academic papers via the ``arxiv`` library
        - **Wikipedia**: encyclopedia articles via ``WikipediaAPIWrapper``
        - **DuckDuckGo**: general web results via ``duckduckgo-search``
    """

    def __init__(self, max_results: int = 5):
        self.max_results = max_results

        # Wikipedia wrapper
        self._wiki = WikipediaAPIWrapper(
            top_k_results=min(max_results, 3),
            doc_content_chars_max=4000,
        )

        logger.info("ResearchTools initialised (max_results=%d)", max_results)

    # -------------------------------------------------------- ArXiv search
    def search_arxiv(self, query: str) -> List[ResearchResult]:
        """
        Search ArXiv for academic papers matching *query*.

        Returns a list of ``ResearchResult`` objects with paper abstracts.
        """
        results: List[ResearchResult] = []
        try:
            import arxiv  # type: ignore

            client = arxiv.Client()
            search = arxiv.Search(
                query=query,
                max_results=self.max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            for paper in client.results(search):
                results.append(
                    ResearchResult(
                        content=paper.summary.strip(),
                        source_type="ArXiv",
                        title=paper.title,
                        url=paper.entry_id,
                        authors=", ".join(a.name for a in paper.authors[:3]),
                    )
                )
            logger.info("ArXiv returned %d results for '%s'", len(results), query)
        except ImportError:
            logger.warning("arxiv library not installed — skipping ArXiv search")
        except Exception as exc:
            logger.error("ArXiv search failed: %s", exc)
        return results

    # --------------------------------------------------- Wikipedia search
    def search_wikipedia(self, query: str) -> List[ResearchResult]:
        """
        Search Wikipedia for articles related to *query*.

        Returns a list of ``ResearchResult`` objects.
        """
        results: List[ResearchResult] = []
        try:
            raw = self._wiki.run(query)
            if raw and raw.strip():
                # WikipediaAPIWrapper returns a single concatenated string
                results.append(
                    ResearchResult(
                        content=raw.strip()[:4000],
                        source_type="Wikipedia",
                        title=f"Wikipedia: {query}",
                        url=f"https://en.wikipedia.org/wiki/{query.replace(' ', '_')}",
                        authors="Wikipedia Contributors",
                    )
                )
            logger.info("Wikipedia returned %d results for '%s'",
                        len(results), query)
        except Exception as exc:
            logger.error("Wikipedia search failed: %s", exc)
        return results

    # ------------------------------------------------- DuckDuckGo search
    def search_duckduckgo(self, query: str) -> List[ResearchResult]:
        """
        Search the web via DuckDuckGo for results matching *query*.

        Returns a list of ``ResearchResult`` objects.
        """
        results: List[ResearchResult] = []
        try:
            from duckduckgo_search import DDGS  # type: ignore

            with DDGS() as ddg:
                ddg_results = ddg.text(
                    query,
                    max_results=self.max_results,
                )
                for r in ddg_results:
                    results.append(
                        ResearchResult(
                            content=r.get("body", ""),
                            source_type="Web (DuckDuckGo)",
                            title=r.get("title", "Untitled"),
                            url=r.get("href", ""),
                            authors="Web Source",
                        )
                    )
            logger.info("DuckDuckGo returned %d results for '%s'",
                        len(results), query)
        except ImportError:
            logger.warning(
                "duckduckgo-search library not installed — skipping web search"
            )
        except Exception as exc:
            logger.error("DuckDuckGo search failed: %s", exc)
        return results

    # ------------------------------------------------- Unified interface
    def search_all(self, query: str) -> List[ResearchResult]:
        """
        Search all available sources and return combined results.

        The list is returned unsorted; relevance scoring and filtering
        are handled by ``RelevanceFilter``.
        """
        all_results: List[ResearchResult] = []
        all_results.extend(self.search_arxiv(query))
        all_results.extend(self.search_wikipedia(query))
        all_results.extend(self.search_duckduckgo(query))
        logger.info("Total results across all sources: %d", len(all_results))
        return all_results


# ============================================================================
# Relevance Filter
# ============================================================================

class RelevanceFilter:
    """
    Filters research results by cosine similarity between the query
    embedding and each result's content embedding.

    This ensures only topically relevant chunks are forwarded to the
    synthesis pipeline, reducing noise and improving report quality.

    Args:
        threshold: Minimum cosine similarity (0–1) to keep a result.
    """

    def __init__(self, threshold: float = 0.2):
        self.threshold = threshold
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
        logger.info("RelevanceFilter initialised (threshold=%.2f)", threshold)

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        a = np.array(vec_a, dtype=np.float32)
        b = np.array(vec_b, dtype=np.float32)
        dot = np.dot(a, b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(dot / norm) if norm > 0 else 0.0

    def filter(
        self,
        query: str,
        results: List[ResearchResult],
    ) -> List[ResearchResult]:
        """
        Score every result against the *query* and drop those below the
        similarity threshold.

        Side-effect: sets ``result.relevance_score`` for each result.

        Returns:
            Filtered and sorted (by relevance) list of ``ResearchResult``.
        """
        if not results:
            return []

        try:
            # Embed the query
            query_vec = self.embeddings.embed_query(query)

            # Embed each result's content (batch for efficiency)
            contents = [r.content[:1000] for r in results]  # cap length
            content_vecs = self.embeddings.embed_documents(contents)

            # Score and filter
            scored: List[ResearchResult] = []
            for result, c_vec in zip(results, content_vecs):
                sim = self._cosine_similarity(query_vec, c_vec)
                result.relevance_score = round(sim, 4)
                if sim >= self.threshold:
                    scored.append(result)

            # Sort by descending relevance
            scored.sort(key=lambda r: r.relevance_score, reverse=True)
            logger.info(
                "Relevance filter: %d/%d results passed (threshold=%.2f)",
                len(scored), len(results), self.threshold,
            )
            return scored

        except Exception as exc:
            logger.error("Relevance filtering failed: %s — returning all results", exc)
            return results


# ============================================================================
# Citation Manager
# ============================================================================

class CitationManager:
    """
    Tracks all sources used during a research session so that every
    claim in the final report can be traced to an original document.
    """

    def __init__(self):
        self.citations: List[Citation] = []

    def add_from_result(self, result: ResearchResult) -> Citation:
        """
        Create a ``Citation`` from a ``ResearchResult`` and register it.

        Returns:
            The newly created ``Citation``.
        """
        citation = Citation(
            title=result.title,
            authors=result.authors,
            source_type=result.source_type,
            url=result.url,
            snippet=result.content[:300],
            relevance_score=result.relevance_score,
        )
        self.citations.append(citation)
        return citation

    def format_all_markdown(self) -> str:
        """Render all citations as a numbered Markdown list."""
        if not self.citations:
            return "*No citations available.*"
        return "\n\n".join(
            c.format_markdown(i) for i, c in enumerate(self.citations, 1)
        )

    def format_all_json(self) -> List[Dict[str, Any]]:
        """Serialise all citations to a list of dicts."""
        return [c.to_dict() for c in self.citations]

    def clear(self) -> None:
        """Remove all registered citations."""
        self.citations.clear()


# ============================================================================
# Information Synthesiser (Map-Reduce / Refine via LCEL)
# ============================================================================

class InformationSynthesiser:
    """
    Combines content from multiple research results into cohesive
    report sections using LLM chains.

    Two strategies are supported:

    - **map_reduce** — each source is summarised independently (map),
      then the summaries are merged into a final synthesis (reduce).
    - **refine** — sources are processed sequentially, each one
      refining the running summary.

    Args:
        llm: A ``ChatGroq`` (or compatible) language model instance.
        method: ``SynthesisMethod.MAP_REDUCE`` or ``SynthesisMethod.REFINE``.
    """

    def __init__(
        self,
        llm: ChatGroq,
        method: SynthesisMethod = SynthesisMethod.MAP_REDUCE,
    ):
        self.llm = llm
        self.method = method
        self._build_chains()
        logger.info("Synthesiser ready (method=%s)", method.value)

    def _build_chains(self) -> None:
        """Create the LCEL map and reduce / refine chains."""
        # ---- Map chain: extract key points from a single source ----------
        self._map_prompt = ChatPromptTemplate.from_template(
            "You are a research analyst. Extract the key findings, data points, "
            "and important claims from the following source text.\n\n"
            "Source ({source_type}): {title}\n\n"
            "Text:\n{text}\n\n"
            "Provide a concise summary of the most important points. "
            "Be factual and specific."
        )
        self._map_chain = self._map_prompt | self.llm | StrOutputParser()

        # ---- Reduce chain: merge multiple summaries ----------------------
        self._reduce_prompt = ChatPromptTemplate.from_template(
            "You are a research analyst synthesising findings from multiple "
            "sources on the topic: **{query}**.\n\n"
            "Individual source summaries:\n{summaries}\n\n"
            "Generate a unified, coherent synthesis that:\n"
            "1. Combines overlapping findings\n"
            "2. Highlights agreements and contradictions\n"
            "3. Notes the strength of evidence for each claim\n"
            "4. Maintains an academic tone\n\n"
            "Provide the synthesis in well-structured paragraphs."
        )
        self._reduce_chain = self._reduce_prompt | self.llm | StrOutputParser()

        # ---- Refine chain: iteratively refine a summary ------------------
        self._refine_prompt = ChatPromptTemplate.from_template(
            "You are refining an existing research summary with new information.\n\n"
            "Current summary:\n{current_summary}\n\n"
            "New source ({source_type}): {title}\n"
            "New content:\n{text}\n\n"
            "Update and improve the summary by incorporating relevant new "
            "information. Remove redundancy. Keep an academic tone."
        )
        self._refine_chain = self._refine_prompt | self.llm | StrOutputParser()

    # ----------------------------------------------------------- public API
    def synthesise(
        self,
        query: str,
        results: List[ResearchResult],
    ) -> str:
        """
        Synthesise multiple ``ResearchResult`` items into a unified text.

        Delegates to ``_map_reduce`` or ``_refine`` based on the configured
        synthesis method.

        Args:
            query:   The original research question.
            results: Pre-filtered research results to combine.

        Returns:
            A synthesised text string.
        """
        if not results:
            return "No relevant research results were found to synthesise."

        if self.method == SynthesisMethod.MAP_REDUCE:
            return self._map_reduce(query, results)
        return self._refine(query, results)

    def _map_reduce(self, query: str, results: List[ResearchResult]) -> str:
        """Map each source to a summary, then reduce into one synthesis."""
        # Map phase
        summaries: List[str] = []
        for idx, r in enumerate(results, 1):
            try:
                summary = self._map_chain.invoke({
                    "source_type": r.source_type,
                    "title": r.title,
                    "text": r.content[:3000],
                })
                summaries.append(f"### Source {idx}: {r.title}\n{summary}")
            except Exception as exc:
                logger.error("Map failed for '%s': %s", r.title, exc)
                summaries.append(f"### Source {idx}: {r.title}\n[Error summarising]")

        # Reduce phase
        try:
            combined = "\n\n".join(summaries)
            synthesis = self._reduce_chain.invoke({
                "query": query,
                "summaries": combined,
            })
            return synthesis
        except Exception as exc:
            logger.error("Reduce failed: %s", exc)
            return "\n\n".join(summaries)  # fallback to concatenated summaries

    def _refine(self, query: str, results: List[ResearchResult]) -> str:
        """Process sources sequentially, refining the summary each time."""
        # Start with the first result
        try:
            current = self._map_chain.invoke({
                "source_type": results[0].source_type,
                "title": results[0].title,
                "text": results[0].content[:3000],
            })
        except Exception as exc:
            logger.error("Initial refine failed: %s", exc)
            current = results[0].content[:1000]

        # Refine with subsequent results
        for r in results[1:]:
            try:
                current = self._refine_chain.invoke({
                    "current_summary": current,
                    "source_type": r.source_type,
                    "title": r.title,
                    "text": r.content[:3000],
                })
            except Exception as exc:
                logger.error("Refine step failed for '%s': %s", r.title, exc)

        return current


# ============================================================================
# Report Generator
# ============================================================================

class ReportGenerator:
    """
    Generates structured reports from synthesised research content.

    Uses the LLM to produce individual sections (abstract, findings,
    limitations, etc.) according to a ``ReportConfig``.

    Args:
        llm: Language model for text generation.
    """

    def __init__(self, llm: ChatGroq):
        self.llm = llm
        self._section_prompt = ChatPromptTemplate.from_template(
            "Based on the following research synthesis about **{query}**, "
            "write a {section_name} section for an academic report.\n\n"
            "Research synthesis:\n{synthesis}\n\n"
            "Requirements for this section:\n{section_instructions}\n\n"
            "Write in an academic, objective tone. Be concise but thorough."
        )
        self._section_chain = self._section_prompt | self.llm | StrOutputParser()

    def generate(
        self,
        query: str,
        synthesis: str,
        config: ReportConfig,
        citations_md: str,
        metadata: Dict[str, Any],
    ) -> str:
        """
        Generate a complete report as Markdown.

        Each enabled section in *config* is generated via the LLM, then
        assembled with the template structure.

        Args:
            query:        Original research question.
            synthesis:    Combined synthesis text.
            config:       ``ReportConfig`` controlling section inclusion.
            citations_md: Pre-formatted citation list (Markdown).
            metadata:     Report metadata dict for the header.

        Returns:
            Full Markdown report string.
        """
        sections: Dict[str, str] = {}

        # ---- Generate each section via the LLM ----
        section_specs: List[Tuple[str, bool, str, str]] = [
            (
                "abstract",
                config.include_abstract,
                "Abstract",
                "Write a concise abstract (max 300 words) summarising the "
                "research question, methods, key findings, and conclusions.",
            ),
            (
                "key_findings",
                config.include_key_findings,
                "Key Findings",
                "List the 5-8 most important findings as bullet points. "
                "Each point should be specific, factual, and supported by "
                "the synthesis.",
            ),
            (
                "methodology_notes",
                config.include_methodology,
                "Methodology Notes",
                "Describe the research methods: sources searched (ArXiv, "
                "Wikipedia, DuckDuckGo), synthesis strategy used, relevance "
                "filtering approach, and any limitations of the methodology.",
            ),
            (
                "detailed_analysis",
                config.include_detailed_analysis,
                "Detailed Analysis",
                "Provide an in-depth analysis of the findings. Compare and "
                "contrast information from different sources. Identify trends, "
                "consensus views, and controversies.",
            ),
            (
                "limitations",
                config.include_limitations,
                "Limitations",
                "List known limitations of this research, potential biases, "
                "gaps in available data, and areas needing further investigation. "
                "Use bullet points.",
            ),
        ]

        for key, enabled, name, instructions in section_specs:
            if enabled:
                try:
                    sections[key] = self._section_chain.invoke({
                        "query": query,
                        "section_name": name,
                        "synthesis": synthesis,
                        "section_instructions": instructions,
                    })
                except Exception as exc:
                    logger.error("Section '%s' generation failed: %s", name, exc)
                    sections[key] = f"*Error generating {name} section.*"

        # ---- Assemble the full report ----
        report_lines: List[str] = []

        # Title & metadata header
        title = query.title() if len(query) < 80 else query[:80] + "…"
        report_lines.append(f"# {title}\n")
        report_lines.append(
            f"> **Generated:** {metadata.get('generated_at', 'N/A')}  \n"
            f"> **Query:** {query}  \n"
            f"> **Model:** {metadata.get('model_used', 'N/A')}  \n"
            f"> **Sources Searched:** "
            f"{', '.join(metadata.get('sources_searched', []))}  \n"
            f"> **Synthesis Method:** "
            f"{metadata.get('synthesis_method', 'N/A')}\n"
        )
        report_lines.append("---\n")

        # Sections
        if "abstract" in sections:
            report_lines.append(f"## Abstract\n\n{sections['abstract']}\n")
            report_lines.append("---\n")

        if "key_findings" in sections:
            report_lines.append(f"## Key Findings\n\n{sections['key_findings']}\n")
            report_lines.append("---\n")

        if "methodology_notes" in sections:
            report_lines.append(
                f"## Methodology Notes\n\n{sections['methodology_notes']}\n"
            )
            report_lines.append("---\n")

        if "detailed_analysis" in sections:
            report_lines.append(
                f"## Detailed Analysis\n\n{sections['detailed_analysis']}\n"
            )
            report_lines.append("---\n")

        if "limitations" in sections:
            report_lines.append(
                f"## Limitations\n\n{sections['limitations']}\n"
            )
            report_lines.append("---\n")

        if config.include_citations:
            report_lines.append(f"## Citations\n\n{citations_md}\n")
            report_lines.append("---\n")

        report_lines.append(
            "\n*Report generated by the Academic Research Assistant "
            "— powered by LangChain & Groq.*\n"
        )

        return "\n".join(report_lines)


# ============================================================================
# Main Research Assistant
# ============================================================================

class ResearchAssistant:
    """
    Top-level orchestrator that ties together research tools, relevance
    filtering, synthesis, citation management, and report generation.

    Usage::

        assistant = ResearchAssistant()
        report = assistant.research("transformer architectures in NLP")
        print(report)

    Args:
        model_name:  Groq model identifier.
        temperature: LLM sampling temperature.
        config:      Default ``ReportConfig`` (can be overridden per query).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        config: Optional[ReportConfig] = None,
    ):
        self.model_name = (
            model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        )
        self.config = config or ReportConfig()

        # ---- LLM ----
        try:
            self.llm = ChatGroq(
                model=self.model_name,
                temperature=temperature,
                max_tokens=4096,
                api_key=os.getenv("GROQ_API_KEY"),
            )
            logger.info("LLM ready: %s", self.model_name)
        except Exception as exc:
            logger.error("LLM init failed: %s", exc)
            raise

        # ---- Components ----
        self.tools = ResearchTools(max_results=self.config.max_sources_per_query)
        self.relevance_filter = RelevanceFilter(
            threshold=self.config.relevance_threshold,
        )
        self.synthesiser = InformationSynthesiser(
            llm=self.llm,
            method=self.config.synthesis_method,
        )
        self.citation_manager = CitationManager()
        self.report_generator = ReportGenerator(llm=self.llm)

    # ----------------------------------------------------------- public API
    def research(
        self,
        query: str,
        config: Optional[ReportConfig] = None,
    ) -> str:
        """
        Execute a full research pipeline:

        1. Search all sources for the *query*.
        2. Filter results by relevance (cosine similarity).
        3. Register citations.
        4. Synthesise filtered results.
        5. Generate a structured report.

        Args:
            query:  The research question / topic.
            config: Optional per-query ``ReportConfig`` override.

        Returns:
            A complete Markdown report string.
        """
        cfg = config or self.config
        self.citation_manager.clear()

        logger.info("Starting research: '%s'", query)

        # Step 1 — Search all sources
        raw_results = self.tools.search_all(query)
        if not raw_results:
            return (
                "# Research Report\n\n"
                "⚠️ No results were found for this query across any source. "
                "Please try a different or broader query."
            )

        # Step 2 — Relevance filtering
        filtered = self.relevance_filter.filter(query, raw_results)
        if not filtered:
            return (
                "# Research Report\n\n"
                "⚠️ Results were found but none passed the relevance "
                f"threshold ({cfg.relevance_threshold:.2f}). Try lowering "
                "the threshold or broadening your query."
            )

        # Step 3 — Register citations
        for result in filtered:
            self.citation_manager.add_from_result(result)

        # Step 4 — Synthesise
        synthesis = self.synthesiser.synthesise(query, filtered)

        # Step 5 — Generate report
        metadata: Dict[str, Any] = {
            "query": query,
            "generated_at": datetime.now().isoformat(),
            "model_used": self.model_name,
            "sources_searched": ["ArXiv", "Wikipedia", "DuckDuckGo"],
            "total_sources_found": len(raw_results),
            "total_sources_used": len(filtered),
            "synthesis_method": cfg.synthesis_method.value,
            "relevance_threshold": cfg.relevance_threshold,
        }

        citations_md = self.citation_manager.format_all_markdown()

        report = self.report_generator.generate(
            query=query,
            synthesis=synthesis,
            config=cfg,
            citations_md=citations_md,
            metadata=metadata,
        )

        logger.info(
            "Research complete: %d sources used out of %d found",
            len(filtered), len(raw_results),
        )

        # Optionally return JSON instead of Markdown
        if cfg.output_format == "json":
            return json.dumps(
                {
                    "metadata": metadata,
                    "report_markdown": report,
                    "citations": self.citation_manager.format_all_json(),
                },
                indent=2,
            )

        return report


# ============================================================================

# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("This module provides the ResearchAssistant backend.")
    print("Run  'python app.py'  to start the unified Flask web interface.")

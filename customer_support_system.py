"""
Enterprise Customer Support System
===================================
A LangChain-based intelligent customer support system featuring:

- Multi-product knowledge base management with FAISS vector stores
- Conversation memory for multi-turn context retention
- Specialized support tools (order status, escalation, product specs)
- Structured response formatting with confidence scoring
- Professional Gradio web interface

Tech Stack:
    - LLM: Groq (LLaMA 3.3 70B via ChatGroq)
    - Embeddings: HuggingFace sentence-transformers
    - Vector Store: FAISS
    - Memory: ConversationBufferWindowMemory
    - UI: Gradio

Author: Lab Work 4 — Advanced LangChain Applications
Python: 3.10+
"""

import os
import sys
import json
import re
import random
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from pathlib import Path
from enum import Enum

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# LangChain Core Imports
# ---------------------------------------------------------------------------
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

try:
    import gradio as gr
except ImportError:
    gr = None  # Flask mode — Gradio not required

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Load .env from the project root (one level up from this file)
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("CustomerSupport")


# ============================================================================
# Data Classes & Enums
# ============================================================================

class IssueCategory(str, Enum):
    """Enumeration of recognised support-ticket categories."""
    TECHNICAL = "Technical Issue"
    BILLING = "Billing & Account"
    PRODUCT_INFO = "Product Information"
    TROUBLESHOOTING = "Troubleshooting"
    GENERAL = "General Inquiry"
    ESCALATION = "Requires Escalation"


@dataclass
class SupportResponse:
    """
    Structured response from the customer support system.

    Attributes:
        issue_category:    The classified category of the issue.
        resolution_steps:  Ordered list of steps to resolve the issue.
        confidence_score:  Float 0-1 indicating model confidence.
        escalation_flag:   True if the issue needs human intervention.
        response_text:     Human-readable answer to the customer.
        sources_used:      Knowledge-base files that informed the answer.
        timestamp:         ISO-formatted creation timestamp.
    """
    issue_category: str
    resolution_steps: List[str]
    confidence_score: float
    escalation_flag: bool
    response_text: str
    sources_used: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the response to a plain dictionary."""
        return asdict(self)

    def format_for_display(self) -> str:
        """
        Render the response as Markdown suitable for the Gradio chatbot.

        The output includes the main answer followed by a metadata card
        showing category, resolution steps, confidence, and escalation status.
        """
        lines: List[str] = [self.response_text, "", "---"]

        # Category badge
        lines.append(f"**📋 Issue Category:** {self.issue_category}")

        # Resolution steps
        if self.resolution_steps:
            lines.append("**🔧 Resolution Steps:**")
            for idx, step in enumerate(self.resolution_steps, 1):
                lines.append(f"  {idx}. {step}")

        # Confidence bar (visual indicator)
        pct = int(self.confidence_score * 100)
        bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
        lines.append(f"**📊 Confidence:** {bar} {pct}%")

        # Escalation flag
        if self.escalation_flag:
            lines.append(
                "**🚨 Escalation:** This issue has been flagged for human review."
            )

        # Sources
        if self.sources_used:
            sources_str = ", ".join(f"`{s}`" for s in self.sources_used)
            lines.append(f"**📚 Sources:** {sources_str}")

        return "\n".join(lines)


# ============================================================================
# Knowledge Base Manager
# ============================================================================

class KnowledgeBaseManager:
    """
    Manages product knowledge bases using FAISS vector stores.

    Each ``.txt`` file in the knowledge-base directory is loaded into its own
    namespaced FAISS index, allowing product-scoped or cross-product retrieval.

    Args:
        knowledge_base_dir: Path to the directory containing ``.txt`` files.
        chunk_size: Maximum characters per text chunk (default 500).
        chunk_overlap: Overlap between consecutive chunks (default 50).
    """

    def __init__(
        self,
        knowledge_base_dir: str = "knowledge_base",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.kb_dir = Path(knowledge_base_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_stores: Dict[str, FAISS] = {}

        # Sentence-transformer embeddings (runs locally, no API key needed)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )

        # Recursive splitter with sensible separators
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        logger.info("KnowledgeBaseManager initialised (chunk=%d, overlap=%d)",
                     chunk_size, chunk_overlap)

    # ------------------------------------------------------------------ load
    def load_all(self) -> Dict[str, int]:
        """
        Load every ``.txt`` file in *knowledge_base_dir* into separate FAISS
        indices, keyed by the file stem (e.g. ``product_a_manual``).

        Returns:
            Mapping of product name → number of chunks indexed.
        """
        results: Dict[str, int] = {}

        if not self.kb_dir.exists():
            logger.warning("Knowledge-base directory not found: %s", self.kb_dir)
            return results

        for txt_file in sorted(self.kb_dir.glob("*.txt")):
            product_name = txt_file.stem
            try:
                text = txt_file.read_text(encoding="utf-8")
                chunks = self.text_splitter.split_text(text)

                # Attach per-chunk metadata for provenance tracking
                metadatas = [
                    {
                        "source": txt_file.name,
                        "product": product_name,
                        "chunk_id": i,
                    }
                    for i in range(len(chunks))
                ]

                self.vector_stores[product_name] = FAISS.from_texts(
                    chunks, self.embeddings, metadatas=metadatas
                )
                results[product_name] = len(chunks)
                logger.info("Loaded %d chunks from %s", len(chunks), txt_file.name)
            except Exception as exc:
                logger.error("Failed to load %s: %s", txt_file.name, exc)

        return results

    # ---------------------------------------------------------------- search
    def search(
        self,
        query: str,
        product: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Similarity-search across one or all knowledge bases.

        Args:
            query:   Natural-language search query.
            product: Optional product name to restrict the search scope.
            top_k:   Number of results to return *per store*.

        Returns:
            List of dicts with keys ``content``, ``source``, ``product``,
            and ``relevance_score``.
        """
        results: List[Dict[str, Any]] = []

        if not self.vector_stores:
            logger.warning("No knowledge bases loaded — returning empty results")
            return results

        # Decide which stores to query
        stores: Dict[str, FAISS] = {}
        if product and product in self.vector_stores:
            stores[product] = self.vector_stores[product]
        else:
            stores = self.vector_stores

        for name, store in stores.items():
            try:
                docs_with_scores = store.similarity_search_with_score(query, k=top_k)
                for doc, score in docs_with_scores:
                    results.append({
                        "content": doc.page_content,
                        "source": doc.metadata.get("source", name),
                        "product": name,
                        # FAISS returns L2 distance; convert to a 0-1 similarity
                        "relevance_score": round(float(1 / (1 + score)), 4),
                    })
            except Exception as exc:
                logger.error("Search failed for '%s': %s", name, exc)

        # Return the most-relevant chunks first
        results.sort(key=lambda r: r["relevance_score"], reverse=True)
        return results[: top_k * 2]


# ============================================================================
# Support Tools (LangChain @tool functions)
# ============================================================================

# ---------- Simulated order database for demonstration --------------------
MOCK_ORDERS: Dict[str, Dict[str, Any]] = {
    "ORD-2024-001": {
        "status": "Shipped",
        "items": ["SmartHome Hub Pro", "Power Adapter"],
        "tracking": "TRK-789456123",
        "estimated_delivery": "2025-03-15",
        "customer": "John Doe",
    },
    "ORD-2024-002": {
        "status": "Processing",
        "items": ["CloudSync Storage — Professional Plan (Annual)"],
        "tracking": None,
        "estimated_delivery": "2025-03-20",
        "customer": "Jane Smith",
    },
    "ORD-2024-003": {
        "status": "Delivered",
        "items": ["SecureVPN Pro — 1-Year License", "SmartHome Hub Pro"],
        "tracking": "TRK-321654987",
        "estimated_delivery": "2025-02-28",
        "customer": "Alex Johnson",
    },
    "ORD-2024-004": {
        "status": "Pending Payment",
        "items": ["SmartHome Hub Pro", "Wall Mount Bracket"],
        "tracking": None,
        "estimated_delivery": "TBD",
        "customer": "Maria Garcia",
    },
    "ORD-2024-005": {
        "status": "Returned",
        "items": ["CloudSync Storage — Personal Plan"],
        "tracking": "TRK-111222333",
        "estimated_delivery": "N/A",
        "customer": "Sam Wilson",
    },
}


@tool
def check_order_status(order_id: str) -> str:
    """
    Check the current status of a customer order by order ID.

    Use this tool when a customer asks about their order status, delivery
    date, tracking information, or order details.

    Args:
        order_id: The unique order identifier (format: ORD-XXXX-XXX).

    Returns:
        JSON string containing order details or an error message.
    """
    order_id = order_id.strip().upper()

    if order_id in MOCK_ORDERS:
        order = MOCK_ORDERS[order_id]
        return json.dumps(
            {
                "order_id": order_id,
                "status": order["status"],
                "items": order["items"],
                "tracking_number": order.get("tracking") or "Not yet available",
                "estimated_delivery": order["estimated_delivery"],
                "message": (
                    f"Order {order_id} is currently **{order['status']}**."
                ),
            },
            indent=2,
        )

    return json.dumps(
        {
            "order_id": order_id,
            "status": "Not Found",
            "message": (
                f"Order `{order_id}` was not found in our system. "
                "Please double-check the order ID and try again."
            ),
        },
        indent=2,
    )


@tool
def escalate_to_human(reason: str, priority: str = "medium") -> str:
    """
    Escalate the current support case to a human agent.

    Use this tool when the customer's issue cannot be resolved automatically,
    requires human judgement, or the customer explicitly requests to speak
    with a person.

    Args:
        reason:   A brief description of why escalation is needed.
        priority: Urgency level — 'low', 'medium', 'high', or 'critical'.

    Returns:
        JSON string with the escalation ticket details.
    """
    valid_priorities = {"low", "medium", "high", "critical"}
    priority = priority.strip().lower()
    if priority not in valid_priorities:
        priority = "medium"

    ticket_id = f"ESC-{random.randint(10000, 99999)}"
    response_eta = (
        "Within 1 hour" if priority in ("high", "critical") else "Within 24 hours"
    )

    return json.dumps(
        {
            "ticket_id": ticket_id,
            "status": "Escalated",
            "priority": priority.capitalize(),
            "reason": reason,
            "estimated_response": response_eta,
            "message": (
                f"Your case has been escalated to a human specialist "
                f"(Ticket **{ticket_id}**, Priority: **{priority.capitalize()}**). "
                f"Expected response: {response_eta}."
            ),
        },
        indent=2,
    )


@tool
def lookup_product_specs(product_name: str) -> str:
    """
    Look up detailed technical specifications for a TechCorp product.

    Use this tool when customers ask about specific features, compatibility,
    technical details, pricing, or model numbers.

    Args:
        product_name: Name or keyword of the product to look up.

    Returns:
        JSON string with product specifications or an error message.
    """
    PRODUCT_SPECS: Dict[str, Dict[str, Any]] = {
        "smarthome hub pro": {
            "name": "SmartHome Hub Pro",
            "model": "SH-HUB-PRO-2024",
            "connectivity": [
                "WiFi 6 (802.11ax)",
                "Bluetooth 5.2",
                "Zigbee 3.0",
                "Z-Wave Plus",
            ],
            "compatibility": ["Amazon Alexa", "Google Home", "Apple HomeKit"],
            "processor": "Quad-Core ARM Cortex-A55 @ 1.8 GHz",
            "memory": "2 GB LPDDR4 RAM, 16 GB eMMC Storage",
            "display": "7-inch IPS LCD, 1024×600, capacitive touch",
            "power": "USB-C, 5V/2A (adapter included)",
            "dimensions": "120 mm × 120 mm × 35 mm",
            "weight": "285 g",
            "warranty": "2-year limited warranty",
            "price": "$149.99",
        },
        "cloudsync storage": {
            "name": "CloudSync Storage",
            "type": "Cloud Service",
            "plans": {
                "Free": "5 GB, 1 GB max file size",
                "Personal ($4.99/mo)": "100 GB, 5 GB max file size",
                "Professional ($12.99/mo)": "1 TB, 10 GB max file size",
                "Enterprise ($29.99/user/mo)": "Unlimited, 50 GB max file size",
            },
            "platforms": [
                "Windows 10/11", "macOS 12+", "Linux",
                "iOS 15+", "Android 12+", "Web",
            ],
            "encryption": "AES-256 at rest, TLS 1.3 in transit",
            "certifications": ["SOC 2 Type II", "ISO 27001", "GDPR", "CCPA"],
        },
        "securevpn pro": {
            "name": "SecureVPN Pro",
            "version": "6.4.0",
            "encryption": "AES-256-GCM with Perfect Forward Secrecy",
            "protocols": ["WireGuard", "OpenVPN (UDP/TCP)", "IKEv2/IPSec"],
            "servers": "5,000+ servers in 95+ countries",
            "simultaneous_connections": 10,
            "features": [
                "Kill Switch",
                "Split Tunneling",
                "CyberShield (Ad/Malware blocker)",
                "No-logs policy (independently audited)",
            ],
            "platforms": [
                "Windows 10+", "macOS 12+", "Linux",
                "iOS 15+", "Android 12+", "Routers",
            ],
            "price": "$9.99/month or $79.99/year",
        },
    }

    key = product_name.strip().lower()

    # Fuzzy match against known product keys
    for spec_key, specs in PRODUCT_SPECS.items():
        if key in spec_key or spec_key in key or any(
            word in spec_key for word in key.split()
        ):
            return json.dumps(specs, indent=2)

    return json.dumps(
        {
            "error": f"Specifications not found for '{product_name}'.",
            "available_products": [
                "SmartHome Hub Pro",
                "CloudSync Storage",
                "SecureVPN Pro",
            ],
        },
        indent=2,
    )


# ============================================================================
# Customer Support Agent
# ============================================================================

class CustomerSupportAgent:
    """
    Orchestrates the full customer-support pipeline:

    1. Retrieves relevant context from the FAISS knowledge bases.
    2. Feeds context + query to the LLM-powered agent.
    3. Allows the agent to call tools (order status, escalation, specs).
    4. Parses the raw response into a structured ``SupportResponse``.
    5. Maintains conversation memory for multi-turn interactions.

    Args:
        knowledge_base_dir: Directory containing product ``.txt`` files.
        model_name: Groq model identifier.
        temperature: LLM sampling temperature (lower → more deterministic).
    """

    def __init__(
        self,
        knowledge_base_dir: str = "knowledge_base",
        model_name: Optional[str] = None,
        temperature: float = 0.15,
    ):
        self.model_name = (
            model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        )

        # ---- LLM initialisation ----
        try:
            self.llm = ChatGroq(
                model=self.model_name,
                temperature=temperature,
                max_tokens=2048,
                api_key=os.getenv("GROQ_API_KEY"),
            )
            logger.info("LLM ready: %s", self.model_name)
        except Exception as exc:
            logger.error("LLM init failed: %s", exc)
            raise

        # ---- Knowledge base ----
        self.kb_manager = KnowledgeBaseManager(knowledge_base_dir)
        kb_stats = self.kb_manager.load_all()
        logger.info("Knowledge bases indexed: %s", kb_stats)

        # ---- Conversation memory (window of last 10 exchanges) ----
        self.memory = ConversationBufferWindowMemory(
            k=10,
            memory_key="chat_history",
            return_messages=True,
        )

        # ---- Tools & Agent ----
        self.tools = [check_order_status, escalate_to_human, lookup_product_specs]
        self._build_agent()

    # -------------------------------------------------------------- private
    def _build_agent(self) -> None:
        """Construct the tool-calling agent with a carefully designed prompt."""

        system_prompt = (
            "You are a professional, empathetic customer-support agent for "
            "**TechCorp**, a technology company that sells three products:\n"
            "1. **SmartHome Hub Pro** — a smart-home controller\n"
            "2. **CloudSync Storage** — a cloud storage service\n"
            "3. **SecureVPN Pro** — a VPN application\n\n"
            "## Your Responsibilities\n"
            "- Answer questions accurately using any KNOWLEDGE BASE CONTEXT "
            "provided in the user's message.\n"
            "- Use the `check_order_status` tool when a customer asks about an order.\n"
            "- Use the `escalate_to_human` tool when you cannot resolve an issue "
            "or the customer requests human assistance.\n"
            "- Use the `lookup_product_specs` tool for technical specifications.\n\n"
            "## Response Rules\n"
            "1. Be professional, friendly, and concise.\n"
            "2. If you are unsure, say so honestly and offer escalation.\n"
            "3. After your main answer, you **MUST** include a metadata block "
            "wrapped in `<metadata>` tags exactly like this:\n\n"
            "<metadata>\n"
            '{{"issue_category": "Technical Issue | Billing & Account | '
            'Product Information | Troubleshooting | General Inquiry", '
            '"resolution_steps": ["step 1", "step 2"], '
            '"confidence_score": 0.85, '
            '"escalation_flag": false}}\n'
            "</metadata>\n\n"
            "Choose the most appropriate `issue_category`. Set `confidence_score` "
            "between 0.0 and 1.0. Set `escalation_flag` to true only if human "
            "intervention is necessary."
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        agent = create_tool_calling_agent(self.llm, self.tools, prompt)

        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory,
            verbose=False,
            handle_parsing_errors=True,
            max_iterations=5,
        )

    # --------------------------------------------------------------- public
    def process_query(self, query: str) -> SupportResponse:
        """
        Process a customer query end-to-end and return a structured response.

        Steps:
            1. Search the knowledge base for relevant context.
            2. Invoke the agent with context + query.
            3. Parse the raw LLM output into a ``SupportResponse``.

        Args:
            query: The customer's natural-language message.

        Returns:
            A ``SupportResponse`` dataclass instance.
        """
        # -- Step 1: retrieve context from knowledge base --
        try:
            kb_results = self.kb_manager.search(query, top_k=3)
            context = "\n\n".join(
                f"[Source: {r['source']}]\n{r['content']}" for r in kb_results
            ) if kb_results else "No relevant knowledge-base articles found."
            sources = list({r["source"] for r in kb_results})
        except Exception as exc:
            logger.error("KB search error: %s", exc)
            context = "Knowledge base temporarily unavailable."
            sources = []

        # -- Step 2: invoke the agent --
        try:
            # The AgentExecutor with memory only accepts a single 'input' key.
            # We embed the KB context directly into the user's input message.
            augmented_input = (
                f"{query}\n\n"
                f"[KNOWLEDGE BASE CONTEXT]\n{context}"
            )
            result = self.agent_executor.invoke({
                "input": augmented_input,
            })
            raw_response = result.get(
                "output",
                "I apologise, but I couldn't process your request. "
                "Please try again.",
            )
        except Exception as exc:
            logger.error("Agent error: %s", exc)
            return SupportResponse(
                issue_category="General Inquiry",
                resolution_steps=[
                    "Please try again later.",
                    "If the issue persists, contact support@techcorp.com.",
                ],
                confidence_score=0.0,
                escalation_flag=True,
                response_text=(
                    "⚠️ I encountered an error while processing your request. "
                    "Please try again or contact our support team directly at "
                    "**support@techcorp.com** or **1-800-TECHCORP**."
                ),
                sources_used=[],
            )

        # -- Step 3: parse into structured response --
        return self._parse_response(raw_response, sources)

    def _parse_response(
        self, raw_response: str, sources: List[str]
    ) -> SupportResponse:
        """
        Extract the ``<metadata>`` JSON block from the LLM's response and
        build a ``SupportResponse``.

        If the metadata block is missing or malformed, sensible defaults are
        used so the user always receives a well-formed answer.
        """
        defaults: Dict[str, Any] = {
            "issue_category": "General Inquiry",
            "resolution_steps": ["Please contact support for further assistance."],
            "confidence_score": 0.7,
            "escalation_flag": False,
        }

        response_text = raw_response

        # Attempt to pull the <metadata>…</metadata> JSON
        match = re.search(
            r"<metadata>\s*(\{.*?\})\s*</metadata>",
            raw_response,
            re.DOTALL,
        )

        if match:
            try:
                parsed = json.loads(match.group(1))
                defaults.update(parsed)
                # Strip the metadata block from the displayed response
                response_text = raw_response[: match.start()].strip()
            except json.JSONDecodeError:
                logger.warning("Malformed metadata JSON — using defaults")

        return SupportResponse(
            issue_category=defaults["issue_category"],
            resolution_steps=defaults["resolution_steps"],
            confidence_score=min(
                max(float(defaults["confidence_score"]), 0.0), 1.0
            ),
            escalation_flag=bool(defaults["escalation_flag"]),
            response_text=response_text,
            sources_used=sources,
        )

    def reset_conversation(self) -> None:
        """Clear conversation memory to start a fresh session."""
        self.memory.clear()
        logger.info("Conversation memory cleared")


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("This module provides the CustomerSupportAgent backend.")
    print("Run  'python app.py'  to start the unified Flask web interface.")

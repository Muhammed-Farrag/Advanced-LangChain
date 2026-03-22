"""
Advanced LangChain Applications — Flask Launcher
==================================================
League of Legends-themed Flask web interface combining:
  • Tab 1: Enterprise Customer Support System (chat-based)
  • Tab 2: Academic Research Assistant (report-based)

Run:
    python app.py

Author: Lab Work 4 — Advanced LangChain Applications
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional

from flask import Flask, render_template, request, jsonify

# Import backend classes from each module
from customer_support_system import CustomerSupportAgent
from research_assistant import ResearchAssistant, ReportConfig, SynthesisMethod

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("HextechApp")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Backend singletons (lazy-initialised)
# ---------------------------------------------------------------------------
support_agent: Optional[CustomerSupportAgent] = None
research_assistant: Optional[ResearchAssistant] = None
chat_history: list = []  # Simple in-memory chat history


def get_support_agent() -> CustomerSupportAgent:
    """Lazy-init the customer support agent."""
    global support_agent
    if support_agent is None:
        kb_dir = str(Path(__file__).resolve().parent / "knowledge_base")
        support_agent = CustomerSupportAgent(knowledge_base_dir=kb_dir)
        logger.info("Customer Support Agent initialised")
    return support_agent


def get_research_assistant(
    relevance: float = 0.2,
    method: str = "map_reduce",
    output_format: str = "markdown",
) -> ResearchAssistant:
    """Lazy-init (or re-init) the research assistant with given config."""
    global research_assistant
    config = ReportConfig(
        relevance_threshold=relevance,
        synthesis_method=(
            SynthesisMethod.MAP_REDUCE
            if method == "map_reduce"
            else SynthesisMethod.REFINE
        ),
        output_format=output_format,
    )
    research_assistant = ResearchAssistant(config=config)
    logger.info("Research Assistant initialised")
    return research_assistant


# ============================================================================
# Routes
# ============================================================================

@app.route("/")
def index():
    """Serve the main single-page application."""
    return render_template("index.html")


@app.route("/api/support/chat", methods=["POST"])
def support_chat():
    """Handle a customer support chat message."""
    global chat_history
    data = request.get_json(force=True)
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Empty message"}), 400

    try:
        agent = get_support_agent()
        response = agent.process_query(message)

        chat_history.append({"role": "user", "content": message})
        chat_history.append({
            "role": "assistant",
            "content": response.format_for_display(),
            "metadata": {
                "category": response.issue_category,
                "confidence": response.confidence_score,
                "escalation": response.escalation_flag,
                "steps": response.resolution_steps,
                "sources": response.sources_used,
            },
        })

        return jsonify({
            "response": response.format_for_display(),
            "metadata": {
                "category": response.issue_category,
                "confidence": response.confidence_score,
                "escalation": response.escalation_flag,
                "steps": response.resolution_steps,
                "sources": response.sources_used,
            },
            "history": chat_history,
        })

    except Exception as exc:
        logger.error("Support chat error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/api/support/reset", methods=["POST"])
def support_reset():
    """Reset the chat history and agent memory."""
    global chat_history, support_agent
    chat_history = []
    if support_agent is not None:
        support_agent.reset_conversation()
    return jsonify({"status": "ok", "message": "Conversation reset."})


@app.route("/api/research", methods=["POST"])
def research():
    """Run a research query and return the generated report."""
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    relevance = float(data.get("relevance", 0.2))
    method = data.get("method", "map_reduce")
    output_format = data.get("format", "markdown")

    if not query:
        return jsonify({"error": "Empty query"}), 400

    try:
        assistant = get_research_assistant(relevance, method, output_format)
        report = assistant.research(query)
        return jsonify({"report": report, "status": "complete"})

    except Exception as exc:
        logger.error("Research error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  ⚔️  HEXTECH COMMAND CENTER  ⚔️")
    print("  Advanced LangChain Applications")
    print("  http://localhost:7860")
    print("═" * 60 + "\n")

    app.run(host="0.0.0.0", port=7860, debug=True)

"""
API Routes for Provenance Knowledge Graph & Base-Paper Evaluation
"""
from typing import Any, Dict
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from app.services.kg_service import StartupKnowledgeGraph

router = APIRouter(prefix="/kg", tags=["Knowledge Graph & Benchmark"])


@router.post("/ingest-and-export", response_class=PlainTextResponse)
def ingest_and_export_turtle(report: Dict[str, Any]):
    """Converts a StartupSense validation report into a PROV-O RDF Turtle (.ttl) Knowledge Graph."""
    kg = StartupKnowledgeGraph()
    kg.ingest_report_dict(report)
    return kg.export_turtle()


@router.post("/benchmark")
def benchmark_report_vs_base_paper(report: Dict[str, Any]):
    """
    Evaluates a StartupSense report on the IEEE Access 2026 Base Paper metrics:
    F1 Score, Traceability Completeness, Hallucination Resistance, Accuracy, and Latency.
    """
    kg = StartupKnowledgeGraph()
    kg.ingest_report_dict(report)
    latency = float(report.get("latency_s", 0.0))
    return kg.evaluate_vs_base_paper(latency_s=latency)

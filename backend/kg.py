"""Lightweight in-memory knowledge graph, persisted to a JSON file.

Nodes: {id, type, label, properties}
Edges: {source, target, type}
Node types: Document, Equipment, Person
Edge types: MENTIONS_EQUIPMENT, MENTIONS_PERSON, REFERENCES_DOCUMENT
"""
import json
import os
import threading

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
KG_PATH = os.path.join(DATA_DIR, "kg.json")

_lock = threading.Lock()


class KnowledgeGraph:
    def __init__(self):
        self.nodes = {}  # id -> node dict
        self.edges = []  # list of edge dicts
        self._load()

    def _load(self):
        if os.path.exists(KG_PATH):
            with open(KG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.nodes = data.get("nodes", {})
            self.edges = data.get("edges", [])

    def save(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        with _lock:
            with open(KG_PATH, "w", encoding="utf-8") as f:
                json.dump({"nodes": self.nodes, "edges": self.edges}, f, indent=2)

    def upsert_node(self, node_id, node_type, label, properties=None):
        if node_id in self.nodes:
            self.nodes[node_id]["properties"].update(properties or {})
        else:
            self.nodes[node_id] = {
                "id": node_id,
                "type": node_type,
                "label": label,
                "properties": properties or {},
            }
        return self.nodes[node_id]

    def add_edge(self, source, target, edge_type):
        if source not in self.nodes or target not in self.nodes:
            return
        key = (source, target, edge_type)
        for e in self.edges:
            if (e["source"], e["target"], e["type"]) == key:
                return  # already exists
        self.edges.append({"source": source, "target": target, "type": edge_type})

    def remove_document(self, doc_id):
        """Remove a document node and any edges touching it (used on re-ingest)."""
        self.nodes.pop(doc_id, None)
        self.edges = [e for e in self.edges if doc_id not in (e["source"], e["target"])]

    def upsert_from_extraction(self, doc_id, filename, extraction):
        """extraction is the dict returned by ingest.extract_entities()."""
        self.upsert_node(
            doc_id,
            "Document",
            filename,
            properties={
                "doc_type": extraction.get("doc_type", "Unknown"),
                "summary": extraction.get("summary", ""),
                "dates": extraction.get("dates", []),
            },
        )

        for eq in extraction.get("equipment", []) or []:
            tag = (eq.get("tag") or "").strip()
            if not tag:
                continue
            eq_id = f"equipment:{tag}"
            self.upsert_node(
                eq_id,
                "Equipment",
                tag,
                properties={"description": eq.get("description", "")},
            )
            self.add_edge(doc_id, eq_id, "MENTIONS_EQUIPMENT")

        for person in extraction.get("personnel", []) or []:
            name = (person.get("name") or "").strip()
            if not name:
                continue
            person_id = f"person:{name}"
            self.upsert_node(
                person_id,
                "Person",
                name,
                properties={"role": person.get("role", "")},
            )
            self.add_edge(doc_id, person_id, "MENTIONS_PERSON")

        for ref in extraction.get("related_documents", []) or []:
            ref = ref.strip()
            if not ref:
                continue
            ref_id = f"docref:{ref}"
            # Only create a placeholder if we don't already have a real document
            # node matching this reference (matched loosely by label).
            existing = next(
                (n for n in self.nodes.values() if n["type"] == "Document" and ref.lower() in n["label"].lower()),
                None,
            )
            target_id = existing["id"] if existing else ref_id
            if not existing:
                self.upsert_node(ref_id, "Document", ref, properties={"placeholder": True})
            self.add_edge(doc_id, target_id, "REFERENCES_DOCUMENT")

        self.save()

    def to_dict(self):
        return {"nodes": list(self.nodes.values()), "edges": self.edges}


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = KnowledgeGraph()
    return _graph

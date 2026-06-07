# src/query_kg.py
import networkx as nx
from pathlib import Path

root = Path(__file__).resolve().parents[1]
gpath = root / "data" / "kg" / "medrag_kg.gexf"

G = nx.read_gexf(gpath)
print("Nodes:", G.number_of_nodes(), "Edges:", G.number_of_edges())

# Helper: find node by keyword
def find_nodes(keyword):
    keyword = keyword.lower()
    return [n for n in G.nodes() if keyword in n.lower()]

# --- Query 1: Symptoms for pneumonia ---
print("\nSymptoms for pneumonia:")
if "pneumonia" in G:
    print(list(G.successors("pneumonia"))[:20])
else:
    print("Disease 'pneumonia' not found.")

# --- Query 2: Diseases linked to 'fever' using keyword search ---
print("\nSearching for 'fever' node...")
fever_nodes = find_nodes("fever")

if not fever_nodes:
    print("❌ No symptom containing 'fever' found in KG.")
else:
    print("Found fever symptom node(s):")
    for node in fever_nodes:
        print(" -", node)
        print("   Diseases linked:", list(G.predecessors(node))[:20])

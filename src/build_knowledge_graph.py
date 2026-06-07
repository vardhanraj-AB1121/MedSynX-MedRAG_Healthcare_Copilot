import pandas as pd
import networkx as nx
from pathlib import Path
import ast

# Paths
root = Path(__file__).resolve().parents[1]
data_path = root / "data" / "processed" / "ddxplus_clean.csv"
out_dir = root / "data" / "kg"
out_dir.mkdir(parents=True, exist_ok=True)

print("📘 Loading cleaned dataset...")
df = pd.read_csv(data_path)

# Create KG graph
G = nx.DiGraph()

def add_node_if_missing(node, ntype):
    if not G.has_node(node):
        G.add_node(node, type=ntype)

print("🔧 Building Knowledge Graph...")

for idx, row in df.iterrows():

    disease = row["diagnosis"]
    symptoms = row["symptoms"]
    diff_diag = row["differential_diagnosis"]

    # Add disease node
    add_node_if_missing(disease, "disease")

    # Process symptoms (comma separated string)
    symptom_list = [s.strip() for s in symptoms.split(",") if s.strip()]
    for symptom in symptom_list:
        add_node_if_missing(symptom, "symptom")

        # Symptom -> Disease
        G.add_edge(symptom, disease, relation="has_symptom")
        # Disease -> Symptomhe
        G.add_edge(disease, symptom, relation="presents_with")

    # Process differential diagnosis (string of list)
    try:
        diff_list = ast.literal_eval(diff_diag)
    except:
        diff_list = []

    for dd in diff_list:
        if isinstance(dd, list) and len(dd) > 0:
            dd_name = dd[0]
            add_node_if_missing(dd_name, "differential_diagnosis")
            
            # Disease -> DifferentialDiagnosis
            G.add_edge(disease, dd_name, relation="differential_to")

print("💾 Saving KG...")

nx.write_graphml(G, out_dir / "medrag_kg.graphml")
nx.write_gexf(G, out_dir / "medrag_kg.gexf")
nx.write_edgelist(G, out_dir / "medrag_edges.csv", delimiter=",")

print(f"\n✅ KG Built Successfully!")
print(f"   Nodes: {G.number_of_nodes()}")
print(f"   Edges: {G.number_of_edges()}")
print("   Saved in data/kg/")

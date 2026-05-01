import pandas as pd

def load_graph(data_dir="data"):
    """Load nodes and compound-only edges into memory."""
    nodes = pd.read_csv(f"{data_dir}/nodes.tsv", sep="\t")
    edges = pd.read_csv(f"{data_dir}/compound_edges.tsv", sep="\t")
    return nodes, edges

def find_compound(nodes, name):
    """Find a compound node by name (case-insensitive)"""
    matches = nodes[
        (nodes["name"].str.lower() == name.lower()) &
        (nodes["kind"] == "Compound")
    ]
    return matches.iloc[0] if not matches.empty else None

def get_connected_genes(edges, compound_id):
    """Get all genes connected to a compound"""
    gene_edges = edges[
        (edges["source"] == compound_id) &
        (edges["metaedge"].isin(["CuG", "CdG", "CbG"]))
    ]
    return gene_edges["target"].tolist()

def get_connected_diseases(edges, compound_id):
    """Get all diseases a compound treats"""
    disease_edges = edges[
        (edges["source"] == compound_id) &
        (edges["metaedge"] == "CtD")
    ]
    return disease_edges["target"].tolist()

def get_node_names(nodes, id_list):
    """Convert a list of node IDs to human-readable names"""
    matched = nodes[nodes["id"].isin(id_list)]
    return matched["name"].tolist()

def analyze_compound(name, data_dir="data"):
    """Full analysis pipeline for a compound by name"""
    nodes, edges = load_graph(data_dir)
    
    compound = find_compound(nodes, name)
    if compound is None:
        return None
    
    # use full ID format e.g. Compound::DB00014
    compound_id = compound["id"]

    gene_ids = get_connected_genes(edges, compound_id)
    disease_ids = get_connected_diseases(edges, compound_id)
    
    gene_names = get_node_names(nodes, gene_ids)
    disease_names = get_node_names(nodes, disease_ids)

    return {
        "compound": name,
        "compound_id": compound_id,
        "gene_count": len(gene_ids),
        "disease_count": len(disease_ids),
        "genes": gene_names[:10],
        "diseases": disease_names
    }
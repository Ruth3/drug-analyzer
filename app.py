from flask import Flask, jsonify, request
from graph.traversal import analyze_compound, load_graph
from ml.predictor import predict_drug_potential, train_model
from ai.explainer import generate_explanation

app = Flask(__name__)

# load graph and train model once at startup
print("Loading graph...")
nodes, edges = load_graph()
print("Training model...")
model, feature_cols, df = train_model(edges, nodes)
print("Ready!")

@app.route("/")
def home():
    return jsonify({
        "status": "running",
        "description": "Drug-Gene Relationship Analyzer API",
        "endpoints": {
            "analyze": "/analyze?compound=Goserelin",
            "search": "/search?q=gos"
        }
    })

@app.route("/analyze")
def analyze():
    name = request.args.get("compound")
    
    if not name:
        return jsonify({"error": "Please provide a compound name e.g. /analyze?compound=Goserelin"}), 400

    compound_data = analyze_compound(name)
    if compound_data is None:
        return jsonify({"error": f"Compound '{name}' not found in knowledge graph"}), 404

    prediction = predict_drug_potential(compound_data["compound_id"], df, model, feature_cols)
    explanation = generate_explanation(compound_data, prediction)

    return jsonify({
        "compound": compound_data["compound"],
        "graph_analysis": {
            "gene_count": compound_data["gene_count"],
            "disease_count": compound_data["disease_count"],
            "genes": compound_data["genes"],
            "diseases": compound_data["diseases"]
        },
        "ml_prediction": prediction,
        "ai_explanation": explanation
    })

@app.route("/search")
def search():
    query = request.args.get("q", "")
    if not query:
        return jsonify({"error": "Please provide a search query"}), 400

    matches = nodes[
        (nodes["name"].str.lower().str.contains(query.lower())) &
        (nodes["kind"] == "Compound")
    ]["name"].tolist()

    return jsonify({
        "query": query,
        "results": matches[:20]
    })

@app.route("/debug")
def debug():
    sample = nodes[nodes["kind"] == "Compound"].head(3)
    return jsonify(sample.to_dict(orient="records"))

if __name__ == "__main__":
    app.run(debug=True, port=8080)
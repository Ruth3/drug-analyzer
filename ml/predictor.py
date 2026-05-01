import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_feature_matrix(edges, node_ids):
    """Build a feature matrix for all compounds in the graph"""
    records = []
    for compound_id in node_ids:
        upregulates = len(edges[(edges["source"] == compound_id) & (edges["metaedge"] == "CuG")])
        downregulates = len(edges[(edges["source"] == compound_id) & (edges["metaedge"] == "CdG")])
        binds = len(edges[(edges["source"] == compound_id) & (edges["metaedge"] == "CbG")])
        treats = len(edges[(edges["source"] == compound_id) & (edges["metaedge"] == "CtD")])
        total_genes = upregulates + downregulates + binds
        records.append({
            "compound_id": compound_id,
            "binds_genes": binds,
            "upregulates_genes": upregulates,
            "downregulates_genes": downregulates,
            "total_genes": total_genes,
            "treats_diseases": treats
        })
    return pd.DataFrame(records)


def train_model(edges, nodes):
    """Train logistic regression on all compounds in the graph
    Label = 1 if compound treats at least one disease, 0 otherwise
    Uses known drug-disease relationships as ground truth
    """
    compound_ids = nodes[nodes["kind"] == "Compound"]["id"].tolist()
    df = build_feature_matrix(edges, compound_ids)

    # label compounds that treat any disease as pharmacologically active
    df["label"] = (df["treats_diseases"] > 0).astype(int)

    feature_cols = ["binds_genes", "upregulates_genes", "downregulates_genes", "total_genes"]
    X = df[feature_cols].values
    y = df["label"].values

    # scale features then apply logistic regression
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000))
    ])
    model.fit(X, y)

    return model, feature_cols, df


def predict_drug_potential(compound_id, df, model, feature_cols):
    """Use pre-trained logistic regression to score a compound from 0-100"""
    if compound_id is None:
        return {"score": 0, "features": {}, "label": "Unknown"}

    compound_row = df[df["compound_id"] == compound_id]

    if compound_row.empty:
        X = np.array([[0] * len(feature_cols)])
        features = {col: 0 for col in feature_cols}
        treats = 0
    else:
        features = compound_row.iloc[0].to_dict()
        X = compound_row[feature_cols].values
        treats = int(features.get("treats_diseases", 0))

    # get probability of being pharmacologically active
    prob = model.predict_proba(X)[0][1]
    score = round(prob * 100)

    return {
        "score": score,
        "features": {
            "binds_genes": int(features.get("binds_genes", 0)),
            "upregulates_genes": int(features.get("upregulates_genes", 0)),
            "downregulates_genes": int(features.get("downregulates_genes", 0)),
            "total_genes": int(features.get("total_genes", 0)),
            "treats_diseases": treats
        },
        "label": get_score_label(score)
    }


def get_score_label(score):
    if score >= 75:
        return "High Potential"
    elif score >= 40:
        return "Moderate Potential"
    else:
        return "Low Potential"
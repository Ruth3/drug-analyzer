# Drug-Gene Relationship Analyzer

A Flask REST API that analyzes drug compounds using the Hetionet biomedical
knowledge graph. Given a compound name, it finds connected genes and diseases,
predicts its drug potential using logistic regression, and uses Google Gemini
AI to generate a plain-English biological explanation of the results.

I built this to explore how graph traversal and machine learning can be applied
to real biomedical data — specifically to understand how drugs interact with
genes and what diseases they might treat. The idea was inspired by research
showing that a drug's position in a biological knowledge graph can predict its
therapeutic potential.

## Background

This project is built on Hetionet v1.0, an open biomedical knowledge graph
developed by Himmelstein et al. (2017). Hetionet integrates data from 29 public
biological databases including DrugBank, OMIM, UniProt, and the Gene Ontology
database into a single graph with:

- 47,031 nodes across 11 biological entity types (compounds, genes, diseases, etc)
- 2,250,197 edges across 24 relationship types

The key insight from the Himmelstein et al. paper is that the way a compound
connects to genes and diseases in this graph can be used to predict whether
that compound is likely to treat a disease. This project operationalizes that
idea as a REST API.

The edge types this project uses are:
- `CbG` — Compound binds Gene
- `CuG` — Compound upregulates Gene
- `CdG` — Compound downregulates Gene
- `CtD` — Compound treats Disease

## How it works

1. Loads Hetionet's compound edges into memory at startup
2. For a given compound name, traverses the graph to find all connected
   genes and diseases
3. Runs a logistic regression model trained on all compounds in Hetionet
   to predict drug potential as a probability score from 0 to 100
4. Sends the results to Google Gemini AI to generate a plain-English
   biological summary

## ML Model

The scoring uses a logistic regression classifier trained on all compounds
in Hetionet. The label is 1 if a compound treats at least one disease
(pharmacologically active), 0 otherwise. Features are four interaction
counts: binds, upregulates, downregulates, and total genes connected.
The model outputs a probability which is scaled to 0-100 as the final
drug potential score.

This approach is inspired by Guney et al. (2016), which showed that a
compound's network connectivity to disease-associated genes is a strong
predictor of therapeutic efficacy.

## Tech Stack
- Python, Flask, Pandas, scikit-learn
- Hetionet v1.0 knowledge graph
- Google Gemini AI API

## Setup

1. Clone the repo
2. Create a virtual environment:
```bash
   python3 -m venv venv && source venv/bin/activate
```
3. Install dependencies:
```bash
   pip3 install -r requirements.txt
```
4. Create a `.env` file with your Gemini API key

5. Download Hetionet data files into the `data/` folder from
   [github.com/hetio/hetionet](https://github.com/hetio/hetionet)
   - `hetionet-v1.0-nodes.tsv`
   - `hetionet-v1.0-edges.sif.gz` (decompress and save as edges.tsv)

## Running the app
```bash
python3 app.py
```
Server runs at `http://localhost:8080`

## Example Response
```json
{
  "compound": "Metformin",
  "graph_analysis": {
    "gene_count": 86,
    "genes": ["TXNDC9", "CPSF4", "TOMM34", "..."],
    "disease_count": 3,
    "diseases": [
      "polycystic ovary syndrome",
      "metabolic syndrome X",
      "type 2 diabetes mellitus"
    ]
  },
  "ml_prediction": {
    "score": 78,
    "label": "High Potential",
    "features": {
      "binds_genes": 56,
      "upregulates_genes": 8,
      "downregulates_genes": 22,
      "total_genes": 86,
      "treats_diseases": 3
    }
  },
  "ai_explanation": "Metformin is a compound with widespread biological
  influence, interacting with 86 genes..."
}
```

## References

- Himmelstein, D. et al. (2017). Systematic integration of biomedical
  knowledge prioritizes drugs for repurposing. *eLife*.
  https://elifesciences.org/articles/26726

- Wishart, D. et al. (2006). DrugBank: a comprehensive resource for in silico
  drug discovery and exploration. *Nucleic Acids Research*.
  https://academic.oup.com/nar/article/34/suppl_1/D668/1132926

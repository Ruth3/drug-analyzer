from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

def generate_explanation(compound_data, prediction):
    """Send compound analysis to Gemini and get a plain-English explanation."""

    prompt = f"""You are a biomedical AI assistant. A user has looked up a drug compound in a knowledge graph.
Here is the data:

Compound: {compound_data['compound']}
Connected Genes: {', '.join(compound_data['genes'][:5]) if compound_data['genes'] else 'None found'}
Total Gene Connections: {compound_data['gene_count']}
Known Diseases Treated: {', '.join(compound_data['diseases'][:5]) if compound_data['diseases'] else 'None found'}
Total Diseases: {compound_data['disease_count']}
Drug Potential Score: {prediction['score']}/100 ({prediction['label']})
Gene Interaction Breakdown:
  - Binds to genes: {prediction['features']['binds_genes']}
  - Upregulates genes: {prediction['features']['upregulates_genes']}
  - Downregulates genes: {prediction['features']['downregulates_genes']}

Please provide:
1. A plain-English summary of what this compound does biologically
2. Why it has this drug potential score
3. Any interesting patterns in its gene interactions
4. What diseases it might be useful for based on this data

Keep it concise, 3-4 short paragraphs, friendly and accessible to a non-expert."""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text
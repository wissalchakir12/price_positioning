import os
from textwrap import dedent
from typing import Iterator
from dotenv import load_dotenv
from agno.workflow import Workflow
from agno.agent import Agent
from agno.models.mistral import MistralChat
from agno.utils.pprint import pprint_run_response
from exa_py import Exa

load_dotenv()

# --- Clés API ---
exa_api_key = os.environ.get("EXA_API_KEY")
mistral_api_key = os.environ.get("MISTRAL_API_KEY", "H0z6BJIykjTk1ct4a2uJZmJjGRk0bvsa")

exa = Exa(api_key=exa_api_key)

# --- Fonction de recherche produit simplifiée ---
def exa_search(search_term: str):
    response = exa.search_and_contents(search_term, text=True, num_results=3)
    simplified_results = []
    for r in response.results:
        # On affiche seulement le titre et un extrait du texte (200 caractères)
        simplified_results.append(f"**{r.title}**\n{r.text[:200]}...")
    return "\n\n".join(simplified_results)


# --- Workflow d'analyse prix & positionnement ---
class ProductPriceAndPositioning(Workflow):
    pricing_and_positioning_strategist: Agent = Agent(
        name="Pricing Strategist",
        model=MistralChat(id="mistral-small-latest", api_key=mistral_api_key),
        instructions=dedent("""
        You are a pricing and product strategy expert.

        You will receive structured market research data about 3 competitor products, including for each:  
        - Competitor name  
        - Short product description  

        Your tasks:

        1. Analyze the competitor prices and product positioning (budget, midrange, premium).  
        2. Suggest a recommended price range for your product:
            - Classify it as Budget (< $30), Midrange ($30–$50), or Premium (> $50).  
            - Justify why this price range is appropriate, referencing competitors.  
        3. Provide 2–3 tactical recommendations to improve your product and stand out.
        """),
        expected_output=dedent("""
        Return your output exactly in this markdown format:

        ## 💰 Recommended Price Range
        **Range**: `$XX – $YY`  
        **Tier**: _Budget / Midrange / Premium_

        ## 🏷️ Key Competitors
        - **[Competitor Name]**: _Short description..._

        ## 🎯 Tactical Recommendations
        - **[Recommendation 1]**: _Description_
        - **[Recommendation 2]**: _Description_
        """),
        markdown=True,
    )

    def run(self, product_details: str):
        research_response = exa_search(product_details)
        print("\n--- FULL RESEARCH ---\n")
        print(research_response)
        print("\n--------------------\n")
        return self.pricing_and_positioning_strategist.run(research_response, stream=True)


# --- Lancement du script ---
if __name__ == "__main__":
    from rich.prompt import Prompt

    product = Prompt.ask("Enter your product details")
    if product:
        workflow = ProductPriceAndPositioning()
        response = workflow.run(product_details=product)
        pprint_run_response(response, markdown=True)

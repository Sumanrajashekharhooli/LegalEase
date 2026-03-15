import os
import time
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)

# Configure Gemini API using key from .env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")

genai.configure(api_key=GEMINI_API_KEY)

# Using gemini-2.5-flash as it is supported by your API key
model = genai.GenerativeModel("gemini-2.5-flash")


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    """Generate a legal document using the Gemini API."""
    try:
        data = request.get_json()

        document_type = data.get("document_type", "").strip()
        party_names   = data.get("party_names",   "").strip()
        dates         = data.get("dates",         "").strip()
        terms         = data.get("terms",         "").strip()

        if not document_type or not party_names:
            return jsonify({
                "success": False,
                "error": "Document type and party names are required fields."
            }), 400

        prompt = f"""
You are a professional legal document drafting assistant. Generate a complete, formal,
and well-structured legal document based on the following details:

Document Type: {document_type}
Parties Involved: {party_names}
Key Dates: {dates if dates else "Not specified"}
Terms and Conditions: {terms if terms else "Standard terms apply"}

Requirements for the document:
1. Use professional legal language and formatting
2. Include all standard clauses appropriate for this document type
3. Clearly identify all parties with their roles
4. Include signature blocks at the end
5. Add appropriate headers and numbered sections
6. Include a brief recitals/preamble section
7. Add a governing law clause
8. Make it comprehensive yet clear

Generate the complete legal document now:
"""

        generated_text = call_gemini_with_retry(prompt)

        return jsonify({
            "success": True,
            "document": generated_text,
            "document_type": document_type
        })

    except QuotaExceededError:
        return jsonify({
            "success": False,
            "error": (
                "API quota exceeded. Your free-tier limit has been reached. "
                "Please wait 1-2 minutes and try again. "
                "Free tier allows 15 requests/minute and 1,500 requests/day. "
                "Visit https://ai.google.dev/gemini-api/docs/rate-limits for details."
            )
        }), 429

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"An error occurred: {str(e)}"
        }), 500


# ── helpers ───────────────────────────────────────────────────────────────────

class QuotaExceededError(Exception):
    pass


def call_gemini_with_retry(prompt: str, retries: int = 2, wait: int = 10) -> str:
    """Call Gemini with one automatic retry on transient quota/rate errors."""
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            err = str(e)
            is_quota = "429" in err or "quota" in err.lower() or "resource_exhausted" in err.lower()
            if is_quota and attempt < retries - 1:
                time.sleep(wait)
                continue
            elif is_quota:
                raise QuotaExceededError(err)
            else:
                raise
    raise QuotaExceededError("Quota exceeded after retries.")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=5000)
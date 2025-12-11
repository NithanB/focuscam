import sqlite3
import os

# Try to import google.generativeai, fall back to rule-based if not available
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠️ google-generativeai not installed. AI classification disabled, using rule-based fallback.")

# ==============================================================================
# GEMINI CONFIGURATION (GOOGLE)
# ==============================================================================
# API Key - Consider moving to environment variable for production
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "AIzaSyBGkZyoqnNqo8eIv-q-B95UW75pIyT19q")

# Cache Path Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_CACHE_PATH = os.path.join(BASE_DIR, "ai_cache.db")


def init_cache():
    """Creates the AI memory database."""
    conn = sqlite3.connect(DB_CACHE_PATH)
    c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS cache (text TEXT PRIMARY KEY, category TEXT)')
    conn.commit()
    conn.close()


def ask_gemini_flash(text):
    """Queries Gemini 1.5 Flash (Free Tier available)."""
    if not GEMINI_AVAILABLE:
        return "Neutral"
    
    try:
        if "YOUR_GOOGLE" in GOOGLE_API_KEY:
            print("⚠️ ERROR: Google API Key not configured in ai_classifier.py")
            return "Neutral"

        # Configure Key
        genai.configure(api_key=GOOGLE_API_KEY)

        # Select the fastest and cheapest model
        model = genai.GenerativeModel('gemini-1.5-flash')

        # English Prompt
        prompt = f"""
        You are a productivity classifier.
        Analyze this site/window: "{text}"
        Respond ONLY with one of these words: 'Productive', 'Distraction', or 'Neutral'.
        Context: Software Developer working.
        No explanations, just the word.
        """

        response = model.generate_content(prompt)

        # Cleanup response
        clean_response = response.text.replace("*", "").strip()
        return clean_response

    except Exception as e:
        print(f"❌ Error in Google Gemini: {e}")
        return "Neutral"


def classify(app_name, window_title):
    """Main Logic: Cache -> Gemini -> Save"""
    full_text = f"{app_name} - {window_title}".strip().lower()

    if len(full_text) < 3: return "Neutral"

    # 1. Check Cache (Free & Instant)
    conn = sqlite3.connect(DB_CACHE_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT category FROM cache WHERE text = ?", (full_text,))
    result = cursor.fetchone()

    if result:
        conn.close()
        return result[0]

    # 2. Ask Gemini
    print(f"✨ GEMINI Analyzing new site: {full_text[:40]}...")
    category = ask_gemini_flash(full_text)

    # Simple validation
    cat_lower = category.lower()
    if "productive" in cat_lower:
        category = "Productive"
    elif "distraction" in cat_lower:
        category = "Distraction"
    else:
        category = "Neutral"

    # 3. Save to Cache
    cursor.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (full_text, category))
    conn.commit()
    conn.close()

    return category


# Initialize on import
init_cache()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re
import io
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional file parsers (graceful fallback if missing)
try:
    import PyPDF2
    HAS_PDF = True
except Exception:
    HAS_PDF = False

try:
    import docx
    HAS_DOCX = True
except Exception:
    HAS_DOCX = False

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="NexusAI — Resume Analyzer & Study Guide",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ====================== CSS ======================
st.markdown(
    """
    <style>
    .stApp { background-color: #ffffff; color: #000000; }
    .block-container { background-color: #ffffff; color: #000000; padding: 2rem 1rem; }
    h1, h2, h3, h4, h5, h6 { color: #000000 !important; font-weight: 700; }
    p, span, div, label, .stMarkdown, .stCaption { color: #000000 !important; }
    .stMetric label, .stMetricValue, .stMetricDelta { color: #000000 !important; }

    .banner {
        background-color: #ffffff;
        border: 2px solid #cbd5e1;
        border-left: 8px solid #2563eb;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 2rem;
    }
    .banner h1 { color: #000000 !important; margin: 0; font-size: 2rem; }
    .banner p { color: #000000 !important; margin: 0.4rem 0 0 0; font-size: 1rem; }

    .kpi-card {
        background-color: #ffffff;
        border: 2px solid #cbd5e1;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
        height: 120px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .kpi-val { font-size: 1.5rem; font-weight: 800; color: #000000; }
    .kpi-lab { font-size: 0.9rem; color: #000000; margin-top: 0.25rem; font-weight: 700; }

    .section-title {
        background-color: #2563eb;
        color: #ffffff !important;
        font-size: 1.2rem;
        font-weight: 700;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        margin-top: 2rem;
        margin-bottom: 1rem;
        display: inline-block;
    }

    .stButton>button {
        background-color: #f8fafc;
        color: #000000 !important;
        border: 2px solid #94a3b8;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 700;
    }
    .stButton>button:hover {
        background-color: #e2e8f0;
        color: #000000 !important;
        border-color: #64748b;
    }

    .stDataFrame, .stDataEditor {
        background-color: #ffffff !important;
        border: 2px solid #cbd5e1 !important;
        border-radius: 6px !important;
    }
    .stDataEditor [data-baseweb="cell"] {
        background-color: #ffffff !important;
        color: #000000 !important;
        border-bottom: 1px solid #cbd5e1 !important;
    }
    .stDataEditor [data-baseweb="header"] {
        background-color: #f1f5f9 !important;
        color: #000000 !important;
        font-weight: 700 !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 2px solid #cbd5e1;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #000000 !important;
    }

    .footer {
        background-color: #ffffff;
        border-top: 2px solid #cbd5e1;
        color: #000000;
        padding: 1rem;
        text-align: center;
        margin-top: 2rem;
        font-weight: 600;
    }

    .stSuccess, .stInfo, .stWarning, .stError {
        color: #000000 !important;
    }

    .credit-badge {
        background: #fee2e2;
        border: 1px solid #fca5a5;
        color: #991b1b;
        padding: 0.4rem 0.8rem;
        border-radius: 6px;
        font-weight: 700;
        display: inline-block;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ====================== HEADER ======================
st.markdown(
    """
    <div class="banner">
        <h1>🧠 NexusAI — Resume Analyzer & Study Guide</h1>
        <p>AI-powered career tools with vector search, ATS scoring, and usage-based rate limiting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ====================== SESSION STATE ======================
if "credits" not in st.session_state:
    st.session_state.credits = 10
if "history" not in st.session_state:
    st.session_state.history = []
if "premium" not in st.session_state:
    st.session_state.premium = False
if "study_answers" not in st.session_state:
    st.session_state.study_answers = {}
if "study_submitted" not in st.session_state:
    st.session_state.study_submitted = False

def consume_credit(cost=1):
    if st.session_state.premium:
        return True
    if st.session_state.credits >= cost:
        st.session_state.credits -= cost
        return True
    return False

# ====================== SAFE SECRET ACCESS ======================
def get_secret(key):
    try:
        return st.secrets.get(key)
    except Exception:
        return None

# ====================== UTILITY FUNCTIONS ======================
def extract_text_from_file(uploaded_file):
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".pdf") and HAS_PDF:
            import PyPDF2
            reader = PyPDF2.PdfReader(uploaded_file)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        elif name.endswith(".docx") and HAS_DOCX:
            import docx
            d = docx.Document(uploaded_file)
            return "\n".join(p.text for p in d.paragraphs)
        elif name.endswith(".txt") or name.endswith(".md"):
            return uploaded_file.read().decode("utf-8", errors="ignore")
        else:
            return uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        st.warning(f"Could not parse file: {e}")
        return ""

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_keywords(text, top_n=15):
    if not text or len(text.split()) < 5:
        return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50)
    try:
        tfidf = vec.fit_transform([text])
        scores = zip(vec.get_feature_names_out(), tfidf.toarray()[0])
        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [kw for kw, score in ranked if score > 0][:top_n]
    except Exception:
        return []

def calculate_ats_score(resume_text, jd_text):
    if not resume_text or not jd_text:
        return 0, [], []
    resume_kw = set(k.lower() for k in extract_keywords(resume_text, 50))
    jd_kw = set(k.lower() for k in extract_keywords(jd_text, 50))
    if not jd_kw:
        return 0, [], []
    overlap = resume_kw & jd_kw
    missing = jd_kw - resume_kw
    match_pct = len(overlap) / len(jd_kw) * 100

    score = min(100, int(match_pct * 0.6))
    if 300 <= len(resume_text.split()) <= 800:
        score += 10
    if re.search(r"[\w\.-]+@[\w\.-]+", resume_text):
        score += 10
    verbs = ["led", "managed", "created", "developed", "increased", "reduced", "built", "designed"]
    if any(v in resume_text.lower() for v in verbs):
        score += 10
    return min(100, score), sorted(list(missing))[:10], sorted(list(overlap))[:10]

class VectorSearchEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None
        self.docs = []

    def fit(self, documents):
        self.docs = [clean_text(d) for d in documents if d.strip()]
        if not self.docs:
            self.matrix = None
            return
        self.matrix = self.vectorizer.fit_transform(self.docs)

    def search(self, query, top_k=3):
        if self.matrix is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([clean_text(query)])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.docs[i], round(float(sims[i]), 3)) for i in top_idx if sims[i] > 0]

# ====================== OPTIONAL LLM ======================
def call_llm(prompt):
    key = get_secret("GEMINI_API_KEY") or get_secret("OPENAI_API_KEY")
    if key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            resp = model.generate_content(prompt)
            return resp.text
        except Exception:
            pass
    return None

# ====================== SIDEBAR ======================
st.sidebar.title("🔧 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Resume Analyzer", "Study Guide Generator", "Document Q&A (Vector Search)", "Usage & Rate Limit"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Plan:** " + ("💎 Premium" if st.session_state.premium else "🆓 Free Tier"))
st.sidebar.markdown(f'<div class="credit-badge">Credits Remaining: {st.session_state.credits}</div>', unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown("**Built by:** Nitish Kumar")
st.sidebar.markdown("**Email:** heyitsnitish001@gmail.com")

# ====================== KPIs ======================
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="kpi-card"><div class="kpi-val">{len(st.session_state.history)}</div><div class="kpi-lab">Analyses This Session</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="kpi-card"><div class="kpi-val">{st.session_state.credits}</div><div class="kpi-lab">Credits Left</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="kpi-card"><div class="kpi-val">{"∞" if st.session_state.premium else 10}</div><div class="kpi-lab">Monthly Limit</div></div>', unsafe_allow_html=True)

# ====================== PAGES ======================
if page == "Dashboard":
    st.markdown('<div class="section-title">📊 NexusAI Overview</div>', unsafe_allow_html=True)
    st.info("Welcome to NexusAI. Choose a tool from the sidebar to analyze resumes, generate study guides, or query your documents using vector search.")

    if st.session_state.history:
        st.markdown("### 🕒 Recent Activity")
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.write("No activity yet. Start with the Resume Analyzer or Study Guide Generator.")

elif page == "Resume Analyzer":
    st.markdown('<div class="section-title">📄 AI Resume Analyzer</div>', unsafe_allow_html=True)
    st.info("Paste your resume and a job description to get an ATS compatibility score, keyword gaps, and suggestions.")

    col1, col2 = st.columns(2)
    with col1:
        resume_file = st.file_uploader("Upload Resume (PDF/TXT/DOCX)", type=["pdf", "txt", "docx", "md"])
        resume_text = st.text_area("Or paste resume text here", height=250, placeholder="Paste your resume content...")
        if resume_file:
            resume_text = extract_text_from_file(resume_file)
    with col2:
        jd_file = st.file_uploader("Upload Job Description (PDF/TXT)", type=["pdf", "txt", "docx", "md"])
        jd_text = st.text_area("Or paste job description here", height=250, placeholder="Paste the job description...")
        if jd_file:
            jd_text = extract_text_from_file(jd_file)

    if st.button("🔍 Analyze Resume", use_container_width=True):
        if not consume_credit():
            st.error("❌ Out of credits. Upgrade to Premium in the Usage page.")
        elif not resume_text or not jd_text:
            st.warning("Please provide both resume and job description.")
        else:
            score, missing, matched = calculate_ats_score(resume_text, jd_text)
            st.session_state.history.append({
                "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Tool": "Resume Analyzer",
                "Score": score,
                "Details": f"Matched {len(matched)} keywords"
            })

            st.markdown("### 📈 ATS Score")
            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-val">{score}/100</div><div class="kpi-lab">ATS Score</div></div>', unsafe_allow_html=True)
            with k2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-val">{len(missing)}</div><div class="kpi-lab">Missing Keywords</div></div>', unsafe_allow_html=True)
            with k3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-val">{len(matched)}</div><div class="kpi-lab">Matched Keywords</div></div>', unsafe_allow_html=True)

            st.markdown("### ❌ Missing Keywords (Add These)")
            if missing:
                st.write(", ".join(missing))
            else:
                st.success("✅ No major keyword gaps detected.")

            st.markdown("### ✅ Matched Keywords")
            if matched:
                st.write(", ".join(matched))

            st.markdown("### 💡 Suggestions")
            suggestions = []
            if score < 50:
                suggestions.append("Your resume has low keyword overlap with this job description. Tailor it more closely.")
            if len(resume_text.split()) < 300:
                suggestions.append("Resume is too short. Add more project details and metrics.")
            if not re.search(r"[\w\.-]+@[\w\.-]+", resume_text):
                suggestions.append("Add a professional email address.")
            if not any(v in resume_text.lower() for v in ["led", "managed", "created", "developed"]):
                suggestions.append("Use stronger action verbs like Led, Built, Designed, Increased.")
            if not suggestions:
                suggestions.append("Great alignment! Consider quantifying achievements with numbers (%, $, time saved).")
            for s in suggestions:
                st.write(f"• {s}")

elif page == "Study Guide Generator":
    st.markdown('<div class="section-title">📚 Study Guide Generator</div>', unsafe_allow_html=True)
    st.info("Enter any topic and get a structured study guide with varied question types and editable answer fields.")

    topic = st.text_input("Topic", placeholder="e.g. Machine Learning, World War II, Organic Chemistry")
    depth = st.selectbox("Depth", ["Beginner", "Intermediate", "Advanced"])
    col1, col2 = st.columns([3, 1])
    with col1:
        generate_btn = st.button("🎓 Generate Study Guide", use_container_width=True)
    with col2:
        show_answers = st.checkbox("Show Sample Answers", value=False)

    # Reset submitted state when a new guide is generated
    if generate_btn:
        st.session_state.study_submitted = False
        st.session_state.study_answers = {}

        if not consume_credit():
            st.error("❌ Out of credits.")
        elif not topic:
            st.warning("Please enter a topic.")
        else:
            ai_output = call_llm(f"Create a {depth} level study guide for: {topic}. Include outline, key concepts, and 5 varied quiz questions with answers.")

            if ai_output:
                st.markdown("### 🤖 AI-Generated Guide")
                st.write(ai_output)
            else:
                # ✅ Offline fallback with varied questions + editable answers
                st.markdown("### 📋 Generated Study Guide (Offline Mode)")
                st.write(f"**Topic:** {topic}")
                st.write(f"**Level:** {depth}")

                st.markdown("**Suggested Outline:**")
                outline_items = [
                    f"1. Introduction to {topic} & Core Definition",
                    f"2. Historical Evolution of {topic}",
                    f"3. Fundamental Principles & Key Concepts",
                    f"4. Real-World Applications of {topic}",
                    f"5. Advanced Techniques in {topic}",
                    f"6. Common Challenges & Solutions",
                    f"7. Summary & Further Learning Path"
                ]
                for item in outline_items:
                    st.write(item)

                st.markdown("**Key Concepts to Master:**")
                concepts = [
                    f"Basic terminology of {topic}",
                    f"Core theories behind {topic}",
                    f"How {topic} is applied in industry",
                    f"Tools and technologies related to {topic}",
                    f"Best practices in {topic}"
                ]
                for c in concepts:
                    st.write(f"• {c}")

                st.markdown("**📝 Quiz (Edit your answers below):**")
                questions = [
                    (f"Define {topic} in your own words. What is its primary purpose?", f"{topic} is primarily used for solving problems in..."),
                    (f"Explain two key concepts of {topic} and how they relate to each other.", f"In {topic}, concept A and concept B are related because..."),
                    (f"Describe a real-world example where {topic} is applied successfully.", f"A notable application of {topic} is seen in..."),
                    (f"What are the main challenges or limitations of {topic}?", f"Key challenges in {topic} include..."),
                    (f"If you were to teach {topic} to a beginner, what would you emphasize first?", f"I would start by explaining the basics of {topic}...")
                ]

                for i, (q, sample) in enumerate(questions, 1):
                    st.markdown(f"**Q{i}.** {q}")
                    user_answer = st.text_area(
                        "Your Answer",
                        value=st.session_state.study_answers.get(f"study_q_{i}", ""),
                        height=100,
                        key=f"study_q_{i}",
                        placeholder="Type your answer here..."
                    )
                    st.session_state.study_answers[f"study_q_{i}"] = user_answer

                    if show_answers:
                        st.info(f"💡 Sample Answer: {sample}")
                    st.markdown("---")

                # ✅ SUBMIT BUTTON ADDED HERE
                st.markdown("### ✅ Submit Your Answers")
                submit_col1, submit_col2 = st.columns([1, 3])
                with submit_col1:
                    submit_btn = st.button("📤 Submit Answers", use_container_width=True, type="primary")
                with submit_col2:
                    if st.session_state.study_submitted:
                        st.success("✅ Answers submitted successfully!")

                if submit_btn:
                    # Collect all answers
                    all_answers = {}
                    for i in range(1, 6):
                        all_answers[f"Q{i}"] = st.session_state.study_answers.get(f"study_q_{i}", "")
                    
                    # Save to session
                    st.session_state.study_answers = all_answers
                    st.session_state.study_submitted = True
                    
                    # Record in history
                    st.session_state.history.append({
                        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Tool": "Study Guide Generator",
                        "Score": "Submitted",
                        "Details": f"{topic} ({depth})"
                    })
                    
                    st.rerun()

elif page == "Document Q&A (Vector Search)":
    st.markdown('<div class="section-title">🔍 Document Q&A with Vector Search</div>', unsafe_allow_html=True)
    st.info("Upload multiple documents. The app builds a TF-IDF vector index and answers questions from your content.")

    files = st.file_uploader("Upload Documents (PDF/TXT/DOCX)", type=["pdf", "txt", "docx", "md"], accept_multiple_files=True)

    if files:
        docs = []
        for f in files:
            txt = extract_text_from_file(f)
            if txt.strip():
                docs.append(txt)

        if docs:
            engine = VectorSearchEngine()
            engine.fit(docs)
            st.success(f"✅ Indexed {len(docs)} document(s) using TF-IDF vector search.")

            query = st.text_input("Ask a question about your documents", placeholder="What does the document say about X?")
            if st.button("🔎 Search", use_container_width=True):
                if not consume_credit():
                    st.error("❌ Out of credits.")
                elif not query:
                    st.warning("Please enter a question.")
                else:
                    results = engine.search(query, top_k=3)
                    st.markdown("### 📄 Top Relevant Passages")
                    if results:
                        for i, (doc, score) in enumerate(results, 1):
                            st.markdown(f"**Result {i}** (Relevance: {score})")
                            st.write(doc[:800] + ("..." if len(doc) > 800 else ""))
                            st.markdown("---")
                    else:
                        st.warning("No relevant passages found. Try rephrasing your question.")
        else:
            st.warning("No readable text found in uploaded files.")

elif page == "Usage & Rate Limit":
    st.markdown('<div class="section-title">💳 Usage & Rate Limit</div>', unsafe_allow_html=True)
    st.info("Free tier: 10 credits per session. Each analysis costs 1 credit. Upgrade to Premium for unlimited access.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">{st.session_state.credits}</div><div class="kpi-lab">Credits Remaining</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">{"∞" if st.session_state.premium else 10}</div><div class="kpi-lab">Monthly Limit</div></div>', unsafe_allow_html=True)

    if not st.session_state.premium:
        if st.button("⬆️ Upgrade to Premium (Simulation)", use_container_width=True):
            st.session_state.premium = True
            st.session_state.credits = 999999
            st.success("💎 Premium activated! Unlimited access unlocked.")
    else:
        st.success("💎 You are on Premium plan. Unlimited credits active.")

    st.markdown("### 📜 Usage History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.write("No usage recorded yet.")

# ====================== FOOTER ======================
st.markdown(
    """
    <div class="footer">
        NexusAI — Resume Analyzer & Study Guide · Built with Streamlit & Scikit-Learn · Portfolio Project
    </div>
    """,
    unsafe_allow_html=True,
)
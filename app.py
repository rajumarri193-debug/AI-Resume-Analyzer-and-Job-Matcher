
# ============================================================
# PROJECT: AI RESUME ANALYZER AND JOB MATCHER
# TECHNOLOGIES:
# Python, NLP, Sentence Transformers, Gemini API, Streamlit
# ============================================================


# -------------------- 1. IMPORT LIBRARIES --------------------

import streamlit as st
import pymupdf
import re
import os
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from google import genai
from dotenv import load_dotenv


# -------------------- 2. LOAD ENVIRONMENT VARIABLES --------------------

# Load API key and model name from the local .env file
load_dotenv()

# First, get API key from local environment
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# If not available locally, get it from Streamlit Cloud Secrets
if not GEMINI_API_KEY:
    try:
        GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        GEMINI_API_KEY = None

# Load Gemini model name
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

# Check API key availability
if not GEMINI_API_KEY:
    st.error("Gemini API key not configured. Please add GEMINI_API_KEY to Streamlit Secrets.")
    st.stop()


# -------------------- 3. STREAMLIT PAGE CONFIGURATION --------------------

# Configure the browser tab and application layout.
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# -------------------- 4. APPLICATION TITLE --------------------

st.title("📄 AI Resume Analyzer and Job Matcher")

st.write(
    "Upload your resume and compare it with a job description "
    "to identify matching skills, missing skills, and improvements."
)

st.divider()


# -------------------- 5. LOAD SENTENCE TRANSFORMER MODEL --------------------

@st.cache_resource
def load_sentence_model():

    # Load a lightweight pretrained NLP embedding model.
    # It converts sentences into numerical vectors.
    # These vectors help us compare the meaning of two texts.

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    return model


# -------------------- 6. PDF TEXT EXTRACTION --------------------


# Extract text from uploaded PDF resume
def extract_resume_text(pdf_file):

    # Read uploaded PDF as bytes
    pdf_bytes = pdf_file.getvalue()

    # Open PDF using PyMuPDF
    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    extracted_text = ""

    # Extract text from each page
    for page in document:

        extracted_text += page.get_text() + "\n"

    # Close PDF after extraction
    document.close()

    return extracted_text.strip()

# -------------------- 7. TEXT PREPROCESSING --------------------

def preprocess_text(text):

    # Convert text to lowercase.
    text = text.lower()

    # Remove unnecessary special characters.
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)

    # Remove extra spaces and newlines.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# -------------------- 8. SKILLS DATABASE --------------------

# These are example skills.
# Add more skills depending on the job domain.

SKILL_DATABASE = {

    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++"],
    "SQL": ["sql", "mysql", "postgresql"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],

    "Machine Learning": [
        "machine learning",
        "ml"
    ],

    "Deep Learning": [
        "deep learning",
        "dl"
    ],

    "Artificial Intelligence": [
        "artificial intelligence",
        "ai"
    ],

    "NLP": [
        "natural language processing",
        "nlp"
    ],

    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Scikit-learn": ["scikit-learn", "sklearn"],

    "Pandas": ["pandas"],
    "NumPy": ["numpy"],

    "Data Science": ["data science"],
    "Data Analysis": ["data analysis"],

    "Power BI": ["power bi"],
    "Tableau": ["tableau"],

    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],

    "Git": ["git"],
    "GitHub": ["github"],

    "FastAPI": ["fastapi"],
    "Flask": ["flask"],
    "Django": ["django"],

    "Streamlit": ["streamlit"],
    "Generative AI": ["generative ai", "genai"],
    "LLM": ["llm", "large language model"],
    "Transformers": ["transformers"],
    "BERT": ["bert"],
    "LangChain": ["langchain"],

    "Communication": ["communication skills"],
    "Problem Solving": ["problem solving"],
}


# -------------------- 9. SKILLS EXTRACTION --------------------

def extract_skills(text):

    # Preprocess the input text.
    text = preprocess_text(text)

    extracted_skills = []

    # Check every skill and its alternative keywords.
    for skill, keywords in SKILL_DATABASE.items():

        for keyword in keywords:

            # Match complete words or phrases.
            # Avoid matching Python inside another word.
            pattern = (
                r"(?<![a-z0-9+#])"
                + re.escape(keyword.lower())
                + r"(?![a-z0-9+#])"
            )

            if re.search(pattern, text):

                extracted_skills.append(skill)

                # Stop checking aliases for this skill.
                break

    return sorted(set(extracted_skills))


# -------------------- 10. EXPERIENCE EXTRACTION --------------------

def extract_experience(text):

    # Search for common experience formats:
    # 2 years, 3.5 years, 1 year of experience.

    pattern = (
        r"(\d+(?:\.\d+)?)\s*\+?\s*"
        r"(?:years?|yrs?)"
        r"(?:\s+of)?\s+(?:experience|exp)"
    )

    matches = re.findall(
        pattern,
        text.lower()
    )

    if matches:

        # Return the highest explicit duration found.
        return max(float(value) for value in matches)

    return None


# -------------------- 11. SEMANTIC MATCHING --------------------

def calculate_similarity(resume_text, job_text, model):

    # Convert resume and job description into embeddings.
    # Embeddings represent the meaning of the text.

    resume_embedding = model.encode([resume_text])

    job_embedding = model.encode([job_text])

    # Calculate cosine similarity between the embeddings.
    similarity = cosine_similarity(
        resume_embedding,
        job_embedding
    )[0][0]

    # Convert similarity into a percentage.
    # This is a heuristic score, not a probability.

    score = max(0.0, min(1.0, float(similarity))) * 100

    return round(score, 2)


# -------------------- 12. SKILLS MATCHING --------------------

def compare_skills(resume_skills, job_skills):

    # Identify skills appearing in both documents.
    matched_skills = sorted(
        set(resume_skills) & set(job_skills)
    )

    # Identify job skills not found in the resume.
    missing_skills = sorted(
        set(job_skills) - set(resume_skills)
    )

    # Calculate job skill coverage.
    if job_skills:

        skill_score = (
            len(matched_skills) / len(job_skills)
        ) * 100

    else:

        skill_score = 0

    return (
        matched_skills,
        missing_skills,
        round(skill_score, 2)
    )


# -------------------- 13. FINAL MATCH SCORE --------------------

def calculate_final_score(
    semantic_score,
    skill_score,
    has_job_skills
):

    # Combine semantic similarity and skill coverage.
    # Semantic similarity has 65% weight.
    # Skills coverage has 35% weight.

    if has_job_skills:

        final_score = (
            semantic_score * 0.65
            + skill_score * 0.35
        )

    else:

        # If no skills are identified in the JD,
        # use semantic similarity only.

        final_score = semantic_score

    return round(final_score, 2)


# -------------------- 14. GEMINI AI ANALYSIS --------------------

def generate_ai_suggestions(
    resume_text,
    job_text,
    resume_skills,
    missing_skills,
    match_score
):

    # Check whether the API key is configured.
    if not GEMINI_API_KEY:

        return (
            "Gemini API key not configured. "
            "Please add GEMINI_API_KEY to your .env file."
        )

    try:

        # Create Gemini API client.
        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        # Prepare a prompt containing resume and job details.
        prompt = f"""
        You are an experienced career advisor and resume reviewer.

        Analyze the following resume against the job description.

        RESUME:
        {resume_text[:12000]}

        JOB DESCRIPTION:
        {job_text[:8000]}

        EXTRACTED RESUME SKILLS:
        {resume_skills}

        MISSING SKILLS:
        {missing_skills}

        MATCH SCORE:
        {match_score}%

        Provide the following:

        1. Resume strengths.
        2. Important missing skills.
        3. Suggestions to improve the resume.
        4. Suggestions to improve project descriptions.
        5. Suggestions for improving technical skills.
        6. Relevant keywords to include if truthful.
        7. A professional resume summary example.

        IMPORTANT:
        - Do not invent qualifications or experience.
        - Do not claim the candidate has skills that are absent.
        - Clearly distinguish recommendations from verified facts.
        - Give practical and realistic suggestions.
        """

        # Send the prompt to Gemini.
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        return response.text or "No suggestions returned."

    except Exception as error:

        # Display API errors without crashing the application.
        return f"Gemini API Error: {str(error)}"


# -------------------- 15. STREAMLIT INPUT SECTION --------------------

st.header("1. Upload Your Resume")

uploaded_file = st.file_uploader(
    "Upload your resume in PDF format",
    type=["pdf"]
)


st.header("2. Enter Job Description")

job_description = st.text_area(
    "Paste the complete job description here",
    height=250,
    placeholder=(
        "Example: We are looking for a Python Developer "
        "with knowledge of Machine Learning, SQL, "
        "NLP, FastAPI and Docker..."
    )
)


# -------------------- 16. ANALYZE BUTTON --------------------

if st.button(
    "🚀 Analyze My Resume",
    type="primary",
    use_container_width=True
):

    # Validate user inputs.
    if uploaded_file is None:

        st.error("Please upload a PDF resume.")

    elif not job_description.strip():

        st.error("Please enter a job description.")

    else:

        try:

            with st.spinner(
                "Extracting resume information..."
            ):

                # Extract text from uploaded resume.
                resume_text = extract_resume_text(
                    uploaded_file
                )

            if len(resume_text.strip()) < 50:

                st.error(
                    "No readable text found. "
                    "Please upload a text-based PDF resume."
                )

                st.stop()

            with st.spinner(
                "Loading NLP model and analyzing skills..."
            ):

                # Load the Sentence Transformer model.
                model = load_sentence_model()

                # Extract skills from both documents.
                resume_skills = extract_skills(
                    resume_text
                )

                job_skills = extract_skills(
                    job_description
                )

                # Extract explicit experience duration.
                experience = extract_experience(
                    resume_text
                )

                # Calculate semantic similarity.
                semantic_score = calculate_similarity(
                    resume_text,
                    job_description,
                    model
                )

                # Compare extracted skills.
                (
                    matched_skills,
                    missing_skills,
                    skill_score
                ) = compare_skills(
                    resume_skills,
                    job_skills
                )

                # Calculate combined match score.
                final_score = calculate_final_score(
                    semantic_score,
                    skill_score,
                    bool(job_skills)
                )

            # ---------------- RESULTS DASHBOARD ----------------

            st.divider()

            st.header("📊 Resume Analysis Results")

            # Display overall match score.
            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Overall Match Score",
                    f"{final_score}%"
                )

            with col2:

                st.metric(
                    "Semantic Similarity",
                    f"{semantic_score}%"
                )

            with col3:

                st.metric(
                    "Skills Coverage",
                    f"{skill_score}%"
                )

            # Visual progress bar.
            st.progress(final_score / 100)

            # Explain that score is a heuristic.
            st.caption(
                "The score is an approximate comparison "
                "based on semantic similarity and extracted "
                "skills. It is not a hiring probability."
            )

            # ---------------- EXPERIENCE ----------------

            st.subheader("💼 Experience Analysis")

            if experience is not None:

                st.write(
                    f"Explicitly detected experience: "
                    f"{experience:g} years"
                )

            else:

                st.info(
                    "No explicit years-of-experience format "
                    "was detected. Please review manually."
                )

            # ---------------- RESUME SKILLS ----------------

            st.subheader("🧠 Skills Found in Resume")

            if resume_skills:

                st.write(", ".join(resume_skills))

            else:

                st.warning(
                    "No skills were detected using the "
                    "current skills database."
                )

            # ---------------- JOB SKILLS ----------------

            st.subheader("🎯 Skills Required by Job")

            st.write(
                ", ".join(job_skills)
                if job_skills
                else "No known skills detected in job description."
            )

            # ---------------- MATCHED SKILLS ----------------

            st.subheader("✅ Matching Skills")

            if matched_skills:

                st.success(
                    ", ".join(matched_skills)
                )

            else:

                st.warning(
                    "No matching skills detected."
                )

            # ---------------- MISSING SKILLS ----------------

            st.subheader("❌ Missing Skills")

            if missing_skills:

                st.warning(
                    ", ".join(missing_skills)
                )

            else:

                st.success(
                    "All detected job skills are present "
                    "in the resume."
                )

            # ---------------- GEMINI AI SUGGESTIONS ----------------

            st.divider()

            st.header("🤖 Gemini AI Recommendations")

            with st.spinner(
                "Gemini is preparing resume improvement suggestions..."
            ):

                ai_result = generate_ai_suggestions(
                    resume_text,
                    job_description,
                    resume_skills,
                    missing_skills,
                    final_score
                )

            st.markdown(ai_result)

            # ---------------- DOWNLOAD REPORT ----------------

            report = f"""
AI RESUME ANALYZER REPORT

Overall Match Score: {final_score}%

Semantic Similarity: {semantic_score}%

Skills Coverage: {skill_score}%

Detected Experience: {experience}

Resume Skills:
{', '.join(resume_skills)}

Job Skills:
{', '.join(job_skills)}

Matching Skills:
{', '.join(matched_skills)}

Missing Skills:
{', '.join(missing_skills)}

AI Recommendations:
{ai_result}
"""

            st.download_button(
                label="📥 Download Analysis Report",
                data=report,
                file_name="resume_analysis_report.txt",
                mime="text/plain",
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"An error occurred: {str(error)}"
            )


# -------------------- 17. FOOTER --------------------

st.divider()

st.caption(
    "AI Resume Analyzer and Job Matcher "
)

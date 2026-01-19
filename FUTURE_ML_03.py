import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 70)
print("RESUME SCREENING & RANKING SYSTEM (UpdatedResumeDataSet)")
print("=" * 70)

FILE_NAME = "UpdatedResumeDataSet.csv"

if not os.path.exists(FILE_NAME):
    raise FileNotFoundError("❌ UpdatedResumeDataSet.csv not found in folder!")

df = pd.read_csv(FILE_NAME)

df.columns = [c.strip() for c in df.columns]
print(f"\n✅ Loaded dataset: {df.shape[0]} resumes")
print("✅ Columns:", list(df.columns))
print(df.head())

if "Resume" not in df.columns or "Category" not in df.columns:
    raise ValueError("❌ Dataset must contain 'Resume' and 'Category' columns.")

df = df.dropna(subset=["Resume", "Category"]).reset_index(drop=True)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_resume"] = df["Resume"].apply(clean_text)

print("\n✅ Text Cleaning Done!")

print("\nTop Resume Categories (from dataset):")
print(df["Category"].value_counts().head(10))

plt.figure(figsize=(10, 5))
df["Category"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Resume Categories in Dataset")
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.show()

job_role = input("\nEnter job role (Example: Data Scientist, Java Developer, Web Developer): ").strip().lower()

job_descriptions = {
    "data scientist": """
        python, machine learning, deep learning, statistics, pandas, numpy,
        data analysis, data visualization, scikit-learn, regression, classification,
        sql, power bi, tableau, nlp, predictive modeling
    """,
    "java developer": """
        java, oops, spring boot, hibernate, rest api, microservices,
        mysql, postgresql, backend development, git, maven, junit
    """,
    "web developer": """
        html, css, javascript, react, nodejs, express, mongodb,
        frontend, backend, full stack development, ui ux
    """,
    "ai engineer": """
        python, deep learning, tensorflow, pytorch, neural networks,
        computer vision, nlp, transformers, mlops, model deployment
    """,
    "devops engineer": """
        linux, docker, kubernetes, aws, azure, ci cd, jenkins,
        terraform, monitoring, networking, cloud deployment
    """
}

job_desc = job_descriptions.get(job_role, None)

if job_desc is None:
    job_desc = input("\nJob role not found. Paste job description manually:\n")

job_desc_clean = clean_text(job_desc)

vectorizer = TfidfVectorizer(stop_words="english", max_features=25000)
tfidf_matrix = vectorizer.fit_transform([job_desc_clean] + df["clean_resume"].tolist())

job_vector = tfidf_matrix[0]
resume_vectors = tfidf_matrix[1:]

similarity_scores = cosine_similarity(job_vector, resume_vectors).flatten()
df["fit_score"] = np.round(similarity_scores * 100, 2)

skill_bank = [
    "python", "java", "sql", "machine learning", "deep learning", "nlp", "computer vision",
    "pandas", "numpy", "power bi", "tableau", "excel", "scikit-learn", "tensorflow", "pytorch",
    "spring boot", "hibernate", "rest api", "microservices",
    "react", "nodejs", "mongodb", "html", "css", "javascript",
    "git", "docker", "kubernetes", "aws", "linux", "flask", "django"
]

def extract_skills(text):
    found = []
    for skill in skill_bank:
        if skill in text:
            found.append(skill)
    return sorted(list(set(found)))

df["skills_found"] = df["clean_resume"].apply(extract_skills)

required_skills = extract_skills(job_desc_clean)

def missing_skills(resume_skills):
    return [s for s in required_skills if s not in resume_skills]

df["missing_skills"] = df["skills_found"].apply(missing_skills)

df_ranked = df.sort_values("fit_score", ascending=False).reset_index(drop=True)

df_ranked["candidate_id"] = ["CAND_" + str(i+1).zfill(4) for i in range(len(df_ranked))]

print("\n" + "=" * 70)
print("✅ TOP 10 RANKED CANDIDATES")
print("=" * 70)

print(df_ranked[["candidate_id", "Category", "fit_score", "skills_found", "missing_skills"]].head(10))

plt.figure(figsize=(10, 5))
plt.bar(df_ranked["candidate_id"].head(10), df_ranked["fit_score"].head(10))
plt.title(f"Top 10 Candidate Fit Scores for Role: {job_role.title()}")
plt.xlabel("Candidate ID")
plt.ylabel("Fit Score (%)")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.show()

df_ranked.to_csv("ranked_candidates.csv", index=False)
print("\n✅ Ranked candidates saved to ranked_candidates.csv")

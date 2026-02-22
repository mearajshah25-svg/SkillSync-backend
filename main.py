from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI()

# Enable CORS (so frontend can connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# Request schema
class CareerRequest(BaseModel):
    name: str
    education: str
    skills: str
    interests: str
    goals: str


# Test route
@app.get("/")
def home():
    return {"message": "Career Guidance AI Backend is Running 🚀"}


# Main career generation route
@app.post("/generate-career")
async def generate_career(data: CareerRequest):

    prompt = ChatPromptTemplate.from_template("""
You are an expert career counselor.

Student Details:
Name: {name}
Education: {education}
Skills: {skills}
Interests: {interests}
Goals: {goals}

Provide:

1. Top 3 suitable career options
2. Why they are suitable
3. Required skills for each
4. Step-by-step roadmap to achieve them
5. Final motivational advice

Give the response in clear structured format.
""")

    # Modern LangChain chaining
    chain = prompt | llm

    response = chain.invoke({
        "name": data.name,
        "education": data.education,
        "skills": data.skills,
        "interests": data.interests,
        "goals": data.goals
    })

    return {"career_advice": response.content}

from typing import Optional, Any

class FinalReportRequest(BaseModel):
    name:       Optional[str] = "Student"
    education:  Optional[str] = ""
    skills:     Optional[str] = ""
    interests:  Optional[str] = ""
    goals:      Optional[str] = ""
    assessment_answers: Optional[Any] = {}

@app.post("/generate-final-report")
async def generate_final_report(data: FinalReportRequest):

    answers_text = ""
    if data.assessment_answers:
        for key, value in data.assessment_answers.items():
            answers_text += f"  • {key}: {value}\n"

    prompt = ChatPromptTemplate.from_template("""
You are an expert AI career counselor.

Student Profile:
Name: {name}
Education: {education}
Skills: {skills}
Interests: {interests}
Goals: {goals}

Assessment Answers:
{answers}

Provide a full career guidance report with:
1. 🎯 Career Personality Summary
2. 🏆 Top 3 Recommended Career Paths with salary and growth
3. 📚 Skill Development Roadmap (0-6 months, 6-18 months, 18 months+)
4. 🎓 Recommended Courses and Certifications
5. 💡 Personalized Motivational Closing

Use clear headings and bullet points.
""")

    chain = prompt | llm
    response = chain.invoke({
        "name": data.name,
        "education": data.education,
        "skills": data.skills,
        "interests": data.interests,
        "goals": data.goals,
        "answers": answers_text or "No answers provided."
    })


    return {"report": response.content.replace("\n", "<br>")}

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://skill-sync-frontend-kappa.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

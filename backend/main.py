import os
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

app = FastAPI(title="Portfolio Resume Parser API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔑 DIRECT API KEY HERE
GEMINI_API_KEY = ""  # <-- Apni key yahan daalein

client = genai.Client(api_key=GEMINI_API_KEY)

# -------------------------------------------------------------------
# Pydantic Schemas
# -------------------------------------------------------------------
class Experience(BaseModel):
    role: str = Field(description="Job title or role")
    company: str = Field(description="Company or organization name")
    duration: str = Field(description="Time period, e.g. 'Jan 2022 - Present'")
    highlights: List[str] = Field(description="Key bullet points or achievements")

class Project(BaseModel):
    title: str = Field(description="Project name")
    description: str = Field(description="Short summary of what was built and used")
    link: Optional[str] = Field(None, description="GitHub or Live Demo URL if present")

class Education(BaseModel):
    degree: str = Field(description="Degree name or certification")
    institution: str = Field(description="University or institution name")
    year: str = Field(description="Graduation year or date range")

class PortfolioData(BaseModel):
    full_name: str = Field(description="Full name of the candidate")
    tagline: str = Field(description="Professional headline or short bio intro")
    email: Optional[str] = Field(None, description="Email address")
    phone: Optional[str] = Field(None, description="Phone number")
    location: Optional[str] = Field(None, description="City, Country or Remote status")
    github: Optional[str] = Field(None, description="GitHub profile URL")
    linkedin: Optional[str] = Field(None, description="LinkedIn profile URL")
    skills: List[str] = Field(description="List of technical and soft skills")
    experience: List[Experience] = Field(description="Work experience entries")
    projects: List[Project] = Field(description="Notable projects")
    education: List[Education] = Field(description="Educational background")

# -------------------------------------------------------------------
# Resume Extraction Endpoint
# -------------------------------------------------------------------
@app.post("/api/extract-resume", response_model=PortfolioData)
async def extract_resume(file: UploadFile = File(...)):
    allowed_types = ["application/pdf", "image/png", "image/jpeg", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail="Invalid file type. Please upload a PDF or Image (PNG/JPEG/WEBP)."
        )

    try:
        contents = await file.read()

        # Pure generation request with Structured Output
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=[
                types.Part.from_bytes(
                    data=contents,
                    mime_type=file.content_type,
                ),
                "Extract all details from this resume into structured JSON according to the schema."
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PortfolioData,
                temperature=0.1,
            ),
        )

        extracted_data = PortfolioData.model_validate_json(response.text)
        return extracted_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error parsing resume: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
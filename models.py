from typing import Annotated, Optional

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Job(BaseModel):
    """Job details in a structured format"""

    title: str = Field(description="The title of the job")
    company: Optional[str] = None
    location: str = Field(description="The location of the job")
    description: str = Field(
        description="The full description of the job with no details omitted"
    )
    url: str
    salary: Optional[str] = None
    posted_date: str
    skills: list[str] = Field(
        description="The skills required for the job", default_factory=list
    )


class JobEligibilityAgentResponse(BaseModel):
    """Returns the eligibility of the user for the job title they are looking for
    is_eligible: Whether the job title and industry matches the user's industry background
    """

    is_eligible: bool = Field(
        description="Whether the job title and industry matches the user's industry background"
    )
    reason: str = Field(description="The reason for the eligibility")


class JobSearchAgentResponse(BaseModel):
    """Returns the list of jobs found in search results"""

    jobs: list[Job] = Field(
        description="The list of jobs that are eligible for the user"
    )


class JobMatchResult(BaseModel):
    """Returns how well the job matches with the users experience and background"""

    job: Job = Field(description="The job details")
    score: float = Field(
        description="The score of the job matches with the user's experience and background rated from 0 to 10",
        ge=0,
        le=10,
    )
    reason: str = Field(description="The reason for the score")


class JobMatchAgentResponse(BaseModel):
    """Returns the list of jobs that are eligible for the user"""

    jobs: list[JobMatchResult] = Field(
        description="The list of jobs that are eligible for the user"
    )


class State(TypedDict):
    messages: Annotated[list[str], add_messages]
    job_result: Optional[JobSearchAgentResponse]
    job_title: str
    job_eligibility: Optional[JobEligibilityAgentResponse]

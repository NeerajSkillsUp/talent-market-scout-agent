"""Structured output models used by the Talent Market Scout Agent."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ClarificationDecision(BaseModel):
    """Assessment of whether a user's role and location are ready to search."""

    is_clear: bool = Field(
        description=(
            "True only when both the specific job discipline/role and geographic "
            "city or region are clear enough to search accurately."
        )
    )
    extracted_role: str = Field(
        description="Normalized job role extracted from the user's request."
    )
    extracted_location: str = Field(
        description="Normalized city or region extracted from the user's request."
    )
    extracted_seniority: Optional[str] = Field(
        default=None,
        description="Seniority level if stated, such as Junior, Mid, Senior, or Lead.",
    )
    extracted_work_mode: Optional[str] = Field(
        default=None,
        description="Work mode if stated, such as Remote, Hybrid, or On-site.",
    )
    inferred_currency: str = Field(
        default="USD",
        pattern=r"^[A-Z]{3}$",
        description="Three-letter uppercase currency code inferred from context.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "One to three concise questions when the request is ambiguous; empty "
            "when the request is clear."
        ),
    )
    reasoning: str = Field(
        description="Brief explanation of why the request is clear or ambiguous."
    )

    @model_validator(mode="after")
    def validate_questions_match_clarity(self) -> "ClarificationDecision":
        if self.is_clear and self.questions:
            raise ValueError("Clear requests must not include clarifying questions.")
        if not self.is_clear and not self.questions:
            raise ValueError("Ambiguous requests must include at least one question.")
        return self


class SearchPlan(BaseModel):
    """Adzuna search parameters for finding relevant job postings."""

    title_variants: list[str] = Field(
        min_length=2,
        max_length=4,
        description="Two to four search titles ordered from exact to broader.",
    )
    location: str = Field(description="Target city or region to query in the jobs API.")
    country_code: str = Field(
        pattern=r"^[a-z]{2}$",
        description="Lowercase two-letter Adzuna country code, such as 'in' or 'us'.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        description="Maximum posting age in days; may increase on search retries.",
    )
    target_postings: int = Field(
        default=30,
        ge=1,
        description="Desired minimum number of unique relevant postings.",
    )
    rationale: str = Field(
        description="Why the title variants, country code, and lookback were chosen."
    )


class BatchSkillResult(BaseModel):
    """Role relevance and canonical skills extracted from one posting batch."""

    relevant_indices: list[int] = Field(
        description=(
            "Zero-based indices of postings in the current batch that match the "
            "requested role."
        )
    )
    skills_per_posting: list[list[str]] = Field(
        description=(
            "Deduplicated canonical skills for each relevant posting, in the same "
            "order as relevant_indices."
        )
    )

    @model_validator(mode="after")
    def validate_posting_alignment(self) -> "BatchSkillResult":
        if any(index < 0 for index in self.relevant_indices):
            raise ValueError("Relevant posting indices must be zero-based non-negative integers.")
        if len(set(self.relevant_indices)) != len(self.relevant_indices):
            raise ValueError("Relevant posting indices must not contain duplicates.")
        if len(self.skills_per_posting) != len(self.relevant_indices):
            raise ValueError(
                "Provide exactly one skills list for each relevant posting index."
            )
        return self


class MarketInsight(BaseModel):
    """A data-backed market finding with evidence and confidence."""

    claim: str = Field(description="Specific finding grounded in computed numbers.")
    evidence_count: int = Field(
        ge=0,
        description="Exact number of job postings that support this finding.",
    )
    confidence: Literal["High", "Medium", "Low"] = Field(
        description=(
            "High: at least 25 postings with a consistent signal; Medium: 10-24 "
            "supporting postings; Low: fewer than 10 supporting postings."
        )
    )
    rationale: str = Field(description="Brief justification for the confidence tag.")

    @model_validator(mode="after")
    def validate_confidence_threshold(self) -> "MarketInsight":
        if self.confidence == "High" and self.evidence_count < 25:
            raise ValueError("High confidence requires at least 25 supporting postings.")
        if self.confidence == "Medium" and not 10 <= self.evidence_count <= 24:
            raise ValueError("Medium confidence requires 10 to 24 supporting postings.")
        if self.confidence == "Low" and self.evidence_count >= 10:
            raise ValueError("Low confidence requires fewer than 10 supporting postings.")
        return self


class HiringRecommendations(BaseModel):
    """Recommended positioning and compensation for a role."""

    suggested_title: str = Field(
        description="Job title recommended to maximize qualified applicant volume."
    )
    salary_band: str = Field(
        description=(
            "Compensation range in one normalized currency and period, for example "
            "'USD 115,000 – 140,000 / year'."
        )
    )
    top_skills_to_lead: list[str] = Field(
        min_length=5,
        max_length=8,
        description="Five to eight must-have skills to feature prominently.",
    )


class RunNotes(BaseModel):
    """Audit notes describing clarification and analysis performed in a run."""

    questions_asked: list[str] = Field(
        description="Clarifying questions shown to the user, or an empty list."
    )
    answers_given: str = Field(
        description="The user's response to clarification questions, or 'None required'."
    )
    postings_analysed: int = Field(
        ge=0,
        description="Total number of unique relevant postings analyzed.",
    )
    search_retries: int = Field(
        ge=0,
        le=2,
        description="Number of search broadening retries executed, from zero to two.",
    )
    assumptions: list[str] = Field(
        description=(
            "Explicit assumptions, such as currency normalization, annualized hourly "
            "rates, vague answers, or thin-sample caveats."
        )
    )


class MarketBrief(BaseModel):
    """Executive-ready summary of a role's talent market in a location."""

    role: str = Field(description="Role covered by this market brief.")
    location: str = Field(description="Location covered by this market brief.")
    summary: str = Field(
        description="Two to three sentences summarizing the talent market."
    )
    insights: list[MarketInsight] = Field(
        min_length=3,
        max_length=6,
        description="Three to six structured insights on demand, compensation, and skills.",
    )
    recommendations: HiringRecommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        description="Overall hiring outlook for the specified role and location."
    )
    outlook_reason: str = Field(
        description="Crisp, one-line explanation of the hiring outlook."
    )
    run_notes: RunNotes

    def to_markdown(self) -> str:
        """Render the brief as a clean, executive-ready Markdown report."""
        insights = "\n".join(
            (
                f"- **[{insight.confidence.upper()}] {insight.claim}** "
                f"({insight.evidence_count} postings)\n"
                f"  - {insight.rationale}"
            )
            for insight in self.insights
        )
        skills = "\n".join(
            f"- {skill}" for skill in self.recommendations.top_skills_to_lead
        )
        questions = (
            "\n".join(f"- {question}" for question in self.run_notes.questions_asked)
            or "- None"
        )
        assumptions = (
            "\n".join(f"- {assumption}" for assumption in self.run_notes.assumptions)
            or "- None"
        )

        return "\n".join(
            [
                f"# Talent Market Brief: {self.role} — {self.location}",
                "",
                "## Summary",
                self.summary,
                "",
                "## Hiring Outlook",
                f"**{self.hiring_outlook}** — {self.outlook_reason}",
                "",
                "## Key Insights",
                insights,
                "",
                "## Recommendations",
                f"- **Suggested title:** {self.recommendations.suggested_title}",
                f"- **Salary band:** {self.recommendations.salary_band}",
                "- **Skills to lead with:**",
                skills,
                "",
                "## Run Notes",
                f"- **Postings analyzed:** {self.run_notes.postings_analysed}",
                f"- **Search retries:** {self.run_notes.search_retries}",
                f"- **Clarification answers:** {self.run_notes.answers_given}",
                "- **Questions asked:**",
                questions,
                "- **Assumptions:**",
                assumptions,
            ]
        )

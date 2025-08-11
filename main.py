'''This script is essentially setting up an AI-powered multi-agent workflow to read a PDF document, extract key information from it, summarize it, review it, and finally approve it — all in a structured, team-like process.

Here the breakdown of what going on:

1. Core Idea
Its a multi-agent orchestration pipeline using the autogen_agentchat framework, where each “agent” has a specialized role (keyword extraction, formatting, summarizing, fact-checking, etc.), and they work together in teams to process a document end-to-end.

2. High-Level Workflow
Read the document

Loads a PDF file using PyPDF2 and extracts its text.

Team A – Data Extraction

KeywordExtractorAgent → Finds important terms and phrases.

DataFormatterAgent → Formats extracted data into JSON or table.

MetadataExtractorAgent → Finds author, publication date, and source.

These run in round-robin until the metadata agent signals "COMPLETED".

Team B – Summary Writing

ContentCompressorAgent → Reduces text to core content.

BulletPointAgent → Makes concise bullet points.

NarrativeAgent → Writes a smooth narrative summary and signals "COMPLETED".

Team C – QA Review

FactCheckerAgent → Validates factual accuracy.

ToneStyleAgent → Checks tone and style.

ComplianceAgent → Ensures compliance with style rules and signals "COMPLETED".

Outer Coordination

The UserProxyAgent acts as the “human” supervisor who gets the final say.

All teams are part of a RoundRobinGroupChat, moving from extraction → summarization → QA → approval.

Execution

The outer_team.run_stream() processes the task in streaming mode.

A final approval (“APPROVE”) ends the process.'''


import asyncio
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader  # Required to read PDF

from autogen_agentchat.agents import AssistantAgent, SocietyOfMindAgent, UserProxyAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.ui import Console

# ---------------------------
# Load .env API key
# ---------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

# ---------------------------
# Read PDF file content
# ---------------------------
def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ''
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

pdf_path = "./docs/Artificial-Intelligence-Five-Trends-to-Watch-in-2025-Final1-1.pdf"  # Make sure the file is in the same directory or provide full path
document_content = read_pdf(pdf_path)

# ---------------------------
# Team A: Data Extraction Team
# ---------------------------
keyword_agent = AssistantAgent(
    name="KeywordExtractorAgent",
    model_client=model_client,
    description="Extracts important keywords from text.",
    system_message="Extract key terms and phrases from the given document."
)

format_agent = AssistantAgent(
    name="DataFormatterAgent",
    model_client=model_client,
    description="Formats extracted data into structured format.",
    system_message="Format the extracted data into JSON or tabular format."
)

metadata_agent = AssistantAgent(
    name="MetadataExtractorAgent",
    model_client=model_client,
    description="Extracts metadata like author, date, and source.",
    system_message="Identify metadata such as author, publication date, and source. Respond with 'COMPLETED' when done."
)

team_a_inner = RoundRobinGroupChat(
    participants=[keyword_agent, format_agent, metadata_agent],
    termination_condition=TextMentionTermination("COMPLETED")
)

team_a_society = SocietyOfMindAgent(
    name="DataExtractionSoM",
    team=team_a_inner,
    model_client=model_client,
    response_prompt="You are a team focused on extracting structured data from a document."
)

# ---------------------------
# Team B: Summary Writing Team
# ---------------------------
compressor_agent = AssistantAgent(
    name="ContentCompressorAgent",
    model_client=model_client,
    description="Compresses large text into core content.",
    system_message="Summarize the content into its most essential parts."
)

bullet_agent = AssistantAgent(
    name="BulletPointAgent",
    model_client=model_client,
    description="Writes bullet point summaries.",
    system_message="Convert content into clear, concise bullet points."
)

narrative_agent = AssistantAgent(
    name="NarrativeAgent",
    model_client=model_client,
    description="Creates narrative summaries from structured data.",
    system_message="Transform bullet points into a coherent narrative. Respond with 'COMPLETED' when done."
)

team_b_inner = RoundRobinGroupChat(
    participants=[compressor_agent, bullet_agent, narrative_agent],
    termination_condition=TextMentionTermination("COMPLETED")
)

team_b_society = SocietyOfMindAgent(
    name="SummaryWritingSoM",
    team=team_b_inner,
    model_client=model_client,
    response_prompt="You are a team responsible for creating a summary of the extracted data."
)

# ---------------------------
# Team C: QA Review Team
# ---------------------------
fact_checker = AssistantAgent(
    name="FactCheckerAgent",
    model_client=model_client,
    description="Verifies facts in the summary.",
    system_message="Ensure all facts are accurate and backed by sources."
)

tone_checker = AssistantAgent(
    name="ToneStyleAgent",
    model_client=model_client,
    description="Checks tone and writing style of summary.",
    system_message="Ensure the summary tone is formal and suitable for publication."
)

compliance_agent = AssistantAgent(
    name="ComplianceAgent",
    model_client=model_client,
    description="Validates compliance with style guide and rules.",
    system_message="Check that the summary follows style and compliance rules. Respond with 'COMPLETED' when done."
)

team_c_inner = RoundRobinGroupChat(
    participants=[fact_checker, tone_checker, compliance_agent],
    termination_condition=TextMentionTermination("COMPLETED")
)

team_c_society = SocietyOfMindAgent(
    name="QAReviewSoM",
    team=team_c_inner,
    model_client=model_client,
    response_prompt="You are a QA team ensuring accuracy and compliance of the final summary."
)

# ---------------------------
# Outer Team Coordination
# ---------------------------
user_agent = UserProxyAgent(
    name="User",
    description="A user who oversees and intervenes at key decision points."
)

outer_team = RoundRobinGroupChat(
    participants=[user_agent, team_a_society, team_b_society, team_c_society],
    termination_condition=TextMentionTermination("APPROVE")
)

# ---------------------------
# Task (includes extracted document text)
# ---------------------------
task = f"""
You are provided with a tech article . Here is the content:

{document_content}

Your tasks:
1. Team A: Extract keywords, metadata (author, date, source), and format data.
2. Team B: Summarize the content into bullet points and a final narrative.
3. Team C: Review for factual accuracy, tone consistency, and compliance.
4. User: Approve the final version.
"""

stream = outer_team.run_stream(task=task)


async def main():
    await Console(stream)

if __name__ == "__main__":
    asyncio.run(main())
import json
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy

from agent_tools import write_file
from find_job import FindJob
from job_matchers import JobMatcher
from models import State


async def create_graph():
    job_finder = FindJob()
    await job_finder.setup()

    job_matcher = JobMatcher()
    job_matcher.setup()

    graph_builder = StateGraph(State)
    graph_builder.add_node("find_job", job_finder.job_search_node)
    graph_builder.add_node("match_job", job_matcher.create_node)
    graph_builder.add_node(
        "tools",
        ToolNode(
            tools=job_finder.tools + [write_file],
            handle_tool_errors="An error occurred while processing the tool call.",
        ),
        retry_policy=RetryPolicy(max_attempts=3, initial_interval=1.0),
    )
    graph_builder.add_node("tools_2", ToolNode(tools=job_finder.tools + [write_file]))
    graph_builder.add_node("tools_1", ToolNode(tools=job_finder.tools + [write_file]))
    graph_builder.add_node("job_eligibility", job_finder.job_eligibility_node)

    graph_builder.add_edge(START, "job_eligibility")
    graph_builder.add_conditional_edges(
        "job_eligibility",
        job_finder.process_job_eligibility_condition,
        {"tools_1": "tools_1", "find_job": "find_job", "END": END},
    )

    graph_builder.add_edge("tools_1", "job_eligibility")

    graph_builder.add_conditional_edges(
        "find_job",
        job_finder.process_job_condition,
        {"tools": "tools", "END": END, "match_job": "match_job"},
    )

    graph_builder.add_edge("tools", "find_job")

    graph_builder.add_conditional_edges(
        "match_job",
        job_matcher.process_job_condition,
        {"tools_2": "tools_2", "END": END},
    )
    graph_builder.add_edge("tools_2", "match_job")

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)


async def run_super_step(message, history):
    config = {"configurable": {"thread_id": uuid.uuid4()}}
    graph = await create_graph()
    response = await graph.ainvoke(
        {"messages": [HumanMessage(content=message)], "job_title": message},
        config=config,
    )
    content = response["messages"][-1].content

    response = ""

    if isinstance(content, str):
        try:
            content = json.loads(content)
        except:
            return ""

    if content.get("jobs"):
        for idx, job in enumerate(content["jobs"], 1):
            job_data = job.get("job", {})
            response += f"[job {idx}]\n"
            response += f"title: {job_data.get('title', 'N/A')}\n"
            if job_data.get("company"):
                response += f"company: {job_data.get('company')}\n"
            response += f"location: {job_data.get('location', 'N/A')}\n"
            response += f"description: {job_data.get('description', 'N/A')}\n"
            response += f"url: {job_data.get('url', 'N/A')}\n"
            if job_data.get("salary"):
                response += f"salary: {job_data.get('salary')}\n"
            response += f"posted_date: {job_data.get('posted_date', 'N/A')}\n"
            if job_data.get("skills"):
                skills_str = ", ".join(job_data.get("skills", []))
                response += f"skills: {skills_str}\n"
            response += f"score: {job.get('score', 'N/A')}\n"
            response += f"reason: {job.get('reason', 'N/A')}\n"
            response += "\n"
    elif type(content.get("is_eligible")) == bool:
        response += f"You are not eligible for the job because {content['reason']}\n"
    else:
        response += f"Sorry we could not find any jobs that match your skills and experience based on your request\n"

    return history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": response},
    ]

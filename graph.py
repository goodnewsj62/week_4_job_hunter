import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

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
    graph_builder.add_node("find_job", job_finder.create_node)
    graph_builder.add_node("match_job", job_matcher.create_node)
    graph_builder.add_node("tools", ToolNode(tools=job_finder.tools + [write_file]))
    graph_builder.add_node("tools_2", ToolNode(tools=job_finder.tools + [write_file]))

    graph_builder.add_edge(START, "find_job")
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
        {"messages": [HumanMessage(content=message)]}, config=config
    )
    content = response["messages"][-1].content
    print(content)

    return history

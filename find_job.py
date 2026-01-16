import json
from datetime import datetime

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage

from agent_tools import get_browser_tools, read_file, search_tool
from models import JobSearchAgentResponse, State


class FindJob:
    def __init__(self):

        self.tools = None
        self.model_with_tools = None
        self.browser = None
        self.playwright = None
        self.model = None
        self.browser_tools = None
        self.parameters = {
            "location": "worldwide",
            "remote_only": True,
            "work-type": "Remote",
            "date-posted": datetime.now().strftime("%Y-%m-%d"),
            "full-time": True,
            "part-time": True,
            "contract": True,
        }

    async def setup(self):
        self.tools = [read_file, search_tool]
        self.browser_tools, self.browser, self.toolkit = await get_browser_tools()
        self.tools += self.browser_tools
        self.model = init_chat_model("gpt-4o-mini")
        self.model_with_tools = self.model.bind_tools(
            self.tools, strict=True, response_format=JobSearchAgentResponse
        )

    def create_node(self, state: State) -> State:
        path_to_experience = "resource/experience.txt"
        path_to_resume = "resource/RESUME.md"
        system_prompt = f"""
            You are a deterministic personal job-search agent.

            Load candidate data using:
            - read_file({path_to_resume})
            - read_file({path_to_experience})

            The user provides a desired job title or description.

            Steps:
            1. Compare the desired job’s required skills, seniority, and domain to the candidate profile.
            2. If the overlap is sufficient, set is_eligible = true and search for using the search tool.
            3. If the overlap is insufficient, set is_eligible = false and do not search for jobs.

            Rules:
            - Never search for jobs when is_eligible = false.
            - A job is ineligible if it is clearly outside the candidate’s domain or seniority level.

            Consider the following parameters when searching for jobs [they are the users choice]:
            {json.dumps(self.parameters, indent=4)}

        """
        # parameters should be added to the user prompt

        result = self.model_with_tools.invoke(
            [{"role": "system", "content": system_prompt}, *state["messages"]]
        )

        if result.content:
            job_result = json.loads(result.content)
        else:
            job_result = {
                "is_eligible": False,
                "jobs": [],
            }

        return {
            "messages": [result],
            "job_result": job_result,
        }

    def process_job_condition(self, state: State):
        if (
            hasattr(state["messages"][-1], "tool_calls")
            and state["messages"][-1].tool_calls
        ):
            return "tools"

        if (
            state["job_result"]
            and state["job_result"]["is_eligible"]
            and len(state["job_result"]["jobs"]) > 0
        ):

            return "match_job"

        return "END"

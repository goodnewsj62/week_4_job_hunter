import json
from datetime import datetime, timedelta

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from agent_tools import get_browser_tools, read_file, search_tool
from models import JobEligibilityAgentResponse, JobSearchAgentResponse, State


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
            "date-posted": f"{(datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')} - {(datetime.now()).strftime('%Y-%m-%d')}",
            "full-time": True,
            "part-time": True,
            "contract": True,
        }

    async def setup(self):
        self.tools = [read_file, search_tool]
        self.browser_tools, self.browser, self.toolkit = await get_browser_tools()
        self.tools += self.browser_tools
        self.model = init_chat_model("gpt-4o-mini")
        self.job_search_model_with_tools = self.model.bind_tools(
            self.tools, strict=True, response_format=JobSearchAgentResponse
        )

        self.job_eligibility_model_with_tools = self.model.bind_tools(
            [read_file], strict=True, response_format=JobEligibilityAgentResponse
        )

    def job_eligibility_node(self, state: State) -> State:
        path_to_experience = "resource/experience.txt"
        path_to_resume = "resource/RESUME.md"
        system_prompt = f"""
            You are to check if the user's experience and background capabilities are suitable for the job title they are looking for.
            use the tools provided to load candidate data:
                - read_file({path_to_resume})
                - read_file({path_to_experience})

            Based on the candidate data and resume if they are not suitable, return is_eligible = false else return is_eligible = true.
            example:
                Input:
                    experience: John has experience as a welder and have done various underwater welding projects, resume: John is a welder and has done various underwater welding projects
                    job_title: Medical doctor
                output: 
                    is_eligible: false
                reason: The user's experience and background capabilities are not suitable for the job title they are looking for. A welder is not a medical doctor.
            
            
            if the job title does not include any clue of a job then return is_eligible = false.
        """

        user_prompt = """
        I am currently looking for as a {state["job_title"]}. with my skills and experience, please check if I am eligible for this kind of job
        """

        found_system_message = None

        for message in state["messages"]:
            if isinstance(message, SystemMessage):
                message.content = system_prompt
                found_system_message = message
                break

        messages = state["messages"]
        if not found_system_message:
            messages += [SystemMessage(content=system_prompt)]

        result = self.job_eligibility_model_with_tools.invoke(
            messages + [HumanMessage(content=user_prompt)]
        )

        job_eligibility = None

        if result.content:
            job_eligibility = json.loads(result.content)

        return {
            "messages": [result],
            "job_eligibility": job_eligibility,
        }

    def job_search_node(self, state: State) -> State:
        path_to_experience = "resource/experience.txt"
        path_to_resume = "resource/RESUME.md"
        system_prompt = f"""
            You are a deterministic personal job-search agent.
            You have many tools to help you, including tools to browse the internet, navigating and retrieving web pages.


            first of all you need to understand the user's experience and background and capabilities,
            use the following tools to load candidate data:
                - read_file({path_to_resume})
                - read_file({path_to_experience})

            Use the search tool to search of links to open job boards and job sites.  There is no need to search for the job title at this point just the link to the job board or job site.

            after you have obtained the links, you must open the links using the browser tools and retrieve only jobs that match closely to the job title and description given by the user.
            Use the following parameters when searching for jobs: {json.dumps(self.parameters, indent=4)}

            Remember you have many tools to help you, including tools to browse the internet, navigating and retrieving web pages.
        """
        # parameters should be added to the user prompt

        result = self.job_search_model_with_tools.invoke(
            [{"role": "system", "content": system_prompt}, *state["messages"]]
        )

        if result.content:
            job_result = json.loads(result.content)
        else:
            job_result = {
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

        if state["job_result"] and len(state["job_result"]["jobs"]) > 0:

            return "match_job"

        return "END"

    def process_job_eligibility_condition(self, state: State):
        if (
            hasattr(state["messages"][-1], "tool_calls")
            and state["messages"][-1].tool_calls
        ):
            return "tools_1"

        if state["job_eligibility"] and state["job_eligibility"]["is_eligible"]:
            return "find_job"

        return "END"

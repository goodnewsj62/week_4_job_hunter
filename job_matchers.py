import json

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from agent_tools import read_file, write_file
from models import JobMatchAgentResponse, State


class JobMatcher:
    def __init__(self):
        self.tools = None
        self.model_with_tools = None
        self.model = None
        self.path_to_experience = "resource/experience.txt"
        self.path_to_resume = "resource/RESUME.md"

    def setup(self):
        self.tools = [read_file, write_file]
        self.model = init_chat_model("gpt-4o")
        self.model_with_tools = self.model.bind_tools(
            self.tools, strict=True, response_format=JobMatchAgentResponse
        )

    def create_node(self, state: State):
        system_prompt = f"""
            You are an expert at matching jobs to candidates. 
            Your task is to evaluate how well a candidate will fit a job role based on their skills, seniority level,  track record  and experience.
            
            Given the job list {json.dumps(state["job_result"]["jobs"], indent=4)}, statistically evaluate how well the candidate will fit each job role based on their skills, seniority level,  track record  and experience. 
            score each job from 0 to 10 based on the fit.
            
            use the tools provided to load candidate data:
                - read_file({self.path_to_resume})
                - read_file({self.path_to_experience})

            using the write_file tool provided, write the job list to a file called JOBS.md with all the required information.
            you must provide the list of jobs and all other information needed in the file JOBS.md

            

            NOTE: If the output of the job list is empty,  return an empty list: {json.dumps(state["job_result"]["jobs"], indent=4)}
            do not call the tool write_file more than once.
            
        """

        human_message = HumanMessage(
            content="""I would like a list of jobs where i'd be the top candidate for the job.  Rank the jobs from 0 to 10 based on the fit and only filter out jobs with a score of 7 or higher"""
        )
        system_message = SystemMessage(content=system_prompt)

        found_system_message = None
        messages = state["messages"]

        for message in state["messages"]:
            if isinstance(message, SystemMessage):
                message.content = system_prompt
                messages += [human_message]
                found_system_message = message
                break

        if not found_system_message:
            messages += [system_message, human_message]

        result = self.model_with_tools.invoke(messages)

        if hasattr(result, "content") and result.content:
            job_result = json.loads(result.content)
        else:
            job_result = {
                "jobs": [],
            }

        print("\n=================", result, f"{type(result)} \n", job_result, "\n")

        return {
            "messages": [result],
        }

    def process_job_condition(self, state: State):
        if (
            hasattr(state["messages"][-1], "tool_calls")
            and state["messages"][-1].tool_calls
        ):
            return "tools_2"
        return "END"

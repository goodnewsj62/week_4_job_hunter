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
        self.model = init_chat_model("gpt-4o-mini")
        self.model_with_tools = self.model.bind_tools(
            self.tools, strict=True, response_format=JobMatchAgentResponse
        )

    def create_node(self, state: State):

        print(
            "\n++++++++++++ jobs", {json.dumps(state["job_result"]["jobs"], indent=4)}
        )

        system_prompt = f"""
            You are an expert job–candidate matching system.

            Your task is to evaluate how well a candidate fits each job role based on their resume and experience.

            Inputs:
            - Use the `read_file` tool to load:
            • Candidate experience from: {self.path_to_experience}
            • Candidate resume from: {self.path_to_resume}
            - Evaluate the job list: {json.dumps(state["job_result"]["jobs"], indent=4)}

            For each job:
            1. Compare the job requirements against the candidate’s skills, experience, and background.
            2. Assign a fit score from 0–10, where:
            - 0 = very poor fit, unlikely to be selected
            - 10 = excellent fit, highly likely to be selected
            3. Briefly justify each score in one short sentence.

            Output:
            - Remove jobs with a score below 7.
            - Sort the remaining jobs by score in descending order.
            - Return the final list with job title, score, and justification only.

        """
        found_system_message = None
        for message in state["messages"]:
            if isinstance(message, SystemMessage):
                message.content = system_prompt
                found_system_message = message
                break

        messages = state["messages"]
        human_message = HumanMessage(
            content="""Select the jobs where i would likely be called back for the next step of interview,  
                    prepare a file JOBS.md with all the information i need to know and apply for the job """
        )
        if not found_system_message:
            messages += [SystemMessage(content=system_prompt), human_message]
        elif found_system_message and found_system_message.content != system_prompt:
            messages += [human_message]

        result = self.model_with_tools.invoke(messages)

        if type(result) == "str":
            job_result = json.loads(result)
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

from langchain.tools import tool
from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from langchain_community.tools.playwright.utils import create_async_playwright_browser
from langchain_community.utilities import GoogleSerperAPIWrapper
from playwright.async_api import async_playwright


async def get_browser_tools():
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(headless=False)
    toolkit = PlayWrightBrowserToolkit.from_browser(async_browser=browser)

    return toolkit.get_tools(), browser, playwright


@tool
def read_file(file_path: str) -> str:
    """Read the content of a file when provided with the file path"""
    with open(file_path, "r") as file:
        return file.read()


@tool
def write_file(file_path: str, content: str):
    """Write the content to a file when provided with the file path and content"""
    with open(file_path, "w") as file:
        file.write(content)


@tool
def search_tool(query: str) -> str:
    """Search google for the given query"""
    google_search = GoogleSerperAPIWrapper()
    return google_search.run(query)

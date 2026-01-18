import asyncio

from langchain.tools import tool
from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from langchain_community.tools.playwright.utils import create_async_playwright_browser
from langchain_community.utilities import GoogleSerperAPIWrapper
from playwright.async_api import async_playwright


def patch_tool_navigation_wait(tool_instance):
    """
    Patch a tool to handle navigation race conditions by waiting and retrying.

    This fixes the error: "Unable to retrieve content because the page is navigating
    and changing the content" by catching the error, waiting for navigation to complete,
    and retrying the operation.

    Args:
        tool_instance: The tool to patch

    Returns:
        The patched tool instance
    """
    if not hasattr(tool_instance, "_arun"):
        return tool_instance

    original_arun = tool_instance._arun

    async def patched_arun(*args, **kwargs):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return await original_arun(*args, **kwargs)
            except Exception as e:
                error_msg = str(e).lower()
                # Check if it's the navigation error
                if "navigating and changing" in error_msg or (
                    "navigation" in error_msg and attempt < max_retries - 1
                ):
                    # Wait for navigation to complete with progressive backoff
                    wait_time = (
                        1 + attempt
                    )  # 1 second first retry, 2 seconds second retry
                    await asyncio.sleep(wait_time)
                    continue
                # If not navigation error or out of retries, raise
                raise

    tool_instance._arun = patched_arun
    return tool_instance


async def get_browser_tools(timeout_ms: int = 120000):
    """
    Get browser tools with configurable timeout.

    Args:
        timeout_ms: Timeout in milliseconds for browser operations (default: 60000 = 120 seconds)

    Returns:
        Tuple of (tools, browser, playwright)
    """
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(headless=False)

    toolkit = PlayWrightBrowserToolkit.from_browser(async_browser=browser)

    tools = toolkit.get_tools()

    for tool in tools:
        # Configure timeout settings
        if hasattr(tool, "playwright_timeout"):
            tool.playwright_timeout = timeout_ms

        elif hasattr(tool, "timeout"):
            tool.timeout = timeout_ms

        elif hasattr(tool, "sync_browser"):
            if hasattr(tool.sync_browser, "timeout"):
                tool.sync_browser.timeout = timeout_ms

        elif hasattr(tool, "async_browser"):
            if hasattr(tool.async_browser, "timeout"):
                tool.async_browser.timeout = timeout_ms

        # Patch tools that read page content to handle navigation race conditions
        tool_name = tool.name.lower() if hasattr(tool, "name") else ""
        if any(
            keyword in tool_name
            for keyword in ["extract", "hyperlink", "content", "text", "get"]
        ):
            patch_tool_navigation_wait(tool)

    return tools, browser, playwright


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

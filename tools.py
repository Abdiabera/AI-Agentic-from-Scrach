# HTTP and time utilities used by the research tools.
# This comment describes the purpose of the imports and utilities in this file.
import requests
# Import requests to send HTTP requests to external APIs and web services.
from datetime import datetime
# Import datetime so the save function can add timestamps to research output.

# LangChain wrappers expose Python functions to an agent.
# This comment introduces the LangChain Tool import below.
from langchain_core.tools import Tool
# Import LangChain's Tool class to wrap Python functions for use by an agent.

# Provides DuckDuckGo web-search functionality.
# This comment introduces the DuckDuckGo search wrapper import below.
from langchain_community.tools import DuckDuckGoSearchRun
# Import LangChain's DuckDuckGo search tool for web searches.

# Identifies this application to the Wikipedia API.
# This comment explains that HEADERS gives Wikipedia identifying request metadata.
HEADERS = {"User-Agent": "ResearchAgent/1.0 (learning project)"}
# Set the User-Agent header sent with all Wikipedia requests.


def save_to_txt(data: str, filename: str = "research_output.txt"):
# Define a function that appends text data to a file with a default filename.
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# Create a timestamp using the current date and time in year-month-day hour format.
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"
# Build the formatted output block containing a heading, timestamp, and supplied data.
    with open(filename, "a", encoding="utf-8") as f:
# Open the requested file in append mode with UTF-8 encoding.
        f.write(formatted_text)
# Append the formatted research text to the open file.
    return f"Data successfully saved to {filename}"
# Return a confirmation message containing the destination filename.


def wiki_search(query: str) -> str:
# Define a function that accepts a search query and returns a Wikipedia summary string.
    try:
# Begin exception handling for the Wikipedia lookup operation.
        r = requests.get(
# Send an HTTP GET request and store the response in r.
            "https://en.wikipedia.org/w/api.php",
# Use Wikipedia's public API endpoint for the request.
            params={
# Supply the API query parameters in a dictionary.
                "action": "query",
# Specify that the request should query Wikipedia data.
                "format": "json",
# Request the API response in JSON format.
                "generator": "search",
# Use Wikipedia search results as the source of pages.
                "gsrsearch": query[:300],
# Search for the query, limiting it to 300 characters.
                "gsrlimit": 1,
# Return at most one matching Wikipedia page.
                "prop": "extracts",
# Request introductory page extracts in the response.
                "exintro": 1,
# Limit the extract to introductory text.
                "explaintext": 1,
# Request the extract as plain text rather than HTML.
            },
# End the API parameters dictionary.
            headers=HEADERS,
# Include the identifying User-Agent header in the request.
            timeout=15,
# Stop waiting for the request after 15 seconds.
        )
# End the requests.get call.
        r.raise_for_status()
# Raise an exception if the HTTP response status indicates an error.
        pages = r.json().get("query", {}).get("pages", {})
# Parse the JSON response and retrieve its dictionary of pages.
        if not pages:
# Check whether no matching Wikipedia pages were returned.
            return "No Wikipedia page found."
# Return a message when the search has no results.
        page = next(iter(pages.values()))
# Select the first page returned in the pages dictionary.
        return f"Title: {page.get('title')}\nSummary: {page.get('extract', '')[:1000]}"
# Return the page title and a summary truncated to 1000 characters.
    except Exception as e:
# Catch any lookup or parsing exception and store it in e.
        return f"Wikipedia lookup failed: {e}"
# Return an error message that includes the caught exception details.


def web_search(query: str) -> str:
# Define a function that accepts a query and returns web-search results.
    try:
# Begin exception handling for the web search operation.
        return DuckDuckGoSearchRun().run(query)
# Instantiate the DuckDuckGo tool and run it with the supplied query.
    except Exception as e:
# Catch any exception raised during the web search and store it in e.
        return f"Web search failed: {e}"
# Return an error message that includes the caught exception details.


save_tool = Tool(
# Create and assign a LangChain tool for saving text to a file.
    name="save_text_to_file",
# Name the tool so an agent can identify and invoke it.
    func=save_to_txt,
# Bind the save_to_txt function as the tool's implementation.
    description="Saves structured research data to a text file.",
# Describe the save tool's purpose for the agent.
)
# Close the save_tool Tool constructor.

search_tool = Tool(
# Create and assign a LangChain tool for performing web searches.
    name="search",
# Name the tool search for use by the agent.
    func=web_search,
# Bind the web_search function as the tool's implementation.
    description="Search the web for information",
# Describe the web-search tool's purpose for the agent.
)
# Close the search_tool Tool constructor.

wiki_tool = Tool(
# Create and assign a LangChain tool for Wikipedia lookups.
    name="wikipedia",
# Name the tool wikipedia for use by the agent.
    func=wiki_search,
# Bind the wiki_search function as the tool's implementation.
    description="Look up a topic on Wikipedia and return a short summary.",
# Describe the Wikipedia tool's purpose for the agent.
    handle_tool_error=True,
# Tell LangChain to handle tool errors according to its tool-error mechanism.
)
# Close the wiki_tool Tool constructor.
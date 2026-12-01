from pydantic import BaseModel  # Provides the schema base class for validated response data.
from langchain_ollama import ChatOllama  # Imports the Ollama chat-model integration.
from langchain_core.prompts import ChatPromptTemplate  # Builds the agent's message prompt.
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor  # Creates and runs a tool-calling agent.

from tools import search_tool, wiki_tool, save_tool  # Imports the research and saving tools.

MODEL = "llama3.2:3b"  # Selects the local model; change to "llama3.1" after pulling it.


class ResearchResponse(BaseModel):  # Defines the structured format returned after research.
    topic: str  # Stores the subject being researched.
    summary: str  # Stores the plain-language research summary.
    sources: list[str]  # Stores source references found in the research text.
    tools_used: list[str]  # Stores the names of tools used by the agent.


llm = ChatOllama(model=MODEL, temperature=0)  # Creates a deterministic local chat model.

prompt = ChatPromptTemplate.from_messages(  # Creates the messages supplied to the agent.
    [
        (
            "system",
            "You are a research assistant. Only use tools when the user asks about "
            "a real topic. Search for exactly what the user asked, never for other "
            "topics. If the message is a greeting or small talk (like 'hi' or "
            "'what up'), reply in one short sentence and do NOT use any tools. "
            "After researching, write a clear plain-text summary.",
        ),  # Sets the agent's research and small-talk behavior.
        ("placeholder", "{chat_history}"),  # Allows prior conversation messages in the prompt.
        ("human", "{query}"),  # Inserts the user's current question.
        ("placeholder", "{agent_scratchpad}"),  # Inserts the agent's tool-use reasoning state.
    ]
)

tools = [search_tool, wiki_tool, save_tool]  # Makes the available research tools explicit.
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)  # Connects the model, prompt, and tools.
agent_executor = AgentExecutor(  # Configures execution of the tool-calling agent.
    agent=agent,  # Uses the configured agent.
    tools=tools,  # Provides the tools the executor may run.
    verbose=True,  # Prints execution details for visibility.
    max_iterations=4,  # Limits the number of agent/tool cycles.
    handle_parsing_errors=True,  # Lets the agent recover from output parsing errors.
    return_intermediate_steps=True,  # Returns tool calls so they can be recorded.
)

structured_llm = llm.with_structured_output(ResearchResponse)  # Constrains model output to the response schema.


def research(query: str):  # Runs research for a user's query and formats the result.
    result = agent_executor.invoke({"query": query})  # Invokes the agent with the supplied question.
    text = result["output"]  # Extracts the agent's final response.
    if isinstance(text, list):  # Handles responses returned as content blocks.
        text = text[0]["text"]  # Extracts the text from the first content block.

    tools_used = sorted({action.tool for action, _ in result["intermediate_steps"]})  # Collects distinct tools used.
    if not tools_used:  # Checks whether this was small talk rather than research.
        return text  # Returns a plain reply when no tools were needed.

    structured = structured_llm.invoke(  # Converts researched text into the response schema.
        "Fill in the fields from this research. Only list sources that appear "
        f"in the text.\n\nQuestion: {query}\n\nResearch:\n{text}"
    )
    structured.tools_used = tools_used  # Adds the tools recorded during agent execution.
    return structured  # Returns the completed structured response.

if __name__ == "__main__":  # Runs the interactive loop only when this file is executed directly.
    print("Abdi's Research Assistant. Type 'stop' to quit.\n")  # Displays the startup message.
    while True:  # Repeats until the user enters a quit command.
        query = input("What can I help you research? ").strip()  # Reads and trims the user's query.
        if query.lower() in ("stop", "exit", "quit"):  # Checks for supported exit commands.
            print("Goodbye!")  # Displays the exit message.
            break  # Ends the interactive loop.
        if not query:  # Checks whether the input is empty.
            continue  # Prompts the user again without running research.
        try:  # Catches errors so the interactive session can continue.
            print("\n", research(query), "\n")  # Runs research and prints its result.
        except Exception as e:  # Handles exceptions raised during research.
            print("Error:", e, "\n")  # Displays the error message.
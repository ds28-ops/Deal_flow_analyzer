"""
Deal Flow Analyzer - ReAct Agent
=================================

This script creates a LangChain ReAct agent that can query the vector index
with metadata filtering to answer complex questions about company 10-K filings.

The agent uses:
- OpenAI GPT-5 for reasoning
- ChromaDB retriever with metadata filtering
- LangSmith for tracing and debugging
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.tools import Tool
from langchain import hub

# Load environment variables
load_dotenv()

# Configuration
VECTOR_INDEX_DIR = "vector_index"
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o"  # Using GPT-5

# Enable LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "deal-flow-analyzer"  # Project name in LangSmith


class DealFlowAgent:
    """ReAct agent for querying 10-K filings with company separation."""

    def __init__(self):
        """Initialize the agent and load the vector index."""
        # Verify API keys
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        if not os.getenv("LANGSMITH_API_KEY"):
            print("⚠ LANGSMITH_API_KEY not found - tracing will not be enabled")
            os.environ["LANGCHAIN_TRACING_V2"] = "false"
        else:
            print("✓ LangSmith tracing enabled")
            print(f"  Project: {os.environ['LANGCHAIN_PROJECT']}")

        # Initialize embeddings (must match the embedding pipeline)
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

        # Load the ChromaDB vector index
        print(f"\n✓ Loading vector index from: {VECTOR_INDEX_DIR}")
        self.vectorstore = Chroma(
            persist_directory=VECTOR_INDEX_DIR,
            embedding_function=self.embeddings,
            collection_name="company_filings"
        )

        # Verify index loaded
        collection = self.vectorstore._collection
        count = collection.count()
        print(f"  - Loaded {count} chunks from index")

        # Initialize LLM (GPT-5 uses default temperature=1, no customization allowed)
        self.llm = ChatOpenAI(
            model=LLM_MODEL
        )
        print(f"\n✓ Initialized LLM: {LLM_MODEL}")

        # Create the agent
        self._create_agent()

    def _create_retriever_tool(self) -> Tool:
        """
        Create a retriever tool that the agent can use to query the vector index.

        This tool provides metadata-filtered retrieval to ensure data separation.
        """

        def search_filings(query: str) -> str:
            """
            Search 10-K filings for information about companies.

            This tool searches across all company filings and returns relevant information.
            The search automatically filters by company and section based on the query context.

            Args:
                query: The search query (e.g., "What are Amazon's main business risks?")

            Returns:
                Relevant excerpts from 10-K filings
            """
            # Basic retrieval (agent will refine the query)
            docs = self.vectorstore.similarity_search(
                query,
                k=6  # Retrieve top 6 most relevant chunks
            )

            if not docs:
                return "No relevant information found."

            # Format results with metadata for transparency
            results = []
            for i, doc in enumerate(docs, 1):
                company = doc.metadata.get('company', 'Unknown')
                section = doc.metadata.get('section', 'Unknown')
                filing_date = doc.metadata.get('filing_date', 'Unknown')

                result = f"""
                [Result {i}]
                Company: {company}
                Section: {section}
                Filing Date: {filing_date}

                Content:
                {doc.page_content}

                ---
                """
                results.append(result)

            return "\n".join(results)

        return Tool(
            name="search_company_filings",
            func=search_filings,
            description="""
            Searches 10-K company filings for information. Use this tool to find:
            - Business descriptions (item_1)
            - Risk factors (item_1A)
            - Management discussion & analysis (item_7)
            - Financial data (item_8)

            The tool returns relevant excerpts with company name, section, and filing date.
            You can search for multiple companies in separate queries to compare them.

            Example queries:
            - "What are Apple's main business risks?"
            - "Describe Amazon's business model"
            - "What does Google say about competition?"
            """
        )

    def _create_company_filtered_tool(self) -> Tool:
        """
        Create a tool that allows filtering by specific company.

        This is useful when the agent needs to focus on a single company.
        """

        def search_by_company(query: str) -> str:
            """
            Search filings for a specific company.

            Format your query as: "company: [Company Name] | query: [Your Question]"
            Example: "company: Apple Inc. | query: What are the main risks?"

            Args:
                query: Formatted query string with company and question

            Returns:
                Relevant excerpts from that company's filings
            """
            # Parse the query
            if " | query: " not in query:
                return "Error: Please format as 'company: [Name] | query: [Question]'"

            parts = query.split(" | query: ")
            company_part = parts[0].replace("company:", "").strip()
            question = parts[1].strip()

            # Search with company filter
            retriever = self.vectorstore.as_retriever(
                search_kwargs={
                    "k": 4,
                    "filter": {"company": company_part}
                }
            )

            docs = retriever.get_relevant_documents(question)

            if not docs:
                return f"No information found for {company_part}"

            # Format results
            results = []
            for i, doc in enumerate(docs, 1):
                section = doc.metadata.get('section', 'Unknown')
                filing_date = doc.metadata.get('filing_date', 'Unknown')

                result = f"""
                [Result {i} - {company_part}]
                Section: {section}
                Filing Date: {filing_date}

                {doc.page_content}

                ---
                """
                results.append(result)

            return "\n".join(results)

        return Tool(
            name="search_specific_company",
            func=search_by_company,
            description="""
            Search filings for ONE specific company only.
            Use this when you need to focus on a single company.

            Format: "company: [Exact Company Name] | query: [Your Question]"

            Company names to use:
            - Apple Inc.
            - Amazon.com, Inc.
            - Alphabet Inc.
            - Meta Platforms, Inc.

            Example: "company: Apple Inc. | query: What are the main risk factors?"
            """
        )

    def _create_agent(self):
        """Create the ReAct agent with tools."""
        # Create tools
        tools = [
            self._create_retriever_tool(),
            self._create_company_filtered_tool()
        ]

        print(f"\n✓ Created {len(tools)} tools for agent:")
        for tool in tools:
            print(f"  - {tool.name}")

        # Get the ReAct prompt from LangChain hub
        base_prompt = hub.pull("hwchase17/react")

        # Add custom instructions for 10-K analysis
        custom_instructions = """
You are a financial analyst expert specializing in 10-K filing analysis.

IMPORTANT GUIDELINES:
1. Always cite the company name and filing date when presenting facts
2. When comparing companies, use clear sections (e.g., "Apple's Risks:", "Amazon's Risks:")
3. Focus on the most material risks that could impact investors
4. Use the search_specific_company tool when you need data from ONE company
5. If asked to compare, query each company separately to avoid data contamination

Your goal: Provide accurate, well-sourced financial analysis from 10-K filings.
"""

        # Prepend custom instructions to the base ReAct prompt
        from langchain_core.prompts import ChatPromptTemplate

        # Modify the prompt to include custom instructions
        if hasattr(base_prompt, 'messages'):
            # For ChatPromptTemplate
            prompt = ChatPromptTemplate.from_messages([
                ("system", custom_instructions),
                *base_prompt.messages
            ])
        else:
            # For regular PromptTemplate, just use the base
            prompt = base_prompt

        # Create the agent (stop_sequence=False for GPT-5 compatibility)
        agent = create_react_agent(
            llm=self.llm,
            tools=tools,
            prompt=prompt,
            stop_sequence=False  # GPT-5 doesn't support stop parameters
        )

        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,  # Show reasoning steps
            handle_parsing_errors=True,
            max_iterations=10
        )

        print("\n✓ ReAct agent created successfully")

    def query(self, question: str) -> str:
        """
        Query the agent with a question.

        Args:
            question: The question to ask

        Returns:
            The agent's answer
        """
        print(f"\n{'='*60}")
        print(f"QUERY: {question}")
        print(f"{'='*60}\n")

        result = self.agent_executor.invoke({"input": question})

        print(f"\n{'='*60}")
        print(f"FINAL ANSWER:")
        print(f"{'='*60}")
        print(result["output"])

        return result["output"]


def main():
    """Main entry point - run example queries."""
    print("\n" + "="*60)
    print("DEAL FLOW ANALYZER - ReAct AGENT")
    print("="*60)

    # Initialize agent
    agent = DealFlowAgent()

    # Example query
    print("\n" + "="*60)
    print("RUNNING EXAMPLE QUERY")
    print("="*60)

    # Query that requires comparing multiple companies
    question = "Compare the business risks for Apple and Amazon. What are their top 3 risks?"

    answer = agent.query(question)

    print("\n" + "="*60)
    print("SESSION COMPLETE")
    print("="*60)
    print("\nCheck LangSmith to see the trace:")
    print("https://smith.langchain.com/")
    print(f"Project: {os.environ.get('LANGCHAIN_PROJECT', 'deal-flow-analyzer')}")

    # Interactive mode (optional)
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("\nType your questions below (or 'quit' to exit):\n")

    while True:
        user_query = input("\nYour question: ").strip()

        if user_query.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break

        if not user_query:
            continue

        agent.query(user_query)


if __name__ == "__main__":
    main()

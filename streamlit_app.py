"""
Deal Flow Analyzer - Streamlit Frontend
========================================

Beautiful web interface for querying 10-K filings with an AI agent.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.tools import Tool
from langchain import hub
from langchain.callbacks.base import BaseCallbackHandler
from typing import Any, Dict

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Deal Flow Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main title styling */
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 0.5rem;
    }

    /* Subtitle styling */
    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Thought bubble styling */
    .thought-box {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }

    /* Action styling */
    .action-box {
        background: linear-gradient(135deg, #f093fb15 0%, #f5576c15 100%);
        border-left: 4px solid #f093fb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }

    /* Observation styling */
    .observation-box {
        background: linear-gradient(135deg, #4facfe15 0%, #00f2fe15 100%);
        border-left: 4px solid #4facfe;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }

    /* Final answer styling */
    .final-answer {
        background: linear-gradient(135deg, #43e97b15 0%, #38f9d715 100%);
        border: 2px solid #43e97b;
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin: 1rem 0;
        font-size: 1.05rem;
    }

    /* Example question cards */
    .example-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        cursor: pointer;
        transition: all 0.3s;
    }

    .example-card:hover {
        background: #f3f4f6;
        border-color: #667eea;
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea05 0%, #764ba205 100%);
    }

    /* Metrics styling */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
VECTOR_INDEX_DIR = "vector_index"
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o"

# Enable LangSmith tracing (optional)
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "deal-flow-analyzer"


class StreamlitCallbackHandler(BaseCallbackHandler):
    """Custom callback handler to capture agent steps for display."""

    def __init__(self):
        self.thoughts = []
        self.actions = []
        self.observations = []
        self.current_step = 0

    def on_agent_action(self, action: Any, **kwargs) -> None:
        """Capture agent actions."""
        self.actions.append({
            'step': self.current_step,
            'tool': action.tool,
            'input': action.tool_input,
            'log': action.log
        })

    def on_tool_end(self, output: str, **kwargs) -> None:
        """Capture tool outputs."""
        self.observations.append({
            'step': self.current_step,
            'output': output
        })
        self.current_step += 1


@st.cache_resource
def initialize_agent():
    """Initialize the agent and vector store (cached for performance)."""

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        st.error("⚠️ OPENAI_API_KEY not found in environment variables!")
        st.stop()

    # Initialize embeddings
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Load vector store
    with st.spinner("🔄 Loading vector index..."):
        vectorstore = Chroma(
            persist_directory=VECTOR_INDEX_DIR,
            embedding_function=embeddings,
            collection_name="company_filings"
        )

    # Initialize LLM
    llm = ChatOpenAI(model=LLM_MODEL)

    # Create retriever tool
    def search_filings(query: str) -> str:
        """Search 10-K filings for information about companies."""
        docs = vectorstore.similarity_search(query, k=6)

        if not docs:
            return "No relevant information found."

        results = []
        for i, doc in enumerate(docs, 1):
            company = doc.metadata.get('company', 'Unknown')
            section = doc.metadata.get('section', 'Unknown')
            filing_date = doc.metadata.get('filing_date', 'Unknown')

            result = f"""[Result {i}]
Company: {company}
Section: {section}
Filing Date: {filing_date}

Content:
{doc.page_content}

---"""
            results.append(result)

        return "\n".join(results)

    # Create company-filtered tool
    def search_by_company(query: str) -> str:
        """Search filings for a specific company."""
        if " | query: " not in query:
            return "Error: Please format as 'company: [Name] | query: [Question]'"

        parts = query.split(" | query: ")
        company_part = parts[0].replace("company:", "").strip()
        question = parts[1].strip()

        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": 4,
                "filter": {"company": company_part}
            }
        )

        docs = retriever.get_relevant_documents(question)

        if not docs:
            return f"No information found for {company_part}"

        results = []
        for i, doc in enumerate(docs, 1):
            section = doc.metadata.get('section', 'Unknown')
            filing_date = doc.metadata.get('filing_date', 'Unknown')

            result = f"""[Result {i} - {company_part}]
Section: {section}
Filing Date: {filing_date}

{doc.page_content}

---"""
            results.append(result)

        return "\n".join(results)

    # Create tools
    tools = [
        Tool(
            name="search_company_filings",
            func=search_filings,
            description="""Searches 10-K company filings for information. Use this to find business descriptions, risk factors, MD&A, and financial data. Returns excerpts with company name, section, and filing date."""
        ),
        Tool(
            name="search_specific_company",
            func=search_by_company,
            description="""Search filings for ONE specific company. Format: "company: [Exact Company Name] | query: [Question]". Company names: Apple Inc., Amazon.com, Inc., Alphabet Inc., Meta Platforms, Inc."""
        )
    ]

    # Get ReAct prompt and create agent with custom instructions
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

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt,
        stop_sequence=False
    )

    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10
    )

    # Get index stats
    collection = vectorstore._collection
    count = collection.count()

    return agent_executor, count


def parse_agent_output(output: str) -> list:
    """Parse the verbose agent output into structured steps."""
    steps = []
    lines = output.split('\n')

    current_step = {}
    current_type = None

    for line in lines:
        line = line.strip()

        if line.startswith('Thought:'):
            if current_step:
                steps.append(current_step)
            current_step = {'type': 'thought', 'content': line.replace('Thought:', '').strip()}
            current_type = 'thought'

        elif line.startswith('Action:'):
            if current_type == 'thought':
                current_step['action'] = line.replace('Action:', '').strip()
            else:
                if current_step:
                    steps.append(current_step)
                current_step = {'type': 'action', 'content': line.replace('Action:', '').strip()}
            current_type = 'action'

        elif line.startswith('Action Input:'):
            current_step['action_input'] = line.replace('Action Input:', '').strip()

        elif line.startswith('Observation:'):
            if current_step:
                steps.append(current_step)
            current_step = {'type': 'observation', 'content': line.replace('Observation:', '').strip()}
            current_type = 'observation'

        elif line.startswith('Final Answer:'):
            if current_step:
                steps.append(current_step)
            current_step = {'type': 'final', 'content': line.replace('Final Answer:', '').strip()}
            current_type = 'final'

        elif current_type and line:
            current_step['content'] = current_step.get('content', '') + ' ' + line

    if current_step:
        steps.append(current_step)

    return steps


def main():
    """Main Streamlit app."""

    # Title
    st.markdown('<h1 class="main-title">📊 Deal Flow Analyzer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered 10-K Financial Filings Analysis</p>', unsafe_allow_html=True)

    # Initialize agent
    agent_executor, doc_count = initialize_agent()

    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 About")
        st.markdown("""
        This AI agent analyzes 10-K filings using:
        - **GPT-4o** for reasoning
        - **ChromaDB** for vector search
        - **Metadata filtering** for data separation
        """)

        st.markdown("---")

        st.markdown("### 📈 Index Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Chunks", doc_count)
        with col2:
            st.metric("Companies", 4)

        st.markdown("---")

        st.markdown("### 🏢 Available Companies")
        companies = [
            "🍎 Apple Inc.",
            "📦 Amazon.com, Inc.",
            "🔍 Alphabet Inc.",
            "👥 Meta Platforms, Inc."
        ]
        for company in companies:
            st.markdown(f"- {company}")

        st.markdown("---")

        st.markdown("### 💡 Example Questions")
        st.markdown("""
        - Compare risks between companies
        - Analyze business strategies
        - Review competitive positioning
        - Examine MD&A disclosures
        """)

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### 💬 Ask a Question")

    with col2:
        show_reasoning = st.checkbox("Show Agent Reasoning", value=True)

    # Example questions
    with st.expander("📝 Click for Example Questions"):
        examples = [
            "Compare the business risks for Apple and Amazon. What are their top 3 risks?",
            "What is Apple's main business strategy according to their 10-K?",
            "How does Meta describe competition in their industry?",
            "Compare the revenue streams of Apple and Amazon",
            "What are the key risks Google faces in AI development?"
        ]

        for i, example in enumerate(examples):
            if st.button(example, key=f"example_{i}", use_container_width=True):
                st.session_state.selected_question = example

    # Question input
    question = st.text_area(
        "Enter your question:",
        value=st.session_state.get('selected_question', ''),
        height=100,
        placeholder="e.g., Compare the business risks for Apple and Amazon..."
    )

    # Clear button
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        submit_button = st.button("🚀 Analyze", type="primary", use_container_width=True)
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.selected_question = ""
            st.rerun()

    # Process query
    if submit_button and question:
        with st.spinner("🤔 Agent is thinking..."):
            try:
                # Create a container for real-time updates
                reasoning_container = st.container()

                # Execute agent
                import io
                import sys
                from contextlib import redirect_stdout

                # Capture verbose output
                f = io.StringIO()
                with redirect_stdout(f):
                    result = agent_executor.invoke({"input": question})

                verbose_output = f.getvalue()

                # Display reasoning if enabled
                if show_reasoning:
                    with reasoning_container:
                        st.markdown("### 🧠 Agent Reasoning Process")

                        # Parse and display steps
                        steps = parse_agent_output(verbose_output)

                        for i, step in enumerate(steps):
                            step_type = step.get('type', '')
                            content = step.get('content', '')

                            if step_type == 'thought':
                                st.markdown(f"""
                                <div class="thought-box">
                                    <strong>💭 Thought {i+1}:</strong><br>
                                    {content}
                                </div>
                                """, unsafe_allow_html=True)

                            elif step_type == 'action':
                                action_input = step.get('action_input', '')
                                st.markdown(f"""
                                <div class="action-box">
                                    <strong>⚡ Action:</strong> {content}<br>
                                    <strong>Input:</strong> {action_input}
                                </div>
                                """, unsafe_allow_html=True)

                            elif step_type == 'observation':
                                with st.expander(f"👁️ Observation {i+1}", expanded=False):
                                    st.text(content[:500] + "..." if len(content) > 500 else content)

                # Display final answer
                st.markdown("---")
                st.markdown("### ✨ Final Answer")
                st.markdown(f"""
                <div class="final-answer">
                    {result['output']}
                </div>
                """, unsafe_allow_html=True)

                # Success message
                st.success("✅ Analysis complete!")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                with st.expander("Show error details"):
                    st.exception(e)


if __name__ == "__main__":
    main()

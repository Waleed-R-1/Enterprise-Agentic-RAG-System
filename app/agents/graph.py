from langgraph.graph import StateGraph,END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node

# 1 Init state graph
workflow=StateGraph(AgentState)


# 2 define nodes
workflow.add_node("planner",planner_node)
workflow.add_node("retriever",retrieve_node)
workflow.add_node("responder",generate_node)

# 3 define edges & routing logic


def route_planner(state:AgentState):
    """
    Routes the workflow based on the planner's decision
    """

    if state["current_query"] in ("CONVERSATIONAL", "OUT_OF_SCOPE"):
       return "responder"
    return "retriever"

workflow.set_entry_point("planner")


# Condiitonal Edge: planner-> router -> (retriever or responder)


workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever":"retriever",
        "responder":"responder"
    }
)
workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)

checkpointer = MemorySaver()

rag_agent = workflow.compile(checkpointer=checkpointer)


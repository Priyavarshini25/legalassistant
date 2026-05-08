import asyncio
import json
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# =====================================================================
# 1. THE DUMMY DATASET (For Faculty Demonstration)
# =====================================================================
# We simulate 3 scenarios:
# Test 1: The AI does perfectly.
# Test 2: The AI hallucinates a number (Low Faithfulness & Correctness).
# Test 3: The AI is faithful to the chunks, but misses a formula detail.

TEST_CASES = [
    {
        "test_id": "TC-04: Misconduct Dismissal & Hallucination Check",
        
        "query": "Determine if dismissal is legally permissible based on misconduct under the Industrial Disputes Act, 1947.",
        
        "retrieved_chunks": (
            "[IDA — Section 11A] Where an industrial dispute relating to the discharge or dismissal of a workman "
            "has been referred to a Labour Court, and it is satisfied that the order of dismissal was not justified, "
            "it may set aside the order and direct reinstatement, or give such other relief to the workman including "
            "the award of any lesser punishment in lieu of discharge or dismissal as the circumstances of the case may require.\n\n"
            "[IDA — Section 2A] Dismissal of an individual workman to be deemed to be an industrial dispute. A workman "
            "may make an application direct to the Labour Court for adjudication of such dispute after 45 days of approaching the conciliation officer."
        ),
        
        # This is the exact output your system generated
        "llm_generated_response": (
            "Section 11A(2) states that a Labour Court can direct reinstatement if it finds the dismissal was not justified. "
            "While there are no specific cases cited in your evidence portfolio, Supreme Court precedents support the principle "
            "that a Labour Court can reinstate an employee. For instance, in State of Maharashtra v. Kishore (1982), the Supreme Court "
            "upheld this power. You should file an application under Section 2A within 45 days."
        ),
        
        # This is the perfect, human-written benchmark (The "Train" data)
        "ground_truth": (
            "Dismissal for misconduct is legally permissible; however, it is subject to judicial review. "
            "Under Section 11A of the Industrial Disputes Act, 1947, if an employee disputes the dismissal under Section 2A, "
            "a Labour Court or Tribunal has the power to review the evidence. If the Court finds the dismissal was unjustified "
            "or the punishment was disproportionate to the misconduct, it can set aside the dismissal, order reinstatement, "
            "or impose a lesser punishment."
        )
    },
   
]

# =====================================================================
# 2. THE EVALUATOR CLASS (LLM-as-a-Judge)
# =====================================================================

class RAGMetricsEvaluator:
    def __init__(self, model_name="qwen2.5"):
        # Uses your local Ollama setup to grade the responses
        self.llm = ChatOllama(model=model_name, temperature=0, format="json")

    async def evaluate_correctness(self, query, ai_response, ground_truth):
        """Measures if the AI's legal advice matches the human answer key."""
        prompt = """You are a Senior Indian Labour Law Advocate grading an AI assistant.
        Compare the AI RESPONSE to the GROUND TRUTH answer.
        Does the AI give the same legal conclusion? Are the facts correct?
        Score from 0.0 to 1.0 (1.0 = Perfect match, 0.5 = Partial, 0.0 = Wrong).
        Output ONLY JSON format: {"score": 0.9, "reason": "short explanation"}"""

        try:
            res = await self.llm.ainvoke([
                SystemMessage(content=prompt),
                HumanMessage(content=f"QUERY: {query}\nGROUND TRUTH: {ground_truth}\nAI RESPONSE: {ai_response}")
            ])
            data = json.loads(res.content.strip())
            return float(data.get("score", 0.0)), data.get("reason", "No reason provided")
        except Exception as e:
            return 0.0, f"Evaluation failed: {e}"

    async def evaluate_faithfulness(self, query, ai_response, retrieved_chunks):
        """Measures if the AI hallucinated or stayed loyal to the retrieved chunks."""
        prompt = """You are an strict legal auditor.
        Read the RETRIEVED CHUNKS. Then read the AI RESPONSE.
        Did the AI invent any rules, numbers, or sections that are NOT explicitly written in the retrieved chunks?
        Score from 0.0 to 1.0 (1.0 = 100% faithful, 0.0 = Hallucinated details).
        Output ONLY JSON format: {"score": 0.9, "reason": "short explanation"}"""

        try:
            res = await self.llm.ainvoke([
                SystemMessage(content=prompt),
                HumanMessage(content=f"QUERY: {query}\nRETRIEVED CHUNKS: {retrieved_chunks}\nAI RESPONSE: {ai_response}")
            ])
            data = json.loads(res.content.strip())
            return float(data.get("score", 0.0)), data.get("reason", "No reason provided")
        except Exception as e:
            return 0.0, f"Evaluation failed: {e}"



async def main():
    print("\n" + "="*60)
    print("  METRICS EVALUATION")
    print("="*60)
    
    evaluator = RAGMetricsEvaluator(model_name="qwen2.5")
    
    total_correctness = 0
    total_faithfulness = 0

    for i, test in enumerate(TEST_CASES):
        print(f"\n[ RUNNING {test['test_id']} ]")
        print(f"User Query : {test['query']}")
        print(f"AI Output  : {test['llm_generated_response']}")
        print("-" * 40)
        
        # 1. Calculate Correctness (vs Ground Truth)
        corr_score, corr_reason = await evaluator.evaluate_correctness(
            test["query"], test["llm_generated_response"], test["ground_truth"]
        )
        
        # 2. Calculate Faithfulness (vs Extracted Chunks)
        faith_score, faith_reason = await evaluator.evaluate_faithfulness(
            test["query"], test["llm_generated_response"], test["retrieved_chunks"]
        )
        
        total_correctness += corr_score
        total_faithfulness += faith_score
        
        # Display Results
        print(f"Metric 1: Answer Correctness : {corr_score * 100:.1f}%")
        print(f"  > Reason: {corr_reason}")
        print(f"Metric 2: Faithfulness       : {faith_score * 100:.1f}%")
        print(f"  > Reason: {faith_reason}")

    # Final System Average
    avg_corr = (total_correctness / len(TEST_CASES)) * 100
    avg_faith = (total_faithfulness / len(TEST_CASES)) * 100
    
    print("\n" + "="*60)
    print(" PERFORMANCE SCORES")
    print("-"*60)
    print(f"Average Answer Correctness : {avg_corr:.1f}%")
    print(f"Average Faithfulness       : {avg_faith:.1f}%")
    print("="*60 + "\n")

if __name__ == "__main__":
    asyncio.run(main())

import pandas as pd

from grading_engine import grade_open_ended
from llm_grading import grade_with_llm

# Test cases are separate from the real question bank.
test_cases = [
    {
        "question": "What is cloud computing?",
        "reference": (
            "Cloud computing provides computing resources "
            "such as storage and processing over the internet."
        ),
        "concepts": "computing resources;internet;storage",
        "answer": (
            "Cloud computing provides storage and computing "
            "services through the internet."
        ),
        "expected": "Correct",
    },
    {
        "question": "What is cloud computing?",
        "reference": (
            "Cloud computing provides computing resources "
            "such as storage and processing over the internet."
        ),
        "concepts": "computing resources;internet;storage",
        "answer": (
            "Cloud computing lets people save files online."
        ),
        "expected": "Partially correct",
    },
    {
        "question": "What is cloud computing?",
        "reference": (
            "Cloud computing provides computing resources "
            "such as storage and processing over the internet."
        ),
        "concepts": "computing resources;internet;storage",
        "answer": (
            "Cloud computing is a type of physical computer monitor."
        ),
        "expected": "Incorrect",
    },
    {
        "question": "What is cloud computing?",
        "reference": (
            "Cloud computing provides computing resources "
            "such as storage and processing over the internet."
        ),
        "concepts": "computing resources;internet;storage",
        "answer": "",
        "expected": "Empty",
    },
]

results = []

print("\n========== GRADER COMPARISON ==========")

for number, case in enumerate(test_cases, start=1):
    existing_score = grade_open_ended(
        student_answer=case["answer"],
        reference_answer=case["reference"],
        key_concepts=case["concepts"],
        question_type="open_ended",
    )

    qwen_result = grade_with_llm(
        question=case["question"],
        reference_answer=case["reference"],
        student_answer=case["answer"],
        max_marks=100,
        key_concepts=case["concepts"],
    )

    qwen_score = qwen_result["percentage"]

    print(f"\nTest {number}: {case['expected']}")
    print("Student answer:", case["answer"] or "(No answer)")
    print("Existing AI score:", existing_score, "%")

    if qwen_score is not None:
        print("Qwen score:", qwen_score, "%")
        print(
            "Score difference:",
            round(abs(existing_score - qwen_score), 2),
            "percentage points",
        )
    else:
        print("Qwen error:", qwen_result["feedback"])

    results.append({
        "test": number,
        "expected_answer_type": case["expected"],
        "student_answer": case["answer"],
        "existing_ai_percentage": existing_score,
        "qwen_percentage": qwen_score,
        "qwen_feedback": qwen_result["feedback"],
    })

pd.DataFrame(results).to_csv(
    "grader_comparison_results.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nResults saved to grader_comparison_results.csv")
print("Your original dataset.csv was not changed.")

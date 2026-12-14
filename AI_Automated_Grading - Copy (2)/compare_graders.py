from grading_engine import grade_open_ended
from llm_grading import grade_with_llm

question = "What is cloud computing?"

reference_answer = (
    "Cloud computing provides computing resources "
    "such as servers, storage, and processing over the internet."
)

key_concepts = (
    "cloud computing;internet;computing resources;"
    "servers;storage;processing"
)

test_cases = [
    {
        "name": "Correct answer",
        "answer": (
            "Cloud computing provides servers, storage, "
            "and processing services over the internet."
        ),
    },
    {
        "name": "Partially correct answer",
        "answer": (
            "Cloud computing allows users to store files online."
        ),
    },
    {
        "name": "Incorrect answer",
        "answer": (
            "Cloud computing is a type of physical computer monitor."
        ),
    },
    {
        "name": "Empty answer",
        "answer": "",
    },
]

max_marks = 5

print("\n========== MULTIPLE-ANSWER GRADER COMPARISON ==========")

for case in test_cases:
    print("\n----------------------------------------")
    print("Test:", case["name"])
    print("Student answer:", case["answer"] or "[No answer]")

    # Existing AI grader
    existing_percentage = grade_open_ended(
        student_answer=case["answer"],
        reference_answer=reference_answer,
        key_concepts=key_concepts,
        question_type="open_ended",
    )

    existing_marks = existing_percentage / 100 * max_marks

    print("\nExisting AI Grader:")
    print(f"Score: {existing_marks:.2f} / {max_marks}")
    print(f"Percentage: {existing_percentage}%")

    # Local Qwen LLM grader
    print("\nQwen LLM Grader:")

    llm_result = grade_with_llm(
        question=question,
        reference_answer=reference_answer,
        student_answer=case["answer"],
        max_marks=max_marks,
        key_concepts=key_concepts,
    )

    if llm_result["score"] is not None:
        print(f"Score: {llm_result['score']:.2f} / {max_marks}")
        print(f"Percentage: {llm_result['percentage']}%")
        print("Feedback:", llm_result["feedback"])

        difference = abs(existing_marks - llm_result["score"])
        print(f"Score difference: {difference:.2f} marks")
    else:
        print("LLM error:", llm_result["feedback"])

print("\n========== TESTING COMPLETE ==========")
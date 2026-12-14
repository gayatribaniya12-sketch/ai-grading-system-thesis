
from grading_engine import grade_open_ended
from llm_grading import grade_with_llm

QUESTION = "What is cloud computing?"

REFERENCE = (
    "Cloud computing provides computing resources, "
    "such as storage and processing, over the internet."
)

KEY_CONCEPTS = "computing resources;internet;storage;processing"

TEST_CASES = [
    (
        "Correct - different wording",
        "Cloud services let users access storage and processing "
        "power online."
    ),
    (
        "Correct - detailed",
        "Cloud computing delivers servers, storage, and processing "
        "services over the internet instead of relying only on "
        "local computers."
    ),
    (
        "Partially correct",
        "Cloud computing allows people to store files online."
    ),
    (
        "Vague answer",
        "It is a technology used on the internet."
    ),
    (
        "Incorrect - unrelated device",
        "Cloud computing is a physical computer monitor."
    ),
    (
        "Incorrect - wrong definition",
        "Cloud computing is a programming language used to create websites."
    ),
    (
        "Empty answer",
        ""
    ),
]

print("\n========== EXTENDED GRADING TEST ==========")

for number, (label, answer) in enumerate(TEST_CASES, start=1):
    existing_score = grade_open_ended(
        student_answer=answer,
        reference_answer=REFERENCE,
        key_concepts=KEY_CONCEPTS,
        question_type="open_ended",
    )

    qwen_result = grade_with_llm(
        question=QUESTION,
        reference_answer=REFERENCE,
        student_answer=answer,
        max_marks=100,
        key_concepts=KEY_CONCEPTS,
    )

    print(f"\nTest {number}: {label}")
    print("Answer:", answer if answer else "(Empty)")
    print("Existing AI:", existing_score, "%")

    if qwen_result["percentage"] is not None:
        print("Qwen:", qwen_result["percentage"], "%")
        print("Qwen feedback:", qwen_result["feedback"])
    else:
        print("Qwen error:", qwen_result["feedback"])

print("\n========== TEST FINISHED ==========")

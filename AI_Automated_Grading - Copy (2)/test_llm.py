
from llm_grading import grade_with_llm

question = "What is cloud computing?"

reference_answer = (
    "Cloud computing provides computing resources "
    "such as storage and processing over the internet."
)

student_answer = (
    "Cloud computing allows users to access "
    "computing services and store data online."
)

result = grade_with_llm(
    question=question,
    reference_answer=reference_answer,
    student_answer=student_answer,
    max_marks=5,
    key_concepts="internet, computing resources, storage"
)

print("\n--- LLM Grading Test ---")
print("Question:", question)
print("Student answer:", student_answer)
print("LLM score:", result["score"], "/ 5")
print("Percentage:", result["percentage"], "%")
print("Feedback:", result["feedback"])

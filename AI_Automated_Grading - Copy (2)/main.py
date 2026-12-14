import pandas as pd
from sentence_transformers import SentenceTransformer, util

data = pd.read_csv("dataset.csv")

print("Dataset loaded successfully!")
print("Number of rows:", len(data))
print("Number of columns:", len(data.columns))

print("\nLoading AI grading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("AI grading model loaded successfully!")


# --------------------------------------------------
# MCQ Grading
# --------------------------------------------------

def grade_mcq(student_answer, reference_answer):

    student_answer = str(student_answer).strip().lower()
    reference_answer = str(reference_answer).strip().lower()

    if student_answer in reference_answer:
        return 100
    else:
        return 0


mcq_data = data[data["question_type"] == "mcq"].copy()

mcq_data["predicted_score"] = mcq_data.apply(
    lambda row: grade_mcq(
        row["student_answer"],
        row["reference_answer"]
    ),
    axis=1
)

print("\nMCQ Grading Results:")

print(
    mcq_data[
        [
            "id",
            "student_answer",
            "reference_answer",
            "predicted_score"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# Semantic Similarity
# --------------------------------------------------

def calculate_semantic_similarity(
    student_answer,
    reference_answer
):

    student_embedding = model.encode(
        str(student_answer),
        convert_to_tensor=True
    )

    reference_embedding = model.encode(
        str(reference_answer),
        convert_to_tensor=True
    )

    similarity = util.cos_sim(
        student_embedding,
        reference_embedding
    ).item()

    return similarity


# --------------------------------------------------
# Key Concept Matching
# --------------------------------------------------

def calculate_concept_score(student_answer, key_concepts):
    student_answer = str(student_answer).lower()

    concepts = [
        concept.strip().lower()
        for concept in str(key_concepts).split(";")
        if concept.strip()
    ]

    if not concepts:
        return 0

    matched = 0

    # Related words with similar meaning
    synonym_groups = {
        "computer": ["computer", "computers", "system", "systems"],
        "data": ["data", "information"],
        "protect": ["protect", "protects", "protection"],
        "attack": ["attack", "attacks", "hacker", "hackers"],
        "retrieve": ["retrieve", "retrieved", "retrieval", "access", "accessed"],
        "store": ["store", "stored", "storage"],
        "organize": ["organize", "organized", "organization"],
        "predict": ["predict", "predictions"],
        "learn": ["learn", "learning"],
        "instruction": ["instruction", "instructions"],
        "solve": ["solve", "solving"],
        "encode": ["encode", "encoded", "encryption", "encrypted"]
    }

    for concept in concepts:

        # Exact concept match
        if concept in student_answer:
            matched += 1
            continue

        concept_words = concept.split()
        concept_matched = False

        for word in concept_words:

            if len(word) <= 3:
                continue

            # Direct word match
            if word in student_answer:
                concept_matched = True
                break

            # Synonym/related-word match
            for group in synonym_groups.values():
                if word in group:
                    if any(
                        related_word in student_answer
                        for related_word in group
                    ):
                        concept_matched = True
                        break

            if concept_matched:
                break

        if concept_matched:
            matched += 0.75

    return matched / len(concepts)
# --------------------------------------------------
# Contradiction Detection
# --------------------------------------------------

def detect_contradiction(student_answer, reference_answer):
    student = str(student_answer).lower()
    reference = str(reference_answer).lower()

    # Cloud computing
    if "internet" in reference:
        if "without internet" in student:
            return True
        if "without using the internet" in student:
            return True
        if "no internet" in student:
            return True
        if "local computer" in student and "internet" not in student:
            return True

    # Algorithm
    if "steps" in reference:
        if "programming language" in student:
            return True
        if "language used to design websites" in student:
            return True

    # Database
    if "retrieved" in reference or "accessed" in reference or "managed" in reference:
        if "cannot be retrieved" in student:
            return True
        if "cannot be accessed" in student:
            return True
        if "cannot be stored" in student:
            return True
        if "cannot be stored or retrieved" in student:
            return True
        if "cannot be stored or accessed" in student:
            return True

    # Machine learning
    if "learn" in reference:
        if "without learning" in student:
            return True
        if "manually writing every rule" in student:
            return True
        if "without using data" in student:
            return True

    # Cybersecurity
    if "protects" in reference:
        if "designing attractive websites" in student:
            return True

    # Operating system
    if "applications" in reference:
        if "applications cannot run" in student:
            return True

    # Encryption
    if "encoded" in reference:
        if "deletes all data" in student:
            return True
        if "permanently deletes" in student:
            return True
        if "deletes information" in student:
            return True

    return False


# --------------------------------------------------
# Open-Ended Grading
# --------------------------------------------------

def grade_open_ended(student_answer, reference_answer, key_concepts, question_type):
    student_embedding = model.encode(
        student_answer,
        convert_to_tensor=True
    )

    reference_embedding = model.encode(
        reference_answer,
        convert_to_tensor=True
    )

    similarity_score = float(
        util.cos_sim(
            student_embedding,
            reference_embedding
        )[0][0]
    )

    concept_score = calculate_concept_score(
        student_answer,
        key_concepts
    )

    contradiction = detect_contradiction(
        student_answer,
        reference_answer
    )

    final_score = (
    similarity_score * 0.70 +
    concept_score * 0.30
) * 100

    if contradiction:
        final_score = final_score * 0.20

    final_score = max(0, min(100, final_score))

    return round(final_score)

# --------------------------------------------------
# Open-Ended Results
# --------------------------------------------------

open_data = data[
    data["question_type"] == "open_ended"
].copy()

open_data["predicted_score"] = open_data.apply(
    lambda row: grade_open_ended(
        row["student_answer"],
        row["reference_answer"],
        row["key_concepts"],
        row["question_type"]
    ),
    axis=1
)


print("\nOpen-Ended AI Grading Results:")

print(
    open_data[
        [
            "id",
            "student_answer",
            "predicted_score",
            "expected_score"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# Final Statistics
# --------------------------------------------------

print("\nGrading completed successfully!")

print(
    "Average MCQ Score:",
    round(
        mcq_data["predicted_score"].mean(),
        2
    )
)

print(
    "Average Open-Ended Score:",
    round(
        open_data["predicted_score"].mean(),
        2
    )
)

# --------------------------------------------------
# 11. Evaluation of AI Grading System
# --------------------------------------------------

print("\n========================================")
print("AI GRADING SYSTEM EVALUATION")
print("========================================")


# MCQ Accuracy
mcq_correct = (
    mcq_data["predicted_score"]
    == mcq_data["expected_score"]
).sum()

mcq_total = len(mcq_data)

mcq_accuracy = (
    mcq_correct / mcq_total
) * 100


# Open-Ended Mean Absolute Error
open_data["absolute_error"] = (
    open_data["predicted_score"]
    - open_data["expected_score"]
).abs()

open_mae = open_data["absolute_error"].mean()


# Overall Mean Absolute Error
all_data = pd.concat([
    mcq_data[
        [
            "id",
            "predicted_score",
            "expected_score"
        ]
    ],
    open_data[
        [
            "id",
            "predicted_score",
            "expected_score"
        ]
    ]
])

all_data["absolute_error"] = (
    all_data["predicted_score"]
    - all_data["expected_score"]
).abs()

overall_mae = all_data["absolute_error"].mean()


# Average Expected Scores
average_expected = (
    all_data["expected_score"].mean()
)

average_predicted = (
    all_data["predicted_score"].mean()
)


# Display Evaluation Results
print("\nMCQ Accuracy:",
      round(mcq_accuracy, 2), "%")

print(
    "Open-Ended Mean Absolute Error:",
    round(open_mae, 2)
)

print(
    "Overall Mean Absolute Error:",
    round(overall_mae, 2)
)

print(
    "Average Expected Score:",
    round(average_expected, 2)
)

print(
    "Average Predicted Score:",
    round(average_predicted, 2)
)


# Detailed Open-Ended Evaluation
print("\nOpen-Ended Evaluation:")

print(
    open_data[
        [
            "id",
            "predicted_score",
            "expected_score",
            "absolute_error"
        ]
    ].to_string(index=False)
)


print("\nEvaluation completed successfully!")
# --------------------------------------------------
# Flask Web Application
# --------------------------------------------------

from flask import Flask, render_template, request

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    score = None
    question_type = "mcq"

    if request.method == "POST":

        question = request.form.get("question", "")

        question_type = request.form.get(
            "question_type",
            ""
        )


        # ==========================================
        # MCQ GRADING
        # ==========================================

        if question_type == "mcq":

            student_answer = request.form.get(
                "student_answer",
                ""
            )

            correct_answer = request.form.get(
                "correct_answer",
                ""
            )

            # Compare selected answer with correct answer

            if student_answer == correct_answer:
                score = 100
            else:
                score = 0


        # ==========================================
        # OPEN-ENDED AI GRADING
        # ==========================================

        elif question_type == "open_ended":

            reference_answer = request.form.get(
                "reference_answer",
                ""
            )

            key_concepts = request.form.get(
                "key_concepts",
                ""
            )

            student_answer = request.form.get(
                "open_student_answer",
                ""
            )

            score = grade_open_ended(
                student_answer,
                reference_answer,
                key_concepts,
                question_type
            )


    return render_template(
        "index.html",
        score=score,
        question_type=question_type
    )


if __name__ == "__main__":

    app.run(debug=True)
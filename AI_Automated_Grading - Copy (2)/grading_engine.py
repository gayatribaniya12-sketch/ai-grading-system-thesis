
from sentence_transformers import SentenceTransformer, util
import re


# Load the existing sentence embedding model.
model = SentenceTransformer("all-MiniLM-L6-v2")


def calculate_concept_score(student_answer, key_concepts):
    student = str(student_answer).lower()
    student = re.sub(r"[^a-z0-9\s-]", " ", student)
    student_words = set(student.split())

    concepts = [
        item.strip().lower()
        for item in str(key_concepts).split(";")
        if item.strip()
    ]

    if not concepts:
        return 0.0

    # Alternative wording for common computing concepts.
    synonyms = {
        "computing resources": [
            "computing resources", "computing services",
            "cloud services", "servers", "processing power",
            "computing power",
        ],
        "internet": [
            "internet", "online", "web", "internet-based",
        ],
        "storage": [
            "storage", "store", "stored", "save", "saving",
        ],
        "processing": [
            "processing", "process", "processing power",
            "computing power", "compute",
        ],
        "computer": ["computer", "computers", "system", "systems"],
        "data": ["data", "information"],
        "protect": ["protect", "protects", "protection", "secure"],
        "attack": ["attack", "attacks", "hacker", "hackers"],
        "retrieve": ["retrieve", "retrieval", "access", "accessed"],
        "organize": ["organize", "organized", "organization"],
        "predict": ["predict", "predictions", "forecast"],
        "learn": ["learn", "learning", "learns"],
        "instruction": ["instruction", "instructions"],
        "solve": ["solve", "solving", "solution"],
        "encode": ["encode", "encoded", "encryption", "encrypted"],
    }

    matched = 0.0

    for concept in concepts:
        concept_text = re.sub(r"[^a-z0-9\s-]", " ", concept)
        alternatives = synonyms.get(concept, [concept])

        found = False

        # Check the full concept or an alternative phrase.
        for alternative in alternatives:
            alternative_text = re.sub(
                r"[^a-z0-9\s-]", " ", alternative.lower()
            ).strip()

            if not alternative_text:
                continue

            if re.search(
                r"\b" + re.escape(alternative_text) + r"\b",
                student,
            ):
                found = True
                break

        # For other multiword concepts, check meaningful words.
        if not found and concept not in synonyms:
            meaningful_words = [
                word for word in concept_text.split()
                if len(word) > 3
            ]

            if meaningful_words and any(
                word in student_words for word in meaningful_words
            ):
                found = True

        if found:
            matched += 1.0

    return matched / len(concepts)


def detect_contradiction(student_answer, reference_answer):
    student = str(student_answer).lower()
    reference = str(reference_answer).lower()

    # Known false definitions for common computing topics.
    wrong_definitions = [
        (
            ["cloud computing"],
            [
                "programming language",
                "physical computer monitor",
                "type of keyboard",
                "computer mouse",
            ],
        ),
        (
            ["machine learning"],
            [
                "physical computer monitor",
                "type of keyboard",
            ],
        ),
        (
            ["cybersecurity"],
            [
                "making computer screens brighter",
                "designing attractive websites",
            ],
        ),
    ]

    for topics, wrong_terms in wrong_definitions:
        if (
            any(topic in reference for topic in topics)
            and any(term in student for term in wrong_terms)
        ):
            return True

    # Detect statements that explicitly contradict the reference.
    contradiction_patterns = [
        r"\bwithout internet\b",
        r"\bwithout using the internet\b",
        r"\bno internet\b",
        r"\bcannot be retrieved\b",
        r"\bcannot be accessed\b",
        r"\bcannot be stored\b",
        r"\bwithout learning\b",
        r"\bwithout using data\b",
        r"\bmanually writing every rule\b",
        r"\bdeletes all data\b",
        r"\bpermanently deletes\b",
        r"\bdeletes information\b",
        r"\bapplications cannot run\b",
    ]

    if any(re.search(pattern, student) for pattern in contradiction_patterns):
        return True

    if (
        "internet" in reference
        and "local computer" in student
        and "internet" not in student
    ):
        return True

    return False


def grade_mcq(student_answer, reference_answer):
    student = str(student_answer).strip().lower()
    reference = str(reference_answer).strip().lower()

    if student and student == reference:
        return 100

    return 0


def grade_open_ended(
    student_answer,
    reference_answer,
    key_concepts,
    question_type
):
    student_answer = str(student_answer).strip()
    reference_answer = str(reference_answer).strip()

    if not student_answer or not reference_answer:
        return 0

    # Compare the meaning of the two answers.
    student_embedding = model.encode(
        student_answer,
        convert_to_tensor=True
    )
    reference_embedding = model.encode(
        reference_answer,
        convert_to_tensor=True
    )

    similarity_score = float(
        util.cos_sim(student_embedding, reference_embedding)[0][0]
    )

    similarity_score = max(0.0, min(1.0, similarity_score))

    concept_score = calculate_concept_score(
        student_answer,
        key_concepts
    )

    contradiction = detect_contradiction(
        student_answer,
        reference_answer
    )

    # Combine semantic similarity and concept coverage.
    final_score = (
        similarity_score * 0.50
        + concept_score * 0.50
    ) * 100

    # Strongly penalize known incorrect definitions.
    if contradiction:
        final_score *= 0.10

    # Avoid high marks when almost no required concepts appear.
    if concept_score < 0.10:
        final_score = min(final_score, 20)

    final_score = max(0.0, min(100.0, final_score))

    return round(final_score)


import csv
import re
from pathlib import Path
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
)

from grading_engine import grade_mcq, grade_open_ended
from database import initialize_database, get_connection


# ==================================================
# APPLICATION SETUP
# ==================================================

app = Flask(__name__)
app.secret_key = "ai-automated-grading-demo-key"

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

GROUPS = ["A", "B", "C", "D"]

DATASET_COLUMNS = [
    "id",
    "group",
    "question_type",
    "question",
    "reference_answer",
    "student_answer",
    "key_concepts",
    "expected_score",
    "marks",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
]

initialize_database()


# ==================================================
# LOAD AND VALIDATE DATASET
# ==================================================

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_PATH}"
        )

    questions = []
    seen_ids = set()
    duplicate_ids = set()

    with open(
        DATASET_PATH,
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(
                "dataset.csv is empty or has no header."
            )

        missing_columns = [
            column
            for column in DATASET_COLUMNS
            if column not in reader.fieldnames
        ]

        if missing_columns:
            raise ValueError(
                "dataset.csv is missing required columns: "
                + ", ".join(missing_columns)
            )

        for line_number, row in enumerate(reader, start=2):
            if not any(
                str(value or "").strip()
                for value in row.values()
            ):
                continue

            question_id = str(
                row.get("id", "")
            ).strip()

            if not question_id:
                raise ValueError(
                    f"Missing question ID on CSV line {line_number}."
                )

            if question_id in seen_ids:
                duplicate_ids.add(question_id)

            seen_ids.add(question_id)

            row["id"] = question_id
            row["group"] = str(
                row.get("group", "A") or ""
            ).strip().upper()

            row["question_type"] = str(
                row.get("question_type", "") or ""
            ).strip().lower()

            if row["group"] not in GROUPS:
                raise ValueError(
                    f"Invalid group on CSV line {line_number}: "
                    f"{row['group']}"
                )

            if row["question_type"] not in (
                "mcq",
                "open_ended",
            ):
                raise ValueError(
                    f"Invalid question type on CSV line {line_number}: "
                    f"{row['question_type']}"
                )

            try:
                row["marks"] = float(
                    row.get("marks") or 0
                )
                row["expected_score"] = float(
                    row.get("expected_score") or 0
                )
            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid marks or expected score on "
                    f"CSV line {line_number}."
                )

            if row["marks"] < 0:
                raise ValueError(
                    f"Marks cannot be negative on CSV line {line_number}."
                )

            for column in DATASET_COLUMNS:
                row.setdefault(column, "")

            questions.append(row)

    if duplicate_ids:
        raise ValueError(
            "Duplicate question IDs found in dataset.csv: "
            + ", ".join(sorted(duplicate_ids))
            + ". Give every question a unique ID."
        )

    return questions


# ==================================================
# FIND QUESTION
# ==================================================

def get_question(questions, question_id):
    question_id = str(
        question_id or ""
    ).strip()

    for question in questions:
        if question["id"] == question_id:
            return question

    return None


# ==================================================
# MCQ ANSWER HELPERS
# ==================================================

def normalize_answer(answer):
    """Normalize text for case-insensitive answer comparison."""
    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(answer or "").lower(),
        ).split()
    )


def option_text(question, answer):
    """Convert an option letter such as C into its option text."""
    answer = str(answer or "").strip()

    options = {
        "A": str(question.get("option_a", "") or "").strip(),
        "B": str(question.get("option_b", "") or "").strip(),
        "C": str(question.get("option_c", "") or "").strip(),
        "D": str(question.get("option_d", "") or "").strip(),
    }

    if answer.upper() in options:
        selected = options[answer.upper()]
        if selected:
            return selected

    return answer


def get_mcq_correct_answer(question):
    """
    Find the correct MCQ option when the reference answer contains:
    an option letter, exact option text, or an explanatory sentence.
    """
    reference = str(
        question.get("reference_answer", "") or ""
    ).strip()

    options = {
        "A": str(question.get("option_a", "") or "").strip(),
        "B": str(question.get("option_b", "") or "").strip(),
        "C": str(question.get("option_c", "") or "").strip(),
        "D": str(question.get("option_d", "") or "").strip(),
    }

    # Reference answer is A, B, C, or D.
    if reference.upper() in options:
        selected = options[reference.upper()]
        if selected:
            return selected

    normalized_reference = normalize_answer(reference)

    # Reference answer exactly matches an option.
    for option in options.values():
        if (
            option
            and normalize_answer(option) == normalized_reference
        ):
            return option

    # Reference answer is an explanatory sentence.
    # Example: "Python is commonly used for data analysis."
    # Correct option: "Python"
    matching_options = []

    for option in options.values():
        normalized_option = normalize_answer(option)

        if not normalized_option:
            continue

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(normalized_option)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, normalized_reference):
            matching_options.append(option)

    if len(matching_options) == 1:
        return matching_options[0]

    # The hash symbol is used for a single-line Python comment.
    if (
        "hash" in normalized_reference
        and "#" in options.values()
    ):
        return "#"

    # Do not guess when the correct option is ambiguous.
    return reference


# ==================================================
# AI GRADING
# ==================================================

def grade_question(question, student_answer):
    if question["question_type"] == "mcq":
        correct_answer = get_mcq_correct_answer(question)
        submitted_answer = option_text(
            question,
            student_answer,
        )

        return grade_mcq(
            submitted_answer,
            correct_answer,
        )

    return grade_open_ended(
        student_answer,
        question.get("reference_answer", ""),
        question.get("key_concepts", ""),
        question.get("question_type", "open_ended"),
    )


# ==================================================
# DATABASE: STUDENT ATTEMPTS
# ==================================================

def get_attempt(attempt_id):
    if not attempt_id:
        return None

    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM attempts
            WHERE id = ?
            """,
            (attempt_id,),
        ).fetchone()

    return dict(row) if row else None


def create_attempt(student_name, student_id):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO attempts (
                student_name,
                student_id,
                status
            )
            VALUES (?, ?, 'in_progress')
            """,
            (student_name, student_id),
        )

        return cursor.lastrowid


def ensure_attempt(student_name, student_id):
    student_name = str(
        student_name or ""
    ).strip()

    student_id = str(
        student_id or ""
    ).strip()

    if not student_name or not student_id:
        raise ValueError(
            "Student name and student ID are required."
        )

    attempt_id = session.get("attempt_id")
    attempt = get_attempt(attempt_id)

    same_student = (
        attempt is not None
        and attempt.get("student_name") == student_name
        and attempt.get("student_id") == student_id
    )

    if (
        not same_student
        or attempt.get("status") != "in_progress"
    ):
        attempt_id = create_attempt(
            student_name,
            student_id,
        )
        session["attempt_id"] = attempt_id

    session["student_name"] = student_name
    session["student_id"] = student_id

    return attempt_id


# ==================================================
# DATABASE: SAVE AND LOAD ANSWERS
# ==================================================

def get_attempt_results(attempt_id):
    if not attempt_id:
        return {}

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM answers
            WHERE attempt_id = ?
            ORDER BY id ASC
            """,
            (attempt_id,),
        ).fetchall()

    return {
        str(row["question_id"]): dict(row)
        for row in rows
    }


def save_result(
    attempt_id,
    question,
    student_answer,
    ai_score,
):
    awarded_marks = round(
        (ai_score / 100.0) * question["marks"],
        2,
    )

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO answers (
                attempt_id,
                question_id,
                student_answer,
                ai_score,
                marks,
                awarded_marks
            )
            VALUES (?, ?, ?, ?, ?, ?)

            ON CONFLICT(attempt_id, question_id)
            DO UPDATE SET
                student_answer = excluded.student_answer,
                ai_score = excluded.ai_score,
                marks = excluded.marks,
                awarded_marks = excluded.awarded_marks
            """,
            (
                attempt_id,
                question["id"],
                student_answer,
                ai_score,
                question["marks"],
                awarded_marks,
            ),
        )

    return awarded_marks


def update_attempt_totals(attempt_id, questions):
    results = get_attempt_results(attempt_id)

    total_possible = sum(
        question["marks"]
        for question in questions
    )

    total_awarded = round(
        sum(
            float(result.get("awarded_marks", 0) or 0)
            for result in results.values()
        ),
        2,
    )

    percentage = round(
        total_awarded / total_possible * 100,
        2,
    ) if total_possible else 0

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE attempts
            SET total_possible = ?,
                total_awarded = ?,
                percentage = ?
            WHERE id = ?
            """,
            (
                total_possible,
                total_awarded,
                percentage,
                attempt_id,
            ),
        )


# ==================================================
# SUMMARY CALCULATIONS
# ==================================================

def calculate_summary(questions, results=None):
    if results is None:
        results = get_attempt_results(
            session.get("attempt_id")
        )

    valid_ids = {
        question["id"]
        for question in questions
    }

    valid_results = {
        question_id: result
        for question_id, result in results.items()
        if question_id in valid_ids
    }

    total_possible = sum(
        question["marks"]
        for question in questions
    )

    total_awarded = round(
        sum(
            float(result.get("awarded_marks", 0) or 0)
            for result in valid_results.values()
        ),
        2,
    )

    groups = {}

    for group_name in GROUPS:
        group_questions = [
            question
            for question in questions
            if question["group"] == group_name
        ]

        group_ids = {
            question["id"]
            for question in group_questions
        }

        group_awarded = round(
            sum(
                float(result.get("awarded_marks", 0) or 0)
                for question_id, result in valid_results.items()
                if question_id in group_ids
            ),
            2,
        )

        groups[group_name] = {
            "possible": sum(
                question["marks"]
                for question in group_questions
            ),
            "awarded": group_awarded,
            "answered": sum(
                1
                for question_id in valid_results
                if question_id in group_ids
            ),
            "questions": len(group_questions),
        }

    return {
        "total_possible": total_possible,
        "total_awarded": total_awarded,
        "answered": len(valid_results),
        "total_questions": len(questions),
        "groups": groups,
    }


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():
    return render_template("index.html")


# ==================================================
# STUDENT PORTAL
# ==================================================

@app.route("/student")
def student():
    questions = load_dataset()

    student_name = request.args.get(
        "student_name",
        session.get("student_name", ""),
    ).strip()

    student_id = request.args.get(
        "student_id",
        session.get("student_id", ""),
    ).strip()

    if student_name and student_id:
        ensure_attempt(student_name, student_id)

    question_type = request.args.get(
        "question_type",
        "mcq",
    ).strip().lower()

    if question_type not in ("mcq", "open_ended"):
        question_type = "mcq"

    question_id = request.args.get("question_id")

    selected_question = (
        get_question(questions, question_id)
        if question_id
        else None
    )

    results = get_attempt_results(
        session.get("attempt_id")
    )

    return render_template(
        "student.html",
        questions=questions,
        question_type=question_type,
        selected_question=selected_question,
        last_result=session.get("last_result"),
        summary=calculate_summary(questions, results),
    )


# ==================================================
# GRADE STUDENT ANSWER
# ==================================================

@app.route("/student/grade", methods=["POST"])
def student_grade():
    questions = load_dataset()

    student_name = request.form.get(
        "student_name",
        session.get("student_name", ""),
    ).strip()

    student_id = request.form.get(
        "student_id",
        session.get("student_id", ""),
    ).strip()

    if not student_name or not student_id:
        return (
            "Please enter your student name and student ID first.",
            400,
        )

    attempt_id = ensure_attempt(
        student_name,
        student_id,
    )

    attempt = get_attempt(attempt_id)

    if (
        not attempt
        or attempt.get("status") != "in_progress"
    ):
        return (
            "This examination attempt is no longer active.",
            400,
        )

    question_id = request.form.get(
        "question_id",
        "",
    )

    question = get_question(
        questions,
        question_id,
    )

    if not question:
        return (
            "Question not found. Please check the question ID.",
            404,
        )

    student_answer = request.form.get(
        "student_answer",
        "",
    ).strip()

    if not student_answer:
        return redirect(
            url_for(
                "student",
                question_type=question["question_type"],
                question_id=question["id"],
                student_name=student_name,
                student_id=student_id,
            )
        )

    try:
        ai_score = float(
            grade_question(question, student_answer)
        )
    except Exception:
        app.logger.exception("AI grading failed.")
        return (
            "The AI grading process failed. "
            "Check the VS Code terminal for details.",
            500,
        )

    ai_score = max(
        0.0,
        min(100.0, ai_score),
    )

    awarded_marks = save_result(
        attempt_id,
        question,
        student_answer,
        ai_score,
    )

    update_attempt_totals(
        attempt_id,
        questions,
    )

    session["last_result"] = {
        "question_id": question["id"],
        "ai_score": ai_score,
        "marks": question["marks"],
        "awarded_marks": awarded_marks,
    }

    return redirect(
        url_for(
            "student",
            question_type=question["question_type"],
            question_id=question["id"],
            student_name=student_name,
            student_id=student_id,
        )
    )


# ==================================================
# FINISH EXAMINATION
# ==================================================

@app.route("/student/finish", methods=["POST"])
def finish_exam():
    questions = load_dataset()

    student_name = request.form.get(
        "student_name",
        session.get("student_name", ""),
    ).strip()

    student_id = request.form.get(
        "student_id",
        session.get("student_id", ""),
    ).strip()

    if not student_name or not student_id:
        return (
            "Please enter your student name and student ID "
            "before submitting the examination.",
            400,
        )

    attempt_id = session.get("attempt_id")
    attempt = get_attempt(attempt_id)

    if (
        not attempt
        or attempt.get("student_name") != student_name
        or attempt.get("student_id") != student_id
    ):
        return (
            "Your active examination attempt could not be found. "
            "Return to the student portal and start an attempt.",
            400,
        )

    if attempt.get("status") != "in_progress":
        return (
            "This examination has already been submitted or closed.",
            400,
        )

    results = get_attempt_results(attempt_id)
    summary = calculate_summary(
        questions,
        results,
    )

    valid_ids = {
        question["id"]
        for question in questions
    }

    valid_results = {
        question_id: result
        for question_id, result in results.items()
        if question_id in valid_ids
    }

    answered_ids = set(valid_results.keys())

    unanswered_questions = [
        question
        for question in questions
        if question["id"] not in answered_ids
    ]

    percentage = round(
        summary["total_awarded"]
        / summary["total_possible"] * 100,
        2,
    ) if summary["total_possible"] else 0

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE attempts
            SET status = 'completed',
                finished_at = ?,
                total_possible = ?,
                total_awarded = ?,
                percentage = ?
            WHERE id = ?
              AND status = 'in_progress'
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                summary["total_possible"],
                summary["total_awarded"],
                percentage,
                attempt_id,
            ),
        )

    result_list = []

    for question_id, result in valid_results.items():
        question = get_question(
            questions,
            question_id,
        )

        if not question:
            continue

        result_item = dict(result)
        result_item.update({
            "question_id": question_id,
            "question": question["question"],
            "question_type": question["question_type"],
            "group": question["group"],
            "reference_answer": question["reference_answer"],
        })

        result_list.append(result_item)

    return render_template(
        "result.html",
        student_name=attempt["student_name"],
        student_id=attempt["student_id"],
        total_possible=summary["total_possible"],
        total_awarded=summary["total_awarded"],
        percentage=percentage,
        answered=len(answered_ids),
        total_questions=len(questions),
        unanswered_questions=unanswered_questions,
        group_results={
            group_name: {
                "possible": data["possible"],
                "awarded": data["awarded"],
                "answered": data["answered"],
                "total_questions": data["questions"],
            }
            for group_name, data in summary["groups"].items()
        },
        results=result_list,
    )


# ==================================================
# RESET STUDENT ATTEMPT
# ==================================================

@app.route("/student/reset")
def student_reset():
    attempt_id = session.get("attempt_id")

    if attempt_id:
        attempt = get_attempt(attempt_id)

        if (
            attempt
            and attempt.get("status") == "in_progress"
        ):
            with get_connection() as connection:
                connection.execute(
                    """
                    UPDATE attempts
                    SET status = 'abandoned'
                    WHERE id = ?
                      AND status = 'in_progress'
                    """,
                    (attempt_id,),
                )

    session.pop("attempt_id", None)
    session.pop("last_result", None)
    session.pop("results", None)
    session.pop("student_name", None)
    session.pop("student_id", None)

    return redirect(url_for("student"))


# ==================================================
# PROFESSOR DASHBOARD
# ==================================================

@app.route("/professor")
def professor():
    questions = load_dataset()

    with get_connection() as connection:
        attempts = connection.execute(
            """
            SELECT *
            FROM attempts
            ORDER BY id DESC
            """
        ).fetchall()

        answer_rows = connection.execute(
            """
            SELECT
                answers.*,
                attempts.student_name,
                attempts.student_id,
                attempts.status AS attempt_status,
                attempts.started_at,
                attempts.finished_at,
                attempts.percentage
            FROM answers
            JOIN attempts
                ON answers.attempt_id = attempts.id
            ORDER BY attempts.id DESC, answers.id ASC
            """
        ).fetchall()

    attempts = [
        dict(row)
        for row in attempts
    ]

    question_by_id = {
        question["id"]: question
        for question in questions
    }

    results = []

    for row in answer_rows:
        result = dict(row)

        question = question_by_id.get(
            str(result.get("question_id", ""))
        )

        if question:
            result["question"] = question["question"]
            result["question_type"] = question["question_type"]
            result["group"] = question["group"]
            result["reference_answer"] = question["reference_answer"]
            result["question_missing"] = False
        else:
            result["question"] = (
                "Question ID not found in dataset"
            )
            result["question_type"] = "unknown"
            result["group"] = "unknown"
            result["reference_answer"] = ""
            result["question_missing"] = True

        results.append(result)

    bank_total_possible = round(
        sum(
            question["marks"]
            for question in questions
        ),
        2,
    )

    total_awarded = round(
        sum(
            float(result.get("awarded_marks", 0) or 0)
            for result in results
        ),
        2,
    )

    group_summary = {}

    for group_name in GROUPS:
        group_questions = [
            question
            for question in questions
            if question["group"] == group_name
        ]

        group_ids = {
            question["id"]
            for question in group_questions
        }

        group_answers = [
            result
            for result in results
            if (
                not result["question_missing"]
                and str(result.get("question_id", "")) in group_ids
            )
        ]

        group_summary[group_name] = {
            "possible": round(
                sum(
                    question["marks"]
                    for question in group_questions
                ),
                2,
            ),
            "questions": len(group_questions),
            "awarded": round(
                sum(
                    float(result.get("awarded_marks", 0) or 0)
                    for result in group_answers
                ),
                2,
            ),
            "answered": len(group_answers),
        }

    professor_summary = {
        "total_possible": bank_total_possible,
        "total_awarded": total_awarded,
        "answered": len(results),
        "total_questions": len(questions),
        "groups": group_summary,
        "total_students": len({
            (
                attempt.get("student_id"),
                attempt.get("student_name"),
            )
            for attempt in attempts
        }),
        "total_attempts": len(attempts),
        "completed_attempts": sum(
            1
            for attempt in attempts
            if attempt.get("status") == "completed"
        ),
    }

    return render_template(
        "professor.html",
        questions=questions,
        results=results,
        summary=professor_summary,
        attempts=attempts,
    )


# ==================================================
# ADD QUESTION
# ==================================================

@app.route(
    "/professor/questions/add",
    methods=["POST"],
)
def add_question():
    questions = load_dataset()

    group = request.form.get(
        "group", ""
    ).strip().upper()

    question_type = request.form.get(
        "question_type", ""
    ).strip().lower()

    question_text = request.form.get(
        "question", ""
    ).strip()

    reference_answer = request.form.get(
        "reference_answer", ""
    ).strip()

    key_concepts = request.form.get(
        "key_concepts", ""
    ).strip()

    marks_text = request.form.get(
        "marks", ""
    ).strip()

    option_a = request.form.get(
        "option_a", ""
    ).strip()

    option_b = request.form.get(
        "option_b", ""
    ).strip()

    option_c = request.form.get(
        "option_c", ""
    ).strip()

    option_d = request.form.get(
        "option_d", ""
    ).strip()

    if group not in GROUPS:
        return (
            "Please select Group A, B, C, or D.",
            400,
        )

    if question_type not in (
        "mcq",
        "open_ended",
    ):
        return (
            "Please select a valid question type.",
            400,
        )

    if not question_text or not reference_answer or not marks_text:
        return (
            "Question, reference answer, and marks are required.",
            400,
        )

    try:
        marks = float(marks_text)

        if marks <= 0:
            raise ValueError

    except ValueError:
        return (
            "Marks must be a positive number.",
            400,
        )

    if question_type == "mcq":
        options = {
            "A": option_a,
            "B": option_b,
            "C": option_c,
            "D": option_d,
        }

        if not all(options.values()):
            return (
                "Please fill in all four MCQ options.",
                400,
            )

        if reference_answer.upper() in options:
            reference_answer = options[
                reference_answer.upper()
            ]

        elif not any(
            normalize_answer(reference_answer)
            == normalize_answer(option)
            for option in options.values()
        ):
            return (
                "For an MCQ, enter A, B, C, D, or the exact "
                "text of one of the options as the correct answer.",
                400,
            )

    else:
        option_a = ""
        option_b = ""
        option_c = ""
        option_d = ""

    numeric_ids = []

    for question in questions:
        try:
            numeric_ids.append(
                int(question["id"])
            )
        except (ValueError, TypeError):
            continue

    new_id = str(
        max(numeric_ids, default=0) + 1
    )

    new_question = {
        "id": new_id,
        "group": group,
        "question_type": question_type,
        "question": question_text,
        "reference_answer": reference_answer,
        "student_answer": "",
        "key_concepts": key_concepts,
        "expected_score": "100",
        "marks": str(marks),
        "option_a": option_a,
        "option_b": option_b,
        "option_c": option_c,
        "option_d": option_d,
    }

    try:
        with open(
            DATASET_PATH,
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            fieldnames = csv.DictReader(
                file
            ).fieldnames

        if not fieldnames or any(
            column not in fieldnames
            for column in DATASET_COLUMNS
        ):
            return (
                "The dataset.csv header does not match "
                "the required columns.",
                500,
            )

        with open(
            DATASET_PATH,
            "a",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writerow(new_question)

    except (OSError, csv.Error):
        app.logger.exception(
            "Failed to save the new question."
        )

        return (
            "Could not save the question. "
            "Check the VS Code terminal.",
            500,
        )

    return redirect(
        url_for("professor") + "#questions"
    )


# ==================================================
# PROFESSOR RESET
# ==================================================

@app.route("/professor/reset")
def professor_reset():
    # Preserve saved attempts and grades.
    session.pop("last_result", None)

    return redirect(
        url_for("professor")
    )


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":
    app.run(debug=True)

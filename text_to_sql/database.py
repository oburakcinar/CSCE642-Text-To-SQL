"""Schema and reproducible data for the student-records task."""

import sqlite3
from pathlib import Path


STUDENT_SCHEMA = """\
CREATE TABLE students (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    major TEXT NOT NULL,
    year INTEGER NOT NULL CHECK (year BETWEEN 1 AND 4),
    gpa REAL NOT NULL CHECK (gpa BETWEEN 0.0 AND 4.0)
);
"""

_STUDENT_ROWS = {
    "primary": (
        (1, "Maya Patel", "Computer Science", 4, 3.92),
        (2, "Jordan Lee", "Mathematics", 2, 3.45),
        (3, "Sofia Alvarez", "Biology", 3, 3.68),
        (4, "Noah Williams", "Computer Science", 1, 3.20),
        (5, "Aisha Khan", "Economics", 2, 3.84),
        (6, "Ethan Smith", "Computer Science", 3, 3.50),
        (7, "Grace Chen", "Mathematics", 4, 3.92),
        (8, "Mateo Rivera", "Biology", 1, 2.75),
        (9, "Leila Hassan", "Computer Science", 2, 3.76),
        (10, "Oliver Jones", "Economics", 4, 2.95),
        (11, "Priya Shah", "Physics", 3, 3.20),
        (12, "Lucas Martin", "Physics", 1, 2.88),
        (13, "Amara Okafor", "Biology", 2, 3.50),
        (14, "Isabel Santos", "Computer Science", 4, 3.76),
        (15, "Daniel Park", "Mathematics", 3, 3.60),
        (16, "Sam Morgan", "Economics", 1, 3.25),
    ),
    "alternate": (
        (1, "Nina Brooks", "Physics", 1, 3.65),
        (2, "David Nguyen", "Computer Science", 4, 3.18),
        (3, "Zara Malik", "Economics", 3, 3.50),
        (4, "Hugo Silva", "Biology", 4, 3.97),
        (5, "Mina Kim", "Computer Science", 2, 3.50),
        (6, "Elena Rossi", "Mathematics", 1, 2.60),
        (7, "Adam Wilson", "Computer Science", 3, 3.33),
        (8, "Layla Ahmed", "Economics", 2, 3.25),
        (9, "Ben Carter", "Physics", 4, 3.97),
        (10, "Ana Garcia", "Biology", 2, 3.10),
        (11, "Mei Wang", "Computer Science", 1, 3.87),
        (12, "Owen White", "Mathematics", 3, 3.25),
        (13, "Ivy Brown", "Biology", 3, 2.92),
        (14, "Eva Johnson", "Economics", 4, 3.71),
    ),
}
POPULATIONS = tuple(_STUDENT_ROWS)
STUDENT_MAJORS = tuple(sorted({row[2] for students in _STUDENT_ROWS.values() for row in students}))


def _create_students_only(
    population: str = "primary", *, path: str | Path = ":memory:"
) -> sqlite3.Connection:
    """Create and seed the students table in memory or at a SQLite file path."""
    if population not in _STUDENT_ROWS:
        raise ValueError(f"Unknown student population {population!r}")

    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute("BEGIN")
            connection.execute(STUDENT_SCHEMA)
            connection.executemany(
                "INSERT INTO students (id, name, major, year, gpa) VALUES (?, ?, ?, ?, ?)",
                _STUDENT_ROWS[population],
            )
    except Exception:
        connection.close()
        raise
    return connection


ENROLLMENT_SCHEMA = """\
CREATE TABLE enrollments (
    student_id INTEGER NOT NULL REFERENCES students(id),
    course_code TEXT NOT NULL,
    PRIMARY KEY (student_id, course_code)
);
"""

JOIN_SCHEMA = STUDENT_SCHEMA.rstrip().rstrip(";") + ";\n\n" + ENROLLMENT_SCHEMA


# Student IDs in each roster refer to the corresponding population.
_COURSE_ROSTERS = {
    "primary": {
        "CSCE 642": (1, 2, 11),
        "CSCE 629": (1, 6, 7, 9),
        "MATH 308": (2, 4, 7, 15),
        "STAT 302": (3, 5, 9, 13),
    },
    "alternate": {
        "CSCE 642": (2, 5, 6, 9),
        "CSCE 629": (2, 4, 7, 12),
        "MATH 308": (1, 6, 8, 11, 12),
        "STAT 302": (3, 5, 10),
    },
}


def create_student_database(
    population: str = "primary", *, path: str | Path = ":memory:"
) -> sqlite3.Connection:
    """Create and seed the students and enrollments tables."""
    connection = _create_students_only(population, path=path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            connection.execute("BEGIN")
            connection.execute(ENROLLMENT_SCHEMA)
            connection.executemany(
                "INSERT INTO enrollments (student_id, course_code) VALUES (?, ?)",
                (
                    (student_id, course_code)
                    for course_code, roster in _COURSE_ROSTERS[population].items()
                    for student_id in roster
                ),
            )
    except Exception:
        connection.close()
        raise
    return connection

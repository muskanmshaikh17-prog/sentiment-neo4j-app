import os
from dataclasses import dataclass
from typing import List, Dict, Any, Iterable

import numpy as np
from neo4j import GraphDatabase, Driver
from dotenv import load_dotenv


load_dotenv()


@dataclass
class ReviewRecord:
    review_id: str
    name: str
    text: str
    categories: List[str]
    sentiment_label: str
    sentiment_score: float
    vector3d: np.ndarray


def get_driver() -> Driver:
    """Create a Neo4j driver using environment variables."""
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "neo4j")
    return GraphDatabase.driver(uri, auth=(user, password))


def init_constraints() -> None:
    """Create simple constraints for User and Review nodes (id)."""
    driver = get_driver()
    query_user = "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE"
    query_review = (
        "CREATE CONSTRAINT review_id IF NOT EXISTS FOR (r:Review) REQUIRE r.id IS UNIQUE"
    )
    with driver.session() as session:
        session.execute_write(lambda tx: tx.run(query_user))
        session.execute_write(lambda tx: tx.run(query_review))
    driver.close()


def save_review(
    name: str,
    text: str,
    categories: List[str],
    sentiment_label: str,
    sentiment_score: float,
    vector3d: np.ndarray,
) -> None:
    """Store a review and user in Neo4j, with 3D vector as separate properties."""
    driver = get_driver()
    x, y, z = map(float, vector3d.tolist())
    cats = categories or []
    query = """
    MERGE (u:User {name: $name})
    ON CREATE SET u.id = randomUUID()

    CREATE (r:Review {
        id: randomUUID(),
        text: $text,
        categories: $categories,
        sentiment_label: $sentiment_label,
        sentiment_score: $sentiment_score,
        x: $x,
        y: $y,
        z: $z,
        created_at: datetime()
    })

    MERGE (u)-[:WROTE]->(r)
    FOREACH (cat IN $categories |
        MERGE (c:Category {name: cat})
        MERGE (r)-[:IN_CATEGORY]->(c)
    )
    """
    params: Dict[str, Any] = {
        "name": name.strip() or "Anonymous",
        "text": text,
        "categories": cats,
        "sentiment_label": sentiment_label,
        "sentiment_score": float(sentiment_score),
        "x": x,
        "y": y,
        "z": z,
    }
    with driver.session() as session:
        session.execute_write(lambda tx: tx.run(query, **params))
    driver.close()


def fetch_all_reviews() -> Iterable[ReviewRecord]:
    """Load all reviews and their 3D vectors from Neo4j."""
    driver = get_driver()
    query = """
    MATCH (u:User)-[:WROTE]->(r:Review)
    RETURN r.id AS id,
           u.name AS name,
           r.text AS text,
           r.categories AS categories,
           r.sentiment_label AS sentiment_label,
           r.sentiment_score AS sentiment_score,
           r.x AS x,
           r.y AS y,
           r.z AS z
    ORDER BY r.created_at
    """

    records: List[ReviewRecord] = []
    with driver.session() as session:
        result = session.execute_read(lambda tx: tx.run(query))
        for row in result:
            vec = np.array([row["x"], row["y"], row["z"]], dtype=float)
            rec = ReviewRecord(
                review_id=row["id"],
                name=row["name"],
                text=row["text"],
                categories=row["categories"] or [],
                sentiment_label=row["sentiment_label"],
                sentiment_score=row["sentiment_score"],
                vector3d=vec,
            )
            records.append(rec)

    driver.close()
    return records



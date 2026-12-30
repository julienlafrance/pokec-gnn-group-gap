"""Count what the documentation says about Pokec-z: levels of education in each age group, and ages.

Usage: python scripts/describe_data.py [data directory] > results/data_description.json
"""

import json
import sys
from pathlib import Path

from pokec_fairness.data import DATASETS, read_tables

LEVELS = {
    "primary": "zakladne",
    "apprenticeship": "ucnovske",
    "secondary": "stredoskolske",
    "university": "vysokoskolske",
}


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    nodes, _ = read_tables(DATASETS["pokec-z"], root / "pokec-z")
    age = nodes["AGE"].to_numpy()
    declared = {level: nodes[column].to_numpy() > 0 for level, column in LEVELS.items()}
    known = age > 0
    one_level = known & (sum(answer.astype(int) for answer in declared.values()) == 1)
    description = {
        "users": nodes.height,
        "users_with_known_age": int(known.sum()),
        "percent_of_known_ages_below_13": round(100 * float((age[known] < 13).mean()), 1),
        "users_with_known_age_and_one_level": int(one_level.sum()),
        "level_by_age_group": {
            level: {
                "under_25": int((one_level & answer & (age < 25)).sum()),
                "25_or_over": int((one_level & answer & (age >= 25)).sum()),
            }
            for level, answer in declared.items()
        },
        "university_without_secondary_with_known_age": int(
            (known & declared["university"] & ~declared["secondary"]).sum()
        ),
    }
    print(json.dumps(description, indent=2))


if __name__ == "__main__":
    main()

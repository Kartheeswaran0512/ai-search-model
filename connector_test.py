# import requests


# AI_SEARCH_URL = "http://127.0.0.1:8000/api/ai-search/test"


# def parse_query(query):
#     response = requests.post(
#         AI_SEARCH_URL,
#         json={"query": query},
#         timeout=10,
#     )

#     response.raise_for_status()

#     result = response.json()

#     if result.get("intent") != "job_search":
#         return {
#             "search": False,
#             "filters": {},
#         }

#     entities = result.get("entities", {})

#     filters = {}

#     role = entities.get("ROLE", [])
#     location = entities.get("LOCATION", [])
#     salary = entities.get("SALARY", [])
#     job_type = entities.get("JOB_TYPE", [])
#     work_mode = entities.get("WORK_MODE", [])

#     if role:
#         filters["keyword"] = role[0]

#     if location:
#         filters["location"] = location[0]

#     if salary:
#         if len(salary) == 1:
#             filters["salary_value"] = int(salary[0])
#         elif len(salary) == 2:
#             filters["salary_min"] = int(salary[0])
#             filters["salary_max"] = int(salary[1])

#     if job_type:
#         filters["job_type"] = job_type[0]

#     if work_mode:
#         filters["work_mode"] = work_mode[0]

#     return {
#         "search": True,
#         "filters": filters,
#     }


# if __name__ == "__main__":
#     queries = [
#         "python developer jobs in Chennai",
#         "remote java developer jobs above 50000",
#         "full time software developer in Madurai",
#         "python developer jobs between 30000 and 50000",
#         "book a movie ticket",
#     ]

#     for query in queries:
#         print("=" * 60)
#         print("Query:", query)

#         try:
#             result = parse_query(query)
#             print("Connector Result:")
#             print(result)
#         except requests.RequestException as error:
#             print("AI API Error:", error)

import requests


AI_SEARCH_URL = "http://127.0.0.1:8000/api/ai-search/test"


def parse_query(query):
    response = requests.post(
        AI_SEARCH_URL,
        json={"query": query},
        timeout=10,
    )

    response.raise_for_status()

    result = response.json()

    if result.get("intent") != "job_search":
        return {
            "search": False,
            "filters": {},
        }

    entities = result.get("entities", {})

    filters = {}

    role = entities.get("ROLE", [])
    location = entities.get("LOCATION", [])
    salary = entities.get("SALARY", [])
    job_type = entities.get("JOB_TYPE", [])
    work_mode = entities.get("WORK_MODE", [])

    if role:
        filters["keyword"] = role[0]

    if location:
        filters["location"] = location[0]

    if job_type:
        filters["job_type"] = job_type[0]

    if work_mode:
        mode = work_mode[0].lower()

        if mode == "remote":
            filters["is_remote"] = True
        else:
            filters["work_mode"] = mode

    salary_operator = result.get("salary_operator")

    if salary and salary_operator == "above":
        filters["price_min"] = int(salary[0])

    elif salary and salary_operator == "below":
        filters["price_max"] = int(salary[0])

    elif salary and salary_operator == "between" and len(salary) >= 2:
        filters["price_min"] = int(salary[0])
        filters["price_max"] = int(salary[1])

    return {
        "search": True,
        "filters": filters,
    }


if __name__ == "__main__":
    queries = [
        "python developer jobs in Chennai",
        "remote java developer jobs above 50000",
        "python developer jobs below 30000",
        "python developer jobs between 30000 and 50000",
        "full time software developer in Madurai",
        "hybrid python developer jobs in Chennai",
        "book a movie ticket",
    ]

    for query in queries:
        print("=" * 60)
        print("Query:", query)

        try:
            result = parse_query(query)
            print("Connector Result:")
            print(result)
        except requests.RequestException as error:
            print("AI API Error:", error)
import requests


BASE_URL = "http://127.0.0.1:8000"


def main():
    # Test the GET endpoint.
    response = requests.get(BASE_URL, timeout=10)

    print("=== GET REQUEST ===")
    print(f"URL: {BASE_URL}")
    print(f"Status code: {response.status_code}")
    response.raise_for_status()
    print(f"Response: {response.json()}")

    # Sample census observation.
    data = {
        "age": 37,
        "workclass": "Private",
        "fnlgt": 178356,
        "education": "HS-grad",
        "education-num": 10,
        "marital-status": "Married-civ-spouse",
        "occupation": "Prof-specialty",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 40,
        "native-country": "United-States",
    }

    # Test the POST inference endpoint.
    response = requests.post(
        f"{BASE_URL}/data/",
        json=data,
        timeout=10,
    )

    print("\n=== POST REQUEST ===")
    print(f"URL: {BASE_URL}/data/")
    print(f"Status code: {response.status_code}")
    response.raise_for_status()
    print(f"Prediction: {response.json()}")

    print("\nLocal API testing completed successfully.")


if __name__ == "__main__":
    main()

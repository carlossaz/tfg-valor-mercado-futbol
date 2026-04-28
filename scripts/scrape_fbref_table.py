import requests
from bs4 import BeautifulSoup, Comment
import pandas as pd


def scrape_table_from_comments(url, table_id):
    session = requests.Session()

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/122.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://fbref.com/",
    }

    session.headers.update(headers)

    response = session.get(url)

    if response.status_code != 200:
        raise Exception(f"Failed to fetch page: {response.status_code}")

    soup = BeautifulSoup(response.text, "lxml")

    comments = soup.find_all(string=lambda text: isinstance(text, Comment))

    for comment in comments:
        if table_id in comment:
            comment_soup = BeautifulSoup(comment, "lxml")
            table = comment_soup.find("table", {"id": table_id})
            if table:
                df = pd.read_html(str(table))[0]
                return df

    raise Exception(f"Table {table_id} not found")

def main():
    url = "https://fbref.com/en/comps/9/2022-2023/passing/2022-2023-Premier-League-Stats"
    table_id = "stats_passing"

    df = scrape_table_from_comments(url, table_id)

    print(df.head())
    print(df.shape)


if __name__ == "__main__":
    main()

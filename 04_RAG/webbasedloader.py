import os

os.environ["USER_AGENT"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"

from langchain_community.document_loaders import WebBaseLoader

# url = "https://www.apple.com/qa/macbook-pro/"
url = "https://roadmap.sh/ai-engineer"
data = WebBaseLoader(url)
docs = data.load()

print(len(docs))
print(docs[0].metadata)
print(docs[0].page_content[:500])

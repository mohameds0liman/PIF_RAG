from langchain_community.document_loaders import PyPDFLoader
import os

current_path = os.path.dirname(os.path.abspath(__file__))
file_path=os.path.join(current_path,"../Data/PIF_Annual_Report_2024_EN.pdf")

pdf=PyPDFLoader(file_path=file_path).load()

import re
def clean_text(text):
  text=re.sub(r'\b\d{1,3}\b', '', text)
  text=re.sub(r'\s*\n\s*', ' ', text)
  text=re.sub(r'\s+', ' ', text).strip()
  return text
documents = []
for d in pdf:
    d.page_content = clean_text(d.page_content)
    documents.append(d)
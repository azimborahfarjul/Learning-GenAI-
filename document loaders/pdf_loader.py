from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/sdn.pdf")

docs = data.load()
print(len(docs))   #for every page one document is created.. in this case i have 63 pages so doc length is also 63 

print(docs[62]) 
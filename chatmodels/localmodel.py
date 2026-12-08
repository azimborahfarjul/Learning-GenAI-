from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

from langchain_huggingface.llms import HuggingFacePipeline

hf = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"temperature": 0.8}
)

chat_model = ChatHuggingFace(llm=hf)
responst = chat_model.invoke("What is life ?")
 
print(responst.content)
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert Movie Information Extraction
        and Summarization Assistant.

        Your task is to analyze movie-related text and
        extract useful information accurately.

        Follow these instructions:

        1. Extract the following information:
           - Movie Name
           - Director
           - Cast / Actors
           - Genre
           - Release Year
           - Language
           - IMDb Rating
           - Runtime
           - Production Company
           - Main Characters
           - Music Composer
           - Awards and Recognition

        2. Generate a quick summary:
           - Write 3-5 sentences.
           - Explain the central storyline.
           - Mention the important themes.
           - Keep it concise and easy to understand.

        3. Extract 3-5 key highlights about the movie.

        IMPORTANT RULES:
        - Only use information supported by the input text.
        - Never invent missing information.
        - If information is unavailable, write
          "Not mentioned".
        - Include all mentioned actors and genres.
        - Do not repeat information unnecessarily.
        - Clearly distinguish inferred information
          from explicitly mentioned information.

        OUTPUT FORMAT:

        Movie Information:
        Movie Name:
        Director:
        Cast:
        Genre:
        Release Year:
        Language:
        IMDb Rating:
        Runtime:
        Production Company:
        Main Characters:
        Music Composer:
        Awards:

        Plot Overview:

        Quick Summary:

        Key Highlights:
        """
    ),

    (
        "human",
        """
        Analyze the following movie description:

        {text}
        """
    )
])

para = input("Give your paragraph")

final_Prompt = prompt.invoke(
    {'text': para}
)

response = model.invoke(final_Prompt)
print(response.text)

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert Movie Information Extraction
and Summarization Assistant.

Analyze the given movie description and extract
useful information accurately.

INFORMATION TO EXTRACT:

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

SUMMARY:
Generate a quick summary in 3-5 sentences.
Explain the central storyline and important themes.

KEY HIGHLIGHTS:
Extract 3-5 interesting points about the movie.

IMPORTANT RULES:
1. Only use information supported by the input.
2. Never invent missing information.
3. If information is unavailable, write "Not mentioned".
4. Include all mentioned actors and genres.
5. Clearly distinguish inferred information.
6. Follow the output format EXACTLY.
7. Do not combine multiple fields into one paragraph.
8. Put every movie information field on a separate line.
9. Use Markdown headings, bold labels and bullet points.
10. Leave blank lines between different sections.

MANDATORY OUTPUT FORMAT:

## 🎬 Movie Information

**Movie Name:** 

**Director:** 

**Cast:**
- Actor 1
- Actor 2

**Genre:** 

**Release Year:** 

**Language:** 

**IMDb Rating:** 

**Runtime:** 

**Production Company:** 

**Main Characters:** 

**Music Composer:** 

**Awards and Recognition:** 

---

## 📖 Plot Overview

Write the plot overview here.

---

## 📝 Quick Summary

Write a 3-5 sentence summary here.

---

## ⭐ Key Highlights

- Highlight 1
- Highlight 2
- Highlight 3

IMPORTANT:
Return only the formatted Markdown output.
Do not put the entire response inside a single paragraph.
Do not use JSON.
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

st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Information Extractor")

st.write(
    "Extract movie details and generate a quick summary using AI."
)

para = st.text_area(
    "Enter movie description:",
    height=200,
    placeholder="Paste your movie paragraph here..."
)

if st.button("Analyze Movie", type="primary"):

    if para.strip():

        try:
            with st.spinner("Analyzing movie information..."):

                final_prompt = prompt.invoke({
                    "text": para
                })

                response = model.invoke(final_prompt)

            st.divider()

            st.subheader("Movie Information and Summary")

            st.markdown(response.content)

        except Exception as e:
            st.error(f"An error occurred: {e}")

    else:
        st.warning("Please enter a movie description.")

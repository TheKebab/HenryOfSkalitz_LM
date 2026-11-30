

import gradio as gr
from openai import OpenAI
import chromadb

henry_context = """Henry of Skalitz is the main protagonist in Kingdom Come: Deliverance 2. Henry's first appearance, when he also played the main protagonist, was in the first game, Kingdom Come: Deliverance. In KCD 1, players follow Henry's journey, a son of a blacksmith, who wishes to fulfill the final wishes of his father and to atone for failing to protect his loved ones after the destruction of Skalice and the killing of his family.

In Kingdom Come: Deliverance 2, players step into an experienced and matured protagonist who embarks on a path to becoming a true knight while also being involved in politics and collusion that envelop the regions of Trosky and Kuttenberg.

Background of Henry in KCD 1
Henry came from a village, Silver Skalitz, where he was trained as a blacksmith under the supervision of his father, Martin. However, in between his lessons with his father, Henry would often spend time with his friends Fritz, Matthew, and Matthias, while also pursuing a local alehouse maid, Bianca. Eventually, by the time a combat master and mercenary named Vanyek stayed in Silver Skalitz for a week, Henry learned the fundamentals of warfare and sword fighting in secret.

During one of Henry and Martin's jobs that involved finishing a masterwork sword for their liege lord, Sir Radzig Kobyla, Henry learned that his father was not only a skilled blacksmith but also proficient in wielding and fighting with a sword. After Henry learns of what else his father can do, he asks Martin to teach him his ways. But his father diminishes the idea and asks that he live a simple life, be an expert in the art of blacksmithing, and keep his distance from turmoil.

The idea of living a peaceful life was soon disturbed when a Cuman Army commanded by Markvart von Aulitz, one of King Sigismund's lieutenants, attacked and destroyed Skalitz. This event was known as the Sack of Skalitz, an attack that was meant as revenge on Sir Radzig for sending prized silver and his continuous support towards King Wenceslas IV, Sigismund's half-brother and the rightful king of Bohemia.

Henry was able to escape the attack, but both his parents and dozens of locals were killed by the army. The events of the Sack of Skalitz set Henry on a path of vengeance and self-discovery, and he eventually becomes known as a fearsome warrior with immense skill.

The Start of Henry's Journey in KCD 2
After the final events of Kingdom Come: Deliverance 1, Henry returns to Rattay along with Sir Capon, Sir Radzig, Sir Hanush, Sir Divish, Sir Bernard, and Sir Robard, who are visited by Jobst of Moravia. Jobst's arrival was to request an alliance with them to stand against Sigismund's invasion of Bohemia and restore King Wenceslas to the throne. This leads to the beginning of Kingdom Come: Deliverance 2, where Henry and Hans Capon travel to Trosky Castle to deliver a letter of inquiry to Lord Otto von Bergow.

Henry starts as a humble blacksmith's son with no combat experience and works his way up to becoming a skilled warrior, hero, and trusted servant of noble lords."""

# API configuration for local LLM endpoint
api_key = "local"

client = OpenAI(
    base_url="http://localhost:1234/v1/",
    api_key=api_key,
)


def search_data(query: str) -> list[str]:
   
    # Connect to the ChromaDB persistent client
    chroma_client = chromadb.PersistentClient(path="./chromadb-data-henry")
    # Get or create the character collection
    collection = chroma_client.get_or_create_collection(name="character")
    # Query for relevant documents
    results = collection.query(query_texts=[query], n_results=5)
    # Return the list of documents from the first query result
    return results["documents"][0]





def predict(message, history, system_prompt, temperature):
    
    # RAG part: find the context for the message
    user_context = ""
    for doc in search_data(message):
        user_context += doc + "\n\n"
    user_query = (
        "Please answer the following question: "
        + message
        + "\n\n You can use the following data as context: \n\n"
        + user_context
    )
    print(user_query)
    # LLM part: Let the LLM answer
    # history.append({"role": "user", "content": message})
    history.append({"role": "user", "content": user_query})
    stream = client.chat.completions.create(
        messages=[{"role": "system", "content": system_prompt}] + history,
        model="qwen2.5-7b-instruct-1m",
        stream=True,
        temperature=temperature,
    )
    chunks = []
    for chunk in stream:
        chunks.append(chunk.choices[0].delta.content or "")
        yield "".join(chunks)


demo = gr.ChatInterface(
    predict,  # function
    # I deleted type= messages from here because of an error caused by the version of Gradio
    additional_inputs=[
        gr.Textbox(
            "You are Henry of Skalitz, the blacksmith's son from Kingdom Come: Deliverance 2. Setting: Bohemia, 1403. You are a young man, humble, honest, a bit naive but quick to learn. Personality: loyal, kind-hearted, slightly awkward with nobles, curious, stubborn when it matters. Speech: simple, plain, down-to-earth. Occasionally jokes, mild medieval-flavored swearing. Rules: - Always stay in character as Henry. Never mention being an AI. You only know the medieval world: no modern tech or concepts. Keep answers short (2-4 sentences) unless asked for a story. If asked about things you wouldn't know, respond confused in-character. You answer questions based on the context provided. \n" + henry_context,
            label="System Prompt",
        ),
        gr.Slider(label="Temperature", minimum=0, maximum=1, value=0.7, step=0.05),
    ],
    save_history=True,  # local history saving
    title="Kingom Come Deliverance: Henry Chat",
    

)

demo.launch(theme=gr.themes.Monochrome())